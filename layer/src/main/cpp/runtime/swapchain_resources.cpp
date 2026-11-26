#include "swapchain_resources.h"
#include "policy/presentation.h"
#include "backend/swapchain_creation.h"
#include "state/swapchain_state.h"
#include "core/layer_module.h"
#include "core/multiview_attachments.h"
#include <algorithm>
#include <new>

namespace vkfix::runtime {
VkResult SwapchainResources::remember(VkResult result, const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain) {
    if (result != VK_SUCCESS || !info || !swapchain || !*swapchain) return result;
    try {
        if (context_.track_images(context_.owner,context_.device))
            MultiviewAttachments::get().remember_swapchain(context_.device,*swapchain,*info);
        context_.metadata->remember(context_.device,*swapchain,*info);
    } catch (const std::bad_alloc&) {
        destroy(*swapchain,allocator); *swapchain = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return result;
}
VkResult SwapchainResources::create(const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain) {
    VkResult result = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled() &&
        context_.module->on_create_swapchain(context_.device,info,allocator,swapchain,result))
        return remember(result,info,allocator,swapchain);
    const auto& dt = context_.dispatch();
    auto native = dt.CreateSwapchain ? dt.CreateSwapchain : context_.proc<PFN_vkCreateSwapchainKHR>("vkCreateSwapchainKHR");
    if (!info || !swapchain) return VK_ERROR_INITIALIZATION_FAILED;
    auto modified = *info;
    modified.minImageCount = preferred_image_count(modified.minImageCount,context_.preferred_images(context_.owner));
    result = backend::create_native_swapchain(native,context_.device,*info,modified,allocator,swapchain);
    return remember(result,info,allocator,swapchain);
}
void SwapchainResources::destroy(VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
    MultiviewAttachments::get().forget_swapchain(context_.device,swapchain);
    context_.metadata->forget(context_.device,swapchain);
    if (context_.module && context_.module->is_enabled() && context_.module->on_destroy_swapchain(context_.device,swapchain,allocator)) return;
    const auto& dt = context_.dispatch();
    auto native = dt.DestroySwapchain ? dt.DestroySwapchain : context_.proc<PFN_vkDestroySwapchainKHR>("vkDestroySwapchainKHR");
    if (native) native(context_.device,swapchain,allocator);
}
VkResult SwapchainResources::images(VkSwapchainKHR swapchain, uint32_t* count, VkImage* images) {
    VkResult result = VK_SUCCESS;
    const bool handled = context_.module && context_.module->is_enabled() &&
        context_.module->on_get_swapchain_images(context_.device,swapchain,count,images,result);
    if (!handled) {
        const auto& dt = context_.dispatch();
        auto native = dt.GetSwapchainImages ? dt.GetSwapchainImages : context_.proc<PFN_vkGetSwapchainImagesKHR>("vkGetSwapchainImagesKHR");
        result = native ? native(context_.device,swapchain,count,images) : VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if ((result == VK_SUCCESS || result == VK_INCOMPLETE) && images && count && context_.track_images(context_.owner,context_.device)) {
        try { MultiviewAttachments::get().remember_swapchain_images(context_.device,swapchain,*count,images); }
        catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    }
    if (result == VK_SUCCESS && images && count && *count) {
        const auto meta = context_.metadata->get(context_.device,swapchain);
        if (meta) {
            std::lock_guard lock(*context_.observers_mutex);
            for (auto& module : *context_.observers)
                module->on_post_get_swapchain_images(context_.device,swapchain,meta->format,meta->extent,meta->usage,*count,images);
        }
    }
    return result;
}

VkResult SwapchainResources::acquire(
    VkSwapchainKHR swapchain,
    uint64_t timeout,
    VkSemaphore semaphore,
    VkFence fence,
    uint32_t* pImageIndex
) {
    const auto device = context_.device;
    VkResult res = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_acquire_next_image(device, swapchain, timeout, semaphore, fence, pImageIndex, res)) {
            return res;
        }
    }
    const auto& dt = context_.dispatch();
    if (dt.AcquireNextImage) {
        res = dt.AcquireNextImage(device, swapchain, timeout, semaphore, fence, pImageIndex);
        if (res == VK_TIMEOUT && timeout > 0 && timeout != UINT64_MAX) {
            LOGW("LayerManager: vkAcquireNextImageKHR timed out after %llu ns, retrying with 5s timeout to prevent crash...",
                 (unsigned long long)timeout);
            res = dt.AcquireNextImage(device, swapchain, 5000000000ULL, semaphore, fence, pImageIndex);
        }
        return res;
    }
    PFN_vkAcquireNextImageKHR real_fn =
        context_.proc<PFN_vkAcquireNextImageKHR>("vkAcquireNextImageKHR");
    if (real_fn) {
        res = real_fn(device, swapchain, timeout, semaphore, fence, pImageIndex);
        if (res == VK_TIMEOUT && timeout > 0 && timeout != UINT64_MAX) {
            LOGW("LayerManager: vkAcquireNextImageKHR timed out after %llu ns, retrying with 5s timeout to prevent crash...",
                 (unsigned long long)timeout);
            res = real_fn(device, swapchain, 5000000000ULL, semaphore, fence, pImageIndex);
        }
        return res;
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}

VkResult SwapchainResources::acquire2(
    const VkAcquireNextImageInfoKHR* pAcquireInfo,
    uint32_t* pImageIndex
) {
    const auto device = context_.device;
    if (!pAcquireInfo) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_acquire_next_image(device, pAcquireInfo->swapchain, pAcquireInfo->timeout, pAcquireInfo->semaphore, pAcquireInfo->fence, pImageIndex, res)) {
            return res;
        }
    }
    const auto& dt = context_.dispatch();
    if (dt.AcquireNextImage2) {
        res = dt.AcquireNextImage2(device, pAcquireInfo, pImageIndex);
        if (res == VK_TIMEOUT && pAcquireInfo->timeout > 0 && pAcquireInfo->timeout != UINT64_MAX) {
            LOGW("LayerManager: vkAcquireNextImage2KHR timed out after %llu ns, retrying with 5s timeout to prevent crash...",
                 (unsigned long long)pAcquireInfo->timeout);
            VkAcquireNextImageInfoKHR retry_info = *pAcquireInfo;
            retry_info.timeout = 5000000000ULL;
            res = dt.AcquireNextImage2(device, &retry_info, pImageIndex);
        }
        return res;
    }
    PFN_vkAcquireNextImage2KHR real_fn =
        context_.proc<PFN_vkAcquireNextImage2KHR>("vkAcquireNextImage2KHR");
    if (real_fn) {
        res = real_fn(device, pAcquireInfo, pImageIndex);
        if (res == VK_TIMEOUT && pAcquireInfo->timeout > 0 && pAcquireInfo->timeout != UINT64_MAX) {
            LOGW("LayerManager: vkAcquireNextImage2KHR timed out after %llu ns, retrying with 5s timeout to prevent crash...",
                 (unsigned long long)pAcquireInfo->timeout);
            VkAcquireNextImageInfoKHR retry_info = *pAcquireInfo;
            retry_info.timeout = 5000000000ULL;
            res = real_fn(device, &retry_info, pImageIndex);
        }
        return res;
    }
    return acquire( pAcquireInfo->swapchain, pAcquireInfo->timeout, pAcquireInfo->semaphore, pAcquireInfo->fence, pImageIndex);
}

VkResult SwapchainResources::group_capabilities(
    VkDeviceGroupPresentCapabilitiesKHR* pDeviceGroupPresentCapabilities
) {
    const auto device = context_.device;
    PFN_vkGetDeviceGroupPresentCapabilitiesKHR real_fn =
        context_.proc<PFN_vkGetDeviceGroupPresentCapabilitiesKHR>("vkGetDeviceGroupPresentCapabilitiesKHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkGetDeviceGroupPresentCapabilitiesKHR>("vkGetDeviceGroupPresentCapabilities");
    }
    if (real_fn) {
        return real_fn(device, pDeviceGroupPresentCapabilities);
    }
    if (!pDeviceGroupPresentCapabilities) return VK_ERROR_INITIALIZATION_FAILED;
    memset(pDeviceGroupPresentCapabilities->presentMask, 0,
           sizeof(pDeviceGroupPresentCapabilities->presentMask));
    pDeviceGroupPresentCapabilities->presentMask[0] = 1;
    pDeviceGroupPresentCapabilities->modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    return VK_SUCCESS;
}

VkResult SwapchainResources::group_modes(
    VkSurfaceKHR surface,
    VkDeviceGroupPresentModeFlagsKHR* pModes
) {
    const auto device = context_.device;
    PFN_vkGetDeviceGroupSurfacePresentModesKHR real_fn =
        context_.proc<PFN_vkGetDeviceGroupSurfacePresentModesKHR>("vkGetDeviceGroupSurfacePresentModesKHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkGetDeviceGroupSurfacePresentModesKHR>("vkGetDeviceGroupSurfacePresentModes");
    }
    if (real_fn) {
        return real_fn(device, surface, pModes);
    }
    if (!pModes) return VK_ERROR_INITIALIZATION_FAILED;
    *pModes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    return VK_SUCCESS;
}
}
