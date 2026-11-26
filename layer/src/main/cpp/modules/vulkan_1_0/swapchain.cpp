#include "swapchain.h"
#include "runtime/swapchain_window.h"
#include "layer_manager.h"
#include "timeline_scheduler.h"
#include "driver_loader.h"
#include "policy/presentation.h"
#include "backend/surface_present_modes.h"
#include "backend/swapchain_creation.h"
#include <string.h>
#include <strings.h>
#include <stdlib.h>
#include <algorithm>
#include <atomic>

REGISTER_LAYER_MODULE(SwapchainModule);

bool SwapchainModule::is_synthetic_surface(VkInstance instance, VkSurfaceKHR surface) {
    return surfaces_.lookup(instance, surface).synthetic;
}

namespace {
template<class Function>
Function physical_proc(VkPhysicalDevice physical, const char* name) {
    if (!physical) return nullptr;
    auto instance = vkfix::native_instance_for_physical(physical);
    if (!instance) instance = get_last_instance();
    if (auto resolver = get_real_instance_proc_addr())
        return reinterpret_cast<Function>(resolver(instance, name));
    return reinterpret_cast<Function>(get_real_proc(instance, VK_NULL_HANDLE, name));
}

VkResult submit_internal(VkQueue queue, uint32_t count, const VkSubmitInfo* submissions,
                         VkFence fence, PFN_vkQueueSubmit submit) {
    VkResult result{};
    if (vkfix::TimelineScheduler::get().submit_internal(queue, count, submissions, fence, result))
        return result;
    return submit ? submit(queue, count, submissions, fence) : VK_ERROR_INITIALIZATION_FAILED;
}

}

SwapchainModule::SwapchainModule()
    : ExtensionModuleBase(VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_SWAPCHAIN_SPEC_VERSION, 0),
      emulated_({[](VkDevice d, VkQueue& q, uint32_t& family) { return LayerManager::get().get_device_queue_info(d,q,family); },
                 submit_internal, [](VkQueue q) { return LayerManager::get().dispatch_queue_wait_idle(q); }}) {
    LOGI("SwapchainModule initialized");
}

bool SwapchainModule::on_create_android_surface(
    VkInstance instance,
    const VkAndroidSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSurfaceKHR* pSurface,
    VkResult& outResult
) {
    const auto create = reinterpret_cast<PFN_vkCreateAndroidSurfaceKHR>(
        get_real_proc(instance, VK_NULL_HANDLE, "vkCreateAndroidSurfaceKHR"));
    const auto destroy = reinterpret_cast<PFN_vkDestroySurfaceKHR>(
        get_real_proc(instance, VK_NULL_HANDLE, "vkDestroySurfaceKHR"));
    outResult = surfaces_.create(instance,pCreateInfo,pAllocator,pSurface,create,destroy);
    return true;
}

bool SwapchainModule::on_destroy_surface(
    VkInstance instance,
    VkSurfaceKHR surface,
    const VkAllocationCallbacks* pAllocator
) {
    const auto destroy = reinterpret_cast<PFN_vkDestroySurfaceKHR>(
        get_real_proc(instance, VK_NULL_HANDLE, "vkDestroySurfaceKHR"));
    surfaces_.destroy(instance,surface,pAllocator,destroy);
    return true;
}

bool SwapchainModule::on_get_physical_device_surface_support(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    VkSurfaceKHR surface,
    VkBool32* pSupported,
    VkResult& outResult
) {
    const auto entry = surfaces_.lookup(vkfix::native_instance_for_physical(physicalDevice), surface);
    if (!entry.synthetic && is_phys_device_native(physicalDevice)) return false;

    PFN_vkGetPhysicalDeviceSurfaceSupportKHR real_fn =
        entry.synthetic ? nullptr : physical_proc<PFN_vkGetPhysicalDeviceSurfaceSupportKHR>(physicalDevice, "vkGetPhysicalDeviceSurfaceSupportKHR");
    if (real_fn) {
        outResult = real_fn(physicalDevice, queueFamilyIndex, surface, pSupported);
        return true;
    }

    if (pSupported) *pSupported = VK_TRUE;
    outResult = VK_SUCCESS;
    return true;
}

bool SwapchainModule::on_get_physical_device_surface_capabilities(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    VkSurfaceCapabilitiesKHR* pSurfaceCapabilities,
    VkResult& outResult
) {
    if (!pSurfaceCapabilities) {
        outResult = VK_ERROR_INITIALIZATION_FAILED;
        return true;
    }

    uint32_t target_min_images = vkfix::preferred_swapchain_images(getenv("VULKAN_FIX_SWAPCHAIN_MIN_IMAGES"));

    const auto entry = surfaces_.lookup(vkfix::native_instance_for_physical(physicalDevice), surface);
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR real_fn =
        entry.synthetic ? nullptr : physical_proc<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(physicalDevice, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    if (real_fn) {
        outResult = real_fn(physicalDevice, surface, pSurfaceCapabilities);
        if (outResult != VK_SUCCESS) return true;
        pSurfaceCapabilities->minImageCount = vkfix::preferred_image_count(pSurfaceCapabilities->minImageCount,
            target_min_images, pSurfaceCapabilities->maxImageCount);
        outResult = VK_SUCCESS;
        return true;
    }

    if (!entry.synthetic && is_phys_device_native(physicalDevice)) return false;

    *pSurfaceCapabilities = entry.capabilities(target_min_images);
    outResult = VK_SUCCESS;
    return true;
}

bool SwapchainModule::on_get_physical_device_surface_formats(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    uint32_t* pSurfaceFormatCount,
    VkSurfaceFormatKHR* pSurfaceFormats,
    VkResult& outResult
) {
    const auto entry = surfaces_.lookup(vkfix::native_instance_for_physical(physicalDevice), surface);
    if (!entry.synthetic) {
        if (is_phys_device_native(physicalDevice)) return false;
        if (const auto query = physical_proc<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(physicalDevice, "vkGetPhysicalDeviceSurfaceFormatsKHR")) {
            outResult = query(physicalDevice, surface, pSurfaceFormatCount, pSurfaceFormats);
            return true;
        }
    }
    outResult = surfaces_.formats(pSurfaceFormatCount, pSurfaceFormats);
    return true;
}

bool SwapchainModule::on_get_physical_device_surface_present_modes(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    uint32_t* pPresentModeCount,
    VkPresentModeKHR* pPresentModes,
    VkResult& outResult
) {
    const auto entry = surfaces_.lookup(vkfix::native_instance_for_physical(physicalDevice), surface);
    if (!entry.synthetic) {
        if (is_phys_device_native(physicalDevice)) return false;
        if (const auto query = physical_proc<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(physicalDevice, "vkGetPhysicalDeviceSurfacePresentModesKHR")) {
            outResult = query(physicalDevice, surface, pPresentModeCount, pPresentModes);
            return true;
        }
    }
    outResult = surfaces_.present_modes(pPresentModeCount, pPresentModes);
    return true;
}

bool SwapchainModule::on_create_swapchain(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSwapchainKHR* pSwapchain,
    VkResult& outResult
) {
    if (!pCreateInfo || !pSwapchain) {
        outResult = VK_ERROR_INITIALIZATION_FAILED;
        return true;
    }

    VkSwapchainCreateInfoKHR modifiedInfo = *pCreateInfo;

    const uint32_t preferred = vkfix::preferred_swapchain_images(getenv("VULKAN_FIX_SWAPCHAIN_MIN_IMAGES"));

    const auto physDev = LayerManager::get().get_physical_device_for(device);

    const auto entry = surfaces_.lookup(vkfix::native_instance_for_physical(physDev), modifiedInfo.surface);
    // Query caps to avoid exceeding maxImageCount
    VkSurfaceCapabilitiesKHR caps{};
    bool have_caps = false;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR real_caps_fn =
        entry.synthetic ? nullptr : physical_proc<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(physDev, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    if (real_caps_fn && physDev && pCreateInfo->surface) {
        if (real_caps_fn(physDev, pCreateInfo->surface, &caps) == VK_SUCCESS) {
            have_caps = true;
        }
    }
    const auto minimum = vkfix::preferred_image_count(have_caps ? caps.minImageCount : 0, preferred,
                                                      have_caps ? caps.maxImageCount : 0);
    modifiedInfo.minImageCount = std::max(pCreateInfo->minImageCount, minimum);

    const auto candidate = vkfix::requested_present_mode(pCreateInfo->presentMode,
        getenv("VULKAN_FIX_PRESENT_MODE"), getenv("VULKAN_FIX_PREFER_MAILBOX"));
    if (candidate != modifiedInfo.presentMode) {
        if (candidate == VK_PRESENT_MODE_FIFO_KHR) {
            modifiedInfo.presentMode = candidate;
        } else if (!entry.synthetic) {
            const auto query = physical_proc<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
                physDev, "vkGetPhysicalDeviceSurfacePresentModesKHR");
            if (vkfix::backend::supports_present_mode(physDev, modifiedInfo.surface, candidate, query))
                modifiedInfo.presentMode = candidate;
        }
    }

    const bool replacing_emulated = emulated_.owns(device,pCreateInfo->oldSwapchain);
    const auto native = LayerManager::get().get_dispatch_table_slow(device);
    if (!entry.synthetic && !replacing_emulated) {
        outResult = vkfix::backend::create_native_swapchain(native->CreateSwapchain,device,
            *pCreateInfo,modifiedInfo,pAllocator,pSwapchain);
        if (outResult != VK_ERROR_EXTENSION_NOT_PRESENT || pCreateInfo->oldSwapchain || is_device_native(device)) return true;
    }

    VkPhysicalDeviceMemoryProperties memory_properties{};
    if (auto query = physical_proc<PFN_vkGetPhysicalDeviceMemoryProperties>(
            physDev, "vkGetPhysicalDeviceMemoryProperties"))
        query(physDev, &memory_properties);
    outResult = emulated_.create(device,native,entry.window,memory_properties,modifiedInfo,pAllocator,pSwapchain);
    return true;
}

bool SwapchainModule::on_destroy_swapchain(VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
    return emulated_.destroy(device,swapchain,allocator);
}
bool SwapchainModule::on_get_swapchain_images(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count,
        VkImage* images, VkResult& result) {
    return emulated_.images(device,swapchain,count,images,result);
}
bool SwapchainModule::on_acquire_next_image(VkDevice device, VkSwapchainKHR swapchain, uint64_t, VkSemaphore semaphore,
        VkFence fence, uint32_t* index, VkResult& result) {
    return emulated_.acquire(device,swapchain,semaphore,fence,index,result);
}
bool SwapchainModule::on_queue_present(VkDevice device, VkQueue queue, const VkPresentInfoKHR* info, VkResult& result) {
    return emulated_.present(device,queue,info,result);
}
