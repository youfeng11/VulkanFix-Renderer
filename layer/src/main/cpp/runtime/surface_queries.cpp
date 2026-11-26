#include "surface_queries.h"
#include "policy/presentation.h"
#include "core/layer_module.h"
#include <algorithm>
#include <new>

namespace vkfix::runtime {
VkResult SurfaceQueries::support(
    uint32_t queueFamilyIndex,
    VkSurfaceKHR surface,
    VkBool32* pSupported
) {
    const auto physicalDevice = context_.physical;
    VkResult res = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_get_physical_device_surface_support(physicalDevice, queueFamilyIndex, surface, pSupported, res)) {
            return res;
        }
    }
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR real_fn =
        context_.proc<PFN_vkGetPhysicalDeviceSurfaceSupportKHR>("vkGetPhysicalDeviceSurfaceSupportKHR");
    if (real_fn) {
        return real_fn(physicalDevice, queueFamilyIndex, surface, pSupported);
    }
    if (pSupported) *pSupported = VK_TRUE;
    return VK_SUCCESS;
}

VkResult SurfaceQueries::capabilities(
    VkSurfaceKHR surface,
    VkSurfaceCapabilitiesKHR* pSurfaceCapabilities
) {
    const auto physicalDevice = context_.physical;
    VkResult res = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_get_physical_device_surface_capabilities(physicalDevice, surface, pSurfaceCapabilities, res)) {
            return res;
        }
    }
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR real_fn =
        context_.proc<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>("vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    if (real_fn) {
        res = real_fn(physicalDevice, surface, pSurfaceCapabilities);
        if (res == VK_SUCCESS && pSurfaceCapabilities) {
            pSurfaceCapabilities->minImageCount = preferred_image_count(pSurfaceCapabilities->minImageCount,
                context_.preferred_images(context_.owner), pSurfaceCapabilities->maxImageCount);
        }
        return res;
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}

VkResult SurfaceQueries::capabilities2(
    const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
    VkSurfaceCapabilities2KHR* pSurfaceCapabilities
) {
    const auto physicalDevice = context_.physical;
    if (!pSurfaceInfo || !pSurfaceCapabilities) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR real_fn =
        (context_.module && context_.module->is_synthetic_surface(context_.instance,pSurfaceInfo->surface)) ? nullptr : context_.proc<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>("vkGetPhysicalDeviceSurfaceCapabilities2KHR");
    VkResult res = VK_SUCCESS;
    if (real_fn) {
        res = real_fn(physicalDevice, pSurfaceInfo, pSurfaceCapabilities);
    } else {
        res = capabilities( pSurfaceInfo->surface, &pSurfaceCapabilities->surfaceCapabilities);
    }
    if (res == VK_SUCCESS) {
        auto& caps = pSurfaceCapabilities->surfaceCapabilities;
        caps.minImageCount = preferred_image_count(caps.minImageCount, context_.preferred_images(context_.owner),
                                                  caps.maxImageCount);
    }
    return res;
}

VkResult SurfaceQueries::formats(
    VkSurfaceKHR surface,
    uint32_t* pSurfaceFormatCount,
    VkSurfaceFormatKHR* pSurfaceFormats
) {
    const auto physicalDevice = context_.physical;
    VkResult res = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_get_physical_device_surface_formats(physicalDevice, surface, pSurfaceFormatCount, pSurfaceFormats, res)) {
            return res;
        }
    }
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR real_fn =
        context_.proc<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>("vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (real_fn) {
        return real_fn(physicalDevice, surface, pSurfaceFormatCount, pSurfaceFormats);
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}

VkResult SurfaceQueries::modes(
    VkSurfaceKHR surface,
    uint32_t* pPresentModeCount,
    VkPresentModeKHR* pPresentModes
) {
    const auto physicalDevice = context_.physical;
    VkResult res = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_get_physical_device_surface_present_modes(physicalDevice, surface, pPresentModeCount, pPresentModes, res)) {
            return res;
        }
    }
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR real_fn =
        context_.proc<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>("vkGetPhysicalDeviceSurfacePresentModesKHR");
    if (real_fn) {
        return real_fn(physicalDevice, surface, pPresentModeCount, pPresentModes);
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}

VkResult SurfaceQueries::create(
    const VkAndroidSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSurfaceKHR* pSurface
) {
    const auto instance = context_.instance;
    VkResult res = VK_SUCCESS;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_create_android_surface(instance, pCreateInfo, pAllocator, pSurface, res)) {
            return res;
        }
    }
    PFN_vkCreateAndroidSurfaceKHR real_fn =
        context_.proc<PFN_vkCreateAndroidSurfaceKHR>("vkCreateAndroidSurfaceKHR");
    if (real_fn) {
        return real_fn(instance, pCreateInfo, pAllocator, pSurface);
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}

void SurfaceQueries::destroy(
    VkSurfaceKHR surface,
    const VkAllocationCallbacks* pAllocator
) {
    const auto instance = context_.instance;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_destroy_surface(instance, surface, pAllocator)) {
            return;
        }
    }
    PFN_vkDestroySurfaceKHR real_fn =
        context_.proc<PFN_vkDestroySurfaceKHR>("vkDestroySurfaceKHR");
    if (real_fn) {
        real_fn(instance, surface, pAllocator);
    }
}

VkResult SurfaceQueries::formats2(const VkPhysicalDeviceSurfaceInfo2KHR* info, uint32_t* count, VkSurfaceFormat2KHR* output) {
    if (!info) return VK_ERROR_INITIALIZATION_FAILED;
    if (const auto native = (context_.module && context_.module->is_synthetic_surface(context_.instance,info->surface)) ? nullptr : context_.proc<PFN_vkGetPhysicalDeviceSurfaceFormats2KHR>("vkGetPhysicalDeviceSurfaceFormats2KHR"))
        return native(context_.physical,info,count,output);
    if (!output) return formats(info->surface,count,nullptr);
    if (!count) return VK_ERROR_INITIALIZATION_FAILED;
    const auto capacity = *count;
    // A nonnull zero-capacity output is not a count-only request. Preserve
    // native INCOMPLETE/errors and never overwrite caller-owned headers.
    std::vector<VkSurfaceFormatKHR> values(std::max(1u,capacity));
    uint32_t written = capacity;
    const auto result = formats(info->surface,&written,values.data());
    if (result == VK_SUCCESS || result == VK_INCOMPLETE) {
        written = std::min(written,capacity);
        for (uint32_t i = 0; i < written; ++i) output[i].surfaceFormat = values[i];
        *count = written;
    }
    return result;
}
}
