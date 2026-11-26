#pragma once
#include <vulkan/vulkan.h>

namespace vkfix::backend {
inline VkResult create_native_swapchain(PFN_vkCreateSwapchainKHR create, VkDevice device,
        const VkSwapchainCreateInfoKHR& original, const VkSwapchainCreateInfoKHR& preferred,
        const VkAllocationCallbacks* allocator, VkSwapchainKHR* output) {
    *output = VK_NULL_HANDLE;
    if (!create) return VK_ERROR_EXTENSION_NOT_PRESENT;
    // A replacement retires oldSwapchain at the first attempt, even on failure.
    const bool try_preferred = original.minImageCount != preferred.minImageCount ||
                               original.presentMode != preferred.presentMode;
    VkSwapchainKHR handle{};
    VkResult result = create(device, try_preferred ? &preferred : &original, allocator, &handle);
    if (try_preferred && !original.oldSwapchain && result == VK_ERROR_INITIALIZATION_FAILED) {
        handle = VK_NULL_HANDLE;
        result = create(device, &original, allocator, &handle);
    }
    if (result != VK_SUCCESS) return result;
    if (!handle) return VK_ERROR_INITIALIZATION_FAILED;
    *output = handle;
    return VK_SUCCESS;
}
}
