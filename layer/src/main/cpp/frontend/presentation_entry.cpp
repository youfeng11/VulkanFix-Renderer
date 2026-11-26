#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetDeviceGroupPresentCapabilitiesKHR(VkDevice device, VkDeviceGroupPresentCapabilitiesKHR* capabilities) {
    return LayerManager::get().dispatch_group_capabilities(device,capabilities);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetDeviceGroupSurfacePresentModesKHR(VkDevice device, VkSurfaceKHR surface, VkDeviceGroupPresentModeFlagsKHR* modes) {
    return LayerManager::get().dispatch_group_modes(device,surface,modes);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSwapchainKHR* pSwapchain
) {
    return LayerManager::get().dispatch_create_swapchain(device, pCreateInfo, pAllocator, pSwapchain);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroySwapchainKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_swapchain(device, swapchain, pAllocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetSwapchainImagesKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint32_t* pSwapchainImageCount,
    VkImage* pSwapchainImages
) {
    return LayerManager::get().dispatch_get_swapchain_images(device, swapchain, pSwapchainImageCount, pSwapchainImages);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkAcquireNextImageKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint64_t timeout,
    VkSemaphore semaphore,
    VkFence fence,
    uint32_t* pImageIndex
) {
    return LayerManager::get().dispatch_acquire_next_image(device, swapchain, timeout, semaphore, fence, pImageIndex);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkAcquireNextImage2KHR(
    VkDevice device,
    const VkAcquireNextImageInfoKHR* pAcquireInfo,
    uint32_t* pImageIndex
) {
    return LayerManager::get().dispatch_acquire_next_image2(device, pAcquireInfo, pImageIndex);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    VkSurfaceKHR surface,
    VkBool32* pSupported
) {
    return LayerManager::get().dispatch_get_physical_device_surface_support(physicalDevice, queueFamilyIndex, surface, pSupported);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    VkSurfaceCapabilitiesKHR* pSurfaceCapabilities
) {
    return LayerManager::get().dispatch_get_physical_device_surface_capabilities(physicalDevice, surface, pSurfaceCapabilities);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
    VkSurfaceCapabilities2KHR* pSurfaceCapabilities
) {
    return LayerManager::get().dispatch_get_physical_device_surface_capabilities2(physicalDevice, pSurfaceInfo, pSurfaceCapabilities);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    uint32_t* pSurfaceFormatCount,
    VkSurfaceFormatKHR* pSurfaceFormats
) {
    return LayerManager::get().dispatch_get_physical_device_surface_formats(physicalDevice, surface, pSurfaceFormatCount, pSurfaceFormats);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
    uint32_t* pSurfaceFormatCount,
    VkSurfaceFormat2KHR* pSurfaceFormats
) {
    return LayerManager::get().dispatch_get_physical_device_surface_formats2(physicalDevice, pSurfaceInfo, pSurfaceFormatCount, pSurfaceFormats);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    uint32_t* pPresentModeCount,
    VkPresentModeKHR* pPresentModes
) {
    return LayerManager::get().dispatch_get_physical_device_surface_present_modes(physicalDevice, surface, pPresentModeCount, pPresentModes);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateAndroidSurfaceKHR(
    VkInstance instance,
    const VkAndroidSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSurfaceKHR* pSurface
) {
    return LayerManager::get().dispatch_create_android_surface(instance, pCreateInfo, pAllocator, pSurface);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroySurfaceKHR(
    VkInstance instance,
    VkSurfaceKHR surface,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_surface(instance, surface, pAllocator);
}
}
