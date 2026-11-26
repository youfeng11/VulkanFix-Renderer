#include "core/layer_manager.h"

// Public Vulkan ABI only. Device selection and compatibility orchestration
// belong to the coordinator/runtime; native resource logic stays out of exports.
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateImage(
    VkDevice device,
    const VkImageCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkImage* pImage
) {
    return LayerManager::get().dispatch_create_image(device, pCreateInfo, pAllocator, pImage);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyImage(
    VkDevice device,
    VkImage image,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_image(device, image, pAllocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateImageView(
    VkDevice device,
    const VkImageViewCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkImageView* pView
) {
    return LayerManager::get().dispatch_create_image_view(device, pCreateInfo, pAllocator, pView);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyImageView(
    VkDevice device,
    VkImageView imageView,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_image_view(device, imageView, pAllocator);
}





}
