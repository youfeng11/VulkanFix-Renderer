#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice device,
    const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkCommandBuffer* pCommandBuffers
) {
    return LayerManager::get().dispatch_allocate_command_buffers(
        device, pAllocateInfo, pCommandBuffers);
}

VK_LAYER_EXPORT void VKAPI_CALL vkFreeCommandBuffers(
    VkDevice device,
    VkCommandPool commandPool,
    uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers
) {
    LayerManager::get().dispatch_free_command_buffers(
        device, commandPool, commandBufferCount, pCommandBuffers);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkBeginCommandBuffer(
    VkCommandBuffer commandBuffer,
    const VkCommandBufferBeginInfo* pBeginInfo
) {
    return LayerManager::get().dispatch_begin_command_buffer(
        commandBuffer, pBeginInfo);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkResetCommandBuffer(
    VkCommandBuffer commandBuffer,
    VkCommandBufferResetFlags flags
) {
    return LayerManager::get().dispatch_reset_command_buffer(
        commandBuffer, flags);
}

VK_LAYER_EXPORT void VKAPI_CALL vkTrimCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    VkCommandPoolTrimFlags flags
) {
    LayerManager::get().dispatch_trim_command_pool(device, commandPool, flags);
}
VK_LAYER_EXPORT void VKAPI_CALL vkTrimCommandPoolKHR(
    VkDevice device,
    VkCommandPool commandPool,
    VkCommandPoolTrimFlags flags
) {
    LayerManager::get().dispatch_trim_command_pool(device, commandPool, flags);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateCommandPool(VkDevice device, const VkCommandPoolCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkCommandPool* pool) {
    return LayerManager::get().dispatch_create_command_pool(device,info,allocator,pool);
}
VK_LAYER_EXPORT void VKAPI_CALL vkDestroyCommandPool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_command_pool(device,pool,allocator);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkResetCommandPool(VkDevice device, VkCommandPool pool, VkCommandPoolResetFlags flags) {
    return LayerManager::get().dispatch_reset_command_pool(device,pool,flags);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkEndCommandBuffer(VkCommandBuffer command) {
    return LayerManager::get().dispatch_end_command_buffer(command);
}
}
