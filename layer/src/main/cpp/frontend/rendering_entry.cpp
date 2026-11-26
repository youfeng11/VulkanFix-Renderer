#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
    return LayerManager::get().dispatch_create_render_pass(device,info,allocator,pass);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyRenderPass(VkDevice device, VkRenderPass pass, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_render_pass(device,pass,allocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkFramebuffer* framebuffer) {
    return LayerManager::get().dispatch_create_framebuffer(device,info,allocator,framebuffer);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_framebuffer(device,framebuffer,allocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateRenderPass2(
    VkDevice device,
    const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkRenderPass* pRenderPass
) {
    return LayerManager::get().dispatch_create_render_pass2(device, pCreateInfo, pAllocator, pRenderPass);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateRenderPass2KHR(
    VkDevice device,
    const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkRenderPass* pRenderPass
) {
    return LayerManager::get().dispatch_create_render_pass2(device, pCreateInfo, pAllocator, pRenderPass);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginRendering(
    VkCommandBuffer commandBuffer,
    const VkRenderingInfo* pRenderingInfo
) {
    LayerManager::get().dispatch_cmd_begin_rendering(commandBuffer, pRenderingInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginRenderingKHR(
    VkCommandBuffer commandBuffer,
    const VkRenderingInfo* pRenderingInfo
) {
    LayerManager::get().dispatch_cmd_begin_rendering(commandBuffer, pRenderingInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndRendering(
    VkCommandBuffer commandBuffer
) {
    LayerManager::get().dispatch_cmd_end_rendering(commandBuffer);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndRenderingKHR(
    VkCommandBuffer commandBuffer
) {
    LayerManager::get().dispatch_cmd_end_rendering(commandBuffer);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginRenderPass(
    VkCommandBuffer commandBuffer,
    const VkRenderPassBeginInfo* pRenderPassBegin,
    VkSubpassContents contents
) {
    LayerManager::get().dispatch_cmd_begin_render_pass(commandBuffer, pRenderPassBegin, contents);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdNextSubpass(
    VkCommandBuffer commandBuffer,
    VkSubpassContents contents
) {
    LayerManager::get().dispatch_cmd_next_subpass(commandBuffer, contents);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndRenderPass(
    VkCommandBuffer commandBuffer
) {
    LayerManager::get().dispatch_cmd_end_render_pass(commandBuffer);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginRenderPass2(
    VkCommandBuffer commandBuffer,
    const VkRenderPassBeginInfo* pRenderPassBegin,
    const VkSubpassBeginInfo* pSubpassBeginInfo
) {
    LayerManager::get().dispatch_cmd_begin_render_pass2(commandBuffer, pRenderPassBegin, pSubpassBeginInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginRenderPass2KHR(
    VkCommandBuffer commandBuffer,
    const VkRenderPassBeginInfo* pRenderPassBegin,
    const VkSubpassBeginInfo* pSubpassBeginInfo
) {
    LayerManager::get().dispatch_cmd_begin_render_pass2(commandBuffer, pRenderPassBegin, pSubpassBeginInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdNextSubpass2(
    VkCommandBuffer commandBuffer,
    const VkSubpassBeginInfo* pSubpassBeginInfo,
    const VkSubpassEndInfo* pSubpassEndInfo
) {
    LayerManager::get().dispatch_cmd_next_subpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdNextSubpass2KHR(
    VkCommandBuffer commandBuffer,
    const VkSubpassBeginInfo* pSubpassBeginInfo,
    const VkSubpassEndInfo* pSubpassEndInfo
) {
    LayerManager::get().dispatch_cmd_next_subpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndRenderPass2(
    VkCommandBuffer commandBuffer,
    const VkSubpassEndInfo* pSubpassEndInfo
) {
    LayerManager::get().dispatch_cmd_end_render_pass2(commandBuffer, pSubpassEndInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndRenderPass2KHR(
    VkCommandBuffer commandBuffer,
    const VkSubpassEndInfo* pSubpassEndInfo
) {
    LayerManager::get().dispatch_cmd_end_render_pass2(commandBuffer, pSubpassEndInfo);
}
}
