#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer,
    VkBuffer srcBuffer,
    VkBuffer dstBuffer,
    uint32_t regionCount,
    const VkBufferCopy* pRegions
) {
    LayerManager::get().dispatch_cmd_copy_buffer(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdCopyImage(
    VkCommandBuffer commandBuffer,
    VkImage srcImage,
    VkImageLayout srcImageLayout,
    VkImage dstImage,
    VkImageLayout dstImageLayout,
    uint32_t regionCount,
    const VkImageCopy* pRegions
) {
    LayerManager::get().dispatch_cmd_copy_image(commandBuffer, srcImage, srcImageLayout, dstImage, dstImageLayout, regionCount, pRegions);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBlitImage(
    VkCommandBuffer commandBuffer,
    VkImage srcImage,
    VkImageLayout srcImageLayout,
    VkImage dstImage,
    VkImageLayout dstImageLayout,
    uint32_t regionCount,
    const VkImageBlit* pRegions,
    VkFilter filter
) {
    LayerManager::get().dispatch_cmd_blit_image(commandBuffer, srcImage, srcImageLayout, dstImage, dstImageLayout, regionCount, pRegions, filter);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdClearAttachments(
    VkCommandBuffer commandBuffer,
    uint32_t attachmentCount,
    const VkClearAttachment* pAttachments,
    uint32_t rectCount,
    const VkClearRect* pRects
) {
    LayerManager::get().dispatch_cmd_clear_attachments(commandBuffer, attachmentCount, pAttachments, rectCount, pRects);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer commandBuffer,
    VkImage image,
    VkImageLayout imageLayout,
    const VkClearColorValue* pColor,
    uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges
) {
    LayerManager::get().dispatch_cmd_clear_color_image(commandBuffer, image, imageLayout, pColor, rangeCount, pRanges);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdClearDepthStencilImage(
    VkCommandBuffer commandBuffer,
    VkImage image,
    VkImageLayout imageLayout,
    const VkClearDepthStencilValue* pDepthStencil,
    uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges
) {
    LayerManager::get().dispatch_cmd_clear_depth_stencil_image(commandBuffer, image, imageLayout, pDepthStencil, rangeCount, pRanges);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdCopyBufferToImage(VkCommandBuffer command, VkBuffer source, VkImage target, VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions) {
    LayerManager::get().dispatch_cmd_buffer_to_image(command,source,target,layout,count,regions);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdCopyImageToBuffer(VkCommandBuffer command, VkImage source, VkImageLayout layout, VkBuffer target, uint32_t count, const VkBufferImageCopy* regions) {
    LayerManager::get().dispatch_cmd_image_to_buffer(command,source,layout,target,count,regions);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdFillBuffer(VkCommandBuffer command, VkBuffer target, VkDeviceSize offset, VkDeviceSize size, uint32_t value) {
    LayerManager::get().dispatch_cmd_fill_buffer(command,target,offset,size,value);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdUpdateBuffer(VkCommandBuffer command, VkBuffer target, VkDeviceSize offset, VkDeviceSize size, const void* values) {
    LayerManager::get().dispatch_cmd_update_buffer(command,target,offset,size,values);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdResolveImage(VkCommandBuffer command, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageResolve* regions) {
    LayerManager::get().dispatch_cmd_resolve_image(command,source,source_layout,target,target_layout,count,regions);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdCopyQueryPoolResults(VkCommandBuffer command, VkQueryPool pool, uint32_t first, uint32_t count, VkBuffer target, VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags) {
    LayerManager::get().dispatch_cmd_copy_query_results(command,pool,first,count,target,offset,stride,flags);
}
}
