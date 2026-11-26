#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetEvent2(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    const VkDependencyInfo* pDependencyInfo
) {
    LayerManager::get().dispatch_cmd_set_event2(commandBuffer, event, pDependencyInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetEvent2KHR(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    const VkDependencyInfo* pDependencyInfo
) {
    LayerManager::get().dispatch_cmd_set_event2(commandBuffer, event, pDependencyInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdResetEvent2(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    VkPipelineStageFlags2 stageMask
) {
    LayerManager::get().dispatch_cmd_reset_event2(commandBuffer, event, stageMask);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdResetEvent2KHR(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    VkPipelineStageFlags2 stageMask
) {
    LayerManager::get().dispatch_cmd_reset_event2(commandBuffer, event, stageMask);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdWaitEvents2(
    VkCommandBuffer commandBuffer,
    uint32_t eventCount,
    const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos
) {
    LayerManager::get().dispatch_cmd_wait_events2(commandBuffer, eventCount, pEvents, pDependencyInfos);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdWaitEvents2KHR(
    VkCommandBuffer commandBuffer,
    uint32_t eventCount,
    const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos
) {
    LayerManager::get().dispatch_cmd_wait_events2(commandBuffer, eventCount, pEvents, pDependencyInfos);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask,
    VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount,
    const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers
) {
    LayerManager::get().dispatch_cmd_pipeline_barrier(
        commandBuffer,
        srcStageMask,
        dstStageMask,
        dependencyFlags,
        memoryBarrierCount,
        pMemoryBarriers,
        bufferMemoryBarrierCount,
        pBufferMemoryBarriers,
        imageMemoryBarrierCount,
        pImageMemoryBarriers);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPipelineBarrier2(
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo* pDependencyInfo
) {
    LayerManager::get().dispatch_cmd_pipeline_barrier2(commandBuffer, pDependencyInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPipelineBarrier2KHR(
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo* pDependencyInfo
) {
    LayerManager::get().dispatch_cmd_pipeline_barrier2(commandBuffer, pDependencyInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdWriteTimestamp2(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags2 stage,
    VkQueryPool queryPool,
    uint32_t query
) {
    LayerManager::get().dispatch_cmd_write_timestamp2(commandBuffer, stage, queryPool, query);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdWriteTimestamp2KHR(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags2 stage,
    VkQueryPool queryPool,
    uint32_t query
) {
    LayerManager::get().dispatch_cmd_write_timestamp2(commandBuffer, stage, queryPool, query);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdExecuteCommands(
    VkCommandBuffer commandBuffer,
    uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers
) {
    LayerManager::get().dispatch_cmd_execute_commands(commandBuffer, commandBufferCount, pCommandBuffers);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetEvent(VkCommandBuffer command, VkEvent event, VkPipelineStageFlags stages) {
    LayerManager::get().dispatch_cmd_set_event(command,event,stages);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdResetEvent(VkCommandBuffer command, VkEvent event, VkPipelineStageFlags stages) {
    LayerManager::get().dispatch_cmd_reset_event(command,event,stages);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdWaitEvents(VkCommandBuffer command, uint32_t count, const VkEvent* events, VkPipelineStageFlags source, VkPipelineStageFlags target, uint32_t memory_count, const VkMemoryBarrier* memory, uint32_t buffer_count, const VkBufferMemoryBarrier* buffers, uint32_t image_count, const VkImageMemoryBarrier* images) {
    LayerManager::get().dispatch_cmd_wait_events(command,count,events,source,target,memory_count,memory,buffer_count,buffers,image_count,images);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdWriteTimestamp(VkCommandBuffer command, VkPipelineStageFlagBits stage, VkQueryPool pool, uint32_t query) {
    LayerManager::get().dispatch_cmd_write_timestamp(command,stage,pool,query);
}
}
