#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkResetQueryPool(
    VkDevice device,
    VkQueryPool queryPool,
    uint32_t firstQuery,
    uint32_t queryCount
) {
    LayerManager::get().dispatch_reset_query_pool(device, queryPool, firstQuery, queryCount);
}

VK_LAYER_EXPORT void VKAPI_CALL vkResetQueryPoolEXT(
    VkDevice device,
    VkQueryPool queryPool,
    uint32_t firstQuery,
    uint32_t queryCount
) {
    LayerManager::get().dispatch_reset_query_pool(device, queryPool, firstQuery, queryCount);
}
VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginQuery(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags) {
    LayerManager::get().dispatch_query_begin(cmd,pool,query,flags);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndQuery(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query) {
    LayerManager::get().dispatch_query_end(cmd,pool,query);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer command, VkQueryPool pool, uint32_t first, uint32_t count) {
    LayerManager::get().dispatch_query_reset(command,pool,first,count);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginQueryIndexedEXT(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags, uint32_t index) {
    LayerManager::get().dispatch_query_begin_indexed(cmd,pool,query,flags,index);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndQueryIndexedEXT(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, uint32_t index) {
    LayerManager::get().dispatch_query_end_indexed(cmd,pool,query,index);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindTransformFeedbackBuffersEXT(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                                    const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* sizes) {
    LayerManager::get().dispatch_query_bind_feedback(cmd,first,count,buffers,offsets,sizes);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginTransformFeedbackEXT(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    LayerManager::get().dispatch_query_begin_feedback(cmd,first,count,buffers,offsets);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndTransformFeedbackEXT(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    LayerManager::get().dispatch_query_end_feedback(cmd,first,count,buffers,offsets);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindTransformFeedbackBuffers2EXT(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                                     const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    LayerManager::get().dispatch_query_bind_feedback_address(cmd, first, count, infos);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginTransformFeedback2EXT(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                               const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    LayerManager::get().dispatch_query_begin_feedback_address(cmd, first, count, infos);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndTransformFeedback2EXT(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                             const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    LayerManager::get().dispatch_query_end_feedback_address(cmd, first, count, infos);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginConditionalRenderingEXT(VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT* info) {
    LayerManager::get().dispatch_query_begin_conditional(cmd,info);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndConditionalRenderingEXT(VkCommandBuffer cmd) {
    LayerManager::get().dispatch_query_end_conditional(cmd);
}
}
