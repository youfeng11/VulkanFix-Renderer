#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawMultiEXT(VkCommandBuffer cmd, uint32_t count, const VkMultiDrawInfoEXT* info, uint32_t instances, uint32_t first_instance, uint32_t stride) {
    LayerManager::get().dispatch_cmd_draw_multi(cmd,count,info,instances,first_instance,stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawMultiIndexedEXT(VkCommandBuffer cmd, uint32_t count, const VkMultiDrawIndexedInfoEXT* info, uint32_t instances, uint32_t first_instance, uint32_t stride, const int32_t* vertex_offset) {
    LayerManager::get().dispatch_cmd_draw_multi_indexed(cmd,count,info,instances,first_instance,stride,vertex_offset);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDraw(
    VkCommandBuffer commandBuffer,
    uint32_t vertexCount,
    uint32_t instanceCount,
    uint32_t firstVertex,
    uint32_t firstInstance
) {
    LayerManager::get().dispatch_cmd_draw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndexed(
    VkCommandBuffer commandBuffer,
    uint32_t indexCount,
    uint32_t instanceCount,
    uint32_t firstIndex,
    int32_t vertexOffset,
    uint32_t firstInstance
) {
    LayerManager::get().dispatch_cmd_draw_indexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    uint32_t drawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indirect(commandBuffer, buffer, offset, drawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndexedIndirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    uint32_t drawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indexed_indirect(commandBuffer, buffer, offset, drawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndirectByteCountEXT(
    VkCommandBuffer cmd, uint32_t instances, uint32_t first_instance, VkBuffer counter,
    VkDeviceSize buffer_offset, uint32_t counter_offset, uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indirect_byte_count(cmd, instances, first_instance, counter,
                                                             buffer_offset, counter_offset, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndirectByteCount2EXT(
    VkCommandBuffer cmd, uint32_t instances, uint32_t first_instance, const VkBindTransformFeedbackBuffer2InfoEXT* counter,
    uint32_t counter_offset, uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indirect_byte_count_address(cmd, instances, first_instance, counter,
                                                                     counter_offset, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndirectCount(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndirectCountKHR(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndirectCountAMD(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndexedIndirectCount(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indexed_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndexedIndirectCountKHR(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indexed_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDrawIndexedIndirectCountAMD(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride
) {
    LayerManager::get().dispatch_cmd_draw_indexed_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDispatch(
    VkCommandBuffer commandBuffer,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ
) {
    LayerManager::get().dispatch_cmd_dispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDispatchIndirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset
) {
    LayerManager::get().dispatch_cmd_dispatch_indirect(commandBuffer, buffer, offset);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDispatchBase(
    VkCommandBuffer commandBuffer,
    uint32_t baseGroupX,
    uint32_t baseGroupY,
    uint32_t baseGroupZ,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ
) {
    LayerManager::get().dispatch_cmd_dispatch_base(
        commandBuffer, baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY, groupCountZ);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdDispatchBaseKHR(
    VkCommandBuffer commandBuffer,
    uint32_t baseGroupX,
    uint32_t baseGroupY,
    uint32_t baseGroupZ,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ
) {
    LayerManager::get().dispatch_cmd_dispatch_base(
        commandBuffer, baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY, groupCountZ);
}
VK_LAYER_EXPORT void VKAPI_CALL vkCmdExecuteGeneratedCommandsEXT(VkCommandBuffer cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoEXT* info) {
    LayerManager::get().dispatch_execute_generated(cmd,preprocessed,info);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdExecuteGeneratedCommandsNV(VkCommandBuffer cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoNV* info) {
    LayerManager::get().dispatch_execute_generated_nv(cmd,preprocessed,info);
}
}
