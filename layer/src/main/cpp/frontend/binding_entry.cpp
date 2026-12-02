#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count, const VkDescriptorSet* sets, uint32_t dynamic_count, const uint32_t* offsets) {
    LayerManager::get().dispatch_cmd_bind_sets(cmd,point,layout,first,count,sets,dynamic_count,offsets);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindIndexBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    LayerManager::get().dispatch_cmd_bind_index(cmd,buffer,offset,type);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* data) {
    LayerManager::get().dispatch_cmd_push_constants(cmd,layout,stages,offset,size,data);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetViewportWithCount(VkCommandBuffer cmd, uint32_t count, const VkViewport *values) {
    LayerManager::get().dispatch_cmd_viewport_count(cmd, count, values, "vkCmdSetViewportWithCount");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetViewportWithCountEXT(VkCommandBuffer cmd, uint32_t count, const VkViewport *values) {
    LayerManager::get().dispatch_cmd_viewport_count(cmd, count, values, "vkCmdSetViewportWithCountEXT");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetScissorWithCount(VkCommandBuffer cmd, uint32_t count, const VkRect2D *values) {
    LayerManager::get().dispatch_cmd_scissor_count(cmd, count, values, "vkCmdSetScissorWithCount");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetScissorWithCountEXT(VkCommandBuffer cmd, uint32_t count, const VkRect2D *values) {
    LayerManager::get().dispatch_cmd_scissor_count(cmd, count, values, "vkCmdSetScissorWithCountEXT");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetRasterizerDiscardEnable(VkCommandBuffer cmd, VkBool32 value) {
    LayerManager::get().dispatch_cmd_discard_enable(cmd, value, "vkCmdSetRasterizerDiscardEnable");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetRasterizerDiscardEnableEXT(VkCommandBuffer cmd, VkBool32 value) {
    LayerManager::get().dispatch_cmd_discard_enable(cmd, value, "vkCmdSetRasterizerDiscardEnableEXT");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindShadersEXT(VkCommandBuffer cmd, uint32_t count, const VkShaderStageFlagBits* stages, const VkShaderEXT* shaders) {
    LayerManager::get().dispatch_cmd_bind_shaders(cmd,count,stages,shaders);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindPipelineShaderGroupNV(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline, uint32_t group) {
    LayerManager::get().dispatch_cmd_shader_group(cmd,point,pipeline,group);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindDescriptorSets2(VkCommandBuffer cmd, const VkBindDescriptorSetsInfo* info) {
    LayerManager::get().dispatch_cmd_bind_sets2(cmd,info,"vkCmdBindDescriptorSets2");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindDescriptorSets2KHR(VkCommandBuffer cmd, const VkBindDescriptorSetsInfo* info) {
    LayerManager::get().dispatch_cmd_bind_sets2(cmd,info,"vkCmdBindDescriptorSets2KHR");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPushConstants2(VkCommandBuffer cmd, const VkPushConstantsInfo* info) {
    LayerManager::get().dispatch_cmd_push_constants2(cmd,info,"vkCmdPushConstants2");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPushConstants2KHR(VkCommandBuffer cmd, const VkPushConstantsInfo* info) {
    LayerManager::get().dispatch_cmd_push_constants2(cmd,info,"vkCmdPushConstants2KHR");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindIndexBuffer2(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType type) {
    LayerManager::get().dispatch_cmd_bind_index2(cmd,buffer,offset,size,type,"vkCmdBindIndexBuffer2");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindIndexBuffer2KHR(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType type) {
    LayerManager::get().dispatch_cmd_bind_index2(cmd,buffer,offset,size,type,"vkCmdBindIndexBuffer2KHR");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetPrimitiveRestartIndexEXT(VkCommandBuffer cmd, uint32_t index) {
    LayerManager::get().dispatch_cmd_set_primitive_restart_index(cmd, index);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetPrimitiveRestartEnable(VkCommandBuffer cmd, VkBool32 enabled) {
    LayerManager::get().dispatch_cmd_set_primitive_restart_enable(cmd, enabled, "vkCmdSetPrimitiveRestartEnable");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetPrimitiveRestartEnableEXT(VkCommandBuffer cmd, VkBool32 enabled) {
    LayerManager::get().dispatch_cmd_set_primitive_restart_enable(cmd, enabled, "vkCmdSetPrimitiveRestartEnableEXT");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetPrimitiveTopology(VkCommandBuffer cmd, VkPrimitiveTopology topology) {
    LayerManager::get().dispatch_cmd_set_primitive_topology(cmd, topology, "vkCmdSetPrimitiveTopology");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetPrimitiveTopologyEXT(VkCommandBuffer cmd, VkPrimitiveTopology topology) {
    LayerManager::get().dispatch_cmd_set_primitive_topology(cmd, topology, "vkCmdSetPrimitiveTopologyEXT");
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetVertexInputEXT(VkCommandBuffer cmd, uint32_t binding_count,
    const VkVertexInputBindingDescription2EXT* bindings, uint32_t attribute_count,
    const VkVertexInputAttributeDescription2EXT* attributes) {
    LayerManager::get().dispatch_cmd_set_vertex_input(cmd, binding_count, bindings, attribute_count, attributes);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindPipeline(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline
) {
    LayerManager::get().dispatch_cmd_bind_pipeline(commandBuffer, pipelineBindPoint, pipeline);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindVertexBuffers(
    VkCommandBuffer commandBuffer,
    uint32_t firstBinding,
    uint32_t bindingCount,
    const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets
) {
    LayerManager::get().dispatch_cmd_bind_vertex_buffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindVertexBuffers2(
    VkCommandBuffer commandBuffer,
    uint32_t firstBinding,
    uint32_t bindingCount,
    const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets,
    const VkDeviceSize* pSizes,
    const VkDeviceSize* pStrides
) {
    LayerManager::get().dispatch_cmd_bind_vertex_buffers2(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets, pSizes, pStrides);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdBindVertexBuffers2EXT(
    VkCommandBuffer commandBuffer,
    uint32_t firstBinding,
    uint32_t bindingCount,
    const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets,
    const VkDeviceSize* pSizes,
    const VkDeviceSize* pStrides
) {
    LayerManager::get().dispatch_cmd_bind_vertex_buffers2(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets, pSizes, pStrides);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPushDescriptorSetKHR(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites
) {
    LayerManager::get().dispatch_cmd_push_descriptor_set(
        commandBuffer, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer commandBuffer,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout,
    uint32_t set,
    const void* pData
) {
    LayerManager::get().dispatch_cmd_push_descriptor_set_with_template(
        commandBuffer, descriptorUpdateTemplate, layout, set, pData);
}
}
