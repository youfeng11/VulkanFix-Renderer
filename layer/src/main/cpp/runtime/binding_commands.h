#pragma once
#include "command_context.h"
#include <atomic>
class IVulkanLayerModule;
namespace vkfix::runtime {
struct BindingCommandsContext : CommandContext {
    VkDevice (*device_for_command)(void*, VkCommandBuffer) = nullptr;
    const std::atomic<uint32_t>* bypass = nullptr;
    IVulkanLayerModule* dispatch_module = nullptr;
    IVulkanLayerModule* viewport_module = nullptr;
    bool (*apply_viewport_count)(IVulkanLayerModule*, VkCommandBuffer, uint32_t, const VkViewport*, PFN_vkCmdSetViewportWithCount) = nullptr;
    IVulkanLayerModule* divisor_module = nullptr;
    IVulkanLayerModule* push_module = nullptr;
    IVulkanLayerModule* template_module = nullptr;
};
class BindingCommands {
public:
    explicit BindingCommands(BindingCommandsContext context) : context_(context) {}
    void bind_pipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline, PFN_vkCmdBindPipeline replay);
    void set_viewport(VkCommandBuffer, uint32_t, uint32_t, const VkViewport*, PFN_vkCmdSetViewport replay);
    void set_scissor(VkCommandBuffer, uint32_t, uint32_t, const VkRect2D*);
    void bind_vertices(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*, const VkDeviceSize*, PFN_vkCmdBindVertexBuffers replay);
    void bind_vertices2(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*, const VkDeviceSize*, const VkDeviceSize*, const VkDeviceSize*);
    void bind_index(VkCommandBuffer, VkBuffer, VkDeviceSize, VkIndexType, PFN_vkCmdBindIndexBuffer replay);
    void bind_sets(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*, PFN_vkCmdBindDescriptorSets replay);
    void push_constants(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t, const void*, PFN_vkCmdPushConstants replay);
    void track_descriptor_binding(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t,
                                  VkDevice device = VK_NULL_HANDLE);
    void push_descriptors(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkWriteDescriptorSet*);
    void push_template(VkCommandBuffer, VkDescriptorUpdateTemplate, VkPipelineLayout, uint32_t, const void*, PFN_vkCmdPushDescriptorSetKHR);
    void bind_sets2(VkCommandBuffer, const VkBindDescriptorSetsInfo*, const char* native_name);
    void push_constants2(VkCommandBuffer, const VkPushConstantsInfo*, const char* native_name);
    void bind_index2(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, VkIndexType, const char* native_name);
    void set_primitive_restart_index(VkCommandBuffer, uint32_t index);
    void set_primitive_restart_enable(VkCommandBuffer, VkBool32 enabled, const char* name);
    void set_primitive_topology(VkCommandBuffer, VkPrimitiveTopology topology, const char* name);
    void set_vertex_input(VkCommandBuffer, uint32_t binding_count, const VkVertexInputBindingDescription2EXT*,
                          uint32_t attribute_count, const VkVertexInputAttributeDescription2EXT*);
    void viewport_count(VkCommandBuffer, uint32_t, const VkViewport*, const char* native_name);
    void scissor_count(VkCommandBuffer, uint32_t, const VkRect2D*, const char* native_name);
    void discard_enable(VkCommandBuffer, VkBool32, const char* native_name);
    void bind_shaders(VkCommandBuffer, uint32_t, const VkShaderStageFlagBits*, const VkShaderEXT*);
    void shader_group(VkCommandBuffer, VkPipelineBindPoint, VkPipeline, uint32_t);
    void blend_constants(VkCommandBuffer, const float[4]);
    void depth_bias(VkCommandBuffer, float, float, float);
    void depth_bounds(VkCommandBuffer, float, float);
    void line_width(VkCommandBuffer, float);
    void stencil_compare_mask(VkCommandBuffer, VkStencilFaceFlags, uint32_t);
    void stencil_reference(VkCommandBuffer, VkStencilFaceFlags, uint32_t);
    void stencil_write_mask(VkCommandBuffer, VkStencilFaceFlags, uint32_t);
private:
    void track_sets2(VkDevice, VkCommandBuffer, const VkBindDescriptorSetsInfo*);
    BindingCommandsContext context_;
};
}
