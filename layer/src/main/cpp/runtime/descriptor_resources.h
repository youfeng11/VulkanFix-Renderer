#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct DescriptorResourceDevice : DeviceContext {
    bool replay_layouts = false, translate_image_layouts = false;
    bool replay_vertex_stores = false;
    IVulkanLayerModule* push_module = nullptr;
    IVulkanLayerModule* dispatch_module = nullptr;
    IVulkanLayerModule* template_module = nullptr;
    IVulkanLayerModule* maintenance_module = nullptr;
    PFN_vkCreatePipelineLayout create_private_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_private_layout = nullptr;
};
class DescriptorResources {
public:
    explicit DescriptorResources(DescriptorResourceDevice device) : context_(device) {}
    VkResult create_set_layout(const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*, VkDescriptorSetLayout*);
    void destroy_set_layout(VkDescriptorSetLayout, const VkAllocationCallbacks*);
    void layout_support(const VkDescriptorSetLayoutCreateInfo*, VkDescriptorSetLayoutSupport*);
    VkResult create_pipeline_layout(const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout*, bool internal = false);
    void destroy_pipeline_layout(VkPipelineLayout, const VkAllocationCallbacks*, bool internal = false);
    VkResult create_template(const VkDescriptorUpdateTemplateCreateInfo*, const VkAllocationCallbacks*, VkDescriptorUpdateTemplate*);
    void destroy_template(VkDescriptorUpdateTemplate, const VkAllocationCallbacks*);
    void update_template(VkDescriptorSet, VkDescriptorUpdateTemplate, const void*);
    VkResult allocate_sets(const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
    VkResult create_pool(const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*, VkDescriptorPool*);
    void destroy_pool(VkDescriptorPool, const VkAllocationCallbacks*);
    VkResult free_sets(VkDescriptorPool, uint32_t, const VkDescriptorSet*);
    VkResult reset_pool(VkDescriptorPool, VkDescriptorPoolResetFlags);
    void update(uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*);
    void update_template_native(uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*);
private:
    void send_updates(uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*, bool translate);
    template<class T> T entry(T function, const char* name) const {
        return function ? function : context_.proc<T>(context_.device,name);
    }
    bool track() const {
        return !(context_.shader_routes & NativeMultiview) || context_.replay_layouts || context_.replay_vertex_stores;
    }
    DescriptorResourceDevice context_;
};
}
