#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* sets) {
    return LayerManager::get().dispatch_allocate_descriptor_sets(device,info,sets);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateDescriptorPool(VkDevice device, const VkDescriptorPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorPool* pool) {
    return LayerManager::get().dispatch_create_descriptor_pool(device,info,allocator,pool);
}
VK_LAYER_EXPORT void VKAPI_CALL vkDestroyDescriptorPool(VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_descriptor_pool(device,pool,allocator);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkFreeDescriptorSets(VkDevice device, VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets) {
    return LayerManager::get().dispatch_free_descriptor_sets(device,pool,count,sets);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkResetDescriptorPool(VkDevice device, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
    return LayerManager::get().dispatch_reset_descriptor_pool(device,pool,flags);
}
VK_LAYER_EXPORT void VKAPI_CALL vkUpdateDescriptorSets(VkDevice device, uint32_t wc, const VkWriteDescriptorSet* writes, uint32_t cc, const VkCopyDescriptorSet* copies) {
    LayerManager::get().dispatch_update_descriptor_sets(device,wc,writes,cc,copies);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateDescriptorSetLayout(
    VkDevice device,
    const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorSetLayout* pSetLayout
) {
    return LayerManager::get().dispatch_create_descriptor_set_layout(
        device, pCreateInfo, pAllocator, pSetLayout);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyDescriptorSetLayout(
    VkDevice device,
    VkDescriptorSetLayout descriptorSetLayout,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_descriptor_set_layout(
        device, descriptorSetLayout, pAllocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreatePipelineLayout(
    VkDevice device,
    const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkPipelineLayout* pPipelineLayout
) {
    return LayerManager::get().dispatch_create_pipeline_layout(
        device, pCreateInfo, pAllocator, pPipelineLayout);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyPipelineLayout(
    VkDevice device,
    VkPipelineLayout pipelineLayout,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_pipeline_layout(
        device, pipelineLayout, pAllocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateDescriptorUpdateTemplate(
    VkDevice device,
    const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate
) {
    return LayerManager::get().dispatch_create_descriptor_update_template(
        device, pCreateInfo, pAllocator, pDescriptorUpdateTemplate);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateDescriptorUpdateTemplateKHR(
    VkDevice device,
    const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate
) {
    return LayerManager::get().dispatch_create_descriptor_update_template(
        device, pCreateInfo, pAllocator, pDescriptorUpdateTemplate);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyDescriptorUpdateTemplate(
    VkDevice device,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_descriptor_update_template(
        device, descriptorUpdateTemplate, pAllocator);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyDescriptorUpdateTemplateKHR(
    VkDevice device,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_descriptor_update_template(
        device, descriptorUpdateTemplate, pAllocator);
}

VK_LAYER_EXPORT void VKAPI_CALL vkUpdateDescriptorSetWithTemplate(
    VkDevice device,
    VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const void* pData
) {
    LayerManager::get().dispatch_update_descriptor_set_with_template(
        device, descriptorSet, descriptorUpdateTemplate, pData);
}

VK_LAYER_EXPORT void VKAPI_CALL vkUpdateDescriptorSetWithTemplateKHR(
    VkDevice device,
    VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const void* pData
) {
    LayerManager::get().dispatch_update_descriptor_set_with_template(
        device, descriptorSet, descriptorUpdateTemplate, pData);
}
VK_LAYER_EXPORT void VKAPI_CALL vkGetDescriptorSetLayoutSupport(
    VkDevice device,
    const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    VkDescriptorSetLayoutSupport* pSupport
) {
    LayerManager::get().dispatch_get_descriptor_set_layout_support(device, pCreateInfo, pSupport);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetDescriptorSetLayoutSupportKHR(
    VkDevice device,
    const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    VkDescriptorSetLayoutSupport* pSupport
) {
    LayerManager::get().dispatch_get_descriptor_set_layout_support(device, pCreateInfo, pSupport);
}
}
