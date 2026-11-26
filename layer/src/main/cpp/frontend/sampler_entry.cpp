#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateSamplerYcbcrConversion(VkDevice device, const VkSamplerYcbcrConversionCreateInfo* info, const VkAllocationCallbacks* allocator, VkSamplerYcbcrConversion* conversion) {
    return LayerManager::get().dispatch_create_conversion(device,info,allocator,conversion);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateSamplerYcbcrConversionKHR(VkDevice device, const VkSamplerYcbcrConversionCreateInfo* info, const VkAllocationCallbacks* allocator, VkSamplerYcbcrConversion* conversion) {
    return LayerManager::get().dispatch_create_conversion(device,info,allocator,conversion);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroySamplerYcbcrConversion(VkDevice device, VkSamplerYcbcrConversion conversion, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_conversion(device,conversion,allocator);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroySamplerYcbcrConversionKHR(VkDevice device, VkSamplerYcbcrConversion conversion, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_conversion(device,conversion,allocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateSampler(
    VkDevice device,
    const VkSamplerCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSampler* pSampler
) {
    return LayerManager::get().dispatch_create_sampler(device, pCreateInfo, pAllocator, pSampler);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroySampler(
    VkDevice device,
    VkSampler sampler,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_sampler(device, sampler, pAllocator);
}
}
