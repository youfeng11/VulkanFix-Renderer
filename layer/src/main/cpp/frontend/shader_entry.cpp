#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateShaderModule(VkDevice device,
    const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks* allocator, VkShaderModule* out) {
    return LayerManager::get().dispatch_create_shader_module(device,info,allocator,out);
}
VK_LAYER_EXPORT void VKAPI_CALL vkDestroyShaderModule(VkDevice device,
    VkShaderModule module, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_shader_module(device,module,allocator);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateShadersEXT(VkDevice device, uint32_t count, const VkShaderCreateInfoEXT* infos, const VkAllocationCallbacks* allocator, VkShaderEXT* shaders) {
    return LayerManager::get().dispatch_create_shader_objects(device,count,infos,allocator,shaders);
}
}
