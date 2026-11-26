#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkCmdBeginDebugUtilsLabelEXT(
    VkCommandBuffer commandBuffer,
    const VkDebugUtilsLabelEXT* pLabelInfo
) {
    LayerManager::get().dispatch_cmd_begin_debug_utils_label(commandBuffer, pLabelInfo);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdEndDebugUtilsLabelEXT(
    VkCommandBuffer commandBuffer
) {
    LayerManager::get().dispatch_cmd_end_debug_utils_label(commandBuffer);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdInsertDebugUtilsLabelEXT(
    VkCommandBuffer commandBuffer,
    const VkDebugUtilsLabelEXT* pLabelInfo
) {
    LayerManager::get().dispatch_cmd_insert_debug_utils_label(commandBuffer, pLabelInfo);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkSetDebugUtilsObjectNameEXT(
    VkDevice device,
    const VkDebugUtilsObjectNameInfoEXT* pNameInfo
) {
    return LayerManager::get().dispatch_set_debug_utils_object_name(device, pNameInfo);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkSetDebugUtilsObjectTagEXT(
    VkDevice device,
    const VkDebugUtilsObjectTagInfoEXT* pTagInfo
) {
    return LayerManager::get().dispatch_set_debug_utils_object_tag(device, pTagInfo);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* info, const VkAllocationCallbacks* allocator, VkDebugUtilsMessengerEXT* messenger) {
    return LayerManager::get().dispatch_debug_create_messenger(instance,info,allocator,messenger);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyDebugUtilsMessengerEXT(VkInstance instance, VkDebugUtilsMessengerEXT messenger, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_debug_destroy_messenger(instance,messenger,allocator);
}

VK_LAYER_EXPORT void VKAPI_CALL vkSubmitDebugUtilsMessageEXT(VkInstance instance, VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types, const VkDebugUtilsMessengerCallbackDataEXT* data) {
    LayerManager::get().dispatch_debug_submit_message(instance,severity,types,data);
}
}
