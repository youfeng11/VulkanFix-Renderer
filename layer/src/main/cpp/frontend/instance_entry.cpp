#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator, VkInstance* instance) {
    return LayerManager::get().dispatch_instance_create(info,allocator,instance);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_instance_destroy(instance,allocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance instance, uint32_t* count, VkPhysicalDevice* physicals) {
    return LayerManager::get().dispatch_instance_physicals(instance,count,physicals);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(const char* layer, uint32_t* count, VkExtensionProperties* properties) {
    return LayerManager::get().dispatch_instance_extensions(layer,count,properties);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumerateInstanceVersion(uint32_t* version) {
    return LayerManager::get().dispatch_instance_version(version);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumeratePhysicalDeviceGroups(VkInstance instance, uint32_t* count, VkPhysicalDeviceGroupProperties* groups) {
    return LayerManager::get().dispatch_instance_groups(instance,count,groups);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumeratePhysicalDeviceGroupsKHR(VkInstance instance, uint32_t* count, VkPhysicalDeviceGroupProperties* groups) {
    return LayerManager::get().dispatch_instance_groups(instance,count,groups);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(uint32_t* count, VkLayerProperties* properties) {
    return LayerManager::get().dispatch_instance_layers(count,properties);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(VkPhysicalDevice physical, uint32_t* count, VkLayerProperties* properties) {
    return LayerManager::get().dispatch_instance_device_layers(physical,count,properties);
}
}
