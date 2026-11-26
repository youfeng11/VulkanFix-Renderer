#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice physical, VkFormat format, VkFormatProperties* properties) {
    LayerManager::get().dispatch_format(physical,format,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2(VkPhysicalDevice physical, VkFormat format, VkFormatProperties2* properties) {
    LayerManager::get().dispatch_format2(physical,format,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2KHR(VkPhysicalDevice physical, VkFormat format, VkFormatProperties2* properties) {
    LayerManager::get().dispatch_format2(physical,format,properties);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties(VkPhysicalDevice physical, VkFormat format, VkImageType type, VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* properties) {
    return LayerManager::get().dispatch_image_format(physical,format,type,tiling,usage,flags,properties);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* properties) {
    return LayerManager::get().dispatch_image_format2(physical,info,properties);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties2KHR(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* properties) {
    return LayerManager::get().dispatch_image_format2(physical,info,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties2* properties) {
    LayerManager::get().dispatch_queue_families2(physical,count,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2KHR(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties2* properties) {
    LayerManager::get().dispatch_queue_families2(physical,count,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties2* properties) {
    LayerManager::get().dispatch_memory2(physical,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2KHR(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties2* properties) {
    LayerManager::get().dispatch_memory2(physical,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceSparseImageFormatProperties2(VkPhysicalDevice physical, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* properties) {
    LayerManager::get().dispatch_sparse_format2(physical,info,count,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceSparseImageFormatProperties2KHR(VkPhysicalDevice physical, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* properties) {
    LayerManager::get().dispatch_sparse_format2(physical,info,count,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceExternalBufferProperties(VkPhysicalDevice physical, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* properties) {
    LayerManager::get().dispatch_external_buffer(physical,info,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceExternalBufferPropertiesKHR(VkPhysicalDevice physical, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* properties) {
    LayerManager::get().dispatch_external_buffer(physical,info,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceExternalFenceProperties(VkPhysicalDevice physical, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* properties) {
    LayerManager::get().dispatch_external_fence(physical,info,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceExternalFencePropertiesKHR(VkPhysicalDevice physical, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* properties) {
    LayerManager::get().dispatch_external_fence(physical,info,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceExternalSemaphoreProperties(VkPhysicalDevice physical, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* properties) {
    LayerManager::get().dispatch_external_semaphore(physical,info,properties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceExternalSemaphorePropertiesKHR(VkPhysicalDevice physical, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* properties) {
    LayerManager::get().dispatch_external_semaphore(physical,info,properties);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice,
    const char* pLayerName,
    uint32_t* pPropertyCount,
    VkExtensionProperties* pProperties
) {
    return LayerManager::get().dispatch_enumerate_device_extensions(
        physicalDevice, pLayerName, pPropertyCount, pProperties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures* pFeatures
) {
    LayerManager::get().dispatch_get_physical_device_features(physicalDevice, pFeatures);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures
) {
    LayerManager::get().dispatch_get_physical_device_features2(physicalDevice, pFeatures);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceFeatures2KHR(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures
) {
    LayerManager::get().dispatch_get_physical_device_features2(physicalDevice, pFeatures);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties* pProperties
) {
    LayerManager::get().dispatch_get_physical_device_properties(physicalDevice, pProperties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2* pProperties
) {
    LayerManager::get().dispatch_get_physical_device_properties2(physicalDevice, pProperties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2* pProperties
) {
    LayerManager::get().dispatch_get_physical_device_properties2(physicalDevice, pProperties);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties* values) {
    LayerManager::get().dispatch_queue_families(physical,count,values);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties* values) {
    LayerManager::get().dispatch_memory(physical,values);
}
}
