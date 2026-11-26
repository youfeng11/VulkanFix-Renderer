#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkDeviceAddress VKAPI_CALL vkGetBufferDeviceAddress(
    VkDevice device,
    const VkBufferDeviceAddressInfo* pInfo
) {
    return LayerManager::get().dispatch_get_buffer_device_address(device, pInfo);
}

VK_LAYER_EXPORT VkDeviceAddress VKAPI_CALL vkGetBufferDeviceAddressKHR(
    VkDevice device,
    const VkBufferDeviceAddressInfo* pInfo
) {
    return LayerManager::get().dispatch_get_buffer_device_address(device, pInfo);
}

VK_LAYER_EXPORT VkDeviceAddress VKAPI_CALL vkGetBufferDeviceAddressEXT(
    VkDevice device,
    const VkBufferDeviceAddressInfo* pInfo
) {
    return LayerManager::get().dispatch_get_buffer_device_address(device, pInfo);
}

VK_LAYER_EXPORT uint64_t VKAPI_CALL vkGetBufferOpaqueCaptureAddress(
    VkDevice device,
    const VkBufferDeviceAddressInfo* pInfo
) {
    return LayerManager::get().dispatch_get_buffer_opaque_capture_address(device, pInfo);
}

VK_LAYER_EXPORT uint64_t VKAPI_CALL vkGetBufferOpaqueCaptureAddressKHR(
    VkDevice device,
    const VkBufferDeviceAddressInfo* pInfo
) {
    return LayerManager::get().dispatch_get_buffer_opaque_capture_address(device, pInfo);
}

VK_LAYER_EXPORT uint64_t VKAPI_CALL vkGetDeviceMemoryOpaqueCaptureAddress(
    VkDevice device,
    const VkDeviceMemoryOpaqueCaptureAddressInfo* pInfo
) {
    return LayerManager::get().dispatch_get_device_memory_opaque_capture_address(device, pInfo);
}

VK_LAYER_EXPORT uint64_t VKAPI_CALL vkGetDeviceMemoryOpaqueCaptureAddressKHR(
    VkDevice device,
    const VkDeviceMemoryOpaqueCaptureAddressInfo* pInfo
) {
    return LayerManager::get().dispatch_get_device_memory_opaque_capture_address(device, pInfo);
}
}
