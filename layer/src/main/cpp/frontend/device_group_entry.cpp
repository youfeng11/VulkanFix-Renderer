#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetDeviceMask(
    VkCommandBuffer commandBuffer,
    uint32_t deviceMask
) {
    LayerManager::get().dispatch_cmd_set_device_mask(commandBuffer, deviceMask);
}

VK_LAYER_EXPORT void VKAPI_CALL vkCmdSetDeviceMaskKHR(
    VkCommandBuffer commandBuffer,
    uint32_t deviceMask
) {
    LayerManager::get().dispatch_cmd_set_device_mask(commandBuffer, deviceMask);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeatures(
    VkDevice device,
    uint32_t heapIndex,
    uint32_t localDeviceIndex,
    uint32_t remoteDeviceIndex,
    VkPeerMemoryFeatureFlags* pPeerMemoryFeatures
) {
    LayerManager::get().dispatch_get_device_group_peer_memory_features(
        device, heapIndex, localDeviceIndex, remoteDeviceIndex, pPeerMemoryFeatures);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeaturesKHR(
    VkDevice device,
    uint32_t heapIndex,
    uint32_t localDeviceIndex,
    uint32_t remoteDeviceIndex,
    VkPeerMemoryFeatureFlags* pPeerMemoryFeatures
) {
    LayerManager::get().dispatch_get_device_group_peer_memory_features(
        device, heapIndex, localDeviceIndex, remoteDeviceIndex, pPeerMemoryFeatures);
}
}
