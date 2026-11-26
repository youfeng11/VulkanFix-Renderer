#include "device_group_resources.h"
#include "core/layer_module.h"
namespace vkfix::runtime {
void DeviceGroupResources::peer_memory(
    uint32_t heapIndex,
    uint32_t localDeviceIndex,
    uint32_t remoteDeviceIndex,
    VkPeerMemoryFeatureFlags* pPeerMemoryFeatures
) {
    const auto device = context_.device;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_get_device_group_peer_memory_features(
                device, heapIndex, localDeviceIndex, remoteDeviceIndex, pPeerMemoryFeatures)) {
            return;
        }
    }

    const auto& dt = *context_.native;
    if (dt.GetDeviceGroupPeerMemoryFeatures) {
        dt.GetDeviceGroupPeerMemoryFeatures(device, heapIndex, localDeviceIndex, remoteDeviceIndex, pPeerMemoryFeatures);
        return;
    }
    if (pPeerMemoryFeatures) {
        *pPeerMemoryFeatures = 0;
    }
}
}
