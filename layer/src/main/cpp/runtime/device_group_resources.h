#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct DeviceGroupResourceDevice : DeviceContext { IVulkanLayerModule* module = nullptr; };
class DeviceGroupResources {
public:
    explicit DeviceGroupResources(DeviceGroupResourceDevice context) : context_(context) {}
    void peer_memory(uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags*);
private:
    DeviceGroupResourceDevice context_;
};
}
