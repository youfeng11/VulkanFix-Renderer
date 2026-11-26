#pragma once
#include "backend/shader_capabilities.h"
#include <vulkan/vulkan.h>
#include <shared_mutex>
#include <unordered_map>
namespace vkfix::state {
struct ShaderDeviceInfo {
    uint32_t max_spirv_version = 0;
    uint32_t native_routes = 0;
    bool software_multiview = false;
    SubgroupBroadcastSupport broadcast;
};
// Logical shader configuration only. No native queries, probes, callbacks or
// policy selection occur while holding this container's lock.
class ShaderDeviceState {
public:
    void set_version(VkDevice, uint32_t);
    void set_routes(VkDevice, uint32_t, bool software_multiview);
    void set_broadcast(VkDevice, SubgroupBroadcastSupport);
    ShaderDeviceInfo get(VkDevice) const;
    void forget(VkDevice);
    bool empty() const;
private:
    mutable std::shared_mutex mutex_;
    std::unordered_map<VkDevice,ShaderDeviceInfo> devices_;
};
}
