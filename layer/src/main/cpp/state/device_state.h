#pragma once
#include <vulkan/vulkan.h>
#include <atomic>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

namespace vkfix::state {
// Logical device identities and compatibility membership. Native capabilities
// remain in backend snapshots; measured repair decisions remain in modules.
class DeviceState {
public:
    void remember(VkDevice, VkPhysicalDevice);
    void forget(VkDevice);
    VkPhysicalDevice physical(VkDevice) const;
    void enable_compatibility(VkDevice);
    void disable_compatibility(VkDevice);
    bool uses_compatibility(VkDevice device) const {
        if (!device) return false;
        if (device == primary_.load(std::memory_order_relaxed)) return true;
        return uses_compatibility_slow(device);
    }
    VkDevice primary() const { return primary_.load(std::memory_order_relaxed); }
    bool empty() const;
private:
    bool uses_compatibility_slow(VkDevice) const;
    mutable std::shared_mutex mutex_;
    std::unordered_map<VkDevice,VkPhysicalDevice> devices_;
    std::unordered_set<VkDevice> compatible_;
    std::atomic<VkDevice> primary_{VK_NULL_HANDLE};
};
}
