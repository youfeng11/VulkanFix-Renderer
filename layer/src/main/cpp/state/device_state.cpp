#include "device_state.h"
#include <mutex>

namespace vkfix::state {
void DeviceState::remember(VkDevice device, VkPhysicalDevice physical) {
    std::unique_lock lock(mutex_); devices_.insert_or_assign(device,physical);
}
void DeviceState::forget(VkDevice device) {
    std::unique_lock lock(mutex_); devices_.erase(device);
}
VkPhysicalDevice DeviceState::physical(VkDevice device) const {
    std::shared_lock lock(mutex_); const auto found = devices_.find(device);
    return found == devices_.end() ? VK_NULL_HANDLE : found->second;
}
void DeviceState::enable_compatibility(VkDevice device) {
    if (!device) return;
    std::unique_lock lock(mutex_); compatible_.insert(device);
    primary_.store(device,std::memory_order_relaxed);
}
void DeviceState::disable_compatibility(VkDevice device) {
    std::unique_lock lock(mutex_); compatible_.erase(device);
    if (primary_.load(std::memory_order_relaxed) == device)
        primary_.store(compatible_.empty() ? VK_NULL_HANDLE : *compatible_.begin(),std::memory_order_relaxed);
}
bool DeviceState::uses_compatibility_slow(VkDevice device) const {
    std::shared_lock lock(mutex_); return compatible_.count(device) != 0;
}
bool DeviceState::empty() const {
    std::shared_lock lock(mutex_); return devices_.empty() && compatible_.empty();
}
}
