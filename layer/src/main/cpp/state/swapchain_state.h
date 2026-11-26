#pragma once
#include "device_object_key.h"
#include <mutex>
#include <optional>
#include <unordered_map>
namespace vkfix::state {
struct SwapchainInfo { VkFormat format{}; VkExtent2D extent{}; VkImageUsageFlags usage{}; };
// Metadata only; observers run after this container releases its lock.
class SwapchainState {
public:
    void remember(VkDevice, VkSwapchainKHR, const VkSwapchainCreateInfoKHR&);
    std::optional<SwapchainInfo> get(VkDevice, VkSwapchainKHR) const;
    void forget(VkDevice, VkSwapchainKHR);
    void forget_device(VkDevice);
    bool empty() const;
private:
    mutable std::mutex mutex_;
    std::unordered_map<DeviceObjectKey,SwapchainInfo,DeviceObjectKeyHash> swapchains_;
};
}
