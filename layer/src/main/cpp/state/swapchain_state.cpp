#include "swapchain_state.h"
namespace vkfix::state {
void SwapchainState::remember(VkDevice device, VkSwapchainKHR swapchain, const VkSwapchainCreateInfoKHR& info) {
    std::lock_guard lock(mutex_);
    swapchains_.insert_or_assign(DeviceObjectKey::make(device,swapchain),SwapchainInfo{info.imageFormat,info.imageExtent,info.imageUsage});
}
std::optional<SwapchainInfo> SwapchainState::get(VkDevice device, VkSwapchainKHR swapchain) const {
    std::lock_guard lock(mutex_); const auto found = swapchains_.find(DeviceObjectKey::make(device,swapchain));
    return found == swapchains_.end() ? std::nullopt : std::optional<SwapchainInfo>(found->second);
}
void SwapchainState::forget(VkDevice device, VkSwapchainKHR swapchain) { std::lock_guard lock(mutex_); swapchains_.erase(DeviceObjectKey::make(device,swapchain)); }
void SwapchainState::forget_device(VkDevice device) {
    std::lock_guard lock(mutex_);
    for (auto it = swapchains_.begin(); it != swapchains_.end();) if (it->first.device == device) it = swapchains_.erase(it); else ++it;
}
bool SwapchainState::empty() const { std::lock_guard lock(mutex_); return swapchains_.empty(); }
}
