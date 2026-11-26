#include "shader_device_state.h"
#include <mutex>
namespace vkfix::state {
void ShaderDeviceState::set_version(VkDevice device, uint32_t version) {
    if (!device) return;
    std::unique_lock lock(mutex_); devices_[device].max_spirv_version = version;
}
void ShaderDeviceState::set_routes(VkDevice device, uint32_t routes, bool multiview) {
    if (!device) return;
    std::unique_lock lock(mutex_); auto& info = devices_[device]; info.native_routes = routes; info.software_multiview = multiview;
}
void ShaderDeviceState::set_broadcast(VkDevice device, SubgroupBroadcastSupport broadcast) {
    if (!device) return;
    std::unique_lock lock(mutex_); devices_[device].broadcast = broadcast;
}
ShaderDeviceInfo ShaderDeviceState::get(VkDevice device) const {
    std::shared_lock lock(mutex_); const auto found = devices_.find(device);
    return found == devices_.end() ? ShaderDeviceInfo{} : found->second;
}
void ShaderDeviceState::forget(VkDevice device) { std::unique_lock lock(mutex_); devices_.erase(device); }
bool ShaderDeviceState::empty() const { std::shared_lock lock(mutex_); return devices_.empty(); }
}
