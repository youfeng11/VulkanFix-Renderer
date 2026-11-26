#pragma once
#include "backend/physical_query_route.h"
#include <atomic>
#include <memory>
#include <optional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace vkfix {
enum class NativeGroupCreationRoute { Singleton, Core, KHR };
struct NativeInstanceVersions { uint32_t native_api = VK_API_VERSION_1_0, public_api = VK_API_VERSION_1_0; };
struct NativePhysicalQueryContext {
  VkInstance instance;
  uint32_t target_api;
  NativeQuery2Route query2;
  NativeQuery2Route external_memory;
  NativeQuery2Route external_fence;
  NativeQuery2Route external_semaphore;
};
struct NativeInstanceState {
  // target_api is the application's version actually sent to the loader.
  uint32_t target_api = VK_API_VERSION_1_0;
  // The wrapper's application target can exceed the version sent to a 1.0
  // loader. Retain it to enable native extensions backing promoted commands.
  uint32_t public_api = VK_API_VERSION_1_0;
  uint32_t instance_api = VK_API_VERSION_1_0;
  NativePhysicalQueryContext physical_queries{};
  std::set<std::string> enabled_extensions;
  std::set<std::string> enabled_layers;
  std::optional<VkAllocationCallbacks> allocation_callbacks;
};
namespace state {
struct PhysicalDeviceState {
    explicit PhysicalDeviceState(VkInstance owner) : instance(owner) {}
    const VkInstance instance;
    std::optional<bool> native_extension(const std::string& name) const;
    bool remember_native_extension(const std::string& name, bool supported);
private:
    mutable std::mutex capabilities_mutex_;
    std::map<std::string, bool> native_extensions_;
};
// Owns instance capability snapshots and physical-handle ownership. No driver
// resolver or callback runs while these maps are locked.
class InstanceState {
public:
    static InstanceState& get();
    void remember(VkInstance, uint32_t target_api, uint32_t loader_api,
        const std::vector<const char*>& extensions, const std::vector<const char*>& layers = {},
        uint32_t public_api = 0, const VkAllocationCallbacks* = nullptr);
    std::optional<VkAllocationCallbacks> allocation_callbacks(VkInstance) const;
    void remember_physicals(VkInstance, uint32_t, const VkPhysicalDevice*);
    void forget(VkInstance);
    std::optional<NativeInstanceState> for_physical(VkPhysicalDevice) const;
    std::shared_ptr<PhysicalDeviceState> physical_state(VkPhysicalDevice) const;
    VkInstance owner(VkPhysicalDevice) const;
    NativeGroupCreationRoute group_route(VkInstance) const;
    NativeInstanceVersions versions(VkInstance) const;
    // This primitive snapshot does not copy extension sets.
    std::optional<NativePhysicalQueryContext> query_context(VkPhysicalDevice) const;
    uint32_t limit_device_api(VkPhysicalDevice, uint32_t) const;
private:
    mutable std::mutex mutex_;
    std::map<VkInstance,NativeInstanceState> instances_;
    std::map<VkPhysicalDevice,std::shared_ptr<PhysicalDeviceState>> physical_instances_;
};
}
} // namespace vkfix
