#include "instance_state.h"
#include <algorithm>

namespace vkfix::state {
std::optional<bool> PhysicalDeviceState::native_extension(const std::string& name) const {
    std::lock_guard lock(capabilities_mutex_);
    auto it = native_extensions_.find(name);
    if (it == native_extensions_.end()) return std::nullopt;
    return it->second;
}
bool PhysicalDeviceState::remember_native_extension(const std::string& name, bool supported) {
    std::lock_guard lock(capabilities_mutex_);
    return native_extensions_.emplace(name, supported).first->second;
}

InstanceState& InstanceState::get() { static InstanceState state; return state; }
void InstanceState::remember(VkInstance instance, uint32_t target_api,
                              uint32_t loader_api,
                              const std::vector<const char *> &extensions,
                              const std::vector<const char *> &layers,
                              uint32_t public_api,
                              const VkAllocationCallbacks* allocator) {
  NativeInstanceState state;
  state.target_api = target_api ? target_api : VK_API_VERSION_1_0;
  state.public_api = public_api ? public_api : state.target_api;
  state.instance_api = std::min(state.target_api, loader_api);
  if (allocator) state.allocation_callbacks = *allocator;
  for (auto name : extensions)
    state.enabled_extensions.insert(name);
  const auto route = [&](const char* extension) {
    if (state.instance_api >= VK_API_VERSION_1_1) return NativeQuery2Route::Core;
    return state.enabled_extensions.count(extension) ? NativeQuery2Route::KHR : NativeQuery2Route::Legacy;
  };
  state.physical_queries = {instance, state.target_api,
      route(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME),
      route(VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME),
      route(VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME),
      route(VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME)};
  for (auto name : layers)
    state.enabled_layers.insert(name);
  std::lock_guard<std::mutex> lock(mutex_);
  instances_[instance] = std::move(state);
}
std::optional<VkAllocationCallbacks> InstanceState::allocation_callbacks(VkInstance instance) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto found = instances_.find(instance);
  return found == instances_.end() ? std::optional<VkAllocationCallbacks>{} : found->second.allocation_callbacks;
}
void InstanceState::remember_physicals(VkInstance instance, uint32_t count,
                               const VkPhysicalDevice *physical_devices) {
  if (!physical_devices)
    return;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!instances_.count(instance))
    return;
  for (uint32_t i = 0; i < count; ++i) {
    const auto physical = physical_devices[i];
    auto found = physical_instances_.find(physical);
    if (found == physical_instances_.end() || found->second->instance != instance)
      physical_instances_.insert_or_assign(physical, std::make_shared<PhysicalDeviceState>(instance));
  }
}
void InstanceState::forget(VkInstance instance) {
  std::lock_guard<std::mutex> lock(mutex_);
  instances_.erase(instance);
  for (auto it = physical_instances_.begin(); it != physical_instances_.end();)
    if (it->second->instance == instance)
      it = physical_instances_.erase(it);
    else
      ++it;
}
std::optional<NativeInstanceState>
InstanceState::for_physical(VkPhysicalDevice physical) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto parent = physical_instances_.find(physical);
  if (parent == physical_instances_.end())
    return {};
  auto found = instances_.find(parent->second->instance);
  return found == instances_.end() ? std::optional<NativeInstanceState>{}
                                  : found->second;
}
std::shared_ptr<PhysicalDeviceState> InstanceState::physical_state(VkPhysicalDevice physical) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto found = physical_instances_.find(physical);
  return found == physical_instances_.end() ? nullptr : found->second;
}
VkInstance InstanceState::owner(VkPhysicalDevice physical) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto found = physical_instances_.find(physical);
  return found == physical_instances_.end() ? VK_NULL_HANDLE : found->second->instance;
}
NativeGroupCreationRoute InstanceState::group_route(VkInstance instance) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto found = instances_.find(instance);
  if (found == instances_.end()) return NativeGroupCreationRoute::Singleton;
  if (found->second.instance_api >= VK_API_VERSION_1_1) return NativeGroupCreationRoute::Core;
  for (const auto& extension : found->second.enabled_extensions)
    if (extension == VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME) return NativeGroupCreationRoute::KHR;
  return NativeGroupCreationRoute::Singleton;
}
NativeInstanceVersions InstanceState::versions(VkInstance instance) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto found = instances_.find(instance);
  if (found == instances_.end()) return {};
  return {found->second.instance_api,found->second.public_api};
}
std::optional<NativePhysicalQueryContext> InstanceState::query_context(VkPhysicalDevice physical) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto parent = physical_instances_.find(physical);
  if (parent == physical_instances_.end()) return {};
  const auto found = instances_.find(parent->second->instance);
  if (found == instances_.end()) return {};
  return found->second.physical_queries;
}
uint32_t InstanceState::limit_device_api(VkPhysicalDevice physical,uint32_t physical_api) const {
  const auto context = query_context(physical);
  return context ? std::min(physical_api,context->target_api) : physical_api;
}
}
