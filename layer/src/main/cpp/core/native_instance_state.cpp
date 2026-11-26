#include "native_instance_state.h"
namespace vkfix {
void remember_native_instance(VkInstance instance, uint32_t target, uint32_t loader,
    const std::vector<const char*>& extensions, const std::vector<const char*>& layers,
    uint32_t public_api, const VkAllocationCallbacks* allocator) {
    state::InstanceState::get().remember(instance,target,loader,extensions,layers,public_api,allocator);
}
std::optional<VkAllocationCallbacks> native_instance_allocation_callbacks(VkInstance instance) { return state::InstanceState::get().allocation_callbacks(instance); }
void remember_physical_devices(VkInstance instance, uint32_t count, const VkPhysicalDevice* devices) { state::InstanceState::get().remember_physicals(instance,count,devices); }
void forget_native_instance(VkInstance instance) { state::InstanceState::get().forget(instance); }
std::optional<NativeInstanceState> native_state_for_physical(VkPhysicalDevice physical) { return state::InstanceState::get().for_physical(physical); }
VkInstance native_instance_for_physical(VkPhysicalDevice physical) { return state::InstanceState::get().owner(physical); }
NativeGroupCreationRoute native_group_creation_route(VkInstance instance) { return state::InstanceState::get().group_route(instance); }
NativeInstanceVersions native_instance_versions(VkInstance instance) { return state::InstanceState::get().versions(instance); }
std::optional<NativePhysicalQueryContext> native_physical_query_context(VkPhysicalDevice physical) { return state::InstanceState::get().query_context(physical); }
uint32_t limit_native_device_api(VkPhysicalDevice physical, uint32_t api) { return state::InstanceState::get().limit_device_api(physical,api); }
}
