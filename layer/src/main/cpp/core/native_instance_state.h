#pragma once
#include "state/instance_state.h"
namespace vkfix {
NativeGroupCreationRoute native_group_creation_route(VkInstance);
NativeInstanceVersions native_instance_versions(VkInstance);
std::optional<NativePhysicalQueryContext> native_physical_query_context(VkPhysicalDevice);
uint32_t limit_native_device_api(VkPhysicalDevice, uint32_t);
void remember_native_instance(VkInstance instance, uint32_t target_api,
                              uint32_t loader_api,
                              const std::vector<const char *> &extensions,
                              const std::vector<const char *> &layers = {},
                              uint32_t public_api = 0,
                              const VkAllocationCallbacks* allocator = nullptr);
std::optional<VkAllocationCallbacks> native_instance_allocation_callbacks(VkInstance instance);
void remember_physical_devices(VkInstance instance, uint32_t count,
                               const VkPhysicalDevice *physical_devices);
void forget_native_instance(VkInstance instance);
std::optional<NativeInstanceState>
native_state_for_physical(VkPhysicalDevice physical);
VkInstance native_instance_for_physical(VkPhysicalDevice physical);
} // namespace vkfix
