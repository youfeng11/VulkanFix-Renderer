#pragma once

#include <vulkan/vulkan.h>

namespace vkfix {
// Rebuild an exposed Vulkan 1.1 aggregate from the individual structures
// supported by the native query. Use the caller's effective API and route.
void repair_vulkan11_features(VkPhysicalDevice physical,
                              VkPhysicalDeviceFeatures2 *features, uint32_t native_api,
                              PFN_vkGetPhysicalDeviceFeatures2 query2);
void repair_vulkan11_properties(VkPhysicalDevice physical,
                                VkPhysicalDeviceProperties2 *properties, uint32_t native_api,
                              PFN_vkGetPhysicalDeviceProperties2 query2);
} // namespace vkfix
