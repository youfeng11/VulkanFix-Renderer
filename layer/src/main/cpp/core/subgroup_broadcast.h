#pragma once
#include "backend/shader_capabilities.h"
#include <vulkan/vulkan.h>
namespace vkfix {
// Queries raw native properties, never the layer's promoted API version.
bool subgroup_broadcast_rewrite_enabled();
SubgroupBroadcastSupport query_subgroup_broadcast_support(VkPhysicalDevice physical,
    PFN_vkGetPhysicalDeviceProperties2 query, bool variable_size);
} // namespace vkfix
