#include "subgroup_broadcast.h"
#include <cstdlib>
#include <cstring>
#include <strings.h>
namespace vkfix {
bool subgroup_broadcast_rewrite_enabled() {
    // The general SPIR-V downgrade must remain enabled for 1.5 -> 1.3.
    const char *enabled = getenv("VULKAN_FIX_SHADER_REWRITE");
    if (enabled && strcmp(enabled, "1") && strcasecmp(enabled, "true") &&
        strcasecmp(enabled, "on") && strcasecmp(enabled, "yes"))
        return false;
    const char *target = getenv("VULKAN_FIX_SPIRV_MAX_VERSION");
    if (target && strcmp(target, "1.3"))
        return false;
    return true;
}

SubgroupBroadcastSupport query_subgroup_broadcast_support(VkPhysicalDevice physical,
    PFN_vkGetPhysicalDeviceProperties2 query, bool variable_size) {
    if (!query) return {};
    VkPhysicalDeviceSubgroupProperties subgroup{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties sizes{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    if (variable_size)
        subgroup.pNext = &sizes;
    VkPhysicalDeviceProperties2 root{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
    query(physical, &root);
    auto maximum = variable_size ? sizes.maxSubgroupSize : subgroup.subgroupSize;
    if (!maximum || (maximum & (maximum - 1)) || !subgroup.supportedStages)
        return {};
    const char *mode = getenv("VULKAN_FIX_SUBGROUP_BROADCAST_MODE");
    bool shuffle = (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    if (mode && !strcmp(mode, "constant"))
        shuffle = false;
    return {maximum, shuffle};
}
} // namespace vkfix
