#pragma once
#include <vulkan/vulkan.h>
#include <algorithm>
#include <vector>

namespace vkfix::backend {
inline bool supports_present_mode(VkPhysicalDevice physical, VkSurfaceKHR surface,
                                  VkPresentModeKHR mode, PFN_vkGetPhysicalDeviceSurfacePresentModesKHR query) {
    if (!physical || !surface || !query) return false;
    for (unsigned attempt = 0; attempt < 8; ++attempt) {
        uint32_t count = 0;
        if (query(physical, surface, &count, nullptr) != VK_SUCCESS || !count) return false;
        std::vector<VkPresentModeKHR> modes(count);
        const auto status = query(physical, surface, &count, modes.data());
        if (status == VK_INCOMPLETE) continue;
        if (status != VK_SUCCESS) return false;
        const auto end = modes.begin() + count;
        return std::find(modes.begin(), end, mode) != end;
    }
    return false;
}
}
