#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <strings.h>
#include <vulkan/vulkan.h>
namespace vkfix {
inline uint32_t preferred_swapchain_images(const char* override_value) {
    const auto value = override_value && *override_value ? std::atoi(override_value) : 0;
    return value >= 2 && value <= 8 ? uint32_t(value) : 3u;
}
// Vulkan reports zero for an unlimited maximum.
inline uint32_t preferred_image_count(uint32_t minimum, uint32_t preferred, uint32_t maximum = 0) {
    const auto count = std::max(minimum, preferred);
    return maximum ? std::min(count, maximum) : count;
}
inline VkPresentModeKHR requested_present_mode(VkPresentModeKHR original, const char* override_mode,
                                               const char* prefer_mailbox) {
    if (override_mode && *override_mode) {
        if (!strcasecmp(override_mode, "mailbox")) return VK_PRESENT_MODE_MAILBOX_KHR;
        if (!strcasecmp(override_mode, "fifo_relaxed")) return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        if (!strcasecmp(override_mode, "immediate")) return VK_PRESENT_MODE_IMMEDIATE_KHR;
        if (!strcasecmp(override_mode, "fifo")) return VK_PRESENT_MODE_FIFO_KHR;
        return original;
    }
    if (original == VK_PRESENT_MODE_FIFO_KHR && prefer_mailbox &&
        (!strcasecmp(prefer_mailbox, "true") || !strcasecmp(prefer_mailbox, "1")))
        return VK_PRESENT_MODE_MAILBOX_KHR;
    return original;
}
}
