#pragma once
#include <vulkan/vulkan.h>

namespace vkfix {
inline bool has_restricted_image_view_usages(VkImageUsageFlags usage) {
    const unsigned groups = bool(usage & VK_IMAGE_USAGE_SAMPLED_BIT) + bool(usage & VK_IMAGE_USAGE_STORAGE_BIT) +
        bool(usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));
    return groups > 1;
}
// With no native maintenance2 route, removing EXTENDED_USAGE is valid only
// for usages already supported by the native image's own format. A compatible
// view format requires a separate backing/alias lowering, not just flag removal.
inline bool native_image_usage_supported(VkFormatFeatureFlags features, VkImageUsageFlags usage) {
    if ((usage & VK_IMAGE_USAGE_SAMPLED_BIT) && !(features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) return false;
    if ((usage & VK_IMAGE_USAGE_STORAGE_BIT) && !(features & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) return false;
    if ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && !(features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) return false;
    if ((usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) && !(features & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) return false;
    if ((usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) && !(features & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))) return false;
    return true;
}
}
