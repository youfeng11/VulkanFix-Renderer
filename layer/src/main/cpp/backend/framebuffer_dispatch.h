#pragma once
#include <vulkan/vulkan.h>

namespace vkfix::backend {
// Retained by deferred framebuffer records, independently of the caller's table.
struct FramebufferDispatch {
    VkDevice device{};
    PFN_vkCreateFramebuffer create = nullptr;
    PFN_vkDestroyFramebuffer destroy = nullptr;
};
}
