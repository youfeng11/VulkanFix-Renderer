#pragma once
#include <vulkan/vulkan.h>
struct ANativeWindow;
namespace vkfix::runtime {
VkResult configure_swapchain_window(ANativeWindow*, VkExtent2D, VkFormat);
VkResult post_swapchain_pixels(ANativeWindow*, VkExtent2D, VkFormat, const void*);
}
