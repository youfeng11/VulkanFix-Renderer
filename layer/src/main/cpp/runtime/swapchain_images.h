#pragma once
#include <vulkan/vulkan.h>
#include <vector>
namespace vkfix::backend { struct DeviceDispatchTable; }
namespace vkfix::runtime {
struct SwapchainImage { VkImage image{}; VkDeviceMemory memory{}; };
VkResult allocate_swapchain_images(VkDevice, const backend::DeviceDispatchTable&,
    const VkSwapchainCreateInfoKHR&, uint32_t count, const VkPhysicalDeviceMemoryProperties&,
    const VkAllocationCallbacks*, std::vector<SwapchainImage>&);
void release_swapchain_images(VkDevice, const backend::DeviceDispatchTable&,
    const VkAllocationCallbacks*, std::vector<SwapchainImage>&);
}
