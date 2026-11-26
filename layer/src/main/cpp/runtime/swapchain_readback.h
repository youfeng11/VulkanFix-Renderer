#pragma once
#include <vulkan/vulkan.h>
namespace vkfix::backend { struct DeviceDispatchTable; }
namespace vkfix::runtime {
struct SwapchainReadback {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped{};
    VkCommandPool pool{};
    VkCommandBuffer command{};
};
VkResult create_swapchain_readback(VkDevice, const backend::DeviceDispatchTable&, VkExtent2D,
    uint32_t family, const VkPhysicalDeviceMemoryProperties&, const VkAllocationCallbacks*, SwapchainReadback&);
VkResult record_swapchain_readback(const backend::DeviceDispatchTable&, const SwapchainReadback&, VkImage, VkExtent2D);
void release_swapchain_readback(VkDevice, const backend::DeviceDispatchTable&,
    const VkAllocationCallbacks*, SwapchainReadback&);
}
