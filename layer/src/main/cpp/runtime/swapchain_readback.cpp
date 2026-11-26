#include "swapchain_readback.h"
#include "backend/device_dispatch.h"
#include <limits>

namespace vkfix::runtime {
VkResult record_swapchain_readback(const backend::DeviceDispatchTable& native,
        const SwapchainReadback& target, VkImage source, VkExtent2D extent) {
    if (!native.BeginCommandBuffer || !native.CmdPipelineBarrier ||
        !native.CmdCopyImageToBuffer || !native.EndCommandBuffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult status = native.BeginCommandBuffer(target.command, &begin);
    if (status != VK_SUCCESS) return status;

    VkImageMemoryBarrier image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    image.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    image.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    image.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    image.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image.image = source;
    image.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    native.CmdPipelineBarrier(target.command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {extent.width, extent.height, 1};
    native.CmdCopyImageToBuffer(target.command, source, image.newLayout, target.buffer, 1, &region);

    image.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    image.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    image.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    image.dstAccessMask = 0;
    VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    native.CmdPipelineBarrier(target.command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 1, &host, 0, nullptr, 1, &image);
    return native.EndCommandBuffer(target.command);
}

void release_swapchain_readback(VkDevice device, const backend::DeviceDispatchTable& native,
        const VkAllocationCallbacks* allocator, SwapchainReadback& resources) {
    if (resources.pool) native.DestroyCommandPool(device, resources.pool, allocator);
    if (resources.mapped) native.UnmapMemory(device, resources.memory);
    if (resources.buffer) native.DestroyBuffer(device, resources.buffer, allocator);
    if (resources.memory) native.FreeMemory(device, resources.memory, allocator);
    resources = {};
}
VkResult create_swapchain_readback(VkDevice device, const backend::DeviceDispatchTable& native,
        VkExtent2D extent, uint32_t family, const VkPhysicalDeviceMemoryProperties& properties,
        const VkAllocationCallbacks* allocator, SwapchainReadback& output) {
    if (!native.CreateBuffer || !native.GetBufferMemoryRequirements || !native.AllocateMemory ||
        !native.BindBufferMemory || !native.MapMemory || !native.CreateCommandPool ||
        !native.AllocateCommandBuffers || !native.DestroyBuffer || !native.UnmapMemory ||
        !native.DestroyCommandPool || !native.FreeMemory) return VK_ERROR_INITIALIZATION_FAILED;
    const VkDeviceSize pixels = VkDeviceSize(extent.width) * extent.height;
    if (!pixels || pixels > std::numeric_limits<VkDeviceSize>::max() / 4) return VK_ERROR_INITIALIZATION_FAILED;
    SwapchainReadback acquired{};
    auto rollback = [&](VkResult result) {
        release_swapchain_readback(device, native, allocator, acquired);
        return result;
    };
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = pixels * 4;
    buffer.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer handle{};
    VkResult result = native.CreateBuffer(device, &buffer, allocator, &handle);
    if (result != VK_SUCCESS) return result;
    acquired.buffer = handle;
    VkMemoryRequirements requirements{};
    native.GetBufferMemoryRequirements(device, handle, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    constexpr auto required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t index = 0;
    for (; index < properties.memoryTypeCount; ++index) {
        if ((requirements.memoryTypeBits & (1u << index)) &&
            (properties.memoryTypes[index].propertyFlags & required) == required) break;
    }
    if (index == properties.memoryTypeCount) return rollback(VK_ERROR_FEATURE_NOT_PRESENT);
    allocation.memoryTypeIndex = index;
    VkDeviceMemory memory{};
    result = native.AllocateMemory(device, &allocation, allocator, &memory);
    if (result != VK_SUCCESS) return rollback(result);
    acquired.memory = memory;
    result = native.BindBufferMemory(device, handle, memory, 0);
    if (result != VK_SUCCESS) return rollback(result);
    void* mapped{};
    result = native.MapMemory(device, memory, 0, requirements.size, 0, &mapped);
    if (result != VK_SUCCESS) return rollback(result);
    acquired.mapped = mapped;
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = family;
    VkCommandPool pool{};
    result = native.CreateCommandPool(device, &pool_info, allocator, &pool);
    if (result != VK_SUCCESS) return rollback(result);
    acquired.pool = pool;
    VkCommandBufferAllocateInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    command.commandPool = pool;
    command.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command.commandBufferCount = 1;
    result = native.AllocateCommandBuffers(device, &command, &acquired.command);
    if (result != VK_SUCCESS) return rollback(result);
    output = acquired;
    return VK_SUCCESS;
}
}
