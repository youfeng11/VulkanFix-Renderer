#include "swapchain_images.h"
#include "backend/device_dispatch.h"
#include <new>
#include <stdexcept>

namespace vkfix::runtime {
void release_swapchain_images(VkDevice device, const backend::DeviceDispatchTable& native,
    const VkAllocationCallbacks* allocator, std::vector<SwapchainImage>& images) {
    for (const auto& entry : images) {
        if (entry.image) native.DestroyImage(device, entry.image, allocator);
        if (entry.memory) native.FreeMemory(device, entry.memory, allocator);
    }
    images.clear();
}

VkResult allocate_swapchain_images(VkDevice device, const backend::DeviceDispatchTable& native,
    const VkSwapchainCreateInfoKHR& request, uint32_t count, const VkPhysicalDeviceMemoryProperties& properties,
    const VkAllocationCallbacks* allocator, std::vector<SwapchainImage>& output) {
    if (!count || !output.empty() || !native.CreateImage || !native.DestroyImage ||
        !native.AllocateMemory || !native.FreeMemory || !native.GetImageMemoryRequirements ||
        !native.BindImageMemory) return VK_ERROR_INITIALIZATION_FAILED;
    std::vector<SwapchainImage> images;
    try { images.resize(count); }
    catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    catch (const std::length_error&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }

    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = request.imageFormat;
    info.extent = {request.imageExtent.width, request.imageExtent.height, 1};
    info.mipLevels = 1;
    info.arrayLayers = request.imageArrayLayers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = request.imageUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = request.imageSharingMode;
    if (info.sharingMode == VK_SHARING_MODE_CONCURRENT) {
        info.queueFamilyIndexCount = request.queueFamilyIndexCount;
        info.pQueueFamilyIndices = request.pQueueFamilyIndices;
    }
    VkResult result = VK_SUCCESS;
    for (auto& entry : images) {
        VkImage image{};
        result = native.CreateImage(device, &info, allocator, &image);
        if (result != VK_SUCCESS) break;
        entry.image = image;
        VkMemoryRequirements requirements{};
        native.GetImageMemoryRequirements(device, image, &requirements);
        if (!requirements.memoryTypeBits) { result = VK_ERROR_FEATURE_NOT_PRESENT; break; }
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = static_cast<uint32_t>(__builtin_ctz(requirements.memoryTypeBits));
        for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
            if ((requirements.memoryTypeBits & (1u << i)) &&
                (properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                allocation.memoryTypeIndex = i;
                break;
            }
        }
        VkDeviceMemory memory{};
        result = native.AllocateMemory(device, &allocation, allocator, &memory);
        if (result != VK_SUCCESS) break;
        entry.memory = memory;
        result = native.BindImageMemory(device, image, memory, 0);
        if (result != VK_SUCCESS) break;
    }
    if (result != VK_SUCCESS) release_swapchain_images(device, native, allocator, images);
    else output.swap(images);
    return result;
}
}
