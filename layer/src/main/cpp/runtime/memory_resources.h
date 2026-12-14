#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct MemoryResourceDevice : DeviceContext {
    IVulkanLayerModule* bind_module = nullptr;
    IVulkanLayerModule* requirements_module = nullptr;
};
class MemoryResources {
public:
    explicit MemoryResources(MemoryResourceDevice device) : context_(device) {}
    VkResult create_buffer(const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*);
    void destroy_buffer(VkBuffer, const VkAllocationCallbacks*);
    VkResult create_view(const VkBufferViewCreateInfo*, const VkAllocationCallbacks*, VkBufferView*);
    void destroy_view(VkBufferView, const VkAllocationCallbacks*);
    VkResult flush(uint32_t, const VkMappedMemoryRange*);
    VkResult invalidate(uint32_t, const VkMappedMemoryRange*);
    void commitment(VkDeviceMemory, VkDeviceSize*);
    void subresource_layout(VkImage, const VkImageSubresource*, VkSubresourceLayout*);
    void sparse_image_requirements(VkImage, uint32_t*, VkSparseImageMemoryRequirements*);
    VkResult allocate(const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*);
    void free(VkDeviceMemory, const VkAllocationCallbacks*);
    VkResult map(VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void**);
    void unmap(VkDeviceMemory);
    VkResult bind_buffer(VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult bind_image(VkImage, VkDeviceMemory, VkDeviceSize);
    void buffer_requirements(VkBuffer, VkMemoryRequirements*);
    void image_requirements(VkImage, VkMemoryRequirements*);
    VkResult bind_buffers(uint32_t, const VkBindBufferMemoryInfo*);
    VkResult bind_images(uint32_t, const VkBindImageMemoryInfo*);
    void buffer_requirements2(const VkBufferMemoryRequirementsInfo2*, VkMemoryRequirements2*);
    void image_requirements2(const VkImageMemoryRequirementsInfo2*, VkMemoryRequirements2*);
    void sparse_image_requirements2(const VkImageSparseMemoryRequirementsInfo2*, uint32_t*, VkSparseImageMemoryRequirements2*);
private:
    void remember_image_bindings(uint32_t count, const VkBindImageMemoryInfo* infos);
    template<class T> T entry(T function, const char* name) const {
        return function ? function : context_.proc<T>(context_.device,name);
    }
    MemoryResourceDevice context_;
};
}
