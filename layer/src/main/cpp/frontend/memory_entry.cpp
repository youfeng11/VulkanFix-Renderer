#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkGetDeviceImageMemoryRequirements(VkDevice device,
    const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* output) {
    LayerManager::get().dispatch_get_device_image_memory_requirements(device, info, output);
}
VK_LAYER_EXPORT void VKAPI_CALL vkGetDeviceImageMemoryRequirementsKHR(VkDevice device,
    const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* output) {
    LayerManager::get().dispatch_get_device_image_memory_requirements(device, info, output);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateBuffer(VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
    return LayerManager::get().dispatch_create_buffer(device,info,allocator,buffer);
}
VK_LAYER_EXPORT void VKAPI_CALL vkDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_buffer(device,buffer,allocator);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
    return LayerManager::get().dispatch_allocate_memory(device,info,allocator,memory);
}
VK_LAYER_EXPORT void VKAPI_CALL vkFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_free_memory(device,memory,allocator);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void** data) {
    return LayerManager::get().dispatch_map_memory(device,memory,offset,size,flags,data);
}
VK_LAYER_EXPORT void VKAPI_CALL vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    LayerManager::get().dispatch_unmap_memory(device,memory);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkBindBufferMemory2(
    VkDevice device,
    uint32_t bindInfoCount,
    const VkBindBufferMemoryInfo* pBindInfos
) {
    return LayerManager::get().dispatch_bind_buffer_memory2(device, bindInfoCount, pBindInfos);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkBindBufferMemory2KHR(
    VkDevice device,
    uint32_t bindInfoCount,
    const VkBindBufferMemoryInfo* pBindInfos
) {
    return LayerManager::get().dispatch_bind_buffer_memory2(device, bindInfoCount, pBindInfos);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkBindImageMemory2(
    VkDevice device,
    uint32_t bindInfoCount,
    const VkBindImageMemoryInfo* pBindInfos
) {
    return LayerManager::get().dispatch_bind_image_memory2(device, bindInfoCount, pBindInfos);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkBindImageMemory2KHR(
    VkDevice device,
    uint32_t bindInfoCount,
    const VkBindImageMemoryInfo* pBindInfos
) {
    return LayerManager::get().dispatch_bind_image_memory2(device, bindInfoCount, pBindInfos);
}

// Memory Requirements 2
VK_LAYER_EXPORT void VKAPI_CALL vkGetBufferMemoryRequirements2(
    VkDevice device,
    const VkBufferMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements
) {
    LayerManager::get().dispatch_get_buffer_memory_requirements2(device, pInfo, pMemoryRequirements);
}
VK_LAYER_EXPORT void VKAPI_CALL vkGetBufferMemoryRequirements2KHR(
    VkDevice device,
    const VkBufferMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements
) {
    LayerManager::get().dispatch_get_buffer_memory_requirements2(device, pInfo, pMemoryRequirements);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetImageMemoryRequirements2(
    VkDevice device,
    const VkImageMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements
) {
    LayerManager::get().dispatch_get_image_memory_requirements2(device, pInfo, pMemoryRequirements);
}
VK_LAYER_EXPORT void VKAPI_CALL vkGetImageMemoryRequirements2KHR(
    VkDevice device,
    const VkImageMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements
) {
    LayerManager::get().dispatch_get_image_memory_requirements2(device, pInfo, pMemoryRequirements);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetImageSparseMemoryRequirements2(
    VkDevice device,
    const VkImageSparseMemoryRequirementsInfo2* pInfo,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements2* pSparseMemoryRequirements
) {
    LayerManager::get().dispatch_get_image_sparse_memory_requirements2(
        device, pInfo, pSparseMemoryRequirementCount, pSparseMemoryRequirements);
}
VK_LAYER_EXPORT void VKAPI_CALL vkGetImageSparseMemoryRequirements2KHR(
    VkDevice device,
    const VkImageSparseMemoryRequirementsInfo2* pInfo,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements2* pSparseMemoryRequirements
) {
    LayerManager::get().dispatch_get_image_sparse_memory_requirements2(
        device, pInfo, pSparseMemoryRequirementCount, pSparseMemoryRequirements);
}
}
