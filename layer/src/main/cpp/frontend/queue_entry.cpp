#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT void VKAPI_CALL vkGetDeviceQueue(
    VkDevice device,
    uint32_t queueFamilyIndex,
    uint32_t queueIndex,
    VkQueue* pQueue
) {
    LayerManager::get().dispatch_get_device_queue(device, queueFamilyIndex, queueIndex, pQueue);
}

VK_LAYER_EXPORT void VKAPI_CALL vkGetDeviceQueue2(
    VkDevice device,
    const VkDeviceQueueInfo2* pQueueInfo,
    VkQueue* pQueue
) {
    LayerManager::get().dispatch_get_device_queue2(device, pQueueInfo, pQueue);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkQueueSubmit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo* pSubmits,
    VkFence fence
) {
    return LayerManager::get().dispatch_queue_submit(queue, submitCount, pSubmits, fence);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue queue) {
    return LayerManager::get().dispatch_queue_wait_idle(queue);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice device) {
    return LayerManager::get().dispatch_device_wait_idle(device);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkQueueBindSparse(VkQueue queue, uint32_t count, const VkBindSparseInfo* infos, VkFence fence) {
    return LayerManager::get().dispatch_queue_bind_sparse(queue,count,infos,fence);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkQueueSubmit2(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2* pSubmits,
    VkFence fence
) {
    return LayerManager::get().dispatch_queue_submit2(queue, submitCount, pSubmits, fence);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkQueueSubmit2KHR(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2* pSubmits,
    VkFence fence
) {
    return LayerManager::get().dispatch_queue_submit2(queue, submitCount, pSubmits, fence);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkQueuePresentKHR(
    VkQueue queue,
    const VkPresentInfoKHR* pPresentInfo
) {
    return LayerManager::get().dispatch_queue_present(queue, pPresentInfo);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetFenceStatus(VkDevice device, VkFence fence) {
    return LayerManager::get().dispatch_get_fence_status(device,fence);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkWaitForFences(VkDevice device, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t timeout) {
    return LayerManager::get().dispatch_wait_for_fences(device,count,fences,all,timeout);
}
}
