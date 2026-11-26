#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateSemaphore(
    VkDevice device,
    const VkSemaphoreCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSemaphore* pSemaphore
) {
    return LayerManager::get().dispatch_create_semaphore(device, pCreateInfo, pAllocator, pSemaphore);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroySemaphore(
    VkDevice device,
    VkSemaphore semaphore,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_semaphore(device, semaphore, pAllocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetSemaphoreCounterValue(
    VkDevice device,
    VkSemaphore semaphore,
    uint64_t* pValue
) {
    return LayerManager::get().dispatch_get_semaphore_counter_value(device, semaphore, pValue);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetSemaphoreCounterValueKHR(
    VkDevice device,
    VkSemaphore semaphore,
    uint64_t* pValue
) {
    return LayerManager::get().dispatch_get_semaphore_counter_value(device, semaphore, pValue);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkWaitSemaphores(
    VkDevice device,
    const VkSemaphoreWaitInfo* pWaitInfo,
    uint64_t timeout
) {
    return LayerManager::get().dispatch_wait_semaphores(device, pWaitInfo, timeout);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkWaitSemaphoresKHR(
    VkDevice device,
    const VkSemaphoreWaitInfo* pWaitInfo,
    uint64_t timeout
) {
    return LayerManager::get().dispatch_wait_semaphores(device, pWaitInfo, timeout);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkSignalSemaphore(
    VkDevice device,
    const VkSemaphoreSignalInfo* pSignalInfo
) {
    return LayerManager::get().dispatch_signal_semaphore(device, pSignalInfo);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkSignalSemaphoreKHR(
    VkDevice device,
    const VkSemaphoreSignalInfo* pSignalInfo
) {
    return LayerManager::get().dispatch_signal_semaphore(device, pSignalInfo);
}
}
