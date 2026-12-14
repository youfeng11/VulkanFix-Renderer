#include "core/layer_manager.h"
#include "core/tbdr_barrier_optimizer.h"
namespace vkfix { void configure_legacy_transfer_batching(VkPhysicalDevice, VkDevice); }
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice
) {
    const auto result = LayerManager::get().dispatch_create_device(
        physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (result == VK_SUCCESS && pDevice && *pDevice)
        vkfix::configure_legacy_transfer_batching(physicalDevice, *pDevice);
    return result;
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_device(device, pAllocator);
    TBDRBarrierOptimizer::get().forget_transfer_device(device);
}
}
