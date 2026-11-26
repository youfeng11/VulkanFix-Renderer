#pragma once
#include "backend/native_vulkan.h"
#include <memory>
#include <mutex>
#include <vector>
class IVulkanLayerModule;
namespace vkfix::state { class SwapchainState; }
namespace vkfix::runtime {
struct SwapchainDevice {
    VkDevice device{};
    void* owner = nullptr;
    const backend::DeviceDispatchTable* native = nullptr;
    const backend::DeviceDispatchTable* (*lookup_dispatch)(void*, VkDevice) = nullptr;
    backend::DeviceProcResolver resolve = nullptr;
    state::SwapchainState* metadata = nullptr;
    IVulkanLayerModule* module = nullptr;
    const std::vector<std::unique_ptr<IVulkanLayerModule>>* observers = nullptr;
    std::recursive_mutex* observers_mutex = nullptr;
    bool (*track_images)(void*, VkDevice) = nullptr;
    uint32_t (*preferred_images)(void*) = nullptr;
    const backend::DeviceDispatchTable& dispatch() const { return *(native ? native : lookup_dispatch(owner,device)); }
    template<class T> T proc(const char* name) const { return resolve ? reinterpret_cast<T>(resolve(owner,device,name)) : nullptr; }
};
class SwapchainResources {
public:
    explicit SwapchainResources(SwapchainDevice context) : context_(context) {}
    VkResult create(const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR*);
    void destroy(VkSwapchainKHR, const VkAllocationCallbacks*);
    VkResult images(VkSwapchainKHR, uint32_t*, VkImage*);
    VkResult acquire(VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*);
    VkResult acquire2(const VkAcquireNextImageInfoKHR*, uint32_t*);
    VkResult group_capabilities(VkDeviceGroupPresentCapabilitiesKHR*);
    VkResult group_modes(VkSurfaceKHR, VkDeviceGroupPresentModeFlagsKHR*);
private:
    VkResult remember(VkResult, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR*);
    SwapchainDevice context_;
};
}
