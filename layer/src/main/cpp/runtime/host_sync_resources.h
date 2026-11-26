#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct HostSyncDevice : DeviceContext {
    IVulkanLayerModule* timeline_module = nullptr;
    void* dispatch_owner = nullptr;
    const backend::DeviceDispatchTable* (*lookup_dispatch)(void*, VkDevice) = nullptr;
    const backend::DeviceDispatchTable& dispatch() const {
        return *(native ? native : lookup_dispatch(dispatch_owner,device));
    }
};
class HostSyncResources {
public:
    explicit HostSyncResources(HostSyncDevice context) : context_(context) {}
    VkResult create_semaphore(const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore*);
    void destroy_semaphore(VkSemaphore, const VkAllocationCallbacks*);
    VkResult counter(VkSemaphore, uint64_t*);
    VkResult wait(const VkSemaphoreWaitInfo*, uint64_t);
    VkResult signal(const VkSemaphoreSignalInfo*);
    bool is_timeline(VkSemaphore);
    bool native_timeline();
    VkResult create_fence(const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence*);
    void destroy_fence(VkFence, const VkAllocationCallbacks*);
    VkResult reset_fences(uint32_t, const VkFence*);
    VkResult create_event(const VkEventCreateInfo*, const VkAllocationCallbacks*, VkEvent*);
    void destroy_event(VkEvent, const VkAllocationCallbacks*);
    VkResult event_status(VkEvent);
    VkResult set_event(VkEvent);
    VkResult reset_event(VkEvent);
private:
    HostSyncDevice context_;
};
}
