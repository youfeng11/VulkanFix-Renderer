#pragma once
#include "backend/native_vulkan.h"
#include <atomic>
#include <memory>
#include <vector>
class IVulkanLayerModule;
namespace vkfix {
class TimelineScheduler;
namespace state { class DeviceState; class ExecutionState; class ShaderDeviceState; class SwapchainState; }
namespace runtime {
class DeviceRepairs;
struct DeviceLifecycleContext {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    void* provider_context = nullptr;
    backend::InstanceProcResolver resolve_instance = nullptr;
    backend::DeviceProcResolver resolve_device = nullptr;
    PFN_vkGetInstanceProcAddr instance_proc = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 public_features = nullptr;
    const std::vector<std::unique_ptr<IVulkanLayerModule>>* modules = nullptr;
    IVulkanLayerModule* timeline_module = nullptr;
    IVulkanLayerModule* renderpass2_module = nullptr;
    IVulkanLayerModule* template_module = nullptr;
    TimelineScheduler* scheduler = nullptr;
    state::DeviceState* identities = nullptr;
    state::ExecutionState* execution = nullptr;
    state::ShaderDeviceState* shaders = nullptr;
    state::SwapchainState* swapchains = nullptr;
    DeviceRepairs* repairs = nullptr;
    std::atomic<uint32_t>* device_count = nullptr;
    void* owner = nullptr;
    void (*initialize_dispatch)(void*, VkDevice, uint32_t, const std::vector<const char*>&, const VkAllocationCallbacks*) = nullptr;
    const backend::DeviceDispatchTable* (*native_dispatch)(void*, VkDevice) = nullptr;
    void (*update_bypass)(void*, VkDevice) = nullptr;
    void (*remove_dispatch)(void*, VkDevice) = nullptr;
    template<class T> T instance_function(const char* name) const {
        return resolve_instance ? reinterpret_cast<T>(resolve_instance(provider_context,instance,name)) : nullptr;
    }
    template<class T> T device_function(VkDevice device, const char* name) const {
        return resolve_device ? reinterpret_cast<T>(resolve_device(provider_context,device,name)) : nullptr;
    }
};
class DeviceLifecycle {
public:
    explicit DeviceLifecycle(DeviceLifecycleContext context) : context_(context) {}
    VkResult create(const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice*);
    void destroy(VkDevice, const VkAllocationCallbacks*);
private:
    DeviceLifecycleContext context_;
};
}
}
