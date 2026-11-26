#pragma once
#include "backend/device_proc.h"
#include <atomic>
#include <string>
#include <vector>
class IVulkanLayerModule;
namespace vkfix::state { class InstanceState; }
namespace vkfix::runtime {
struct InstanceLifecycleContext {
    void* provider_context = nullptr;
    backend::InstanceProcResolver resolve = nullptr;
    std::atomic<uint32_t>* loader_version = nullptr;
    state::InstanceState* instances = nullptr;
    bool promote_version = true;
    IVulkanLayerModule* device_group_module = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties public_device_extensions = nullptr;
    void* owner = nullptr;
    bool (*prepare_capture)(void*) = nullptr;
    void (*destroy_capture)(void*, VkInstance) = nullptr;
    void (*publish_instance)(void*, VkInstance) = nullptr;
    void (*retire_instance)(void*, VkInstance) = nullptr;
    template<class T> T proc(VkInstance instance, const char* name) const {
        return resolve ? reinterpret_cast<T>(resolve(provider_context,instance,name)) : nullptr;
    }
};
class InstanceLifecycle {
public:
    explicit InstanceLifecycle(InstanceLifecycleContext context) : context_(context) {}
    VkResult create(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance*);
    void destroy(VkInstance, const VkAllocationCallbacks*);
    VkResult physicals(VkInstance, uint32_t*, VkPhysicalDevice*);
    VkResult groups(VkInstance, uint32_t*, VkPhysicalDeviceGroupProperties*);
    VkResult extensions(const char*, uint32_t*, VkExtensionProperties*);
    VkResult layers(uint32_t*, VkLayerProperties*);
    VkResult device_layers(VkPhysicalDevice, uint32_t*, VkLayerProperties*);
    VkResult device_extensions(VkInstance, std::vector<std::string>&);
    VkResult version(uint32_t*);
private:
    uint32_t native_version();
    InstanceLifecycleContext context_;
};
}
