#pragma once
#include "backend/native_vulkan.h"

namespace vkfix::runtime {
// Common immutable inputs for one immediate resource call. Registries and
// module policy are resolved by the coordinator, never via a global last device.
struct DeviceContext {
    VkDevice device{};
    VkPhysicalDevice physical{};
    VkInstance instance{};
    const backend::DeviceDispatchTable* native = nullptr;
    uint32_t shader_routes = 0;
    backend::DeviceProcResolver resolve = nullptr;
    void* resolver_context = nullptr;
    PFN_vkGetInstanceProcAddr instance_proc = nullptr;
    template<class T> T proc(VkDevice target, const char* name) const {
        return resolve ? reinterpret_cast<T>(resolve(resolver_context,target,name)) : nullptr;
    }
};
}
