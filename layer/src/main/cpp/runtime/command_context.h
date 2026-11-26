#pragma once
#include "backend/device_dispatch.h"
#include "backend/device_proc.h"
namespace vkfix::runtime {
inline constexpr uint32_t DirectDrawBypass = 1, MultiDrawBypass = 2;
struct CommandBackend {
    VkDevice device{};
    const backend::DeviceDispatchTable* native = nullptr;
};
// Resolve ownership only when execution reaches a native call. Captured or
// fully emulated commands need no device lookup. No context is retained by a
// recording; replay reenters through a stable layer-owned function pointer.
struct CommandContext {
    void* owner = nullptr;
    CommandBackend (*backend_for_command)(void*, VkCommandBuffer) = nullptr;
    backend::DeviceProcResolver resolve_proc = nullptr;
    template<class T> T proc(VkDevice device, const char* name) const {
        return resolve_proc ? reinterpret_cast<T>(resolve_proc(owner,device,name)) : nullptr;
    }
};
}
