#pragma once
#include "backend/native_vulkan.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct DeviceAddressContext {
    VkDevice device{};
    void* owner = nullptr;
    IVulkanLayerModule* module = nullptr;
    const backend::DeviceDispatchTable* native = nullptr;
    const backend::DeviceDispatchTable* (*lookup_dispatch)(void*, VkDevice) = nullptr;
    const backend::DeviceDispatchTable& dispatch() const { return *(native ? native : lookup_dispatch(owner,device)); }
};
class DeviceAddresses {
public:
    explicit DeviceAddresses(DeviceAddressContext context) : context_(context) {}
    VkDeviceAddress buffer(const VkBufferDeviceAddressInfo*);
    uint64_t buffer_capture(const VkBufferDeviceAddressInfo*);
    uint64_t memory_capture(const VkDeviceMemoryOpaqueCaptureAddressInfo*);
private:
    DeviceAddressContext context_;
};
}
