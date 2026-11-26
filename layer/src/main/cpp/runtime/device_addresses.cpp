#include "device_addresses.h"
#include "core/layer_module.h"
#include "state/device_object_key.h"

namespace vkfix::runtime {
VkDeviceAddress DeviceAddresses::buffer(
    const VkBufferDeviceAddressInfo* pInfo
) {
    const auto device = context_.device;
    VkDeviceAddress addr = 0;
    if (context_.module && context_.module->is_enabled()) {
        if (context_.module->on_get_buffer_device_address(device, pInfo, addr)) {
            return addr;
        }
    }
    const auto native = context_.dispatch().GetBufferDeviceAddress;
    return native ? native(device, pInfo) : 0;
}

uint64_t DeviceAddresses::buffer_capture(
    const VkBufferDeviceAddressInfo* pInfo
) {
    const auto device = context_.device;
    const auto native = context_.dispatch().GetBufferOpaqueCaptureAddress;
    if (native) return native(device, pInfo);
    return pInfo ? DeviceObjectKey::make(device,pInfo->buffer).handle : 0;
}

uint64_t DeviceAddresses::memory_capture(
    const VkDeviceMemoryOpaqueCaptureAddressInfo* pInfo
) {
    const auto device = context_.device;
    const auto native = context_.dispatch().GetDeviceMemoryOpaqueCaptureAddress;
    if (native) return native(device, pInfo);
    return pInfo ? DeviceObjectKey::make(device,pInfo->memory).handle : 0;
}
}
