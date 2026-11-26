#pragma once
#include "device_dispatch.h"
#include "device_proc.h"

namespace vkfix::backend {
DeviceDispatchTable load_native_device(VkDevice, DeviceCapabilities, DeviceProcResolver,
                                      void* context = nullptr, const VkAllocationCallbacks* = nullptr);
}
