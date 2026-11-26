#pragma once
#include <vulkan/vulkan.h>
namespace vkfix::backend {
// Resolves the provider which created this device. No front-end registry or
// process-wide current-device selection is part of this contract.
using DeviceProcResolver = void* (*)(void* context, VkDevice, const char* name);
using InstanceProcResolver = void* (*)(void* context, VkInstance, const char* name);
}
