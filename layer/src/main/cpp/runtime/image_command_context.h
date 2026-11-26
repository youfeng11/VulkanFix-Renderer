#pragma once
#include "command_context.h"
#include "policy/image_commands.h"
namespace vkfix::state { class ExecutionState; }
namespace vkfix::runtime {
struct ImageCommandContext : CommandContext {
    state::ExecutionState* execution = nullptr;
    VkDevice (*device_for_command)(void*, VkCommandBuffer) = nullptr;
    const backend::DeviceDispatchTable* (*backend_for_device)(void*, VkDevice) = nullptr;
    policy::ImageCommandPolicy (*policy_for_device)(void*, VkDevice) = nullptr;
    VkPhysicalDevice (*physical_for_device)(void*, VkDevice) = nullptr;
};
}
