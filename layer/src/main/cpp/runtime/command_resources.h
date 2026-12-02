#pragma once
#include "device_context.h"
#include "core/multiview_commands.h"
#include <memory>
#include <vector>
class IVulkanLayerModule;
namespace vkfix::state { class ExecutionState; }
namespace vkfix::runtime {
struct CommandResourceDevice : DeviceContext {
    // Borrowed for an immediate call. State methods release their own locks
    // before this service invokes modules or the native backend.
    state::ExecutionState* execution = nullptr;
    const std::vector<std::unique_ptr<IVulkanLayerModule>>* observers = nullptr;
    IVulkanLayerModule* rendering_module = nullptr;
    IVulkanLayerModule* dispatch_module = nullptr;
    IVulkanLayerModule* push_module = nullptr;
    IVulkanLayerModule* maintenance_module = nullptr;
    bool replay_attachments = false;
    MultiviewCommands::Callbacks replay{};
};
class CommandResources {
public:
    explicit CommandResources(CommandResourceDevice device) : context_(device) {}
    VkResult allocate(const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
    void free(VkCommandPool, uint32_t, const VkCommandBuffer*);
    VkResult begin(VkCommandBuffer, const VkCommandBufferBeginInfo*);
    VkResult reset(VkCommandBuffer, VkCommandBufferResetFlags);
    VkResult end(VkCommandBuffer);
    VkResult recording_error(VkCommandBuffer);
    VkResult create_pool(const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool*);
    void destroy_pool(VkCommandPool, const VkAllocationCallbacks*);
    VkResult reset_pool(VkCommandPool, VkCommandPoolResetFlags);
    void trim_pool(VkCommandPool, VkCommandPoolTrimFlags);
    void remember_pool(VkCommandPool, uint32_t);
    void retire_pool(VkCommandPool, bool destroyed, bool release_resources = false);
private:
    void retired_buffers(uint32_t, const VkCommandBuffer*);
    CommandResourceDevice context_;
};
}
