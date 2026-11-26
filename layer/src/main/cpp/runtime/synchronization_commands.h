#pragma once
#include "image_command_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct SynchronizationCommandsContext : ImageCommandContext {
    void (*invalidate_secondary_state)(void*, VkCommandBuffer) = nullptr;
    IVulkanLayerModule* synchronization_module = nullptr;
};
class SynchronizationCommands {
public:
    explicit SynchronizationCommands(SynchronizationCommandsContext context) : context_(context) {}
    void set_event(VkCommandBuffer, VkEvent, VkPipelineStageFlags);
    void reset_event(VkCommandBuffer, VkEvent, VkPipelineStageFlags);
    void wait_events(VkCommandBuffer, uint32_t, const VkEvent*, VkPipelineStageFlags, VkPipelineStageFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*);
    void set_event2(VkCommandBuffer, VkEvent, const VkDependencyInfo*);
    void reset_event2(VkCommandBuffer, VkEvent, VkPipelineStageFlags2);
    void wait_events2(VkCommandBuffer, uint32_t, const VkEvent*, const VkDependencyInfo*);
    void barrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*, PFN_vkCmdPipelineBarrier replay);
    void barrier2(VkCommandBuffer, const VkDependencyInfo*);
    void timestamp(VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t, PFN_vkCmdWriteTimestamp replay);
    void timestamp2(VkCommandBuffer, VkPipelineStageFlags2, VkQueryPool, uint32_t);
    void execute(VkCommandBuffer, uint32_t, const VkCommandBuffer*);
    void device_mask(VkCommandBuffer, uint32_t, PFN_vkCmdSetDeviceMask replay);
private:
    SynchronizationCommandsContext context_;
};
}
