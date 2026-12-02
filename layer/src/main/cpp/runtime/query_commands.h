#pragma once
#include "command_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct QueryCommandsContext : CommandContext {
    VkDevice (*device_for_command)(void*, VkCommandBuffer) = nullptr;
    IVulkanLayerModule* rendering_module = nullptr;
};
class QueryCommands {
public:
    explicit QueryCommands(QueryCommandsContext context) : context_(context) {}
    void begin(VkCommandBuffer, VkQueryPool, uint32_t, VkQueryControlFlags, PFN_vkCmdBeginQuery, PFN_vkCmdEndQuery);
    void end(VkCommandBuffer, VkQueryPool, uint32_t, PFN_vkCmdEndQuery);
    void reset(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
    void begin_indexed(VkCommandBuffer, VkQueryPool, uint32_t, VkQueryControlFlags, uint32_t);
    void end_indexed(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
    void bind_feedback(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*, const VkDeviceSize*, const VkDeviceSize*);
    void begin_feedback(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*, const VkDeviceSize*);
    void end_feedback(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*, const VkDeviceSize*);
    void bind_feedback_address(VkCommandBuffer, uint32_t, uint32_t, const VkBindTransformFeedbackBuffer2InfoEXT*);
    void begin_feedback_address(VkCommandBuffer, uint32_t, uint32_t, const VkBindTransformFeedbackBuffer2InfoEXT*);
    void end_feedback_address(VkCommandBuffer, uint32_t, uint32_t, const VkBindTransformFeedbackBuffer2InfoEXT*);
    void begin_conditional(VkCommandBuffer, const VkConditionalRenderingBeginInfoEXT*);
    void end_conditional(VkCommandBuffer);
private:
    void block(VkCommandBuffer, bool);
    bool begin_feedback_scope(VkCommandBuffer);
    void end_feedback_scope(VkCommandBuffer, bool deferred);
    QueryCommandsContext context_;
};
}
