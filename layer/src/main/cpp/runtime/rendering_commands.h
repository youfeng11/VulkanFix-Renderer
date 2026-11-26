#pragma once
#include "image_command_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct RenderingCommandsContext : ImageCommandContext {
    IVulkanLayerModule* rendering_module = nullptr;
    IVulkanLayerModule* renderpass2_module = nullptr;
};
class RenderingCommands {
public:
    explicit RenderingCommands(RenderingCommandsContext context) : context_(context) {}
    void begin(VkCommandBuffer, const VkRenderingInfo*);
    void end(VkCommandBuffer);
    void begin_pass(VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents);
    void next_subpass(VkCommandBuffer, VkSubpassContents);
    void end_pass(VkCommandBuffer);
    void begin_pass2(VkCommandBuffer, const VkRenderPassBeginInfo*, const VkSubpassBeginInfo*);
    void next_subpass2(VkCommandBuffer, const VkSubpassBeginInfo*, const VkSubpassEndInfo*);
    void end_pass2(VkCommandBuffer, const VkSubpassEndInfo*);
    void block_split(VkCommandBuffer, bool);
private:
    RenderingCommandsContext context_;
};
}
