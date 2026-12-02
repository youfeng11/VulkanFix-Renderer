#pragma once
#include "command_context.h"
#include <atomic>
class IVulkanLayerModule;
namespace vkfix::runtime {
struct DrawCommandsContext : CommandContext {
    const std::atomic<uint32_t>* bypass = nullptr;
    IVulkanLayerModule* rendering_module = nullptr;
    IVulkanLayerModule* viewport_module = nullptr;
    IVulkanLayerModule* divisor_module = nullptr;
    IVulkanLayerModule* multi_draw_module = nullptr;
    IVulkanLayerModule* indirect_count_module = nullptr;
    IVulkanLayerModule* dispatch_module = nullptr;
    IVulkanLayerModule* device_group_module = nullptr;
};
class DrawCommands {
public:
    explicit DrawCommands(DrawCommandsContext context) : context_(context) {}
    void draw(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t, PFN_vkCmdDraw replay);
    void draw_indexed(VkCommandBuffer, uint32_t, uint32_t, uint32_t, int32_t, uint32_t, PFN_vkCmdDrawIndexed replay);
    void draw_indirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t, PFN_vkCmdDrawIndirect replay);
    void draw_indexed_indirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t, PFN_vkCmdDrawIndexedIndirect replay);
    void draw_indirect_byte_count(VkCommandBuffer, uint32_t, uint32_t, VkBuffer, VkDeviceSize,
                                  uint32_t, uint32_t, PFN_vkCmdDrawIndirectByteCountEXT replay);
    void draw_indirect_byte_count_address(VkCommandBuffer, uint32_t, uint32_t, const VkBindTransformFeedbackBuffer2InfoEXT*,
                                          uint32_t, uint32_t, PFN_vkCmdDrawIndirectByteCount2EXT replay);
    void draw_indirect_count(VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t,
                             PFN_vkCmdDrawIndirectCount replay = nullptr);
    void draw_indexed_indirect_count(VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t,
                                     PFN_vkCmdDrawIndexedIndirectCount replay = nullptr);
    void dispatch(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    void dispatch_indirect(VkCommandBuffer, VkBuffer, VkDeviceSize);
    void dispatch_base(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    void draw_multi(VkCommandBuffer, uint32_t, const VkMultiDrawInfoEXT*, uint32_t, uint32_t, uint32_t);
    void draw_multi_indexed(VkCommandBuffer, uint32_t, const VkMultiDrawIndexedInfoEXT*, uint32_t, uint32_t, uint32_t, const int32_t*);
    void execute_generated(VkCommandBuffer, VkBool32, const VkGeneratedCommandsInfoEXT*);
    void execute_generated_nv(VkCommandBuffer, VkBool32, const VkGeneratedCommandsInfoNV*);
private:
    DrawCommandsContext context_;
};
}
