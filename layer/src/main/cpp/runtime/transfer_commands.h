#pragma once
#include "image_command_context.h"
namespace vkfix::runtime {
class TransferCommands {
public:
    explicit TransferCommands(ImageCommandContext context) : context_(context) {}
    void copy_buffer(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
    void copy_image(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageCopy*);
    void blit_image(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit*, VkFilter);
    void clear_attachments(VkCommandBuffer, uint32_t, const VkClearAttachment*, uint32_t, const VkClearRect*, PFN_vkCmdClearAttachments replay);
    void clear_color(VkCommandBuffer, VkImage, VkImageLayout, const VkClearColorValue*, uint32_t, const VkImageSubresourceRange*);
    void clear_depth_stencil(VkCommandBuffer, VkImage, VkImageLayout, const VkClearDepthStencilValue*, uint32_t, const VkImageSubresourceRange*);
    void buffer_to_image(VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*);
    void image_to_buffer(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const VkBufferImageCopy*);
    void fill_buffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
    void update_buffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*);
    void resolve_image(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageResolve*);
    void copy_query_results(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t, VkBuffer, VkDeviceSize, VkDeviceSize, VkQueryResultFlags);
private:
    VkImageLayout buffer_copy_layout(VkDevice device, VkImage image, VkImageLayout layout) const;
    ImageCommandContext context_;
};
}
