#include "transfer_commands.h"
#include "core/vertex_store_emulator.h"
#include "state/execution_state.h"
#include "core/multiview_commands.h"
#include "core/multiview_attachments.h"
#include "core/image_type_copy.h"
#include "core/image_slice_copy_repair.h"
#include "core/layout_compat.h"
#include "core/tbdr_barrier_optimizer.h"
#include <algorithm>
#include <new>

namespace vkfix::runtime {
void TransferCommands::copy_buffer(
    VkCommandBuffer commandBuffer,
    VkBuffer srcBuffer,
    VkBuffer dstBuffer,
    uint32_t regionCount,
    const VkBufferCopy* pRegions
) {
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (!TBDRBarrierOptimizer::get().copy_buffer(device, commandBuffer, dt.CmdCopyBuffer,
            srcBuffer, dstBuffer, regionCount, pRegions) && dt.CmdCopyBuffer) {
        dt.CmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions);
    }
}

void TransferCommands::copy_image(
    VkCommandBuffer commandBuffer,
    VkImage srcImage,
    VkImageLayout srcImageLayout,
    VkImage dstImage,
    VkImageLayout dstImageLayout,
    uint32_t regionCount,
    const VkImageCopy* pRegions
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    const auto policy = context_.policy_for_device(context_.owner,device);
    if (policy.legacy_layouts) {
        srcImageLayout = vkfix::attachment_image_layout(device,srcImage,srcImageLayout);
        dstImageLayout = vkfix::attachment_image_layout(device,dstImage,dstImageLayout);
    }
    if (!(policy.native_routes & vkfix::NativeMaintenance1) &&
        vkfix::ImageTypeCopy::get().copy(device,context_.physical_for_device(context_.owner,device),commandBuffer,srcImage,
            LayoutCompat::sanitize(srcImageLayout),dstImage,LayoutCompat::sanitize(dstImageLayout),regionCount,pRegions)) return;
    if (dt.CmdCopyImage) {
        std::vector<VkImageCopy> slices;
        if (pRegions && std::any_of(pRegions, pRegions + regionCount,
                                   [](const VkImageCopy &region) { return region.extent.depth > 1; })) {
            const auto family = context_.execution->command_family(device,commandBuffer);
            if (family) slices = vkfix::ImageSliceCopyRepair::get().split_regions(device, *family, srcImage, dstImage,
                                                                                regionCount, pRegions);
        }
        dt.CmdCopyImage(commandBuffer, srcImage, LayoutCompat::sanitize(srcImageLayout),
                        dstImage, LayoutCompat::sanitize(dstImageLayout),
                        slices.empty() ? regionCount : static_cast<uint32_t>(slices.size()),
                        slices.empty() ? pRegions : slices.data());
    }
}

void TransferCommands::blit_image(
    VkCommandBuffer commandBuffer,
    VkImage srcImage,
    VkImageLayout srcImageLayout,
    VkImage dstImage,
    VkImageLayout dstImageLayout,
    uint32_t regionCount,
    const VkImageBlit* pRegions,
    VkFilter filter
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    const auto policy = context_.policy_for_device(context_.owner,device);
    if (policy.legacy_layouts) {
        srcImageLayout = vkfix::attachment_image_layout(device,srcImage,srcImageLayout);
        dstImageLayout = vkfix::attachment_image_layout(device,dstImage,dstImageLayout);
    }
    if (dt.CmdBlitImage) {
        dt.CmdBlitImage(commandBuffer, srcImage, LayoutCompat::sanitize(srcImageLayout),
                        dstImage, LayoutCompat::sanitize(dstImageLayout), regionCount, pRegions, filter);
    }
}

void TransferCommands::clear_attachments(
    VkCommandBuffer commandBuffer,
    uint32_t attachmentCount,
    const VkClearAttachment* pAttachments,
    uint32_t rectCount,
    const VkClearRect* pRects,
    PFN_vkCmdClearAttachments replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, false, [&] {
        std::vector<VkClearAttachment> attachments; std::vector<VkClearRect> rects;
        if (attachmentCount) attachments.assign(pAttachments, pAttachments + attachmentCount);
        if (rectCount) rects.assign(pRects, pRects + rectCount);
        return [attachments = std::move(attachments), rects = std::move(rects), replay](VkCommandBuffer cmd, uint32_t) {
            replay(cmd, uint32_t(attachments.size()), attachments.data(), uint32_t(rects.size()), rects.data()); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdClearAttachments) {
        dt.CmdClearAttachments(commandBuffer, attachmentCount, pAttachments, rectCount, pRects);
    }
}

void TransferCommands::clear_color(
    VkCommandBuffer commandBuffer,
    VkImage image,
    VkImageLayout imageLayout,
    const VkClearColorValue* pColor,
    uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges
) {
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    TBDRBarrierOptimizer::get().clear_color(device, commandBuffer, dt.CmdClearColorImage ? image : VK_NULL_HANDLE);
    if (dt.CmdClearColorImage) {
        if (imageLayout != VK_IMAGE_LAYOUT_GENERAL && context_.policy_for_device(context_.owner,device).legacy_layouts)
            imageLayout = vkfix::attachment_image_layout(device,image,imageLayout);
        dt.CmdClearColorImage(commandBuffer, image, imageLayout, pColor, rangeCount, pRanges);
    }
}

void TransferCommands::clear_depth_stencil(
    VkCommandBuffer commandBuffer,
    VkImage image,
    VkImageLayout imageLayout,
    const VkClearDepthStencilValue* pDepthStencil,
    uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges
) {
    TBDRBarrierOptimizer::get().on_cmd_transfer(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdClearDepthStencilImage) {
        dt.CmdClearDepthStencilImage(commandBuffer, image, LayoutCompat::sanitize(imageLayout),
                                     pDepthStencil, rangeCount, pRanges);
    }
}

VkImageLayout TransferCommands::buffer_copy_layout(VkDevice device, VkImage image, VkImageLayout layout) const {
    // GENERAL is already valid for both separate depth/stencil and aliased images.
    if (layout == VK_IMAGE_LAYOUT_GENERAL) return layout;
    const auto combined = LayoutCompat::sanitize(layout);
    if (combined != layout && LayoutCompat::get().is_emulated(device)) layout = combined;
    return context_.policy_for_device(context_.owner,device).legacy_layouts
        ? vkfix::attachment_image_layout(device,image,layout) : layout;
}

void TransferCommands::buffer_to_image(
    VkCommandBuffer commandBuffer,
    VkBuffer srcBuffer,
    VkImage dstImage,
    VkImageLayout dstImageLayout,
    uint32_t regionCount,
    const VkBufferImageCopy* pRegions
) {
    TBDRBarrierOptimizer::get().on_cmd_transfer(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdCopyBufferToImage) {
        dt.CmdCopyBufferToImage(commandBuffer, srcBuffer, dstImage,
                                buffer_copy_layout(device,dstImage,dstImageLayout), regionCount, pRegions);
    }
}

void TransferCommands::image_to_buffer(
    VkCommandBuffer commandBuffer,
    VkImage srcImage,
    VkImageLayout srcImageLayout,
    VkBuffer dstBuffer,
    uint32_t regionCount,
    const VkBufferImageCopy* pRegions
) {
    TBDRBarrierOptimizer::get().on_cmd_transfer(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdCopyImageToBuffer) {
        dt.CmdCopyImageToBuffer(commandBuffer, srcImage,
                                buffer_copy_layout(device,srcImage,srcImageLayout), dstBuffer, regionCount, pRegions);
    }
}

void TransferCommands::fill_buffer(
    VkCommandBuffer commandBuffer,
    VkBuffer dstBuffer,
    VkDeviceSize dstOffset,
    VkDeviceSize size,
    uint32_t data
) {
    TBDRBarrierOptimizer::get().on_cmd_transfer(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    PFN_vkCmdFillBuffer real_fn = backend.native->CmdFillBuffer ? backend.native->CmdFillBuffer : context_.proc<PFN_vkCmdFillBuffer>(device,"vkCmdFillBuffer");
    if (real_fn) {
        real_fn(commandBuffer, dstBuffer, dstOffset, size, data);
    }
}

void TransferCommands::update_buffer(
    VkCommandBuffer commandBuffer,
    VkBuffer dstBuffer,
    VkDeviceSize dstOffset,
    VkDeviceSize dataSize,
    const void* pData
) {
    TBDRBarrierOptimizer::get().on_cmd_transfer(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    PFN_vkCmdUpdateBuffer real_fn = backend.native->CmdUpdateBuffer ? backend.native->CmdUpdateBuffer : context_.proc<PFN_vkCmdUpdateBuffer>(device,"vkCmdUpdateBuffer");
    if (real_fn) {
        real_fn(commandBuffer, dstBuffer, dstOffset, dataSize, pData);
    }
}

void TransferCommands::resolve_image(
    VkCommandBuffer commandBuffer,
    VkImage srcImage,
    VkImageLayout srcImageLayout,
    VkImage dstImage,
    VkImageLayout dstImageLayout,
    uint32_t regionCount,
    const VkImageResolve* pRegions
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    PFN_vkCmdResolveImage real_fn = backend.native->CmdResolveImage ? backend.native->CmdResolveImage : context_.proc<PFN_vkCmdResolveImage>(device,"vkCmdResolveImage");
    if (real_fn) {
        const bool emulated = LayoutCompat::get().is_emulated(device);
        if (context_.policy_for_device(context_.owner,device).legacy_layouts) {
            srcImageLayout = vkfix::attachment_image_layout(device,srcImage,srcImageLayout);
            dstImageLayout = vkfix::attachment_image_layout(device,dstImage,dstImageLayout);
        }
        real_fn(commandBuffer, srcImage,
                emulated ? LayoutCompat::sanitize(srcImageLayout) : srcImageLayout,
                dstImage,
                emulated ? LayoutCompat::sanitize(dstImageLayout) : dstImageLayout,
                regionCount, pRegions);
    }
}

void TransferCommands::copy_query_results(
    VkCommandBuffer commandBuffer,
    VkQueryPool queryPool,
    uint32_t firstQuery,
    uint32_t queryCount,
    VkBuffer dstBuffer,
    VkDeviceSize dstOffset,
    VkDeviceSize stride,
    VkQueryResultFlags flags
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (VertexStoreEmulator::get().copy_segmented_occlusion(commandBuffer, queryPool, firstQuery, queryCount,
            dstBuffer, dstOffset, stride, flags)) return;
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    PFN_vkCmdCopyQueryPoolResults real_fn = backend.native->CmdCopyQueryPoolResults ? backend.native->CmdCopyQueryPoolResults : context_.proc<PFN_vkCmdCopyQueryPoolResults>(device,"vkCmdCopyQueryPoolResults");
    if (real_fn) {
        real_fn(commandBuffer, queryPool, firstQuery, queryCount,
                dstBuffer, dstOffset, stride, flags);
    }
}
}
