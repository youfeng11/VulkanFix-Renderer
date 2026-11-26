#include "legacy_synchronization.h"

namespace vkfix::backend {
VkPipelineStageFlags legacy_stage_mask(VkPipelineStageFlags2 flags2) {
    // Bits 0..16 match standard VkPipelineStageFlagBits in Vulkan 1.0:
    // TOP_OF_PIPE (0x1), DRAW_INDIRECT (0x2), VERTEX_INPUT (0x4), VERTEX_SHADER (0x8),
    // TESSELLATION_CONTROL_SHADER (0x10), TESSELLATION_EVALUATION_SHADER (0x20),
    // GEOMETRY_SHADER (0x40), FRAGMENT_SHADER (0x80), EARLY_FRAGMENT_TESTS (0x100),
    // LATE_FRAGMENT_TESTS (0x200), COLOR_ATTACHMENT_OUTPUT (0x400), COMPUTE_SHADER (0x800),
    // TRANSFER / ALL_TRANSFER (0x1000), BOTTOM_OF_PIPE (0x2000), HOST (0x4000),
    // ALL_GRAPHICS (0x8000), ALL_COMMANDS (0x10000)
    VkPipelineStageFlags out = (VkPipelineStageFlags)(flags2 & 0x0001FFFFULL);

    if (flags2 & (VK_PIPELINE_STAGE_2_COPY_BIT |
                  VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                  VK_PIPELINE_STAGE_2_BLIT_BIT |
                  VK_PIPELINE_STAGE_2_CLEAR_BIT |
                  VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                  VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT_KHR)) {
        out |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    if (flags2 & (VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                  VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT)) {
        out |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
    }
    if (flags2 & VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT) {
        out |= (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
                VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT);
    }
    if (flags2 & (VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR |
                  VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR |
                  VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                  VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
                  VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                  VK_PIPELINE_STAGE_2_COPY_BIT)) {
        out |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }

    if (out == 0 && flags2 != 0) {
        out = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }
    return out;
}

static inline VkAccessFlags access_flags2_to_access_flags(VkAccessFlags2 flags2) {
    // Bits 0..16 match standard VkAccessFlagBits in Vulkan 1.0
    VkAccessFlags out = (VkAccessFlags)(flags2 & 0x0001FFFFULL);

    if (flags2 & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT)) {
        out |= VK_ACCESS_SHADER_READ_BIT;
    }
    if (flags2 & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) {
        out |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (flags2 & VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT) {
        out |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    }
    if (flags2 & (VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR |
                  VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR |
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR)) {
        out |= VK_ACCESS_MEMORY_READ_BIT;
    }
    if (flags2 & (VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR |
                  VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR |
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR)) {
        out |= VK_ACCESS_MEMORY_WRITE_BIT;
    }
    if (out == 0 && flags2 != 0) {
        // Fallback for extended 64-bit access flags: check write vs read
        const VkAccessFlags2 write_mask =
            VK_ACCESS_2_SHADER_WRITE_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_2_TRANSFER_WRITE_BIT |
            VK_ACCESS_2_HOST_WRITE_BIT |
            VK_ACCESS_2_MEMORY_WRITE_BIT |
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        out = (flags2 & write_mask) ? VK_ACCESS_MEMORY_WRITE_BIT : VK_ACCESS_MEMORY_READ_BIT;
    }
    return out;
}

static inline VkImageLayout sanitize_barrier_layout(VkImageLayout layout, VkImageAspectFlags aspectMask) {
    // Map synchronization2 generic layouts to standard Vulkan 1.0 layouts
    if (layout == VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL) {
        if (aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
            return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    if (layout == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL) {
        if (aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
            return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        }
        return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    return layout;
}

void lower_dependency(const VkDependencyInfo& dep, VkMemoryBarrier* memory,
                      VkBufferMemoryBarrier* buffers, VkImageMemoryBarrier* images,
                      VkPipelineStageFlags& source_stages, VkPipelineStageFlags& destination_stages) {
    for (uint32_t i = 0; i < dep.memoryBarrierCount; ++i) {
        const auto& b = dep.pMemoryBarriers[i];
        source_stages |= legacy_stage_mask(b.srcStageMask);
        destination_stages |= legacy_stage_mask(b.dstStageMask);

        auto& mb = memory[i];
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.pNext = nullptr;
        mb.srcAccessMask = access_flags2_to_access_flags(b.srcAccessMask);
        mb.dstAccessMask = access_flags2_to_access_flags(b.dstAccessMask);
    }
    for (uint32_t i = 0; i < dep.bufferMemoryBarrierCount; ++i) {
        const auto& b = dep.pBufferMemoryBarriers[i];
        source_stages |= legacy_stage_mask(b.srcStageMask);
        destination_stages |= legacy_stage_mask(b.dstStageMask);

        auto& bb = buffers[i];
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.pNext = nullptr;
        bb.srcAccessMask = access_flags2_to_access_flags(b.srcAccessMask);
        bb.dstAccessMask = access_flags2_to_access_flags(b.dstAccessMask);
        bb.srcQueueFamilyIndex = b.srcQueueFamilyIndex;
        bb.dstQueueFamilyIndex = b.dstQueueFamilyIndex;
        bb.buffer = b.buffer;
        bb.offset = b.offset;
        bb.size = b.size;
    }
    for (uint32_t i = 0; i < dep.imageMemoryBarrierCount; ++i) {
        const auto& b = dep.pImageMemoryBarriers[i];
        source_stages |= legacy_stage_mask(b.srcStageMask);
        destination_stages |= legacy_stage_mask(b.dstStageMask);

        auto& ib = images[i];
        ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        ib.pNext = nullptr;
        ib.srcAccessMask = access_flags2_to_access_flags(b.srcAccessMask);
        ib.dstAccessMask = access_flags2_to_access_flags(b.dstAccessMask);
        ib.oldLayout = sanitize_barrier_layout(b.oldLayout, b.subresourceRange.aspectMask);
        ib.newLayout = sanitize_barrier_layout(b.newLayout, b.subresourceRange.aspectMask);
        ib.srcQueueFamilyIndex = b.srcQueueFamilyIndex;
        ib.dstQueueFamilyIndex = b.dstQueueFamilyIndex;
        ib.image = b.image;
        ib.subresourceRange = b.subresourceRange;
    }
}
}
