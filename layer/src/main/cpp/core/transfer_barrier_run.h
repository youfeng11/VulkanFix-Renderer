#pragma once

#include <vulkan/vulkan.h>

namespace vkfix {

// Only used when every command that can execute on this device is tracked.
// The initial full dependency covers work recorded before the transfer run.
// Keep each transfer dependency, and join their device visibility at the end.
class TransferBarrierRun {
public:
    void transfer() {
        if (phase_ == Phase::Covered) phase_ = Phase::Transfer;
    }

    void finish(VkCommandBuffer cmd) {
        if (pending_) {
            VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            memory.srcAccessMask = memory.dstAccessMask = device_memory;
            pending_(cmd, transfer_stage, device_stage, 0, 1, &memory, 0, nullptr, 0, nullptr);
        }
        discard();
    }

    void discard() {
        phase_ = Phase::Idle;
        pending_ = nullptr;
    }

    bool apply(VkCommandBuffer cmd, PFN_vkCmdPipelineBarrier record,
               VkPipelineStageFlags &src, VkPipelineStageFlags &dst,
               VkDependencyFlags flags, uint32_t memory_count, const VkMemoryBarrier *&memory,
               uint32_t buffer_count, uint32_t image_count, VkMemoryBarrier &scratch) {
        constexpr VkPipelineStageFlags supported_source = device_stage | transfer_stage |
            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr VkAccessFlags supported_access = transfer_memory | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        if (!record || flags || memory_count != 1 || !memory || memory->pNext || buffer_count || image_count ||
            !(src & (device_stage | transfer_stage)) || (src & ~supported_source) ||
            (dst != device_stage && dst != transfer_stage) ||
            (memory->srcAccessMask & ~supported_access) || (memory->dstAccessMask & ~transfer_memory)) {
            finish(cmd);
            return false;
        }
        const bool full = src == device_stage && dst == device_stage &&
            memory->srcAccessMask == device_memory && memory->dstAccessMask == device_memory;
        if (phase_ != Phase::Transfer) {
            if (full) phase_ = Phase::Covered;
            return false;
        }

        if (src == transfer_stage) return false;
        scratch = *memory;
        scratch.srcAccessMask &= transfer_memory;
        memory = &scratch;
        src = transfer_stage;
        if (full) {
            dst = transfer_stage;
            pending_ = record;
        }
        return true;
    }

private:
    static constexpr auto transfer_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    static constexpr auto device_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    static constexpr VkAccessFlags device_memory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    static constexpr VkAccessFlags transfer_memory = device_memory |
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    enum class Phase { Idle, Covered, Transfer };

    Phase phase_ = Phase::Idle;
    PFN_vkCmdPipelineBarrier pending_ = nullptr;
};

} // namespace vkfix
