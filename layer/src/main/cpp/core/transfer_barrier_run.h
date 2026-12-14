#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <new>
#include <vector>
#include <vulkan/vulkan.h>

namespace vkfix {

// Only used when every command that can execute on this device is tracked.
// The initial full dependency covers work recorded before the transfer run.
// Split or retain dependencies for overlapping copies and join device
// visibility at the end of the run.
class TransferBarrierRun {
public:
    void transfer(VkCommandBuffer cmd) {
        finish_clears(cmd);
        flush_copies(cmd);
        copy_predecessor_ = false;
        if (phase_ == Phase::Covered) phase_ = Phase::Transfer;
    }

    void finish(VkCommandBuffer cmd) {
        // The full device dependency also covers deferred transfer separators.
        finish_clears(cmd, !pending_);
        flush_copies(cmd, !pending_);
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
        copy_predecessor_ = false;
        copies_.clear();
        copy_separator_ = nullptr;
        copy_visibility_ = nullptr;
        clear_barrier_ = {};
        clear_writes_.clear();
        clear_separator_ = clear_visibility_ = false;
    }

    bool can_batch_copy() const { return copy_predecessor_ || copy_separator_; }

    struct BufferBinding {
        uint64_t allocation{};
        VkDeviceSize offset{};
    };

    struct MemoryRange {
        uint64_t allocation{};
        VkDeviceSize begin{}, end{};
    };

    static MemoryRange range(BufferBinding binding, VkDeviceSize offset, VkDeviceSize size) {
        constexpr auto limit = std::numeric_limits<VkDeviceSize>::max();
        if (!binding.allocation || !size || offset > limit - binding.offset) return {};
        const auto begin = binding.offset + offset;
        if (size > limit - begin) return {};
        return {binding.allocation, begin, begin + size};
    }

    bool can_batch_clear() const { return clear_barrier_.record != nullptr; }

    void clear(VkCommandBuffer cmd, MemoryRange write) {
        flush_copies(cmd);
        copy_predecessor_ = false;
        if (phase_ == Phase::Covered) phase_ = Phase::Transfer;
        if (can_batch_clear() && write.allocation && (clear_writes_.empty() || clear_separator_) &&
            clear_writes_.size() < max_copies && std::none_of(clear_writes_.begin(), clear_writes_.end(),
                [&](MemoryRange earlier) { return overlaps(earlier, write); })) {
            try {
                clear_writes_.push_back(write);
                clear_visibility_ |= clear_separator_;
                clear_separator_ = false;
                return;
            } catch (const std::bad_alloc&) {}
        }
        finish_clears(cmd);
    }

    bool copy(VkCommandBuffer cmd, PFN_vkCmdCopyBuffer record, VkBuffer src, VkBuffer dst,
              uint32_t count, const VkBufferCopy* regions, BufferBinding source, BufferBinding destination) {
        finish_clears(cmd);
        Copy pending{};
        if (can_batch_copy() && record && count == 1 && regions && regions->size) {
            pending = {src, dst, *regions,
                range(source, regions->srcOffset, regions->size),
                range(destination, regions->dstOffset, regions->size)};
        }
        const bool eligible = pending.read.allocation && pending.write.allocation &&
            !overlaps(pending.read, pending.write);
        if (phase_ == Phase::Covered) phase_ = Phase::Transfer;
        copy_predecessor_ = false;
        if (eligible && copy_separator_ && record == copy_ && copies_.size() < max_copies &&
            std::none_of(copies_.begin(), copies_.end(), [&](const Copy& earlier) {
                return overlaps(earlier.write, pending.read) || overlaps(earlier.read, pending.write) ||
                    overlaps(earlier.write, pending.write);
            })) {
            try {
                copies_.push_back(pending);
                copy_visibility_ = copy_separator_;
                copy_separator_ = nullptr;
                return true;
            } catch (const std::bad_alloc&) {}
        }
        flush_copies(cmd);
        if (!eligible) return false;
        try {
            copies_.push_back(pending);
        } catch (const std::bad_alloc&) {
            return false;
        }
        copy_ = record;
        return true;
    }

    enum class BarrierResult { Record, Narrowed, Deferred };
    BarrierResult apply(VkCommandBuffer cmd, PFN_vkCmdPipelineBarrier record,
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
            return BarrierResult::Record;
        }
        const bool full = src == device_stage && dst == device_stage &&
            memory->srcAccessMask == device_memory && memory->dstAccessMask == device_memory;
        // The first retained full dependency covers every earlier transfer.
        // Each following full dependency is narrowed by the original transfer
        // optimizer. Hold one separator until the next copy proves it can join.
        if (full && !copies_.empty() && !copy_separator_) {
            pending_ = copy_separator_ = record;
            return BarrierResult::Deferred;
        }
        flush_copies(cmd);
        copy_predecessor_ = full;
        auto result = BarrierResult::Record;
        if (phase_ != Phase::Transfer) {
            if (full) phase_ = Phase::Covered;
        } else if (src != transfer_stage) {
            scratch = *memory;
            scratch.srcAccessMask &= transfer_memory;
            memory = &scratch;
            src = transfer_stage;
            if (full) {
                dst = transfer_stage;
                pending_ = record;
            }
            result = BarrierResult::Narrowed;
        }

        // Keep the first dependency ahead of the clears. Every matching separator
        // can then wait until the next clear proves it targets different memory.
        constexpr VkAccessFlags writes = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const bool covers_clear_writes = (memory->srcAccessMask & writes) && (memory->dstAccessMask & writes);
        const bool clear_gate = covers_clear_writes && dst == transfer_stage &&
            memory->dstAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT;
        const ClearBarrier barrier{record, src, memory->srcAccessMask};
        if (clear_gate && !clear_writes_.empty() && !clear_separator_ && barrier == clear_barrier_) {
            clear_separator_ = true;
            return BarrierResult::Deferred;
        }
        // The accepted stage masks include transfer on both sides. A following
        // barrier that covers transfer writes can also close the clear run.
        finish_clears(cmd, !covers_clear_writes);
        if (clear_gate) clear_barrier_ = barrier;
        return result;
    }

private:
    struct Copy {
        VkBuffer src{}, dst{};
        VkBufferCopy region{};
        MemoryRange read, write;
    };
    struct ClearBarrier {
        PFN_vkCmdPipelineBarrier record{};
        VkPipelineStageFlags src{};
        VkAccessFlags access{};
        bool operator==(const ClearBarrier& other) const {
            return record == other.record && src == other.src && access == other.access;
        }
    };
    static constexpr size_t max_copies = 16;

    static bool overlaps(MemoryRange a, MemoryRange b) {
        return a.allocation == b.allocation && a.begin < b.end && b.begin < a.end;
    }

    void finish_clears(VkCommandBuffer cmd, bool keep_transfer_dependency = true) {
        if (keep_transfer_dependency && (clear_separator_ || clear_visibility_)) {
            // The first barrier already covers work before the run. Only the
            // intervening clears can supply new writes for later transfer work.
            const VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
            clear_barrier_.record(cmd, transfer_stage, transfer_stage, 0, 1, &memory, 0, nullptr, 0, nullptr);
        }
        clear_barrier_ = {};
        clear_writes_.clear();
        clear_separator_ = clear_visibility_ = false;
    }

    void flush_copies(VkCommandBuffer cmd, bool keep_transfer_dependency = true) {
        if (copies_.empty()) return;
        // Disjoint commands need no separator even when their buffers differ.
        // Only adjacent regions with the same endpoints share a driver call.
        std::array<VkBufferCopy, max_copies> regions;
        for (size_t begin = 0; begin < copies_.size();) {
            const auto& first = copies_[begin];
            uint32_t count = 0;
            size_t end = begin;
            do {
                regions[count++] = copies_[end++].region;
            } while (end < copies_.size() && copies_[end].src == first.src && copies_[end].dst == first.dst);
            copy_(cmd, first.src, first.dst, count, regions.data());
            begin = end;
        }
        const auto separator = copy_separator_ ? copy_separator_ : copy_visibility_;
        if (keep_transfer_dependency && separator) {
            const VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, device_memory, device_memory};
            separator(cmd, transfer_stage, transfer_stage, 0, 1, &memory, 0, nullptr, 0, nullptr);
        }
        copies_.clear();
        copy_separator_ = nullptr;
        copy_visibility_ = nullptr;
    }

    static constexpr auto transfer_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    static constexpr auto device_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    static constexpr VkAccessFlags device_memory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    static constexpr VkAccessFlags transfer_memory = device_memory |
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    enum class Phase { Idle, Covered, Transfer };

    Phase phase_ = Phase::Idle;
    PFN_vkCmdPipelineBarrier pending_ = nullptr;
    bool copy_predecessor_ = false;
    PFN_vkCmdCopyBuffer copy_ = nullptr;
    std::vector<Copy> copies_;
    PFN_vkCmdPipelineBarrier copy_separator_ = nullptr;
    PFN_vkCmdPipelineBarrier copy_visibility_ = nullptr;
    ClearBarrier clear_barrier_;
    std::vector<MemoryRange> clear_writes_;
    bool clear_separator_ = false;
    bool clear_visibility_ = false;
};

} // namespace vkfix
