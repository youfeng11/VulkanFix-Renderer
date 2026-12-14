#ifndef TBDR_BARRIER_OPTIMIZER_H
#define TBDR_BARRIER_OPTIMIZER_H

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>
#include "transfer_barrier_run.h"

/**
 * Removes duplicate barriers and adjacent graphics or transfer dependencies covered by
 * a full device memory barrier when no action intervenes.
 * Also groups the device visibility of legacy transfer barriers on devices
 * with complete command tracking.
 */
class TBDRBarrierOptimizer {
    using MemorySignature = std::array<uint64_t, 5>;
  public:
    static TBDRBarrierOptimizer &get();

    struct ScratchStorage2 {
        std::vector<uint64_t> signature;
        std::vector<VkMemoryBarrier2> memoryBarriers;
        std::vector<VkBufferMemoryBarrier2> bufferBarriers;
        std::vector<VkImageMemoryBarrier2> imageBarriers;
    };

    struct ScratchStorage1 {
        std::vector<uint64_t> signature;
        std::vector<VkMemoryBarrier> memoryBarriers;
        std::vector<VkBufferMemoryBarrier> bufferBarriers;
        std::vector<VkImageMemoryBarrier> imageBarriers;
    };

    // Optimize VkDependencyInfo for vkCmdPipelineBarrier2.
    // Returns false when the preceding barrier already provides the dependency.
    // Returns true if the barrier should proceed, populating outOptimized and storage.
    bool optimize_dependency_info(VkCommandBuffer cmd, const VkDependencyInfo *pSrc,
                                  VkDependencyInfo &outOptimized, ScratchStorage2 &storage);

    // Optimize parameters for Vulkan 1.0 vkCmdPipelineBarrier.
    // Returns false if the barrier should be DROPPED entirely.
    bool optimize_pipeline_barrier1(
        VkCommandBuffer cmd, VkPipelineStageFlags &inOutSrcStageMask,
        VkPipelineStageFlags &inOutDstStageMask, VkDependencyFlags &inOutDependencyFlags,
        uint32_t &inOutMemCount, const VkMemoryBarrier *&pInOutMemBarriers, uint32_t &inOutBufCount,
        const VkBufferMemoryBarrier *&pInOutBufBarriers, uint32_t &inOutImgCount,
        const VkImageMemoryBarrier *&pInOutImgBarriers, ScratchStorage1 &storage);

    struct CmdTracker {
        std::vector<uint64_t> signature;
        MemorySignature memory_signature{};
        bool full_device_memory = false;
        uint64_t barrier_configuration = 0;
        std::atomic<bool> hasLastBarrier{false};
        std::atomic<bool> valid{true};
        vkfix::TransferBarrierRun transfers;
        bool batch_transfers = false;
    };

    // High-frequency action notification (called on draw, dispatch, copy, clear, blit)
    // Marks that rendering/state commands occurred on this command buffer since last barrier.
    inline void on_cmd_action(VkCommandBuffer cmd) {
        if (cmd == VK_NULL_HANDLE || (!is_enabled() && !has_transfer_devices()))
            return;
        invalidate(cmd);
    }

    inline void on_cmd_transfer(VkCommandBuffer cmd) {
        if (cmd == VK_NULL_HANDLE || (!is_enabled() && !has_transfer_devices()))
            return;
        invalidate(cmd, true);
    }

    // Command buffer lifecycle hooks
    void on_cmd_begin(VkCommandBuffer cmd, VkDevice device = VK_NULL_HANDLE);
    void on_cmd_reset(VkCommandBuffer cmd);
    void on_cmd_free(VkCommandBuffer cmd);

    // Configuration
    inline bool is_enabled() const {
        return (m_configuration.load(std::memory_order_relaxed) & enabled_bit) &&
               m_tracking_complete.load(std::memory_order_relaxed);
    }
    void set_enabled(bool enabled);
    void on_untracked_command(const char *name);
    static bool state_only_command(const char *name);
    void enable_transfer_batching(VkDevice device, VkDeviceSize image_granularity = 0);
    void forget_transfer_device(VkDevice device);
    bool tracks_transfers(VkDevice device) const;
    void remember_transfer_memory(VkDevice device, VkDeviceMemory memory, const VkMemoryAllocateInfo* info);
    void forget_transfer_memory(VkDevice device, VkDeviceMemory memory);
    void remember_transfer_bindings(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo* infos);
    void forget_transfer_buffer(VkDevice device, VkBuffer buffer);
    void remember_transfer_image(VkDevice device, const VkBindImageMemoryInfo& info, VkDeviceSize size);
    void forget_transfer_image(VkDevice device, VkImage image);
    void clear_color(VkDevice device, VkCommandBuffer cmd, VkImage image);
    bool copy_buffer(VkDevice device, VkCommandBuffer cmd, PFN_vkCmdCopyBuffer record,
        VkBuffer src, VkBuffer dst, uint32_t count, const VkBufferCopy* regions);
    bool transfer_barrier(VkCommandBuffer cmd, PFN_vkCmdPipelineBarrier record,
        VkPipelineStageFlags &src, VkPipelineStageFlags &dst, VkDependencyFlags flags,
        uint32_t memory_count, const VkMemoryBarrier *&memory, uint32_t buffer_count,
        uint32_t image_count, VkMemoryBarrier &scratch);

    // Statistics
    struct Stats {
        uint64_t total_barriers;
        uint64_t eliminated_barriers;
        uint64_t narrowed_stages;
        uint64_t stripped_image_barriers;
        uint64_t stripped_buffer_barriers;
    };
    Stats get_stats() const;

    // Logs cumulative optimization counts every 1024 processed barriers.
    void maybe_log_stats();

  private:
    TBDRBarrierOptimizer();
    ~TBDRBarrierOptimizer() = default;

    struct TrackerCache {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        std::shared_ptr<CmdTracker> tracker;
        uint64_t creation_epoch = 0;
    };
    static TrackerCache &local_cache() {
        thread_local TrackerCache cache;
        return cache;
    }
    const std::shared_ptr<CmdTracker> &get_or_create_tracker(VkCommandBuffer cmd);
    bool has_transfer_devices() const {
        return m_transfer_device_count.load(std::memory_order_relaxed) != 0;
    }
    static void record_action(VkCommandBuffer cmd, CmdTracker &tracker, bool transfer) {
        tracker.hasLastBarrier.store(false, std::memory_order_relaxed);
        if (!tracker.batch_transfers) return;
        if (transfer) tracker.transfers.transfer(cmd);
        else tracker.transfers.finish(cmd);
    }
    void invalidate_slow(VkCommandBuffer cmd, TrackerCache &cache, bool transfer);
    void invalidate(VkCommandBuffer cmd, bool transfer = false) {
        auto &cache = local_cache();
        if (cmd == cache.cmd) {
            if (cache.tracker && cache.tracker->valid.load(std::memory_order_relaxed)) {
                record_action(cmd, *cache.tracker, transfer);
                return;
            }
            if (!cache.tracker && cache.creation_epoch == m_creation_epoch.load(std::memory_order_acquire))
                return;
        }
        invalidate_slow(cmd, cache, transfer);
    }
    enum class MemoryScope { Other, FullDevice, CoveredDeviceCommands };
    struct TransferDevice {
        std::unordered_map<VkDeviceMemory, uint64_t> allocations;
        std::unordered_map<VkBuffer, vkfix::TransferBarrierRun::BufferBinding> buffers;
        std::unordered_map<VkImage, vkfix::TransferBarrierRun::MemoryRange> images;
        VkDeviceSize image_granularity = 0;
        uint64_t next_allocation = 0;
    };
    using TransferBindings = std::pair<vkfix::TransferBarrierRun::BufferBinding, vkfix::TransferBarrierRun::BufferBinding>;
    TransferBindings transfer_bindings(VkDevice device, VkBuffer src, VkBuffer dst) const;
    static MemoryScope memory_scope(VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
                                    VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access);
    template <class Signature> bool retain_barrier(VkCommandBuffer cmd, Signature &signature, MemoryScope scope);

    // The low bit enables optimization. The remaining bits distinguish
    // configurations so a signature recorded before a toggle cannot match.
    static constexpr uint64_t enabled_bit = 1;
    std::atomic<uint64_t> m_configuration{0};
    std::atomic<bool> m_tracking_complete{true};
    std::atomic<bool> m_dedup_consecutive{false};

    mutable std::mutex m_tracker_mutex;
    std::atomic<uint64_t> m_creation_epoch{0};
    std::unordered_map<uint64_t, std::shared_ptr<CmdTracker>> m_trackers;
    mutable std::shared_mutex m_transfer_devices_mutex;
    std::unordered_map<VkDevice, TransferDevice> m_transfer_devices;
    std::atomic<uint32_t> m_transfer_device_count{0};

    std::atomic<uint64_t> m_stat_total{0};
    std::atomic<uint64_t> m_stat_eliminated{0};
    std::atomic<uint64_t> m_stat_narrowed{0};
};

#endif // TBDR_BARRIER_OPTIMIZER_H
