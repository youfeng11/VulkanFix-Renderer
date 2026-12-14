#include "tbdr_barrier_optimizer.h"
#include "vk_common.h"
#include <initializer_list>
#include <new>
#include <type_traits>
namespace {
using Signature = std::vector<uint64_t>;
void append(Signature &s, std::initializer_list<uint64_t> v) {
    s.insert(s.end(), v.begin(), v.end());
}
template <class B> void scope2(Signature &s, const B &b) {
    append(s, {b.srcStageMask, b.srcAccessMask, b.dstStageMask, b.dstAccessMask});
}
template <class B> void buffer_range(Signature &s, const B &b) {
    append(s, {b.srcQueueFamilyIndex, b.dstQueueFamilyIndex, (uint64_t)b.buffer, b.offset, b.size});
}
template <class B> void image_range(Signature &s, const B &b) {
    const auto &r = b.subresourceRange;
    append(s, {b.srcQueueFamilyIndex, b.dstQueueFamilyIndex, (uint64_t)b.image,
               uint64_t(b.oldLayout), uint64_t(b.newLayout), r.aspectMask, r.baseMipLevel,
               r.levelCount, r.baseArrayLayer, r.layerCount});
}
template <class B> bool ordinary_image(const B &b) {
    return !b.pNext && b.srcQueueFamilyIndex == b.dstQueueFamilyIndex &&
           b.oldLayout == b.newLayout && b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
           b.oldLayout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR &&
           b.oldLayout != VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR;
}
bool option(const char *v, bool fallback) {
    return v && *v ? !strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "on") : fallback;
}
} // namespace

bool TBDRBarrierOptimizer::state_only_command(const char* name) {
    // Exact names only: vkCmdSetEvent, for example, is synchronization rather
    // than state. These commands affect later draws, whose action hooks close
    // the dedup window; they cannot access resources between two barriers.
    static constexpr const char* commands[] = {
        "vkCmdSetViewport", "vkCmdSetScissor", "vkCmdSetLineWidth", "vkCmdSetDepthBias",
        "vkCmdSetBlendConstants", "vkCmdSetDepthBounds", "vkCmdSetStencilCompareMask",
        "vkCmdSetStencilWriteMask", "vkCmdSetStencilReference", "vkCmdSetViewportWithCount",
        "vkCmdSetViewportWithCountEXT", "vkCmdSetScissorWithCount", "vkCmdSetScissorWithCountEXT",
        "vkCmdSetCullMode", "vkCmdSetCullModeEXT", "vkCmdSetFrontFace", "vkCmdSetFrontFaceEXT",
        "vkCmdSetDepthBiasEnable", "vkCmdSetDepthBiasEnableEXT", "vkCmdSetDepthBoundsTestEnable",
        "vkCmdSetDepthBoundsTestEnableEXT", "vkCmdSetDepthCompareOp", "vkCmdSetDepthCompareOpEXT",
        "vkCmdSetDepthTestEnable", "vkCmdSetDepthTestEnableEXT", "vkCmdSetDepthWriteEnable",
        "vkCmdSetDepthWriteEnableEXT", "vkCmdSetStencilOp", "vkCmdSetStencilOpEXT",
        "vkCmdSetStencilTestEnable", "vkCmdSetStencilTestEnableEXT", "vkCmdSetLineStipple",
        "vkCmdSetLineStippleEXT", "vkCmdSetLineStippleKHR", "vkCmdPushDescriptorSet",
        "vkCmdPushDescriptorSetKHR", "vkCmdPushDescriptorSet2", "vkCmdPushDescriptorSet2KHR",
        "vkCmdPushDescriptorSetWithTemplate", "vkCmdPushDescriptorSetWithTemplateKHR",
        "vkCmdPushDescriptorSetWithTemplate2", "vkCmdPushDescriptorSetWithTemplate2KHR",
        "vkCmdSetRenderingAttachmentLocations", "vkCmdSetRenderingAttachmentLocationsKHR",
        "vkCmdSetRenderingInputAttachmentIndices", "vkCmdSetRenderingInputAttachmentIndicesKHR",
        "vkCmdBeginDebugUtilsLabelEXT", "vkCmdEndDebugUtilsLabelEXT", "vkCmdInsertDebugUtilsLabelEXT"
    };
    if (name)
        for (const auto* command : commands)
            if (!strcmp(name, command)) return true;
    return false;
}
TBDRBarrierOptimizer &TBDRBarrierOptimizer::get() {
    static TBDRBarrierOptimizer value;
    return value;
}
TBDRBarrierOptimizer::TBDRBarrierOptimizer() {
    const char *v = getenv("VULKAN_FIX_OPTIMIZE_BARRIER");
    if (!v || !*v)
        v = getenv("OPTIMIZE_BARRIER");
    if (!v || !*v)
        v = getenv("optimize_barrier");
    m_configuration.store(option(v, true) ? enabled_bit : 0, std::memory_order_relaxed);
    m_dedup_consecutive.store(option(getenv("VULKAN_FIX_BARRIER_DEDUP"), true),
                              std::memory_order_relaxed);
    LOGI("TBDRBarrierOptimizer: %s (adjacent barrier coverage)",
         is_enabled() ? "ENABLED" : "disabled");
}
void TBDRBarrierOptimizer::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(m_tracker_mutex);
    const auto previous = m_configuration.load(std::memory_order_relaxed);
    m_configuration.store(((previous & ~enabled_bit) + 2) | (enabled ? enabled_bit : 0),
                          std::memory_order_relaxed);
}
void TBDRBarrierOptimizer::on_untracked_command(const char *name) {
    if (state_only_command(name)) return;
    if (m_tracking_complete.exchange(false, std::memory_order_relaxed))
        LOGI("TBDRBarrierOptimizer: bypassed after native command lookup %s; action tracking is "
             "incomplete",
             name ? name : "<unknown>");
}
void TBDRBarrierOptimizer::maybe_log_stats() {
    auto total = m_stat_total.load(std::memory_order_relaxed);
    static std::atomic<uint64_t> last{0};
    auto previous = last.load(std::memory_order_relaxed);
    if (total < previous + 1024 ||
        !last.compare_exchange_strong(previous, total, std::memory_order_relaxed))
        return;
    LOGI("TBDR stats: total=%llu eliminated=%llu transfer_scopes=%llu",
         (unsigned long long)total,
         (unsigned long long)m_stat_eliminated.load(std::memory_order_relaxed),
         (unsigned long long)m_stat_narrowed.load(std::memory_order_relaxed));
}
void TBDRBarrierOptimizer::enable_transfer_batching(VkDevice device, VkDeviceSize image_granularity) {
    if (!device || !is_enabled() || !m_dedup_consecutive.load(std::memory_order_relaxed)) return;
    try {
        std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
        auto [entry, inserted] = m_transfer_devices.try_emplace(device);
        if (inserted) {
            entry->second.image_granularity = image_granularity;
            m_transfer_device_count.fetch_add(1, std::memory_order_relaxed);
        }
    } catch (const std::bad_alloc&) {
        // Recording can continue without batching.
    }
}
void TBDRBarrierOptimizer::forget_transfer_device(VkDevice device) {
    if (!has_transfer_devices()) return;
    std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    if (m_transfer_devices.erase(device))
        m_transfer_device_count.fetch_sub(1, std::memory_order_relaxed);
}
bool TBDRBarrierOptimizer::tracks_transfers(VkDevice device) const {
    if (!has_transfer_devices()) return false;
    std::shared_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    return m_transfer_devices.count(device) != 0;
}

void TBDRBarrierOptimizer::remember_transfer_memory(VkDevice device, VkDeviceMemory memory,
    const VkMemoryAllocateInfo* info) {
    if (!has_transfer_devices() || !memory || !info) return;
    // Imports and export-capable allocations can alias storage through distinct
    // handles. Accept only ordinary or dedicated allocations.
    for (auto* node = static_cast<const VkBaseInStructure*>(info->pNext); node; node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) continue;
        if (node->sType != VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO ||
            (reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(node)->flags &
             ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT))
            return;
    }
    std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    const auto owner = m_transfer_devices.find(device);
    if (owner == m_transfer_devices.end()) return;
    auto& tracking = owner->second;
    try {
        tracking.allocations.insert_or_assign(memory, ++tracking.next_allocation);
    } catch (const std::bad_alloc&) {}
}

void TBDRBarrierOptimizer::forget_transfer_memory(VkDevice device, VkDeviceMemory memory) {
    if (!has_transfer_devices()) return;
    std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    const auto owner = m_transfer_devices.find(device);
    if (owner != m_transfer_devices.end()) owner->second.allocations.erase(memory);
}

void TBDRBarrierOptimizer::remember_transfer_bindings(VkDevice device, uint32_t count,
    const VkBindBufferMemoryInfo* infos) {
    if (!has_transfer_devices() || !infos || !count) return;
    std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    const auto owner = m_transfer_devices.find(device);
    if (owner == m_transfer_devices.end()) return;
    auto& tracking = owner->second;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& info = infos[i];
        tracking.buffers.erase(info.buffer);
        if (info.pNext) continue;
        const auto allocation = tracking.allocations.find(info.memory);
        if (allocation == tracking.allocations.end()) continue;
        try {
            tracking.buffers.emplace(info.buffer,
                vkfix::TransferBarrierRun::BufferBinding{allocation->second, info.memoryOffset});
        } catch (const std::bad_alloc&) {}
    }
}

void TBDRBarrierOptimizer::forget_transfer_buffer(VkDevice device, VkBuffer buffer) {
    if (!has_transfer_devices()) return;
    std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    const auto owner = m_transfer_devices.find(device);
    if (owner != m_transfer_devices.end()) owner->second.buffers.erase(buffer);
}

void TBDRBarrierOptimizer::remember_transfer_image(VkDevice device, const VkBindImageMemoryInfo& info,
                                                  VkDeviceSize size) {
    if (info.pNext || !size) return;
    std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    const auto owner = m_transfer_devices.find(device);
    if (owner == m_transfer_devices.end()) return;
    auto& tracking = owner->second;
    const auto allocation = tracking.allocations.find(info.memory);
    const auto granularity = tracking.image_granularity;
    if (allocation == tracking.allocations.end() || !granularity || (granularity & (granularity - 1))) return;
    auto range = vkfix::TransferBarrierRun::range({allocation->second, info.memoryOffset}, 0, size);
    const auto padding = granularity - 1;
    if (!range.allocation || range.end > std::numeric_limits<VkDeviceSize>::max() - padding) return;
    // Mixed linear/optimal images can alias within a granularity page even if
    // their byte ranges are disjoint. Use whole pages for any image pair.
    range.begin &= ~padding;
    range.end = (range.end + padding) & ~padding;
    try {
        tracking.images.insert_or_assign(info.image, range);
    } catch (const std::bad_alloc&) {}
}

void TBDRBarrierOptimizer::forget_transfer_image(VkDevice device, VkImage image) {
    if (!has_transfer_devices()) return;
    std::unique_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    const auto owner = m_transfer_devices.find(device);
    if (owner != m_transfer_devices.end()) owner->second.images.erase(image);
}

TBDRBarrierOptimizer::TransferBindings TBDRBarrierOptimizer::transfer_bindings(
    VkDevice device, VkBuffer src, VkBuffer dst) const {
    std::shared_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
    const auto owner = m_transfer_devices.find(device);
    if (owner == m_transfer_devices.end()) return {};
    const auto& buffers = owner->second.buffers;
    const auto from = buffers.find(src), to = buffers.find(dst);
    if (from == buffers.end() || to == buffers.end()) return {};
    return {from->second, to->second};
}
const std::shared_ptr<TBDRBarrierOptimizer::CmdTracker> &
TBDRBarrierOptimizer::get_or_create_tracker(VkCommandBuffer cmd) {
    auto key = (uint64_t)(uintptr_t)cmd;
    auto it = m_trackers.find(key);
    if (it != m_trackers.end())
        return it->second;
    auto inserted = m_trackers.emplace(key, std::make_shared<CmdTracker>()).first;
    m_creation_epoch.fetch_add(1, std::memory_order_release);
    return inserted->second;
}
void TBDRBarrierOptimizer::invalidate_slow(VkCommandBuffer cmd, TrackerCache &cache, bool transfer) {
    {
        std::lock_guard<std::mutex> lock(m_tracker_mutex);
        const auto it = m_trackers.find((uint64_t)(uintptr_t)cmd);
        cache.cmd = cmd;
        if (it == m_trackers.end()) {
            cache.tracker.reset();
            // A barrier recorded on another thread may create the missing tracker.
            cache.creation_epoch = m_creation_epoch.load(std::memory_order_relaxed);
            return;
        }
        cache.tracker = it->second;
    }
    record_action(cmd, *cache.tracker, transfer);
}
void TBDRBarrierOptimizer::on_cmd_begin(VkCommandBuffer cmd, VkDevice device) {
    const bool batching = tracks_transfers(device);
    std::lock_guard<std::mutex> lock(m_tracker_mutex);
    auto it = m_trackers.find((uint64_t)(uintptr_t)cmd);
    if (it != m_trackers.end()) {
        it->second->hasLastBarrier.store(false, std::memory_order_relaxed);
        it->second->signature.clear();
        it->second->transfers.discard();
        it->second->batch_transfers = batching;
    } else if (batching) {
        try {
            get_or_create_tracker(cmd)->batch_transfers = true;
        } catch (const std::bad_alloc&) {
            // Recording can continue without batching.
        }
    }
}
void TBDRBarrierOptimizer::on_cmd_reset(VkCommandBuffer cmd) {
    on_cmd_begin(cmd);
}
void TBDRBarrierOptimizer::on_cmd_free(VkCommandBuffer cmd) {
    std::lock_guard<std::mutex> lock(m_tracker_mutex);
    auto it = m_trackers.find((uint64_t)(uintptr_t)cmd);
    if (it != m_trackers.end()) {
        it->second->valid.store(false, std::memory_order_relaxed);
        it->second->hasLastBarrier.store(false, std::memory_order_relaxed);
        it->second->transfers.discard();
        // TLS holds ownership until it observes invalidation; raw pointers into
        // a bounded retirement list can become dangling after command churn.
        m_trackers.erase(it);
    }
}

bool TBDRBarrierOptimizer::copy_buffer(VkDevice device, VkCommandBuffer cmd, PFN_vkCmdCopyBuffer record,
    VkBuffer src, VkBuffer dst, uint32_t count, const VkBufferCopy* regions) {
    if (!has_transfer_devices()) {
        on_cmd_transfer(cmd);
        return false;
    }
    auto& cache = local_cache();
    if (cmd && cache.cmd == cmd && cache.tracker && cache.tracker->valid.load(std::memory_order_relaxed) &&
        cache.tracker->batch_transfers && is_enabled()) {
        auto& tracker = *cache.tracker;
        tracker.hasLastBarrier.store(false, std::memory_order_relaxed);
        const auto bindings = tracker.transfers.can_batch_copy() && count == 1 ?
            transfer_bindings(device, src, dst) : TransferBindings{};
        return tracker.transfers.copy(cmd, record, src, dst, count, regions, bindings.first, bindings.second);
    }
    on_cmd_transfer(cmd);
    return false;
}

void TBDRBarrierOptimizer::clear_color(VkDevice device, VkCommandBuffer cmd, VkImage image) {
    if (!has_transfer_devices()) {
        on_cmd_transfer(cmd);
        return;
    }
    auto& cache = local_cache();
    if (!cmd || cache.cmd != cmd || !cache.tracker ||
        !cache.tracker->valid.load(std::memory_order_relaxed) || !cache.tracker->batch_transfers || !is_enabled()) {
        on_cmd_transfer(cmd);
        return;
    }
    auto& tracker = *cache.tracker;
    tracker.hasLastBarrier.store(false, std::memory_order_relaxed);
    vkfix::TransferBarrierRun::MemoryRange range{};
    if (tracker.transfers.can_batch_clear()) {
        std::shared_lock<std::shared_mutex> lock(m_transfer_devices_mutex);
        const auto owner = m_transfer_devices.find(device);
        if (owner != m_transfer_devices.end()) {
            const auto binding = owner->second.images.find(image);
            if (binding != owner->second.images.end()) range = binding->second;
        }
    }
    tracker.transfers.clear(cmd, range);
}

bool TBDRBarrierOptimizer::transfer_barrier(VkCommandBuffer cmd, PFN_vkCmdPipelineBarrier record,
    VkPipelineStageFlags &src, VkPipelineStageFlags &dst, VkDependencyFlags flags,
    uint32_t memory_count, const VkMemoryBarrier *&memory, uint32_t buffer_count,
    uint32_t image_count, VkMemoryBarrier &scratch) {
    if (!has_transfer_devices()) return false;
    if (!is_enabled()) {
        on_cmd_action(cmd); // A pending barrier must still reach the driver.
        return false;
    }
    auto &cache = local_cache();
    if (cache.cmd != cmd || !cache.tracker || !cache.tracker->valid.load(std::memory_order_relaxed)) {
        // A new recording thread cannot reuse another command's window.
        invalidate(cmd);
        return false;
    }
    auto &tracker = *cache.tracker;
    if (!tracker.batch_transfers) return false;
    const auto result = tracker.transfers.apply(cmd, record, src, dst, flags, memory_count,
                                                memory, buffer_count, image_count, scratch);
    if (result != vkfix::TransferBarrierRun::BarrierResult::Record)
        m_stat_narrowed.fetch_add(1, std::memory_order_relaxed);
    return result == vkfix::TransferBarrierRun::BarrierResult::Deferred;
}
TBDRBarrierOptimizer::MemoryScope TBDRBarrierOptimizer::memory_scope(
    VkPipelineStageFlags2 src, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst,
    VkAccessFlags2 dst_access) {
    constexpr auto all_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    if (src == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT && dst == src &&
        src_access == all_access && dst_access == all_access)
        return MemoryScope::FullDevice;
    constexpr auto transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
        VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT;
    constexpr auto producers = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | transfer;
    constexpr auto device_writes = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    constexpr auto transfer_access = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    constexpr auto graphics = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    constexpr auto graphics_access = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
        VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if (src && !(src & ~producers) && !(src_access & ~device_writes) && dst &&
        ((!(dst & ~transfer) && !(dst_access & ~transfer_access)) ||
         (!(dst & ~graphics) && !(dst_access & ~graphics_access))))
        return MemoryScope::CoveredDeviceCommands;
    return MemoryScope::Other;
}
template <class T>
bool TBDRBarrierOptimizer::retain_barrier(VkCommandBuffer cmd, T &signature, MemoryScope scope) {
    auto &cache = local_cache();
    if (cache.cmd != cmd || !cache.tracker || !cache.tracker->valid.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lock(m_tracker_mutex);
        cache.tracker = get_or_create_tracker(cmd);
        cache.cmd = cmd;
    }
    auto &t = *cache.tracker;
    // Recording and resetting the same command buffer are externally synchronized.
    // The map lock is only needed to resolve its tracker on a cache miss.
    const auto configuration = m_configuration.load(std::memory_order_relaxed);
    if (!(configuration & enabled_bit) || !m_tracking_complete.load(std::memory_order_relaxed)) {
        record_action(cmd, t, false);
        return true;
    }
    if (t.hasLastBarrier.load(std::memory_order_relaxed) && t.barrier_configuration == configuration) {
        const bool identical = [&] {
            if constexpr (std::is_same_v<T, MemorySignature>)
                return t.memory_signature == signature;
            else
                return !t.memory_signature.front() && t.signature == signature;
        }();
        if (identical || (t.full_device_memory && scope == MemoryScope::CoveredDeviceCommands)) {
            m_stat_eliminated.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    if constexpr (std::is_same_v<T, MemorySignature>) {
        t.memory_signature = signature;
    } else {
        t.memory_signature.front() = 0;
        t.signature.swap(signature);
    }
    t.full_device_memory = scope == MemoryScope::FullDevice;
    t.barrier_configuration = configuration;
    t.hasLastBarrier.store(true, std::memory_order_relaxed);
    return true;
}
bool TBDRBarrierOptimizer::optimize_dependency_info(VkCommandBuffer cmd,
                                                    const VkDependencyInfo *src,
                                                    VkDependencyInfo &out,
                                                    ScratchStorage2 &storage) {
    if (!src)
        return false;
    out = *src; // Preserve the original arrays, execution scopes and extension chains.
    if (!is_enabled())
        return true;
    m_stat_total.fetch_add(1, std::memory_order_relaxed);
    auto pass = [&] {
        invalidate(cmd);
        return true;
    };
    if (!m_dedup_consecutive.load(std::memory_order_relaxed) || src->pNext ||
        (src->memoryBarrierCount && !src->pMemoryBarriers) ||
        (src->bufferMemoryBarrierCount && !src->pBufferMemoryBarriers) ||
        (src->imageMemoryBarrierCount && !src->pImageMemoryBarriers))
        return pass();
    if (src->memoryBarrierCount == 1 && !src->bufferMemoryBarrierCount && !src->imageMemoryBarrierCount) {
        const auto& b = src->pMemoryBarriers[0];
        if (b.pNext) return pass();
        // A nonzero tag distinguishes both API forms from variable-size signatures.
        MemorySignature signature{(uint64_t{2} << 32) | src->dependencyFlags,
            b.srcStageMask, b.srcAccessMask, b.dstStageMask, b.dstAccessMask};
        const auto scope = src->dependencyFlags ? MemoryScope::Other :
            memory_scope(b.srcStageMask, b.srcAccessMask, b.dstStageMask, b.dstAccessMask);
        try { return retain_barrier(cmd, signature, scope); }
        catch (const std::bad_alloc &) { return pass(); }
    }
    try {
        auto &s = storage.signature;
        s.clear();
        append(s, {2, src->dependencyFlags, src->memoryBarrierCount, src->bufferMemoryBarrierCount,
                   src->imageMemoryBarrierCount});
        for (uint32_t i = 0; i < src->memoryBarrierCount; ++i) {
            auto &b = src->pMemoryBarriers[i];
            if (b.pNext)
                return pass();
            scope2(s, b);
        }
        for (uint32_t i = 0; i < src->bufferMemoryBarrierCount; ++i) {
            auto &b = src->pBufferMemoryBarriers[i];
            if (b.pNext || b.srcQueueFamilyIndex != b.dstQueueFamilyIndex)
                return pass();
            scope2(s, b);
            buffer_range(s, b);
        }
        for (uint32_t i = 0; i < src->imageMemoryBarrierCount; ++i) {
            auto &b = src->pImageMemoryBarriers[i];
            if (!ordinary_image(b))
                return pass();
            scope2(s, b);
            image_range(s, b);
        }
        return retain_barrier(cmd, s, MemoryScope::Other);
    } catch (const std::bad_alloc &) {
        return pass();
    }
}
bool TBDRBarrierOptimizer::optimize_pipeline_barrier1(
    VkCommandBuffer cmd, VkPipelineStageFlags &src, VkPipelineStageFlags &dst,
    VkDependencyFlags &flags, uint32_t &mc, const VkMemoryBarrier *&memory, uint32_t &bc,
    const VkBufferMemoryBarrier *&buffers, uint32_t &ic, const VkImageMemoryBarrier *&images,
    ScratchStorage1 &storage) {
    if (!is_enabled())
        return true;
    m_stat_total.fetch_add(1, std::memory_order_relaxed);
    auto pass = [&] {
        invalidate(cmd);
        return true;
    };
    if (!m_dedup_consecutive.load(std::memory_order_relaxed) || (mc && !memory) ||
        (bc && !buffers) || (ic && !images))
        return pass();
    if (mc == 1 && !bc && !ic) {
        const auto& b = memory[0];
        if (b.pNext) return pass();
        MemorySignature signature{(uint64_t{1} << 32) | flags, src, b.srcAccessMask, dst, b.dstAccessMask};
        const auto scope = flags ? MemoryScope::Other : memory_scope(src, b.srcAccessMask, dst, b.dstAccessMask);
        try { return retain_barrier(cmd, signature, scope); }
        catch (const std::bad_alloc &) { return pass(); }
    }
    try {
        auto &s = storage.signature;
        s.clear();
        // Legacy barriers with no memory arrays still define execution dependencies.
        append(s, {1, src, dst, flags, mc, bc, ic});
        for (uint32_t i = 0; i < mc; ++i) {
            if (memory[i].pNext)
                return pass();
            append(s, {memory[i].srcAccessMask, memory[i].dstAccessMask});
        }
        for (uint32_t i = 0; i < bc; ++i) {
            auto &b = buffers[i];
            if (b.pNext || b.srcQueueFamilyIndex != b.dstQueueFamilyIndex)
                return pass();
            append(s, {b.srcAccessMask, b.dstAccessMask});
            buffer_range(s, b);
        }
        for (uint32_t i = 0; i < ic; ++i) {
            auto &b = images[i];
            if (!ordinary_image(b))
                return pass();
            append(s, {b.srcAccessMask, b.dstAccessMask});
            image_range(s, b);
        }
        return retain_barrier(cmd, s, MemoryScope::Other);
    } catch (const std::bad_alloc &) {
        return pass();
    }
}
TBDRBarrierOptimizer::Stats TBDRBarrierOptimizer::get_stats() const {
    return {m_stat_total.load(std::memory_order_relaxed),
            m_stat_eliminated.load(std::memory_order_relaxed),
            m_stat_narrowed.load(std::memory_order_relaxed), 0, 0};
}
