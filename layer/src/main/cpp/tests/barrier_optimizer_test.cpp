#include "core/tbdr_barrier_optimizer.h"
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <thread>
static unsigned failures = 0, checks = 0;
static unsigned transfer_closes = 0;
static bool transfer_close_valid = true;
static std::vector<unsigned> copy_stream;
static std::vector<VkDeviceSize> copy_offsets;
static VKAPI_ATTR void VKAPI_CALL batch_copy(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t count, const VkBufferCopy* copies) {
    copy_stream.push_back(count);
    for (uint32_t i = 0; i < count; ++i) copy_offsets.push_back(copies[i].dstOffset);
}
static VKAPI_ATTR void VKAPI_CALL batch_barrier(VkCommandBuffer, VkPipelineStageFlags src,
    VkPipelineStageFlags dst, VkDependencyFlags, uint32_t, const VkMemoryBarrier*,
    uint32_t, const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {
    copy_stream.push_back(src == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT ? 100 :
        dst == VK_PIPELINE_STAGE_TRANSFER_BIT ? 101 : 102);
}
static VKAPI_ATTR void VKAPI_CALL close_transfer(VkCommandBuffer, VkPipelineStageFlags src,
    VkPipelineStageFlags dst, VkDependencyFlags flags, uint32_t memory_count, const VkMemoryBarrier* memory,
    uint32_t buffer_count, const VkBufferMemoryBarrier*, uint32_t image_count, const VkImageMemoryBarrier*) {
    ++transfer_closes;
    constexpr VkAccessFlags access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    transfer_close_valid = transfer_close_valid && src == VK_PIPELINE_STAGE_TRANSFER_BIT &&
        dst == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT && !flags && memory_count == 1 && memory &&
        memory->srcAccessMask == access && memory->dstAccessMask == access && !buffer_count && !image_count;
}
static void check(bool good, const char *name) {
    ++checks;
    printf("%s: %s\n", good ? "PASS" : "FAIL", name);
    if (!good)
        ++failures;
}
int main() {
    setenv("VULKAN_FIX_LOG_PATH", "/dev/null", 1);
    setenv("VULKAN_FIX_OPTIMIZE_BARRIER", "1", 1);
    auto &opt = TBDRBarrierOptimizer::get();
    opt.set_enabled(true);
    auto cmd = (VkCommandBuffer)(uintptr_t)0x100;
    TBDRBarrierOptimizer::ScratchStorage2 storage;
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    memory.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    info.memoryBarrierCount = 1;
    info.pMemoryBarriers = &memory;
    VkDependencyInfo out{};
    auto send = [&] { return opt.optimize_dependency_info(cmd, &info, out, storage); };
    check(send() && out.pMemoryBarriers == &memory &&
              memory.srcStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
              memory.dstStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
          "access masks never narrow ALL_COMMANDS execution scopes");
    check(!send(), "exact adjacent duplicate barriers are eliminated");
    const auto original = memory;
    memory.srcAccessMask = memory.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    check(send(), "a full device memory barrier reaches the driver");
    memory.srcStageMask |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    memory.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    check(!send(), "a preceding full device barrier covers an adjacent copy dependency");
    opt.on_cmd_action(cmd);
    check(send(), "a copy or clear invalidates full device barrier coverage");
    opt.on_cmd_reset(cmd);
    VkMemoryBarrier full{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    full.srcAccessMask = full.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    const VkMemoryBarrier* full_ptr = &full;
    VkPipelineStageFlags all_src = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, all_dst = all_src;
    VkDependencyFlags global = 0;
    uint32_t one = 1, zero = 0;
    const VkBufferMemoryBarrier* no_buffers = nullptr;
    const VkImageMemoryBarrier* no_images = nullptr;
    TBDRBarrierOptimizer::ScratchStorage1 legacy_full;
    auto send_full = [&] { return opt.optimize_pipeline_barrier1(cmd, all_src, all_dst, global,
        one, full_ptr, zero, no_buffers, zero, no_images, legacy_full); };
    check(send_full() && !send(), "legacy full barrier covers an adjacent synchronization2 transfer");
    const auto transfer_dependency = memory;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    memory.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_2_SHADER_READ_BIT;
    check(!send(), "full device barrier also covers the next graphics dependency before any work");
    opt.on_cmd_action(cmd);
    check(send(), "drawing between barriers requires a fresh graphics dependency");
    check(send_full(), "restore full dependency before testing host scope");
    memory = transfer_dependency;
    memory.srcStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
    check(send(), "host operations are outside device-only coverage");
    memory.srcStageMask &= ~VK_PIPELINE_STAGE_2_HOST_BIT;
    info.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    check(send_full() && send(), "region-scoped transfer barriers retain their own dependency");
    info.dependencyFlags = 0;
    memory = original;
    opt.on_cmd_action(cmd);
    check(send(), "an intervening GPU action retains a repeated barrier");
    VkMemoryBarrier2 pair[]{memory, memory};
    info.memoryBarrierCount = 2;
    info.pMemoryBarriers = pair;
    check(send() && !send(), "a variable-size signature replaces the previous single barrier");
    info.memoryBarrierCount = 1;
    info.pMemoryBarriers = &memory;
    check(send() && !send(), "a single barrier replaces the variable-size signature");
    opt.on_cmd_reset(cmd);
    check(send(), "recording reset discards the previous barrier signature");
    opt.on_cmd_action(cmd); // Keep this thread's tracker reference across a rerecord on another thread.
    bool new_recording_ok = false;
    std::thread rerecord([&] {
        opt.on_cmd_begin(cmd);
        TBDRBarrierOptimizer::ScratchStorage2 scratch;
        VkDependencyInfo forwarded{};
        new_recording_ok = opt.optimize_dependency_info(cmd, &info, forwarded, scratch);
    });
    rerecord.join();
    opt.on_cmd_action(cmd);
    check(new_recording_ok && send() && !send(),
          "cached action after cross-thread rerecord invalidates the new recording's barrier");
    info.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    check(send(), "dependency flags participate in exact equality");
    opt.on_cmd_begin(cmd);
    memory.srcAccessMask = memory.dstAccessMask = 0;
    check(send() && out.memoryBarrierCount == 1 &&
              out.pMemoryBarriers[0].srcStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
          "zero-access same-stage barriers retain execution dependencies");
    VkBufferMemoryBarrier2 buffer{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    buffer.srcStageMask = buffer.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    buffer.srcAccessMask = buffer.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    buffer.srcQueueFamilyIndex = buffer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buffer.buffer = (VkBuffer)0x100001234ULL;
    buffer.size = 256;
    info.memoryBarrierCount = 0;
    info.bufferMemoryBarrierCount = 1;
    info.pBufferMemoryBarriers = &buffer;
    check(send() && out.bufferMemoryBarrierCount == 1 && out.pBufferMemoryBarriers == &buffer,
          "read-only buffer barriers are preserved");
    buffer.buffer = (VkBuffer)0x200001234ULL;
    check(send(), "full 64-bit resource handles participate in equality");
    buffer.offset = 64;
    check(send(), "buffer byte ranges participate in equality");
    buffer.srcQueueFamilyIndex = 0;
    buffer.dstQueueFamilyIndex = 1;
    check(send() && send() && out.pBufferMemoryBarriers[0].dstQueueFamilyIndex == 1,
          "ownership transfers are never stripped or deduplicated");
    VkImageMemoryBarrier2 image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    image.srcStageMask = image.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    image.srcAccessMask = image.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image.image = (VkImage)0x100003456ULL;
    image.oldLayout = image.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    image.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    info.bufferMemoryBarrierCount = 0;
    info.imageMemoryBarrierCount = 1;
    info.pImageMemoryBarriers = &image;
    check(send() && out.imageMemoryBarrierCount == 1 && out.pImageMemoryBarriers == &image,
          "read-only same-layout image barriers are preserved");
    image.subresourceRange.baseMipLevel = 1;
    check(send(), "image subresource ranges participate in equality");
    image.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(send() && send(), "image layout transitions always reach the driver");
    image.oldLayout = image.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    check(send() && send(), "presentation barriers always reach the driver");
    info.imageMemoryBarrierCount = 0;
    info.memoryBarrierCount = 1;
    memory.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    check(send() && out.pMemoryBarriers[0].srcStageMask == memory.srcStageMask,
          "synchronization2 high stage bits are preserved");
    VkBaseInStructure extension{VK_STRUCTURE_TYPE_MAX_ENUM, nullptr};
    memory.pNext = &extension;
    check(send() && send() && out.pMemoryBarriers[0].pNext == &extension,
          "barrier extension chains bypass dedup without mutation");
    memory.pNext = nullptr;
    check(send(), "an opaque barrier invalidates duplicate history");
    info.pNext = &extension;
    check(send() && send() && out.pNext == &extension,
          "dependency extension chains remain untouched");
    info.pNext = nullptr;
    check(send() && !send(), "the command retains a duplicate signature before toggling optimization");
    opt.set_enabled(false);
    check(send(), "disabled optimizer passes original barriers through");
    opt.set_enabled(true);
    check(send() && !send(), "reenabling optimization records a fresh signature without an intervening command");
    TBDRBarrierOptimizer::ScratchStorage1 legacy;
    VkPipelineStageFlags src = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst = src;
    VkDependencyFlags flags = 0;
    uint32_t mc = 0, bc = 0, ic = 0;
    const VkMemoryBarrier *m = nullptr;
    const VkBufferMemoryBarrier *b = nullptr;
    const VkImageMemoryBarrier *i = nullptr;
    auto old = [&] {
        return opt.optimize_pipeline_barrier1(cmd, src, dst, flags, mc, m, bc, b, ic, i, legacy);
    };
    check(old() && src == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT && dst == src,
          "legacy barriers with no memory arrays retain their full execution scope");
    check(!old(), "exact adjacent legacy execution barriers can deduplicate");
    VkMemoryBarrier legacy_memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m = &legacy_memory;
    mc = 1;
    check(old() && mc == 1 && m == &legacy_memory,
          "legacy zero-access memory barriers are retained");
    VkBufferMemoryBarrier legacy_buffer{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    legacy_buffer.srcQueueFamilyIndex = legacy_buffer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    legacy_buffer.srcAccessMask = legacy_buffer.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    legacy_buffer.buffer = (VkBuffer)0x100005678ULL;
    legacy_buffer.size = 128;
    mc = 0;
    bc = 1;
    b = &legacy_buffer;
    check(old() && bc == 1 && b == &legacy_buffer,
          "legacy read-only resource barriers are retained");
    legacy_buffer.buffer = (VkBuffer)0x200005678ULL;
    check(old(), "legacy 64-bit handles do not truncate on 32-bit ABIs");
    legacy_buffer.pNext = &extension;
    check(old() && old(), "legacy extension chains bypass dedup");
    legacy_buffer.pNext = nullptr;
    legacy_buffer.srcQueueFamilyIndex = 2;
    legacy_buffer.dstQueueFamilyIndex = 3;
    check(old() && old(), "legacy ownership transfers always reach the driver");
    std::mutex mutex;
    std::condition_variable cv;
    bool cached = false, retired = false, thread_ok = false;
    std::thread worker([&] {
        opt.on_cmd_action(cmd);
        {
            std::unique_lock<std::mutex> lock(mutex);
            cached = true;
            cv.notify_all();
            cv.wait(lock, [&] { return retired; });
        }
        opt.on_cmd_action(cmd);
        TBDRBarrierOptimizer::ScratchStorage2 s;
        VkDependencyInfo result{};
        thread_ok = opt.optimize_dependency_info(cmd, &info, result, s) &&
                    !opt.optimize_dependency_info(cmd, &info, result, s);
    });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return cached; });
    }
    opt.on_cmd_free(cmd);
    for (uintptr_t n = 0; n < 512; ++n) {
        auto temp = (VkCommandBuffer)(n + 0x1000);
        opt.on_cmd_action(temp);
        opt.on_cmd_free(temp);
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        retired = true;
        cv.notify_all();
    }
    worker.join();
    check(thread_ok, "thread-local trackers survive command retirement and handle reuse");
    auto stats = opt.get_stats();
    check(stats.narrowed_stages == 0 && stats.stripped_image_barriers == 0 &&
              stats.stripped_buffer_barriers == 0,
          "optimizer reports no scope narrowing or resource barrier stripping");
    opt.on_cmd_free(cmd);
    opt.on_cmd_reset(cmd);
    send();
    for (const char* name : {"vkCmdSetViewport", "vkCmdSetScissor", "vkCmdSetLineWidth",
                            "vkCmdSetDepthBias", "vkCmdSetBlendConstants", "vkCmdSetDepthBounds",
                            "vkCmdSetStencilCompareMask", "vkCmdSetStencilWriteMask",
                            "vkCmdSetStencilReference", "vkCmdSetViewportWithCount",
                            "vkCmdSetViewportWithCountEXT", "vkCmdSetScissorWithCount",
                            "vkCmdSetScissorWithCountEXT"})
        opt.on_untracked_command(name);
    check(opt.is_enabled() && !send(),
          "native fixed-function state lookups preserve exact adjacent barrier dedup");
    opt.on_cmd_action(cmd);
    check(send(), "draws after native state changes still require the following barrier");
    opt.on_cmd_free(cmd);
    opt.on_cmd_action(cmd); // Cache the absence of a retained barrier.
    std::thread first_barrier([&] {
        TBDRBarrierOptimizer::ScratchStorage2 scratch;
        VkDependencyInfo forwarded{};
        opt.optimize_dependency_info(cmd, &info, forwarded, scratch);
    });
    first_barrier.join();
    opt.on_cmd_action(cmd);
    check(send() && !send(),
          "an action sees a first barrier retained by another thread after a cached miss");
    opt.on_cmd_free(cmd);
    const auto batching_device = (VkDevice)(uintptr_t)0x200;
    opt.enable_transfer_batching(batching_device, 16);
    const auto global_dependency = [&] {
        VkPipelineStageFlags src = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst = src;
        VkDependencyFlags flags = 0;
        uint32_t count = 1, buffers = 0, images = 0;
        const VkBufferMemoryBarrier* buffer_data = nullptr;
        const VkImageMemoryBarrier* image_data = nullptr;
        VkMemoryBarrier full{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        full.srcAccessMask = full.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        const VkMemoryBarrier* memory_data = &full;
        VkMemoryBarrier scratch{};
        TBDRBarrierOptimizer::ScratchStorage1 scratch1;
        if (!opt.optimize_pipeline_barrier1(cmd, src, dst, flags, count, memory_data,
                                            buffers, buffer_data, images, image_data, scratch1)) return false;
        opt.transfer_barrier(cmd, close_transfer, src, dst, flags, count, memory_data, buffers, images, scratch);
        return src == VK_PIPELINE_STAGE_TRANSFER_BIT && dst == VK_PIPELINE_STAGE_TRANSFER_BIT;
    };
    opt.on_cmd_begin(cmd, batching_device);
    check(!global_dependency(), "the first full dependency covers work before the transfer run");
    opt.on_cmd_transfer(cmd);
    check(global_dependency(), "a later full dependency orders transfers immediately");
    opt.on_cmd_transfer(cmd);
    check(global_dependency() && transfer_closes == 0, "successive transfer barriers share pending device visibility");
    opt.on_cmd_action(cmd);
    check(transfer_closes == 1 && transfer_close_valid, "the first following action sees one full transfer dependency");

    const auto src_buffer = (VkBuffer)uint64_t(0x501), dst_buffer = (VkBuffer)uint64_t(0x502);
    const auto src_memory = (VkDeviceMemory)uint64_t(0x601), dst_memory = (VkDeviceMemory)uint64_t(0x602);
    VkMemoryAllocateInfo allocated{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    opt.remember_transfer_memory(batching_device, src_memory, &allocated);
    opt.remember_transfer_memory(batching_device, dst_memory, &allocated);
    VkBindBufferMemoryInfo bindings[]{
        {VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, nullptr, src_buffer, src_memory, 0},
        {VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, nullptr, dst_buffer, dst_memory, 0},
    };
    opt.remember_transfer_bindings(batching_device, 2, bindings);
    const auto copy_boundary = [&] {
        VkPipelineStageFlags src = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst = src;
        const VkMemoryBarrier full{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        const VkMemoryBarrier* memory = &full;
        VkMemoryBarrier scratch{};
        if (!opt.transfer_barrier(cmd, batch_barrier, src, dst, 0, 1, memory, 0, 0, scratch))
            batch_barrier(cmd, src, dst, 0, 1, memory, 0, nullptr, 0, nullptr);
    };
    const auto copy_range = [&](VkBuffer source, VkBuffer destination, VkDeviceSize read, VkDeviceSize write) {
        const VkBufferCopy region{read, write, 16};
        if (!opt.copy_buffer(batching_device, cmd, batch_copy, source, destination, 1, &region))
            batch_copy(cmd, source, destination, 1, &region);
    };
    const auto copy_at = [&](VkDeviceSize offset) { copy_range(src_buffer, dst_buffer, 0, offset); };
    opt.on_cmd_begin(cmd, batching_device);
    copy_boundary(); copy_at(0); copy_boundary(); copy_at(16); copy_boundary(); copy_at(32);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 3, 102} &&
          copy_offsets == std::vector<VkDeviceSize>{0, 16, 32},
          "independent copies combine in source order and preserve the dependency to later work");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    copy_boundary(); copy_at(0); copy_boundary(); copy_at(8);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 1, 101, 1, 102}, "overlapping destinations preserve copy ordering");
    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    copy_boundary(); copy_at(0); copy_boundary();
    opt.on_cmd_transfer(cmd);
    check(copy_stream == std::vector<unsigned>{100, 1, 101}, "intervening transfers flush a pending copy and its separator");
    opt.on_cmd_reset(cmd);
    check(copy_stream == std::vector<unsigned>{100, 1, 101}, "reset drops the old recording's deferred visibility");

    copy_stream.clear();
    bindings[1].memory = src_memory;
    bindings[1].memoryOffset = 64;
    opt.remember_transfer_bindings(batching_device, 2, bindings);
    opt.on_cmd_begin(cmd, batching_device);
    copy_boundary(); copy_at(0); copy_boundary(); copy_at(16);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 2, 102}, "copies in one allocation combine when their physical ranges are disjoint");

    const auto alias = (VkBuffer)uint64_t(0x503);
    const VkBindBufferMemoryInfo alias_binding{VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, nullptr, alias, src_memory, 32};
    opt.remember_transfer_bindings(batching_device, 1, &alias_binding);
    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    copy_boundary(); copy_at(0); copy_boundary(); copy_range(src_buffer, alias, 16, 0);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 1, 1, 102},
          "copies to independent ranges of different buffers share the final dependency");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    copy_boundary(); copy_at(0); copy_boundary(); copy_range(src_buffer, alias, 16, 0);
    copy_boundary(); copy_range(alias, dst_buffer, 32, 32);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 1, 1, 101, 1, 102},
          "reading an earlier write through a different buffer restores ordering across the whole batch");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    copy_boundary(); copy_range(alias, dst_buffer, 0, 0);
    copy_boundary(); copy_range(src_buffer, alias, 0, 0);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 1, 101, 1, 102},
          "writing a range still read through an alias preserves the separator");

    const auto first_image = (VkImage)uint64_t(0x701), second_image = (VkImage)uint64_t(0x702);
    const auto third_image = (VkImage)uint64_t(0x703), aliased_image = (VkImage)uint64_t(0x704);
    const auto bind_image = [&](VkImage image, VkDeviceSize offset) {
        const VkBindImageMemoryInfo binding{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, nullptr, image, dst_memory, offset};
        opt.remember_transfer_image(batching_device, binding, 8);
    };
    bind_image(first_image, 0);
    bind_image(second_image, 16);
    bind_image(third_image, 32);
    bind_image(aliased_image, 8); // Disjoint bytes, but the same bufferImageGranularity page.
    const auto clear_boundary = [&](VkAccessFlags dst_access = VK_ACCESS_TRANSFER_WRITE_BIT) {
        VkPipelineStageFlags src = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst = VK_PIPELINE_STAGE_TRANSFER_BIT;
        const VkMemoryBarrier dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, dst_access};
        const VkMemoryBarrier* memory = &dependency;
        VkMemoryBarrier scratch{};
        if (!opt.transfer_barrier(cmd, batch_barrier, src, dst, 0, 1, memory, 0, 0, scratch))
            batch_barrier(cmd, src, dst, 0, 1, memory, 0, nullptr, 0, nullptr);
    };
    const auto clear = [&](VkImage image) {
        opt.clear_color(batching_device, cmd, image);
        copy_stream.push_back(200);
    };
    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    clear_boundary(); clear(first_image); clear_boundary(); clear(second_image); clear_boundary(); clear(third_image);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 200, 200, 200, 101},
          "three independent clears share one transfer-only trailing dependency");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    clear_boundary(); clear(first_image); clear_boundary(); clear(aliased_image);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 200, 101, 200},
          "two clears on a shared granularity page preserve the intervening dependency");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    clear_boundary(); clear(first_image); clear_boundary(); clear(second_image);
    clear_boundary(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 200, 200, 100},
          "a following dependency covering transfer writes doubles as the clear batch close");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    clear_boundary(); clear(first_image); clear_boundary(); clear(VK_NULL_HANDLE);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 200, 101, 200},
          "an untracked image closes the batch before its clear");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    clear_boundary(); clear(first_image); clear_boundary(); clear(second_image);
    clear_boundary(); clear(first_image);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 200, 200, 101, 200},
          "a clear matching an earlier image is ordered after every write in the batch");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    clear_boundary(); clear(first_image); clear_boundary(); clear(second_image);
    clear_boundary(VK_ACCESS_TRANSFER_READ_BIT);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 200, 200, 101, 100},
          "a following read-only barrier preserves the separate transfer-write dependency");

    copy_stream.clear();
    opt.on_cmd_begin(cmd, batching_device);
    clear_boundary(); clear(first_image); clear_boundary(); clear(second_image);
    opt.on_cmd_reset(cmd);
    opt.on_cmd_action(cmd);
    check(copy_stream == std::vector<unsigned>{100, 200, 200},
          "resetting a command buffer drops its deferred clear dependency");

    for (const auto image : {first_image, second_image, third_image, aliased_image})
        opt.forget_transfer_image(batching_device, image);

    opt.forget_transfer_buffer(batching_device, alias);
    opt.forget_transfer_buffer(batching_device, src_buffer);
    opt.forget_transfer_buffer(batching_device, dst_buffer);
    opt.forget_transfer_memory(batching_device, src_memory);
    opt.forget_transfer_memory(batching_device, dst_memory);

    opt.on_cmd_begin(cmd, batching_device);
    global_dependency();
    opt.on_cmd_transfer(cmd);
    global_dependency();
    opt.on_cmd_reset(cmd);
    opt.on_cmd_action(cmd);
    check(transfer_closes == 1, "reset discards the pending dependency from the old recording");
    opt.on_cmd_begin(cmd, batching_device);
    global_dependency();
    opt.on_cmd_transfer(cmd);
    global_dependency();
    opt.on_untracked_command("vkCmdSetEvent");
    opt.on_cmd_action(cmd);
    check(transfer_closes == 2 && transfer_close_valid, "disabling dedup does not lose already recorded visibility");
    opt.on_cmd_free(cmd);
    opt.forget_transfer_device(batching_device);
    opt.set_enabled(true);
    check(!opt.is_enabled() && send() && send(),
          "native commands outside action tracking permanently bypass barrier dedup");
    printf("Barrier optimizer checks: %u failures: %u\n", checks, failures);
    return failures ? 1 : 0;
}
