#include "synchronization_commands.h"
#include "core/layer_module.h"
#include "core/multiview_commands.h"
#include "core/multiview_attachments.h"
#include "core/discard_state_repair.h"
#include "core/layout_compat.h"
#include "core/tbdr_barrier_optimizer.h"
#include "core/vertex_store_emulator.h"
#include <algorithm>
#include <new>

namespace vkfix::runtime {
void SynchronizationCommands::set_event2(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    const VkDependencyInfo* pDependencyInfo
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.synchronization_module && context_.synchronization_module->is_enabled()) {
        if (context_.synchronization_module->on_cmd_set_event2(commandBuffer, event, pDependencyInfo)) {
            return;
        }
    }

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    PFN_vkCmdSetEvent2KHR real_fn =
        context_.proc<PFN_vkCmdSetEvent2KHR>(device,"vkCmdSetEvent2KHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCmdSetEvent2KHR>(device,"vkCmdSetEvent2");
    }
    if (real_fn) {
        real_fn(commandBuffer, event, pDependencyInfo);
    }
}

void SynchronizationCommands::reset_event2(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    VkPipelineStageFlags2 stageMask
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.synchronization_module && context_.synchronization_module->is_enabled()) {
        if (context_.synchronization_module->on_cmd_reset_event2(commandBuffer, event, stageMask)) {
            return;
        }
    }

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    PFN_vkCmdResetEvent2KHR real_fn =
        context_.proc<PFN_vkCmdResetEvent2KHR>(device,"vkCmdResetEvent2KHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCmdResetEvent2KHR>(device,"vkCmdResetEvent2");
    }
    if (real_fn) {
        real_fn(commandBuffer, event, stageMask);
    }
}

void SynchronizationCommands::wait_events2(
    VkCommandBuffer commandBuffer,
    uint32_t eventCount,
    const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.synchronization_module && context_.synchronization_module->is_enabled()) {
        if (context_.synchronization_module->on_cmd_wait_events2(commandBuffer, eventCount, pEvents, pDependencyInfos)) {
            return;
        }
    }

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    PFN_vkCmdWaitEvents2KHR real_fn =
        context_.proc<PFN_vkCmdWaitEvents2KHR>(device,"vkCmdWaitEvents2KHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCmdWaitEvents2KHR>(device,"vkCmdWaitEvents2");
    }
    if (real_fn) {
        real_fn(commandBuffer, eventCount, pEvents, pDependencyInfos);
    }
}

void SynchronizationCommands::barrier(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask,
    VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount,
    const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers,
    PFN_vkCmdPipelineBarrier replay
) {
    auto& multiview = vkfix::MultiviewCommands::get();
    if (multiview.has_active_recordings() && multiview.pipeline_barrier(commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
        memoryBarrierCount, pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
        imageMemoryBarrierCount, pImageMemoryBarriers,
        (context_.policy_for_device(context_.owner,context_.device_for_command(context_.owner,commandBuffer)).native_routes & vkfix::NativeDeviceGroup) != 0,
        replay)) return;
    const auto device = context_.device_for_command(context_.owner,commandBuffer);
    const auto policy = context_.policy_for_device(context_.owner,device);
    if (!(policy.native_routes & vkfix::NativeDeviceGroup))
        dependencyFlags &= ~VK_DEPENDENCY_DEVICE_GROUP_BIT;
    if (__builtin_expect(TBDRBarrierOptimizer::get().is_enabled(), 0)) {
        static thread_local TBDRBarrierOptimizer::ScratchStorage1 storage;
        if (!TBDRBarrierOptimizer::get().optimize_pipeline_barrier1(
                commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
                memoryBarrierCount, pMemoryBarriers,
                bufferMemoryBarrierCount, pBufferMemoryBarriers,
                imageMemoryBarrierCount, pImageMemoryBarriers,
                storage)) {
            return; // Dropped by TBDR optimizer!
        }
    }

    const auto& dt = *context_.backend_for_device(context_.owner,device);

    const VkImageMemoryBarrier* image_barriers = pImageMemoryBarriers;
    static thread_local std::vector<VkImageMemoryBarrier> sanitized_barriers;
    static thread_local std::vector<VkMemoryBarrier> alias_memory;
    sanitized_barriers.clear();
    const bool volume_layouts = policy.volume_sync();
    if (volume_layouts) {
        srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | (srcStageMask & VK_PIPELINE_STAGE_HOST_BIT);
        dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | (dstStageMask & VK_PIPELINE_STAGE_HOST_BIT);
    }
    try {
    if ((LayoutCompat::get().any_emulated() || policy.legacy_layouts) && imageMemoryBarrierCount > 0 && pImageMemoryBarriers != nullptr) {
        VkMemoryBarrier alias_dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        const auto status = vkfix::lower_attachment_barriers(device,imageMemoryBarrierCount,pImageMemoryBarriers,
            sanitized_barriers,alias_dependency);
        if (status != VK_SUCCESS) { multiview.record_error(commandBuffer,status); return; }
        if (alias_dependency.srcAccessMask || alias_dependency.dstAccessMask) {
            alias_memory.clear();
            if (memoryBarrierCount) alias_memory.assign(pMemoryBarriers,pMemoryBarriers + memoryBarrierCount);
            alias_memory.push_back(alias_dependency); pMemoryBarriers = alias_memory.data(); memoryBarrierCount = uint32_t(alias_memory.size());
        }
        image_barriers = sanitized_barriers.data();
        imageMemoryBarrierCount = uint32_t(sanitized_barriers.size());
    }
    } catch (const std::bad_alloc&) { multiview.record_error(commandBuffer,VK_ERROR_OUT_OF_HOST_MEMORY); return; }

    if (dt.CmdPipelineBarrier) {
        VkMemoryBarrier transfer_scope{};
        auto& optimizer = TBDRBarrierOptimizer::get();
        if (volume_layouts) {
            if (optimizer.tracks_transfers(device)) optimizer.on_cmd_action(commandBuffer);
        } else {
            optimizer.transfer_barrier(commandBuffer, dt.CmdPipelineBarrier,
                srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount, pMemoryBarriers,
                bufferMemoryBarrierCount, imageMemoryBarrierCount, transfer_scope);
        }
        dt.CmdPipelineBarrier(
            commandBuffer,
            srcStageMask,
            dstStageMask,
            dependencyFlags,
            memoryBarrierCount,
            pMemoryBarriers,
            bufferMemoryBarrierCount,
            pBufferMemoryBarriers,
            imageMemoryBarrierCount,
            image_barriers);
    }
}

void SynchronizationCommands::barrier2(
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo* pDependencyInfo
) {
    const auto attachment_device = context_.device_for_command(context_.owner,commandBuffer);
    const auto policy = context_.policy_for_device(context_.owner,attachment_device);
    if (policy.legacy_layouts &&
        context_.synchronization_module && context_.synchronization_module->is_enabled() && context_.synchronization_module->on_cmd_pipeline_barrier2(commandBuffer,pDependencyInfo)) return;
    if (vkfix::MultiviewCommands::get().unsupported(commandBuffer)) return;
    const VkDependencyInfo* pInfoToUse = pDependencyInfo;
    static thread_local TBDRBarrierOptimizer::ScratchStorage2 storage;
    VkDependencyInfo optInfo{};
    if (__builtin_expect(TBDRBarrierOptimizer::get().is_enabled(), 0)) {
        if (!TBDRBarrierOptimizer::get().optimize_dependency_info(commandBuffer, pDependencyInfo, optInfo, storage)) {
            return; // Dropped by TBDR optimizer!
        }
        pInfoToUse = &optInfo;
    }

    const VkDependencyInfo* info = pInfoToUse;
    VkDependencyInfo sanitized_info{};
    if (LayoutCompat::get().any_emulated() && info != nullptr &&
        info->imageMemoryBarrierCount > 0 && info->pImageMemoryBarriers != nullptr) {
        const auto* images = info->pImageMemoryBarriers;
        for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
            const auto old_layout = LayoutCompat::sanitize(images[i].oldLayout);
            const auto new_layout = LayoutCompat::sanitize(images[i].newLayout);
            if (old_layout == images[i].oldLayout && new_layout == images[i].newLayout)
                continue;
            static thread_local std::vector<VkImageMemoryBarrier2> sanitized_barriers;
            if (info != &sanitized_info) {
                try {
                    sanitized_barriers.assign(images, images + info->imageMemoryBarrierCount);
                } catch (const std::bad_alloc&) {
                    vkfix::MultiviewCommands::get().record_error(commandBuffer, VK_ERROR_OUT_OF_HOST_MEMORY);
                    return;
                }
                sanitized_info = *info;
                sanitized_info.pImageMemoryBarriers = sanitized_barriers.data();
                info = &sanitized_info;
            }
            sanitized_barriers[i].oldLayout = old_layout;
            sanitized_barriers[i].newLayout = new_layout;
        }
    }

    if (context_.synchronization_module && context_.synchronization_module->is_enabled()) {
        if (context_.synchronization_module->on_cmd_pipeline_barrier2(commandBuffer, info)) {
            return;
        }
    }

    const auto device = attachment_device;
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdPipelineBarrier2) {
        auto& optimizer = TBDRBarrierOptimizer::get();
        if (optimizer.tracks_transfers(device)) optimizer.on_cmd_action(commandBuffer);
        dt.CmdPipelineBarrier2(commandBuffer, info);
    }
}

void SynchronizationCommands::timestamp2(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags2 stage,
    VkQueryPool queryPool,
    uint32_t query
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.synchronization_module && context_.synchronization_module->is_enabled()) {
        if (context_.synchronization_module->on_cmd_write_timestamp2(commandBuffer, stage, queryPool, query)) {
            return;
        }
    }

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdWriteTimestamp2) {
        dt.CmdWriteTimestamp2(commandBuffer, stage, queryPool, query);
    } else if (dt.CmdWriteTimestamp) {
        dt.CmdWriteTimestamp(commandBuffer, (VkPipelineStageFlagBits)(stage & 0x0001FFFFULL), queryPool, query);
    }
}

void SynchronizationCommands::execute(
    VkCommandBuffer commandBuffer,
    uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers
) {
    // A software multiview pass replays secondary commands inline. Clear the
    // target recording at the same boundary as a native secondary execution.
    const auto invalidate = [owner = context_.owner, invalidate_secondary_state = context_.invalidate_secondary_state](VkCommandBuffer target, uint32_t) {
        if (invalidate_secondary_state) invalidate_secondary_state(owner, target);
        vkfix::DiscardStateRepair::get().forget_command(target);
        VertexStoreEmulator::get().invalidate_bindings(target);
        return VK_SUCCESS;
    };
    if (vkfix::MultiviewCommands::get().execute(commandBuffer, commandBufferCount, pCommandBuffers, invalidate)) {
        invalidate(commandBuffer, 0);
        return;
    }
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdExecuteCommands) {
        dt.CmdExecuteCommands(commandBuffer, commandBufferCount, pCommandBuffers);
        invalidate(commandBuffer, 0);
    }
}

void SynchronizationCommands::set_event(VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stages) {
    if (vkfix::MultiviewCommands::get().unsupported(commandBuffer)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto device = context_.device_for_command(context_.owner,commandBuffer);
    const auto policy = context_.policy_for_device(context_.owner,device);
    if (policy.volume_sync()) stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const auto real = context_.proc<PFN_vkCmdSetEvent>(device,"vkCmdSetEvent");
    if (real) real(commandBuffer,event,stages);
}

void SynchronizationCommands::reset_event(VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stages) {
    if (vkfix::MultiviewCommands::get().unsupported(commandBuffer)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto device = context_.device_for_command(context_.owner,commandBuffer);
    const auto policy = context_.policy_for_device(context_.owner,device);
    if (policy.volume_sync()) stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const auto real = context_.proc<PFN_vkCmdResetEvent>(device,"vkCmdResetEvent");
    if (real) real(commandBuffer,event,stages);
}

void SynchronizationCommands::wait_events(VkCommandBuffer commandBuffer, uint32_t count, const VkEvent* events,
    VkPipelineStageFlags src, VkPipelineStageFlags dst, uint32_t mc, const VkMemoryBarrier* memory,
    uint32_t bc, const VkBufferMemoryBarrier* buffers, uint32_t ic, const VkImageMemoryBarrier* images) {
    if (vkfix::MultiviewCommands::get().unsupported(commandBuffer)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto device = context_.device_for_command(context_.owner,commandBuffer);
    const auto policy = context_.policy_for_device(context_.owner,device);
    std::vector<VkImageMemoryBarrier> lowered;
    std::vector<VkMemoryBarrier> alias_memory;
    if (policy.legacy_layouts) {
        // Host-set events retain HOST as their source scope. GPU-set events
        // use the strengthened scope recorded by vkCmdSetEvent above.
        if (policy.volume_sync()) {
            src = src == VK_PIPELINE_STAGE_HOST_BIT ? src : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | (src & VK_PIPELINE_STAGE_HOST_BIT);
            dst = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | (dst & VK_PIPELINE_STAGE_HOST_BIT);
        }
        try {
            VkMemoryBarrier alias_dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            const auto status = vkfix::lower_attachment_barriers(device,ic,images,lowered,alias_dependency);
            if (status != VK_SUCCESS) { vkfix::MultiviewCommands::get().record_error(commandBuffer,status); return; }
            if (alias_dependency.srcAccessMask || alias_dependency.dstAccessMask) {
                if (mc) alias_memory.assign(memory,memory + mc);
                alias_memory.push_back(alias_dependency); memory = alias_memory.data(); mc = uint32_t(alias_memory.size());
            }
            images = lowered.data(); ic = uint32_t(lowered.size());
        } catch (const std::bad_alloc&) { vkfix::MultiviewCommands::get().record_error(commandBuffer,VK_ERROR_OUT_OF_HOST_MEMORY); return; }
    }
    const auto real = context_.proc<PFN_vkCmdWaitEvents>(device,"vkCmdWaitEvents");
    if (real) real(commandBuffer,count,events,src,dst,mc,memory,bc,buffers,ic,images);
}

void SynchronizationCommands::timestamp(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, VkQueryPool pool, uint32_t query, PFN_vkCmdWriteTimestamp replay) {
    if (vkfix::MultiviewCommands::get().timestamp(cmd, stage, pool, query, replay)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto real = backend.native->CmdWriteTimestamp ? backend.native->CmdWriteTimestamp : context_.proc<PFN_vkCmdWriteTimestamp>(device,"vkCmdWriteTimestamp");
    if (real) real(cmd, stage, pool, query);
}
void SynchronizationCommands::device_mask(
    VkCommandBuffer commandBuffer,
    uint32_t deviceMask,
    PFN_vkCmdSetDeviceMask replay
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto device = context_.device_for_command(context_.owner,commandBuffer);
    // A singleton mask of one is implicit in native Vulkan1.0. Function
    // pointer presence alone does not mean its core/KHR route was enabled.
    if (!(context_.policy_for_device(context_.owner,device).native_routes & vkfix::NativeDeviceGroup)) return;
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        return [=](VkCommandBuffer cmd, uint32_t) { replay(cmd, deviceMask); return VK_SUCCESS; };
    })) return;
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdSetDeviceMask) {
        dt.CmdSetDeviceMask(commandBuffer, deviceMask);
    }
}
}
