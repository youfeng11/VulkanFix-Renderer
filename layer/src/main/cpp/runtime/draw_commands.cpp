#include "draw_commands.h"
#include "core/layer_module.h"
#include "core/discard_state_repair.h"
#include "core/discard_state_repair.h"
#include "core/multiview_commands.h"
#include "core/vertex_store_emulator.h"
#include "core/tbdr_barrier_optimizer.h"

namespace vkfix::runtime {
void DrawCommands::draw(
    VkCommandBuffer commandBuffer,
    uint32_t vertexCount,
    uint32_t instanceCount,
    uint32_t firstVertex,
    uint32_t firstInstance,
    PFN_vkCmdDraw replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, false, [=] {
        return [=](VkCommandBuffer cmd, uint32_t) { replay(cmd, vertexCount, instanceCount, firstVertex, firstInstance); return VK_SUCCESS; };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(commandBuffer,
        uint64_t(vertexCount) * instanceCount);
    if (VertexStoreEmulator::get().draw(commandBuffer, vertexCount, instanceCount, firstVertex, 0, firstInstance, false)) return;

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.viewport_module && context_.viewport_module->is_enabled() &&
        context_.viewport_module
            ->on_cmd_draw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance))
        return;

    if (__builtin_expect(context_.bypass->load(std::memory_order_acquire) & DirectDrawBypass, 1)) {
        const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
        const auto& primary_dt = *backend.native;
        primary_dt.CmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
        return;
    }

    if (context_.divisor_module && context_.divisor_module->is_enabled()) {
        if (context_.divisor_module->on_cmd_draw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance)) {
            return;
        }
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDraw) {
        dt.CmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
    }
}

void DrawCommands::draw_indexed(
    VkCommandBuffer commandBuffer,
    uint32_t indexCount,
    uint32_t instanceCount,
    uint32_t firstIndex,
    int32_t vertexOffset,
    uint32_t firstInstance,
    PFN_vkCmdDrawIndexed replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, false, [=] {
        return [=](VkCommandBuffer cmd, uint32_t) { replay(cmd, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance); return VK_SUCCESS; };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(commandBuffer,
        uint64_t(indexCount) * instanceCount);
    if (VertexStoreEmulator::get().draw(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, true)) return;

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.viewport_module && context_.viewport_module->is_enabled() &&
        context_.viewport_module
            ->on_cmd_draw_indexed(commandBuffer, indexCount, instanceCount, firstIndex,
                                  vertexOffset, firstInstance))
        return;

    if (__builtin_expect(context_.bypass->load(std::memory_order_acquire) & DirectDrawBypass, 1)) {
        const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
        const auto& primary_dt = *backend.native;
        primary_dt.CmdDrawIndexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
        return;
    }

    if (context_.divisor_module && context_.divisor_module->is_enabled()) {
        if (context_.divisor_module->on_cmd_draw_indexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance)) {
            return;
        }
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDrawIndexed) {
        dt.CmdDrawIndexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    }
}

void DrawCommands::draw_indirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    uint32_t drawCount,
    uint32_t stride,
    PFN_vkCmdDrawIndirect replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, false, [=] {
        return [=](VkCommandBuffer cmd, uint32_t) { replay(cmd, buffer, offset, drawCount, stride); return VK_SUCCESS; };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(commandBuffer, 0, drawCount);
    if (VertexStoreEmulator::get().draw_indirect(commandBuffer, buffer, offset, drawCount, stride, false))
        return;

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.viewport_module && context_.viewport_module->is_enabled() &&
        context_.viewport_module
            ->on_cmd_draw_indirect(commandBuffer, buffer, offset, drawCount, stride))
        return;

    if (context_.divisor_module && context_.divisor_module->is_enabled() &&
        context_.divisor_module->has_active_divisor_pipeline(commandBuffer)) {
        static std::atomic<uint64_t> warned{0};
        if (warned.fetch_add(1, std::memory_order_relaxed) == 0) {
            LOGW("VertexAttributeDivisor: indirect draw uses a divisor>1 pipeline; indirect draws are not expanded, instanced attributes may be incorrect");
        }
    }

    if (__builtin_expect((context_.bypass->load(std::memory_order_acquire) & MultiDrawBypass) != 0, 1)) {
        const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
        const auto& primary_dt = *backend.native;
        if (primary_dt.CmdDrawIndirect) {
            primary_dt.CmdDrawIndirect(commandBuffer, buffer, offset, drawCount, stride);
            return;
        }
    }

    if (context_.multi_draw_module && context_.multi_draw_module->is_enabled()) {
        if (context_.multi_draw_module->on_cmd_draw_indirect(commandBuffer, buffer, offset, drawCount, stride)) {
            return;
        }
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDrawIndirect) {
        dt.CmdDrawIndirect(commandBuffer, buffer, offset, drawCount, stride);
    }
}

void DrawCommands::draw_indirect_byte_count(VkCommandBuffer cmd, uint32_t instances, uint32_t first_instance,
                                           VkBuffer counter, VkDeviceSize offset, uint32_t counter_offset, uint32_t stride,
                                           PFN_vkCmdDrawIndirectByteCountEXT replay) {
    if (vkfix::MultiviewCommands::get().capture(cmd, false, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            replay(target, instances, first_instance, counter, offset, counter_offset, stride);
            return VK_SUCCESS;
        };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(cmd, 0, 1);
    if (VertexStoreEmulator::get().draw_indirect_byte_count(cmd, instances, first_instance, counter,
                                                          offset, counter_offset, stride)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto backend = context_.backend_for_command(context_.owner, cmd);
    const auto native = context_.proc<PFN_vkCmdDrawIndirectByteCountEXT>(backend.device, "vkCmdDrawIndirectByteCountEXT");
    if (native) native(cmd, instances, first_instance, counter, offset, counter_offset, stride);
}

void DrawCommands::draw_indirect_byte_count_address(VkCommandBuffer cmd, uint32_t instances, uint32_t first_instance,
    const VkBindTransformFeedbackBuffer2InfoEXT* counter, uint32_t counter_offset, uint32_t stride,
    PFN_vkCmdDrawIndirectByteCount2EXT replay) {
    if (!counter) return;
    if (vkfix::MultiviewCommands::get().capture(cmd, false, [=] {
        return [=, info = *counter](VkCommandBuffer target, uint32_t) {
            replay(target, instances, first_instance, &info, counter_offset, stride);
            return VK_SUCCESS;
        };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(cmd, 0, 1);
    if (VertexStoreEmulator::get().draw_indirect_byte_count(cmd, instances, first_instance, VK_NULL_HANDLE,
                                                          0, counter_offset, stride, &counter->addressRange)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto backend = context_.backend_for_command(context_.owner, cmd);
    const auto native = context_.proc<PFN_vkCmdDrawIndirectByteCount2EXT>(backend.device, "vkCmdDrawIndirectByteCount2EXT");
    if (native) native(cmd, instances, first_instance, counter, counter_offset, stride);
}

void DrawCommands::draw_indexed_indirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    uint32_t drawCount,
    uint32_t stride,
    PFN_vkCmdDrawIndexedIndirect replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, false, [=] {
        return [=](VkCommandBuffer cmd, uint32_t) { replay(cmd, buffer, offset, drawCount, stride); return VK_SUCCESS; };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(commandBuffer, 0, drawCount);
    if (VertexStoreEmulator::get().draw_indirect(commandBuffer, buffer, offset, drawCount, stride, true))
        return;

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.viewport_module && context_.viewport_module->is_enabled() &&
        context_.viewport_module
            ->on_cmd_draw_indexed_indirect(commandBuffer, buffer, offset, drawCount, stride))
        return;

    if (context_.divisor_module && context_.divisor_module->is_enabled() &&
        context_.divisor_module->has_active_divisor_pipeline(commandBuffer)) {
        static std::atomic<uint64_t> warned{0};
        if (warned.fetch_add(1, std::memory_order_relaxed) == 0) {
            LOGW("VertexAttributeDivisor: indirect draw uses a divisor>1 pipeline; indirect draws are not expanded, instanced attributes may be incorrect");
        }
    }

    if (__builtin_expect((context_.bypass->load(std::memory_order_acquire) & MultiDrawBypass) != 0, 1)) {
        const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
        const auto& primary_dt = *backend.native;
        if (primary_dt.CmdDrawIndexedIndirect) {
            primary_dt.CmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride);
            return;
        }
    }

    if (context_.multi_draw_module && context_.multi_draw_module->is_enabled()) {
        if (context_.multi_draw_module->on_cmd_draw_indexed_indirect(commandBuffer, buffer, offset, drawCount, stride)) {
            return;
        }
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDrawIndexedIndirect) {
        dt.CmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride);
    }
}

void DrawCommands::draw_indirect_count(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride,
    PFN_vkCmdDrawIndirectCount replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, false, [=] {
        return [=](VkCommandBuffer cmd, uint32_t) {
            if (!replay) return VK_ERROR_INITIALIZATION_FAILED;
            replay(cmd, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
            return VK_SUCCESS;
        };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(commandBuffer, 0, maxDrawCount);
    if (VertexStoreEmulator::get().draw_indirect(commandBuffer, buffer, offset, maxDrawCount, stride,
                                                 false, countBuffer, countBufferOffset))
        return;

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.viewport_module && context_.viewport_module->is_enabled() &&
        context_.viewport_module
            ->on_cmd_draw_indirect_count(commandBuffer, buffer, offset, countBuffer,
                                         countBufferOffset, maxDrawCount, stride))
        return;

    if (context_.indirect_count_module && context_.indirect_count_module->is_enabled()) {
        if (context_.indirect_count_module->on_cmd_draw_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride)) {
            return;
        }
    }
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDrawIndirectCount) {
        dt.CmdDrawIndirectCount(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
    }
}

void DrawCommands::draw_indexed_indirect_count(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkBuffer countBuffer,
    VkDeviceSize countBufferOffset,
    uint32_t maxDrawCount,
    uint32_t stride,
    PFN_vkCmdDrawIndexedIndirectCount replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, false, [=] {
        return [=](VkCommandBuffer cmd, uint32_t) {
            if (!replay) return VK_ERROR_INITIALIZATION_FAILED;
            replay(cmd, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
            return VK_SUCCESS;
        };
    })) return;
    if (context_.rendering_module) context_.rendering_module->before_draw(commandBuffer, 0, maxDrawCount);
    if (VertexStoreEmulator::get().draw_indirect(commandBuffer, buffer, offset, maxDrawCount, stride,
                                                 true, countBuffer, countBufferOffset))
        return;

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.viewport_module && context_.viewport_module->is_enabled() &&
        context_.viewport_module
            ->on_cmd_draw_indexed_indirect_count(commandBuffer, buffer, offset, countBuffer,
                                                 countBufferOffset, maxDrawCount, stride))
        return;

    if (context_.indirect_count_module && context_.indirect_count_module->is_enabled()) {
        if (context_.indirect_count_module->on_cmd_draw_indexed_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride)) {
            return;
        }
    }
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDrawIndexedIndirectCount) {
        dt.CmdDrawIndexedIndirectCount(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
    }
}

void DrawCommands::dispatch(
    VkCommandBuffer commandBuffer,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDispatch) {
        dt.CmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
    }
}

void DrawCommands::dispatch_indirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDispatchIndirect) {
        dt.CmdDispatchIndirect(commandBuffer, buffer, offset);
    }
}

void DrawCommands::dispatch_base(
    VkCommandBuffer commandBuffer,
    uint32_t baseGroupX,
    uint32_t baseGroupY,
    uint32_t baseGroupZ,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (context_.dispatch_module && context_.dispatch_module->is_enabled()) {
        if (context_.dispatch_module->on_cmd_dispatch_base(
                commandBuffer, baseGroupX, baseGroupY, baseGroupZ,
                groupCountX, groupCountY, groupCountZ))
            return;
    }

    if (context_.device_group_module && context_.device_group_module->is_enabled()) {
        if (context_.device_group_module->on_cmd_dispatch_base(
                commandBuffer, baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY, groupCountZ)) {
            return;
        }
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdDispatchBase) {
        dt.CmdDispatchBase(commandBuffer, baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY, groupCountZ);
        return;
    }

    if (baseGroupX == 0 && baseGroupY == 0 && baseGroupZ == 0) {
        PFN_vkCmdDispatch real_disp =
            context_.proc<PFN_vkCmdDispatch>(backend.device,"vkCmdDispatch");
        if (real_disp) {
            real_disp(commandBuffer, groupCountX, groupCountY, groupCountZ);
        }
    } else {
        LOGW("vkCmdDispatchBase: non-zero base group (%u,%u,%u) needs shader-side emulation; dispatch skipped",
             baseGroupX, baseGroupY, baseGroupZ);
    }
}

void DrawCommands::draw_multi(VkCommandBuffer cmd, uint32_t count,
                                                             const VkMultiDrawInfoEXT *info,
                                                             uint32_t instances,
                                                             uint32_t first_instance,
                                                             uint32_t stride) {
    if (vkfix::MultiviewCommands::get().unsupported(cmd)) return;
    if (VertexStoreEmulator::get().draw_multi(cmd, count, info, instances, first_instance, stride, false))
        return;
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    auto real =
        context_.proc<PFN_vkCmdDrawMultiEXT>(device,"vkCmdDrawMultiEXT");
    if (real)
        real(cmd, count, info, instances, first_instance, stride);
}

void DrawCommands::draw_multi_indexed(
    VkCommandBuffer cmd, uint32_t count, const VkMultiDrawIndexedInfoEXT *info, uint32_t instances,
    uint32_t first_instance, uint32_t stride, const int32_t *vertex_offset) {
    if (vkfix::MultiviewCommands::get().unsupported(cmd)) return;
    if (VertexStoreEmulator::get().draw_multi(cmd, count, info, instances, first_instance,
                                             stride, true, vertex_offset))
        return;
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    auto real = context_.proc<PFN_vkCmdDrawMultiIndexedEXT>(device,"vkCmdDrawMultiIndexedEXT");
    if (real)
        real(cmd, count, info, instances, first_instance, stride, vertex_offset);
}
void DrawCommands::execute_generated(VkCommandBuffer cmd, VkBool32 preprocessed,
    const VkGeneratedCommandsInfoEXT *info) {
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto fn = context_.proc<PFN_vkCmdExecuteGeneratedCommandsEXT>(device,"vkCmdExecuteGeneratedCommandsEXT");
    vkfix::DiscardStateRepair::get().forget_command(cmd);
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    if (fn) fn(cmd, preprocessed, info);
}
void DrawCommands::execute_generated_nv(VkCommandBuffer cmd, VkBool32 preprocessed,
    const VkGeneratedCommandsInfoNV *info) {
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto fn = context_.proc<PFN_vkCmdExecuteGeneratedCommandsNV>(device,"vkCmdExecuteGeneratedCommandsNV");
    vkfix::DiscardStateRepair::get().forget_command(cmd);
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    if (fn) fn(cmd, preprocessed, info);
}
}
