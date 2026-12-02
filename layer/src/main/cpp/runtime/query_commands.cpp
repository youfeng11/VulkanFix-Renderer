#include "query_commands.h"
#include "core/layer_module.h"
#include "core/multiview_commands.h"
#include "core/vertex_store_emulator.h"
#include "core/tbdr_barrier_optimizer.h"
namespace vkfix::runtime {
void QueryCommands::begin(VkCommandBuffer cmd, VkQueryPool pool,
                                                           uint32_t query,
                                                           VkQueryControlFlags flags, PFN_vkCmdBeginQuery replay_begin, PFN_vkCmdEndQuery replay_end) {
    if (vkfix::MultiviewCommands::get().begin_query(cmd, pool, query, flags, replay_begin, replay_end)) return;
    block(cmd, true);
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    auto& vertex = VertexStoreEmulator::get();
    if (vertex.relocate_occlusion(cmd, pool, query, true, flags)) return;
    if (vertex.segmented_occlusion(cmd, pool, query, true, flags)) return;
    vertex.query(cmd, true, pool, query);
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto real = backend.native->CmdBeginQuery ? backend.native->CmdBeginQuery : context_.proc<PFN_vkCmdBeginQuery>(device,"vkCmdBeginQuery");
    if (real)
        real(cmd, pool, query, flags);
}

void QueryCommands::end(VkCommandBuffer cmd, VkQueryPool pool,
                                                         uint32_t query, PFN_vkCmdEndQuery replay_end) {
    if (vkfix::MultiviewCommands::get().end_query(cmd, pool, query, replay_end)) return;
    block(cmd, false);
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    auto& vertex = VertexStoreEmulator::get();
    if (vertex.relocate_occlusion(cmd, pool, query, false)) return;
    if (vertex.segmented_occlusion(cmd, pool, query, false)) return;
    vertex.query(cmd, false, pool, query);
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto real = backend.native->CmdEndQuery ? backend.native->CmdEndQuery : context_.proc<PFN_vkCmdEndQuery>(device,"vkCmdEndQuery");
    if (real)
        real(cmd, pool, query);
}

void QueryCommands::block(VkCommandBuffer command, bool begin) {
    if (context_.rendering_module) context_.rendering_module->block_tiler_split(command,begin);
}
void QueryCommands::reset(VkCommandBuffer command, VkQueryPool pool, uint32_t first, uint32_t count) {
    if (MultiviewCommands::get().unsupported(command)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(command);
    const auto backend = context_.backend_for_command(context_.owner,command);
    VertexStoreEmulator::get().reset_occlusion_totals(backend.device, command, pool, first, count);
    auto native = backend.native->CmdResetQueryPool ? backend.native->CmdResetQueryPool : context_.proc<PFN_vkCmdResetQueryPool>(backend.device,"vkCmdResetQueryPool");
    if (native) native(command,pool,first,count);
}

void QueryCommands::begin_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags, uint32_t index) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    block(cmd,true);
    auto& vertex = VertexStoreEmulator::get();
    if (index == 0 && (vertex.relocate_occlusion(cmd, pool, query, true, flags) ||
        vertex.segmented_occlusion(cmd, pool, query, true, flags))) return;
    vertex.query(cmd, true, pool, query);
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdBeginQueryIndexedEXT>(device,"vkCmdBeginQueryIndexedEXT");
    if (native) native(cmd,pool,query,flags,index);
}

void QueryCommands::end_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, uint32_t index) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    auto& vertex = VertexStoreEmulator::get();
    if (index == 0 && (vertex.relocate_occlusion(cmd, pool, query, false) ||
        vertex.segmented_occlusion(cmd, pool, query, false))) {
        block(cmd,false);
        return;
    }
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdEndQueryIndexedEXT>(device,"vkCmdEndQueryIndexedEXT");
    if (native) native(cmd,pool,query,index);
    vertex.query(cmd, false, pool, query);
    block(cmd,false);
}

void QueryCommands::bind_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers,
                                  const VkDeviceSize* offsets, const VkDeviceSize* sizes) {
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdBindTransformFeedbackBuffersEXT>(device,"vkCmdBindTransformFeedbackBuffersEXT");
    if (!native) return;
    VertexStoreEmulator::get().bind_feedback(cmd, first, count, buffers, offsets, sizes);
    native(cmd, first, count, buffers, offsets, sizes);
}

void QueryCommands::bind_feedback_address(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                          const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdBindTransformFeedbackBuffers2EXT>(device,"vkCmdBindTransformFeedbackBuffers2EXT");
    if (!native) return;
    VertexStoreEmulator::get().bind_feedback(cmd, first, count, infos, native);
    native(cmd, first, count, infos);
}

bool QueryCommands::begin_feedback_scope(VkCommandBuffer cmd) {
    if (MultiviewCommands::get().unsupported(cmd)) return false;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    block(cmd,true);
    return true;
}

void QueryCommands::end_feedback_scope(VkCommandBuffer cmd, bool deferred) {
    if (!deferred) VertexStoreEmulator::get().query(cmd, false);
    block(cmd,false);
}

void QueryCommands::begin_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    if (!begin_feedback_scope(cmd)) return;
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdBeginTransformFeedbackEXT>(device,"vkCmdBeginTransformFeedbackEXT");
    auto& vertex = VertexStoreEmulator::get();
    if (vertex.defer_feedback(cmd, first, count, buffers, offsets, native)) return;
    vertex.query(cmd, true);
    if (native) native(cmd,first,count,buffers,offsets);
}

void QueryCommands::end_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdEndTransformFeedbackEXT>(device,"vkCmdEndTransformFeedbackEXT");
    const bool deferred = VertexStoreEmulator::get().finish_feedback(cmd, first, count, buffers, offsets, native);
    if (!deferred && native) native(cmd,first,count,buffers,offsets);
    end_feedback_scope(cmd, deferred);
}

void QueryCommands::begin_feedback_address(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                           const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    if (!begin_feedback_scope(cmd)) return;
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdBeginTransformFeedback2EXT>(device,"vkCmdBeginTransformFeedback2EXT");
    auto& vertex = VertexStoreEmulator::get();
    if (vertex.defer_feedback(cmd, first, count, infos, native)) return;
    vertex.query(cmd, true);
    if (native) native(cmd, first, count, infos);
}

void QueryCommands::end_feedback_address(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                         const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdEndTransformFeedback2EXT>(device,"vkCmdEndTransformFeedback2EXT");
    const bool deferred = VertexStoreEmulator::get().finish_feedback(cmd, first, count, infos, native);
    if (!deferred && native) native(cmd, first, count, infos);
    end_feedback_scope(cmd, deferred);
}

void QueryCommands::begin_conditional(
    VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT *info) {
    auto& replay = vkfix::MultiviewCommands::get();
    if (replay.has_active_recordings()) {
        if (!info || info->pNext) {
            if (replay.unsupported(cmd)) return;
        } else if (replay.capture_conditional(cmd, true,
            [context = context_, condition = *info](VkCommandBuffer target, uint32_t) {
                QueryCommands(context).begin_conditional(target, &condition);
                return VK_SUCCESS;
            }, [context = context_](VkCommandBuffer target, uint32_t) {
                QueryCommands(context).end_conditional(target);
                return VK_SUCCESS;
            })) return;
    }
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    block(cmd, true);
    auto device = context_.device_for_command(context_.owner,cmd);
    auto real = context_.proc<PFN_vkCmdBeginConditionalRenderingEXT>(device,"vkCmdBeginConditionalRenderingEXT");
    if (real && info) {
        const auto data = VertexStoreEmulator::get().begin_conditional(cmd, *info);
        real(cmd, &data);
    }
}

void QueryCommands::end_conditional(VkCommandBuffer cmd) {
    auto& replay = vkfix::MultiviewCommands::get();
    if (replay.has_active_recordings() && replay.capture_conditional(cmd, false,
        [context = context_](VkCommandBuffer target, uint32_t) {
            QueryCommands(context).end_conditional(target);
            return VK_SUCCESS;
        })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    VertexStoreEmulator::get().end_conditional(cmd);
    block(cmd, false);
    auto device = context_.device_for_command(context_.owner,cmd);
    auto real = context_.proc<PFN_vkCmdEndConditionalRenderingEXT>(device,"vkCmdEndConditionalRenderingEXT");
    if (real)
        real(cmd);
}
}
