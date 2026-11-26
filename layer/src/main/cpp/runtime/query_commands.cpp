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
    VertexStoreEmulator::get().query(cmd, true);
    block(cmd, true);
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto real = backend.native->CmdBeginQuery ? backend.native->CmdBeginQuery : context_.proc<PFN_vkCmdBeginQuery>(device,"vkCmdBeginQuery");
    if (real)
        real(cmd, pool, query, flags);
}

void QueryCommands::end(VkCommandBuffer cmd, VkQueryPool pool,
                                                         uint32_t query, PFN_vkCmdEndQuery replay_end) {
    if (vkfix::MultiviewCommands::get().end_query(cmd, pool, query, replay_end)) return;
    VertexStoreEmulator::get().query(cmd, false);
    block(cmd, false);
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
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
    auto native = backend.native->CmdResetQueryPool ? backend.native->CmdResetQueryPool : context_.proc<PFN_vkCmdResetQueryPool>(backend.device,"vkCmdResetQueryPool");
    if (native) native(command,pool,first,count);
}

void QueryCommands::begin_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags, uint32_t index) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    block(cmd,true);
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdBeginQueryIndexedEXT>(device,"vkCmdBeginQueryIndexedEXT");
    if (native) native(cmd,pool,query,flags,index);
}

void QueryCommands::end_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, uint32_t index) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdEndQueryIndexedEXT>(device,"vkCmdEndQueryIndexedEXT");
    if (native) native(cmd,pool,query,index);
    block(cmd,false);
}

void QueryCommands::begin_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    block(cmd,true);
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdBeginTransformFeedbackEXT>(device,"vkCmdBeginTransformFeedbackEXT");
    if (native) native(cmd,first,count,buffers,offsets);
}

void QueryCommands::end_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    if (MultiviewCommands::get().unsupported(cmd)) return;
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto device = context_.device_for_command(context_.owner,cmd);
    const auto native = context_.proc<PFN_vkCmdEndTransformFeedbackEXT>(device,"vkCmdEndTransformFeedbackEXT");
    if (native) native(cmd,first,count,buffers,offsets);
    block(cmd,false);
}

void QueryCommands::begin_conditional(
    VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT *info) {
    if (vkfix::MultiviewCommands::get().unsupported(cmd)) return;
    VertexStoreEmulator::get().query(cmd, true);
    block(cmd, true);
    auto device = context_.device_for_command(context_.owner,cmd);
    auto real = context_.proc<PFN_vkCmdBeginConditionalRenderingEXT>(device,"vkCmdBeginConditionalRenderingEXT");
    if (real)
        real(cmd, info);
}

void QueryCommands::end_conditional(VkCommandBuffer cmd) {
    if (vkfix::MultiviewCommands::get().unsupported(cmd)) return;
    VertexStoreEmulator::get().query(cmd, false);
    block(cmd, false);
    auto device = context_.device_for_command(context_.owner,cmd);
    auto real = context_.proc<PFN_vkCmdEndConditionalRenderingEXT>(device,"vkCmdEndConditionalRenderingEXT");
    if (real)
        real(cmd);
}
}
