#include "rendering_commands.h"
#include "core/layer_module.h"
#include "core/multiview_commands.h"
#include "core/vertex_store_emulator.h"
#include "core/tbdr_barrier_optimizer.h"
#include "imageless_framebuffer_manager.h"
#include "core/singleton_device_group.h"
#include <new>
#include <stdexcept>

namespace vkfix::runtime {
void RenderingCommands::begin(
    VkCommandBuffer commandBuffer,
    const VkRenderingInfo* pRenderingInfo
) {
    pRenderingInfo = VertexStoreEmulator::get().begin_rendering(commandBuffer, pRenderingInfo);

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);

    if (context_.rendering_module && context_.rendering_module->is_enabled()) {
        if (context_.rendering_module->on_cmd_begin_rendering(commandBuffer, pRenderingInfo)) {
            return;
        }
    }

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdBeginRendering) {
        dt.CmdBeginRendering(commandBuffer, pRenderingInfo);
    }
}

void RenderingCommands::end(
    VkCommandBuffer commandBuffer
) {
    VertexStoreEmulator::get().end_rendering(commandBuffer);

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);

    if (context_.rendering_module && context_.rendering_module->is_enabled()) {
        if (context_.rendering_module->on_cmd_end_rendering(commandBuffer)) {
            return;
        }
    }

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdEndRendering) {
        dt.CmdEndRendering(commandBuffer);
    }
}

void RenderingCommands::begin_pass(
    VkCommandBuffer commandBuffer,
    const VkRenderPassBeginInfo* pRenderPassBegin,
    VkSubpassContents contents
) {
    if (vkfix::MultiviewCommands::get().begin_pass(commandBuffer, pRenderPassBegin, contents)) return;
    VertexStoreEmulator::get().legacy_rendering(commandBuffer, true);

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);

    VkRenderPassBeginInfo resolved{};
    const VkRenderPassBeginInfo* begin = pRenderPassBegin;
    const auto imageless = ImagelessFramebufferManager::get().resolve(pRenderPassBegin, resolved);
    if (imageless == ImagelessFramebufferManager::ResolveResult::Failed) {
        LOGE("vkCmdBeginRenderPass: imageless framebuffer could not be resolved; skipping submission");
        return;
    }
    if (imageless == ImagelessFramebufferManager::ResolveResult::Resolved) {
        begin = &resolved;
    }

    VkRenderPassBeginInfo native_begin{}; vkfix::SingletonRenderPassBeginChain group_chain;
    if (begin && !(context_.policy_for_device(context_.owner,device).native_routes & vkfix::NativeDeviceGroup)) {
        const auto status = vkfix::lower_singleton_group(*begin,native_begin,group_chain);
        if (status != VK_SUCCESS) { LOGE("vkCmdBeginRenderPass: device-group input lowering failed (%d)",status); return; }
        begin = &native_begin;
    }
    if (dt.CmdBeginRenderPass) {
        if (context_.rendering_module)
            context_.rendering_module->begin_legacy_rendering(commandBuffer, begin, contents);
        dt.CmdBeginRenderPass(commandBuffer, begin, contents);
    }
}

void RenderingCommands::next_subpass(
    VkCommandBuffer commandBuffer,
    VkSubpassContents contents
) {
    if (vkfix::MultiviewCommands::get().next_subpass(commandBuffer, contents)) return;
    if (context_.rendering_module) context_.rendering_module->end_legacy_rendering(commandBuffer);
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdNextSubpass) {
        dt.CmdNextSubpass(commandBuffer, contents);
    }
}

void RenderingCommands::end_pass(
    VkCommandBuffer commandBuffer
) {
    if (vkfix::MultiviewCommands::get().end_pass(commandBuffer)) return;
    if (context_.rendering_module) context_.rendering_module->end_legacy_rendering(commandBuffer);
    VertexStoreEmulator::get().legacy_rendering(commandBuffer, false);

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdEndRenderPass) {
        dt.CmdEndRenderPass(commandBuffer);
    }
}

void RenderingCommands::begin_pass2(
    VkCommandBuffer commandBuffer,
    const VkRenderPassBeginInfo* pRenderPassBegin,
    const VkSubpassBeginInfo* pSubpassBeginInfo
) {
    if (vkfix::MultiviewCommands::get().begin_pass(commandBuffer, pRenderPassBegin,
        pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE)) {
        if (pSubpassBeginInfo && pSubpassBeginInfo->pNext) vkfix::MultiviewCommands::get().unsupported(commandBuffer);
        return;
    }
    VertexStoreEmulator::get().legacy_rendering(commandBuffer, true);

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);

    VkRenderPassBeginInfo resolved{};
    const VkRenderPassBeginInfo* begin = pRenderPassBegin;
    const auto imageless = ImagelessFramebufferManager::get().resolve(pRenderPassBegin, resolved);
    if (imageless == ImagelessFramebufferManager::ResolveResult::Failed) {
        LOGE("vkCmdBeginRenderPass2: imageless framebuffer could not be resolved; skipping submission");
        return;
    }
    if (imageless == ImagelessFramebufferManager::ResolveResult::Resolved) {
        begin = &resolved;
    }

    const auto device = context_.device_for_command(context_.owner,commandBuffer);
    VkRenderPassBeginInfo native_begin{}; vkfix::SingletonRenderPassBeginChain group_chain;
    if (begin && !(context_.policy_for_device(context_.owner,device).native_routes & vkfix::NativeDeviceGroup)) {
        const auto status = vkfix::lower_singleton_group(*begin,native_begin,group_chain);
        if (status != VK_SUCCESS) { LOGE("vkCmdBeginRenderPass2: device-group input lowering failed (%d)",status); return; }
        begin = &native_begin;
    }
    if (context_.rendering_module) {
        context_.rendering_module->begin_legacy_rendering(commandBuffer, begin,
            pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE);
        if (pSubpassBeginInfo && pSubpassBeginInfo->pNext)
            context_.rendering_module->end_legacy_rendering(commandBuffer);
    }
    if (context_.renderpass2_module && context_.renderpass2_module->is_enabled()) {
        if (context_.renderpass2_module->on_cmd_begin_render_pass2(commandBuffer, begin, pSubpassBeginInfo)) {
            return;
        }
    }
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdBeginRenderPass2) {
        dt.CmdBeginRenderPass2(commandBuffer, begin, pSubpassBeginInfo);
    } else if (dt.CmdBeginRenderPass) {
        VkSubpassContents contents = pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE;
        dt.CmdBeginRenderPass(commandBuffer, begin, contents);
    }
}

void RenderingCommands::next_subpass2(
    VkCommandBuffer commandBuffer,
    const VkSubpassBeginInfo* pSubpassBeginInfo,
    const VkSubpassEndInfo* pSubpassEndInfo
) {
    if (vkfix::MultiviewCommands::get().next_subpass(commandBuffer,
        pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE)) {
        if ((pSubpassBeginInfo && pSubpassBeginInfo->pNext) || (pSubpassEndInfo && pSubpassEndInfo->pNext))
            vkfix::MultiviewCommands::get().unsupported(commandBuffer);
        return;
    }
    if (context_.rendering_module) context_.rendering_module->end_legacy_rendering(commandBuffer);
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);

    if (context_.renderpass2_module && context_.renderpass2_module->is_enabled()) {
        if (context_.renderpass2_module->on_cmd_next_subpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo)) {
            return;
        }
    }
    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdNextSubpass2) {
        dt.CmdNextSubpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo);
    } else if (dt.CmdNextSubpass) {
        VkSubpassContents contents = pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE;
        dt.CmdNextSubpass(commandBuffer, contents);
    }
}

void RenderingCommands::end_pass2(
    VkCommandBuffer commandBuffer,
    const VkSubpassEndInfo* pSubpassEndInfo
) {
    if (pSubpassEndInfo && pSubpassEndInfo->pNext) vkfix::MultiviewCommands::get().unsupported(commandBuffer);
    if (vkfix::MultiviewCommands::get().end_pass(commandBuffer)) return;
    if (context_.rendering_module) context_.rendering_module->end_legacy_rendering(commandBuffer);
    VertexStoreEmulator::get().legacy_rendering(commandBuffer, false);

    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);

    if (context_.renderpass2_module && context_.renderpass2_module->is_enabled()) {
        if (context_.renderpass2_module->on_cmd_end_render_pass2(commandBuffer, pSubpassEndInfo)) {
            return;
        }
    }
    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdEndRenderPass2) {
        dt.CmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
    } else if (dt.CmdEndRenderPass) {
        dt.CmdEndRenderPass(commandBuffer);
    }
}

void RenderingCommands::block_split(VkCommandBuffer commandBuffer, bool begin) {
    if (context_.rendering_module) context_.rendering_module->block_tiler_split(commandBuffer, begin);
}
}
