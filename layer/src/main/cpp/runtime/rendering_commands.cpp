#include "rendering_commands.h"
#include "core/layer_module.h"
#include "core/multiview_commands.h"
#include "core/vertex_store_emulator.h"
#include "core/tbdr_barrier_optimizer.h"
#include "imageless_framebuffer_manager.h"
#include "core/singleton_device_group.h"
#include "core/input_pnext_copy.h"
#include "core/vk_pnext.h"
#include <new>
#include <stdexcept>

namespace vkfix::runtime {
void RenderingCommands::begin(
    VkCommandBuffer commandBuffer,
    const VkRenderingInfo* pRenderingInfo
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    VkRenderingInfo inline_rendering{};
    if (pRenderingInfo && vkfix::MultiviewCommands::get().begin_dynamic_secondary(commandBuffer, *pRenderingInfo)) {
        inline_rendering = *pRenderingInfo;
        inline_rendering.flags &= ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        pRenderingInfo = &inline_rendering;
    }
    bool depth_stencil_resolve_supported = false;
    const auto has_resolve = [](const VkRenderingAttachmentInfo* attachment) {
        return attachment && attachment->resolveMode != VK_RESOLVE_MODE_NONE;
    };
    if (pRenderingInfo && (has_resolve(pRenderingInfo->pDepthAttachment) ||
                          has_resolve(pRenderingInfo->pStencilAttachment))) {
        const auto device = context_.device_for_command(context_.owner,commandBuffer);
        const auto* backend = context_.backend_for_device(context_.owner,device);
        const bool module_enabled = context_.rendering_module && context_.rendering_module->is_enabled();
        if (backend && !context_.policy_for_device(context_.owner,device).volume_sync()) {
            depth_stencil_resolve_supported = module_enabled && !context_.rendering_module->is_device_native(device) ?
                backend->depth_stencil_resolve : backend->CmdBeginRendering != nullptr;
        }
    }
    pRenderingInfo = VertexStoreEmulator::get().begin_rendering(commandBuffer, pRenderingInfo,
                                                                depth_stencil_resolve_supported);

    if (context_.rendering_module && context_.rendering_module->is_enabled() &&
        context_.rendering_module->on_cmd_begin_rendering(commandBuffer, pRenderingInfo))
        return;

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.CmdBeginRendering)
        dt.CmdBeginRendering(commandBuffer, pRenderingInfo);
}

void RenderingCommands::end(
    VkCommandBuffer commandBuffer
) {
    vkfix::MultiviewCommands::get().end_dynamic_secondary(commandBuffer);
    auto& vertex = VertexStoreEmulator::get();
    if (!vertex.end_rendering(commandBuffer)) {
        TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
        if (!(context_.rendering_module && context_.rendering_module->is_enabled() &&
              context_.rendering_module->on_cmd_end_rendering(commandBuffer))) {
            const auto device = context_.device_for_command(context_.owner,commandBuffer);
            const auto& dt = *context_.backend_for_device(context_.owner,device);
            if (dt.CmdEndRendering) dt.CmdEndRendering(commandBuffer);
        }
    }
    vertex.close_deferred_occlusion(commandBuffer);
}

void RenderingCommands::begin_pass(
    VkCommandBuffer commandBuffer,
    const VkRenderPassBeginInfo* pRenderPassBegin,
    VkSubpassContents contents
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    std::shared_ptr<vkfix::MultiviewPassResources> native_pass;
    if (vkfix::MultiviewCommands::get().begin_pass(commandBuffer, pRenderPassBegin, contents, &native_pass)) return;
    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    const auto& dt = *context_.backend_for_device(context_.owner,device);

    VkRenderPassBeginInfo resolved{};
    vkfix::InputPNextCopy imageless_chain;
    const VkRenderPassBeginInfo* begin = pRenderPassBegin;
    const auto imageless = ImagelessFramebufferManager::get().resolve(pRenderPassBegin, resolved, imageless_chain);
    if (imageless == ImagelessFramebufferManager::ResolveResult::Failed) {
        LOGE("vkCmdBeginRenderPass: imageless framebuffer could not be resolved; skipping submission");
        return;
    }
    if (imageless == ImagelessFramebufferManager::ResolveResult::Resolved) {
        begin = &resolved;
    }

    VkRenderPassBeginInfo native_begin{}; vkfix::SingletonRenderPassBeginChain group_chain;
    if (begin && vku::has_pnext(begin->pNext, VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO) &&
        !(context_.policy_for_device(context_.owner,device).native_routes & vkfix::NativeDeviceGroup)) {
        const auto status = vkfix::lower_singleton_group(*begin,native_begin,group_chain);
        if (status != VK_SUCCESS) { LOGE("vkCmdBeginRenderPass: device-group input lowering failed (%d)",status); return; }
        begin = &native_begin;
    }
    if (dt.CmdBeginRenderPass) {
        VkRenderPassBeginInfo variant{};
        if (const auto pass = VertexStoreEmulator::get().begin_legacy_rendering(commandBuffer, begin, contents, false,
                imageless == ImagelessFramebufferManager::ResolveResult::Resolved, dt, std::move(native_pass))) {
            variant = *begin;
            variant.renderPass = pass;
            begin = &variant;
        }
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
    auto& vertex = VertexStoreEmulator::get();
    if (!vertex.end_legacy_rendering(commandBuffer)) {
        TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
        const auto device = context_.device_for_command(context_.owner,commandBuffer);
        const auto& dt = *context_.backend_for_device(context_.owner,device);
        if (dt.CmdEndRenderPass) dt.CmdEndRenderPass(commandBuffer);
    }
    vertex.close_deferred_occlusion(commandBuffer);
}

void RenderingCommands::begin_pass2(
    VkCommandBuffer commandBuffer,
    const VkRenderPassBeginInfo* pRenderPassBegin,
    const VkSubpassBeginInfo* pSubpassBeginInfo
) {
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    std::shared_ptr<vkfix::MultiviewPassResources> native_pass;
    if (vkfix::MultiviewCommands::get().begin_pass(commandBuffer, pRenderPassBegin,
        pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE, &native_pass)) {
        if (pSubpassBeginInfo && pSubpassBeginInfo->pNext) vkfix::MultiviewCommands::get().unsupported(commandBuffer);
        return;
    }
    VkRenderPassBeginInfo resolved{};
    vkfix::InputPNextCopy imageless_chain;
    const VkRenderPassBeginInfo* begin = pRenderPassBegin;
    const auto imageless = ImagelessFramebufferManager::get().resolve(pRenderPassBegin, resolved, imageless_chain);
    if (imageless == ImagelessFramebufferManager::ResolveResult::Failed) {
        LOGE("vkCmdBeginRenderPass2: imageless framebuffer could not be resolved; skipping submission");
        return;
    }
    if (imageless == ImagelessFramebufferManager::ResolveResult::Resolved) {
        begin = &resolved;
    }

    const auto device = context_.device_for_command(context_.owner,commandBuffer);
    VkRenderPassBeginInfo native_begin{}; vkfix::SingletonRenderPassBeginChain group_chain;
    if (begin && vku::has_pnext(begin->pNext, VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO) &&
        !(context_.policy_for_device(context_.owner,device).native_routes & vkfix::NativeDeviceGroup)) {
        const auto status = vkfix::lower_singleton_group(*begin,native_begin,group_chain);
        if (status != VK_SUCCESS) { LOGE("vkCmdBeginRenderPass2: device-group input lowering failed (%d)",status); return; }
        begin = &native_begin;
    }
    const VkSubpassContents contents = pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE;
    auto& vertex_store = VertexStoreEmulator::get();
    const auto* native = vertex_store.enabled(device) ?
        context_.backend_for_device(context_.owner, device) : nullptr;
    VkRenderPassBeginInfo variant{};
    if (native) {
        if (const auto pass = vertex_store.begin_legacy_rendering(commandBuffer,
                pSubpassBeginInfo && pSubpassBeginInfo->pNext ? nullptr : begin,
                contents, native->CmdBeginRenderPass2 != nullptr,
                imageless == ImagelessFramebufferManager::ResolveResult::Resolved, *native, std::move(native_pass))) {
            variant = *begin;
            variant.renderPass = pass;
            begin = &variant;
        }
    }
    if (context_.rendering_module) {
        context_.rendering_module->begin_legacy_rendering(commandBuffer, begin, contents);
        if (pSubpassBeginInfo && pSubpassBeginInfo->pNext)
            context_.rendering_module->end_legacy_rendering(commandBuffer);
    }
    if (context_.renderpass2_module && context_.renderpass2_module->is_enabled() &&
        context_.renderpass2_module->on_cmd_begin_render_pass2(commandBuffer, begin, pSubpassBeginInfo))
        return;
    const auto& dt = *(native ? native : context_.backend_for_device(context_.owner, device));
    if (dt.CmdBeginRenderPass2) {
        dt.CmdBeginRenderPass2(commandBuffer, begin, pSubpassBeginInfo);
    } else if (dt.CmdBeginRenderPass) {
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
    auto& vertex = VertexStoreEmulator::get();
    if (!vertex.end_legacy_rendering(commandBuffer, pSubpassEndInfo)) {
        TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
        if (!(context_.renderpass2_module && context_.renderpass2_module->is_enabled() &&
              context_.renderpass2_module->on_cmd_end_render_pass2(commandBuffer, pSubpassEndInfo))) {
            const auto device = context_.device_for_command(context_.owner,commandBuffer);
            const auto& dt = *context_.backend_for_device(context_.owner,device);
            if (dt.CmdEndRenderPass2) dt.CmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
            else if (dt.CmdEndRenderPass) dt.CmdEndRenderPass(commandBuffer);
        }
    }
    vertex.close_deferred_occlusion(commandBuffer);
}

void RenderingCommands::block_split(VkCommandBuffer commandBuffer, bool begin) {
    if (context_.rendering_module) context_.rendering_module->block_tiler_split(commandBuffer, begin);
}
}
