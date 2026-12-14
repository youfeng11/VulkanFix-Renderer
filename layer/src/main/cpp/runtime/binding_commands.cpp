#include "binding_commands.h"
#include <array>
#include <cstring>
#include "core/layer_module.h"
#include "core/multiview_pipelines.h"
#include "core/multiview_commands.h"
#include "core/vertex_store_emulator.h"
#include "core/discard_state_repair.h"
#include "core/tbdr_barrier_optimizer.h"
#include "pipe/command_replay.h"
#include "modules/vulkan_1_1/descriptor_update_template.h"

namespace vkfix::runtime {
void BindingCommands::bind_pipeline(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline,
    PFN_vkCmdBindPipeline replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [&](VkDevice device, bool& single_layer) {
        auto variants = pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS ?
            vkfix::MultiviewPipelines::get().acquire(device, pipeline) : nullptr;
        single_layer = variants && variants->requires_single_layer();
        return [variants = std::move(variants), pipelineBindPoint, pipeline, replay](VkCommandBuffer cmd, uint32_t view) {
            auto selected = pipeline;
            if (variants && (variants->view_mask() & (uint32_t(1) << view))) {
                selected = variants->for_view(view, vkfix::pipe::replay_attachment_layers());
                if (!selected) return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            replay(cmd, pipelineBindPoint, selected); return VK_SUCCESS;
        };
    })) return;
    VertexStoreEmulator::get().bind_pipeline(commandBuffer, pipelineBindPoint, pipeline);
    // Compute tracking is required even when graphics draws can bypass their
    // emulation modules. Publish it before the graphics fast path.
    if (context_.dispatch_module && context_.dispatch_module->is_enabled())
        context_.dispatch_module->on_cmd_bind_pipeline(commandBuffer, pipelineBindPoint, pipeline);
    if (context_.viewport_module && context_.viewport_module->is_enabled())
        context_.viewport_module->on_cmd_bind_pipeline(commandBuffer, pipelineBindPoint, pipeline);

    // Binding state does not access memory. Do not mark it as a barrier action:
    // identical barriers separated only by binds can still be deduplicated.

    if (__builtin_expect(context_.bypass->load(std::memory_order_acquire) & DirectDrawBypass, 1)) {
        const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
        const auto dev = backend.device;
        const auto& primary_dt = *backend.native;
        primary_dt.CmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
        if (vkfix::DiscardStateRepair::get().enabled(dev))
            vkfix::DiscardStateRepair::get().bound(dev, commandBuffer, pipelineBindPoint, pipeline,
                primary_dt.CmdSetViewport ? primary_dt.CmdSetViewport : context_.proc<PFN_vkCmdSetViewport>(dev,"vkCmdSetViewport"),
                primary_dt.CmdSetScissor ? primary_dt.CmdSetScissor : context_.proc<PFN_vkCmdSetScissor>(dev,"vkCmdSetScissor"));
        return;
    }

    if (context_.divisor_module && context_.divisor_module->is_enabled()) {
        context_.divisor_module->on_cmd_bind_pipeline(commandBuffer, pipelineBindPoint, pipeline);
    }
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdBindPipeline) {
        dt.CmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
        if (vkfix::DiscardStateRepair::get().enabled(device))
            vkfix::DiscardStateRepair::get().bound(device, commandBuffer, pipelineBindPoint, pipeline,
                dt.CmdSetViewport ? dt.CmdSetViewport : context_.proc<PFN_vkCmdSetViewport>(device,"vkCmdSetViewport"),
                dt.CmdSetScissor ? dt.CmdSetScissor : context_.proc<PFN_vkCmdSetScissor>(device,"vkCmdSetScissor"));
    }
}

void BindingCommands::set_viewport(
    VkCommandBuffer commandBuffer,
    uint32_t firstViewport,
    uint32_t viewportCount,
    const VkViewport* pViewports,
    PFN_vkCmdSetViewport replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [&] {
        std::vector<VkViewport> values; if (viewportCount) values.assign(pViewports, pViewports + viewportCount);
        return [values = std::move(values), firstViewport, replay](VkCommandBuffer cmd, uint32_t) {
            replay(cmd, firstViewport, uint32_t(values.size()), values.data()); return VK_SUCCESS;
        };
    })) return;
    VertexStoreEmulator::get().viewport(commandBuffer, firstViewport, viewportCount, pViewports);
    if (context_.viewport_module && context_.viewport_module->is_enabled()) {
        if (context_.viewport_module
                ->on_cmd_set_viewport(commandBuffer, firstViewport, viewportCount, pViewports))
            return;
    }
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    auto real = backend.native->CmdSetViewport ? backend.native->CmdSetViewport : context_.proc<PFN_vkCmdSetViewport>(device,"vkCmdSetViewport");
    if (real) {
        real(commandBuffer, firstViewport, viewportCount, pViewports);
        vkfix::DiscardStateRepair::get().viewport(device, commandBuffer, firstViewport, viewportCount, pViewports);
    }
}

void BindingCommands::bind_vertices(
    VkCommandBuffer commandBuffer,
    uint32_t firstBinding,
    uint32_t bindingCount,
    const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets,
    PFN_vkCmdBindVertexBuffers replay
) {
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [&]() -> vkfix::MultiviewCommands::Replay {
        if (bindingCount == 1) {
            return [buffer = pBuffers[0], offset = pOffsets[0], firstBinding, replay](VkCommandBuffer cmd, uint32_t) {
                replay(cmd, firstBinding, 1, &buffer, &offset);
                return VK_SUCCESS;
            };
        }
        std::vector<VkBuffer> buffers; std::vector<VkDeviceSize> offsets;
        if (bindingCount) { buffers.assign(pBuffers, pBuffers + bindingCount); offsets.assign(pOffsets, pOffsets + bindingCount); }
        return [buffers = std::move(buffers), offsets = std::move(offsets), firstBinding, replay](VkCommandBuffer cmd, uint32_t) {
            replay(cmd, firstBinding, uint32_t(buffers.size()), buffers.data(), offsets.data()); return VK_SUCCESS;
        };
    })) return;
    VertexStoreEmulator::get().bind_vertices(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);

    // Vertex buffer binding is not a memory access; keep the TBDR dedup window open.

    if (__builtin_expect(context_.bypass->load(std::memory_order_acquire) & DirectDrawBypass, 1)) {
        const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
        const auto& primary_dt = *backend.native;
        primary_dt.CmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
        return;
    }

    if (context_.divisor_module && context_.divisor_module->is_enabled()) {
        context_.divisor_module->on_cmd_bind_vertex_buffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdBindVertexBuffers) {
        dt.CmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
    }
}

void BindingCommands::bind_vertices2(
    VkCommandBuffer commandBuffer,
    uint32_t firstBinding,
    uint32_t bindingCount,
    const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets,
    const VkDeviceSize* pSizes,
    const VkDeviceSize* pStrides
) {
    if (vkfix::MultiviewCommands::get().unsupported(commandBuffer)) return;
    VertexStoreEmulator::get().bind_vertices(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets, pStrides, pSizes);

    // Vertex buffer binding is not a memory access; keep the TBDR dedup window open.

    if (__builtin_expect(context_.bypass->load(std::memory_order_acquire) & DirectDrawBypass, 1)) {
        const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
        const auto& primary_dt = *backend.native;
        if (primary_dt.CmdBindVertexBuffers2) {
            primary_dt.CmdBindVertexBuffers2(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets, pSizes, pStrides);
        } else if (primary_dt.CmdBindVertexBuffers) {
            primary_dt.CmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
        }
        return;
    }

    if (context_.divisor_module && context_.divisor_module->is_enabled()) {
        if (pStrides != nullptr && bindingCount > 0) {
            // The divisor emulation rewrites divisor bindings to stride 0 and
            // applies the element offset per sub-draw. A dynamic stride from
            // vkCmdBindVertexBuffers2 would override that, so let the module
            // zero the strides for divisor bindings before forwarding.
            std::vector<VkDeviceSize> adjusted(pStrides, pStrides + bindingCount);
            context_.divisor_module->on_cmd_bind_vertex_buffers2(
                commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets, adjusted.data());
            const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
            const auto device = backend.device;
            const auto& dt = *backend.native;
            if (dt.CmdBindVertexBuffers2) {
                dt.CmdBindVertexBuffers2(commandBuffer, firstBinding, bindingCount,
                                         pBuffers, pOffsets, pSizes, adjusted.data());
                return;
            }
            // No vkCmdBindVertexBuffers2 on the driver: the dynamic strides are
            // dropped together with vkCmdBindVertexBuffers, matching the 1.0
            // fallback semantics used below.
        } else {
            context_.divisor_module->on_cmd_bind_vertex_buffers(
                commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
        }
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdBindVertexBuffers2) {
        dt.CmdBindVertexBuffers2(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets, pSizes, pStrides);
    } else if (dt.CmdBindVertexBuffers) {
        dt.CmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
    }
}

void BindingCommands::push_descriptors(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites
) {
    if (vkfix::MultiviewCommands::get().unsupported(commandBuffer)) return;
    // Descriptor writes are command state, not barrier-relevant memory access.

    if (context_.push_module && context_.push_module->is_enabled()) {
        if (context_.push_module->on_cmd_push_descriptor_set(
                commandBuffer, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites)) {
            return;
        }
    }

    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    const auto& dt = *backend.native;
    if (dt.CmdPushDescriptorSetKHR) {
        dt.CmdPushDescriptorSetKHR(commandBuffer, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites);
    }
}

void BindingCommands::push_template(
    VkCommandBuffer commandBuffer,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout,
    uint32_t set,
    const void* pData,
    PFN_vkCmdPushDescriptorSetKHR push_writes
) {
    if (vkfix::MultiviewCommands::get().unsupported(commandBuffer)) return;
    // Descriptor writes are command state, not barrier-relevant memory access.

    if (context_.push_module && context_.push_module->is_enabled()) {
        if (context_.push_module->on_cmd_push_descriptor_set_with_template(
                commandBuffer, descriptorUpdateTemplate, layout, set, pData)) {
            return;
        }
    }

    VkDevice device = context_.device_for_command(context_.owner,commandBuffer);
    if (context_.template_module && context_.template_module->is_enabled() &&
        static_cast<DescriptorUpdateTemplateModule*>(context_.template_module)->push_emulated_template(
            device, commandBuffer, descriptorUpdateTemplate, layout, set, pData, push_writes)) return;
    PFN_vkCmdPushDescriptorSetWithTemplateKHR real_fn =
        context_.proc<PFN_vkCmdPushDescriptorSetWithTemplateKHR>(device,"vkCmdPushDescriptorSetWithTemplateKHR");
    if (real_fn) {
        real_fn(commandBuffer, descriptorUpdateTemplate, layout, set, pData);
    }
}

void BindingCommands::track_descriptor_binding(VkCommandBuffer cmd, VkPipelineBindPoint point,
    VkPipelineLayout layout, uint32_t first, uint32_t count, VkDevice device) {
    if (context_.push_module && context_.push_module->is_enabled())
        context_.push_module->on_cmd_bind_descriptor_sets(cmd, point, layout, first, count, device);
}

void BindingCommands::bind_sets(
    VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first,
    uint32_t count, const VkDescriptorSet *sets, uint32_t dynamic_count, const uint32_t *offsets, PFN_vkCmdBindDescriptorSets replay) {
    if (vkfix::MultiviewCommands::get().bind_descriptors(cmd, point, layout, first, count, sets,
        dynamic_count, offsets, replay)) return;
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    track_descriptor_binding(cmd, point, layout, first, count, device);
    VertexStoreEmulator::get().bind_sets(cmd, point, layout, first, count, sets, dynamic_count,
                                         offsets);
    auto real = backend.native->CmdBindDescriptorSets ? backend.native->CmdBindDescriptorSets : context_.proc<PFN_vkCmdBindDescriptorSets>(device,"vkCmdBindDescriptorSets");
    if (real)
        real(cmd, point, layout, first, count, sets, dynamic_count, offsets);
}

void BindingCommands::bind_index(VkCommandBuffer cmd,
                                                                VkBuffer buffer,
                                                                VkDeviceSize offset,
                                                                VkIndexType type, PFN_vkCmdBindIndexBuffer replay) {
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) { replay(target, buffer, offset, type); return VK_SUCCESS; };
    })) return;
    VertexStoreEmulator::get().bind_index(cmd, buffer, offset, type);
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto real = backend.native->CmdBindIndexBuffer ? backend.native->CmdBindIndexBuffer : context_.proc<PFN_vkCmdBindIndexBuffer>(device,"vkCmdBindIndexBuffer");
    if (real)
        real(cmd, buffer, offset, type);
}

void BindingCommands::push_constants(VkCommandBuffer cmd,
                                                              VkPipelineLayout layout,
                                                              VkShaderStageFlags stages,
                                                              uint32_t offset, uint32_t size,
                                                              const void *data, PFN_vkCmdPushConstants replay) {
    if (vkfix::MultiviewCommands::get().push_constants(cmd, layout, stages, offset, size, data, replay)) return;
    VertexStoreEmulator::get().push(cmd, layout, stages, offset, size, data);
    const auto backend = context_.backend_for_command(context_.owner,cmd);
    const auto device = backend.device;
    auto real =
        backend.native->CmdPushConstants ? backend.native->CmdPushConstants : context_.proc<PFN_vkCmdPushConstants>(device,"vkCmdPushConstants");
    if (real)
        real(cmd, layout, stages, offset, size, data);
}

void BindingCommands::viewport_count(VkCommandBuffer cmd, uint32_t count, const VkViewport *values, const char *name) {
    const auto device = context_.device_for_command(context_.owner,cmd);
    auto fn = context_.proc<PFN_vkCmdSetViewportWithCount>(device,name);
    auto apply = [fn, name, module = context_.viewport_module, adjust = context_.apply_viewport_count]
                 (VkCommandBuffer target, uint32_t size, const VkViewport* data) {
        if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
        VertexStoreEmulator::get().viewport(target, 0, size, data, name);
        vkfix::DiscardStateRepair::get().invalidate_viewport(target);
        if (!module || !module->is_enabled() || !adjust || !adjust(module, target, size, data, fn))
            fn(target, size, data);
        return VK_SUCCESS;
    };
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] {
        std::vector<VkViewport> owned;
        if (count) owned.assign(values, values + count);
        return [=](VkCommandBuffer target, uint32_t) { return apply(target, count, owned.data()); };
    })) return;
    apply(cmd, count, values);
}

void BindingCommands::scissor_count(VkCommandBuffer cmd, uint32_t count, const VkRect2D *values, const char *name) {
    const auto device = context_.device_for_command(context_.owner,cmd);
    auto fn = context_.proc<PFN_vkCmdSetScissorWithCount>(device,name);
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] {
        std::vector<VkRect2D> owned;
        if (count) owned.assign(values, values + count);
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            VertexStoreEmulator::get().scissor(target, 0, count, owned.data(), name);
            vkfix::DiscardStateRepair::get().invalidate_scissor(target);
            fn(target, count, owned.data());
            return VK_SUCCESS;
        };
    })) return;
    vkfix::DiscardStateRepair::get().invalidate_scissor(cmd);
    if (fn) {
        VertexStoreEmulator::get().scissor(cmd, 0, count, values, name);
        fn(cmd, count, values);
    }
}

void BindingCommands::discard_enable(VkCommandBuffer cmd, VkBool32 value, const char *name) {
    const auto device = context_.device_for_command(context_.owner,cmd);
    auto fn = context_.proc<PFN_vkCmdSetRasterizerDiscardEnable>(device,name);
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            vkfix::DiscardStateRepair::get().forget_command(target);
            fn(target, value);
            return VK_SUCCESS;
        };
    })) return;
    vkfix::DiscardStateRepair::get().forget_command(cmd);
    if (fn) fn(cmd, value);
}

void BindingCommands::bind_shaders(VkCommandBuffer cmd, uint32_t count,
    const VkShaderStageFlagBits *stages, const VkShaderEXT *shaders) {
    const auto device = context_.device_for_command(context_.owner,cmd);
    auto fn = context_.proc<PFN_vkCmdBindShadersEXT>(device,"vkCmdBindShadersEXT");
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] {
        std::vector<VkShaderStageFlagBits> owned_stages;
        std::vector<VkShaderEXT> owned_shaders;
        if (count) { owned_stages.assign(stages, stages + count); owned_shaders.assign(shaders, shaders + count); }
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            vkfix::DiscardStateRepair::get().forget_command(target);
            fn(target, count, owned_stages.data(), owned_shaders.data());
            return VK_SUCCESS;
        };
    })) return;
    vkfix::DiscardStateRepair::get().forget_command(cmd);
    if (fn) fn(cmd, count, stages, shaders);
}

void BindingCommands::shader_group(VkCommandBuffer cmd, VkPipelineBindPoint point,
    VkPipeline pipeline, uint32_t group) {
    const auto device = context_.device_for_command(context_.owner,cmd);
    auto fn = context_.proc<PFN_vkCmdBindPipelineShaderGroupNV>(device,"vkCmdBindPipelineShaderGroupNV");
    vkfix::DiscardStateRepair::get().forget_command(cmd);
    if (fn) fn(cmd, point, pipeline, group);
}

void BindingCommands::track_sets2(VkDevice device, VkCommandBuffer cmd, const VkBindDescriptorSetsInfo *info) {
    if (!info)
        return;
    auto &emulator = VertexStoreEmulator::get();
    if (info->pNext)
        emulator.unsupported(cmd, "descriptor binding extensions are unsupported");
    for (auto point : {VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_BIND_POINT_COMPUTE}) {
        const auto mask = point == VK_PIPELINE_BIND_POINT_GRAPHICS ? VK_SHADER_STAGE_ALL_GRAPHICS
                                                                   : VK_SHADER_STAGE_COMPUTE_BIT;
        if (info->stageFlags & mask) {
            track_descriptor_binding(cmd, point, info->layout,
                info->firstSet, info->descriptorSetCount, device);
            emulator.bind_sets(cmd, point, info->layout, info->firstSet, info->descriptorSetCount,
                               info->pDescriptorSets, info->dynamicOffsetCount,
                               info->pDynamicOffsets);
        }
    }
}

static void track_push2(VkCommandBuffer cmd, const VkPushConstantsInfo *info) {
    if (!info)
        return;
    if (info->pNext)
        VertexStoreEmulator::get().unsupported(cmd, "push constant extensions are unsupported");
    VertexStoreEmulator::get().push(cmd, info->layout, info->stageFlags, info->offset, info->size,
                                    info->pValues);
}

void BindingCommands::bind_sets2(VkCommandBuffer cmd, const VkBindDescriptorSetsInfo* info, const char* name) {
    if (vkfix::MultiviewCommands::get().unsupported(cmd)) return;
    const auto device = context_.device_for_command(context_.owner,cmd);
    track_sets2(device,cmd,info);
    auto native = context_.proc<PFN_vkCmdBindDescriptorSets2>(device,name);
    if (native) native(cmd,info);
}

void BindingCommands::push_constants2(VkCommandBuffer cmd, const VkPushConstantsInfo* info, const char* name) {
    if (vkfix::MultiviewCommands::get().unsupported(cmd)) return;
    track_push2(cmd,info);
    const auto device = context_.device_for_command(context_.owner,cmd);
    auto native = context_.proc<PFN_vkCmdPushConstants2>(device,name);
    if (native) native(cmd,info);
}

void BindingCommands::bind_index2(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType type, const char* name) {
    if (vkfix::MultiviewCommands::get().unsupported(cmd)) return;
    VertexStoreEmulator::get().bind_index(cmd,buffer,offset,type,size,name);
    const auto device = context_.device_for_command(context_.owner,cmd);
    auto native = context_.proc<PFN_vkCmdBindIndexBuffer2>(device,name);
    if (native) native(cmd,buffer,offset,size,type);
}

void BindingCommands::set_primitive_restart_index(VkCommandBuffer cmd, uint32_t index) {
    const auto device = context_.device_for_command(context_.owner, cmd);
    const auto native = context_.proc<PFN_vkCmdSetPrimitiveRestartIndexEXT>(device, "vkCmdSetPrimitiveRestartIndexEXT");
    if (!native) return;
    const auto record = [=](VkCommandBuffer target, uint32_t) {
        VertexStoreEmulator::get().primitive_restart_index(target, index);
        native(target, index);
        return VK_SUCCESS;
    };
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] { return record; })) return;
    record(cmd, 0);
}

void BindingCommands::set_primitive_restart_enable(VkCommandBuffer cmd, VkBool32 enabled, const char* name) {
    const auto device = context_.device_for_command(context_.owner, cmd);
    const auto native = context_.proc<PFN_vkCmdSetPrimitiveRestartEnable>(device, name);
    if (!native) return;
    const auto record = [=](VkCommandBuffer target, uint32_t) {
        VertexStoreEmulator::get().primitive_restart_enable(target, enabled, native);
        native(target, enabled);
        return VK_SUCCESS;
    };
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] { return record; })) return;
    record(cmd, 0);
}

void BindingCommands::set_primitive_topology(VkCommandBuffer cmd, VkPrimitiveTopology topology, const char* name) {
    const auto device = context_.device_for_command(context_.owner, cmd);
    const auto native = context_.proc<PFN_vkCmdSetPrimitiveTopology>(device, name);
    if (!native) return;
    const auto record = [=](VkCommandBuffer target, uint32_t) {
        VertexStoreEmulator::get().primitive_topology(target, topology, native);
        native(target, topology);
        return VK_SUCCESS;
    };
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] { return record; })) return;
    record(cmd, 0);
}

void BindingCommands::set_vertex_input(VkCommandBuffer cmd, uint32_t binding_count,
    const VkVertexInputBindingDescription2EXT* bindings, uint32_t attribute_count,
    const VkVertexInputAttributeDescription2EXT* attributes) {
    const auto device = context_.device_for_command(context_.owner, cmd);
    const auto native = context_.proc<PFN_vkCmdSetVertexInputEXT>(device, "vkCmdSetVertexInputEXT");
    if (!native) return;
    const auto record = [native](VkCommandBuffer target, uint32_t bc,
        const VkVertexInputBindingDescription2EXT* b, uint32_t ac, const VkVertexInputAttributeDescription2EXT* a) {
        VertexStoreEmulator::get().vertex_input(target, bc, b, ac, a);
        native(target, bc, b, ac, a);
        return VK_SUCCESS;
    };
    if (vkfix::MultiviewCommands::get().capture(cmd, true, [=] {
        std::vector<VkVertexInputBindingDescription2EXT> owned_bindings;
        std::vector<VkVertexInputAttributeDescription2EXT> owned_attributes;
        if (binding_count) owned_bindings.assign(bindings, bindings + binding_count);
        if (attribute_count) owned_attributes.assign(attributes, attributes + attribute_count);
        return [record, binding_count, attribute_count, b = std::move(owned_bindings), a = std::move(owned_attributes)](
            VkCommandBuffer target, uint32_t) {
            return record(target, binding_count, b.data(), attribute_count, a.data());
        };
    })) return;
    record(cmd, binding_count, bindings, attribute_count, attributes);
}

void BindingCommands::set_scissor(VkCommandBuffer commandBuffer, uint32_t firstScissor, uint32_t scissorCount, const VkRect2D* pScissors) {
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto device = backend.device;
    auto fn = backend.native->CmdSetScissor ? backend.native->CmdSetScissor : context_.proc<PFN_vkCmdSetScissor>(device,"vkCmdSetScissor");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        std::vector<VkRect2D> owned; if (scissorCount) owned.assign(pScissors, pScissors + scissorCount);
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            VertexStoreEmulator::get().scissor(target, firstScissor, scissorCount, owned.data());
            fn(target, firstScissor, scissorCount, owned.data());
            vkfix::DiscardStateRepair::get().scissor(device, target, firstScissor, scissorCount, owned.data());
            return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) {
        VertexStoreEmulator::get().scissor(commandBuffer, firstScissor, scissorCount, pScissors);
        fn(commandBuffer, firstScissor, scissorCount, pScissors);
        vkfix::DiscardStateRepair::get().scissor(device, commandBuffer, firstScissor, scissorCount, pScissors);
    }
}
void BindingCommands::blend_constants(VkCommandBuffer commandBuffer, const float blendConstants[4]) {
    auto device = context_.device_for_command(context_.owner,commandBuffer);
    auto fn = context_.proc<PFN_vkCmdSetBlendConstants>(device,"vkCmdSetBlendConstants");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        std::array<float, 4> owned; std::memcpy(owned.data(), blendConstants, sizeof(owned));
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            fn(target, owned.data()); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) fn(commandBuffer, blendConstants);
}

void BindingCommands::depth_bias(VkCommandBuffer commandBuffer, float depthBiasConstantFactor, float depthBiasClamp, float depthBiasSlopeFactor) {
    auto device = context_.device_for_command(context_.owner,commandBuffer);
    auto fn = context_.proc<PFN_vkCmdSetDepthBias>(device,"vkCmdSetDepthBias");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            fn(target, depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) fn(commandBuffer, depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor);
}

void BindingCommands::depth_bounds(VkCommandBuffer commandBuffer, float minDepthBounds, float maxDepthBounds) {
    auto device = context_.device_for_command(context_.owner,commandBuffer);
    auto fn = context_.proc<PFN_vkCmdSetDepthBounds>(device,"vkCmdSetDepthBounds");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            fn(target, minDepthBounds, maxDepthBounds); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) fn(commandBuffer, minDepthBounds, maxDepthBounds);
}

void BindingCommands::line_width(VkCommandBuffer commandBuffer, float lineWidth) {
    auto device = context_.device_for_command(context_.owner,commandBuffer);
    auto fn = context_.proc<PFN_vkCmdSetLineWidth>(device,"vkCmdSetLineWidth");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            fn(target, lineWidth); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) fn(commandBuffer, lineWidth);
}

void BindingCommands::stencil_compare_mask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t compareMask) {
    auto device = context_.device_for_command(context_.owner,commandBuffer);
    auto fn = context_.proc<PFN_vkCmdSetStencilCompareMask>(device,"vkCmdSetStencilCompareMask");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            fn(target, faceMask, compareMask); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) fn(commandBuffer, faceMask, compareMask);
}

void BindingCommands::stencil_reference(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t reference) {
    auto device = context_.device_for_command(context_.owner,commandBuffer);
    auto fn = context_.proc<PFN_vkCmdSetStencilReference>(device,"vkCmdSetStencilReference");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            fn(target, faceMask, reference); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) fn(commandBuffer, faceMask, reference);
}

void BindingCommands::stencil_write_mask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t writeMask) {
    auto device = context_.device_for_command(context_.owner,commandBuffer);
    auto fn = context_.proc<PFN_vkCmdSetStencilWriteMask>(device,"vkCmdSetStencilWriteMask");
    if (vkfix::MultiviewCommands::get().capture(commandBuffer, true, [=] {
        return [=](VkCommandBuffer target, uint32_t) {
            if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
            TBDRBarrierOptimizer::get().on_cmd_action(target);
            fn(target, faceMask, writeMask); return VK_SUCCESS;
        };
    })) return;
    TBDRBarrierOptimizer::get().on_cmd_action(commandBuffer);
    if (fn) fn(commandBuffer, faceMask, writeMask);
}
}
