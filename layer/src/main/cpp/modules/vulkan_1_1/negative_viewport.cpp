#include "negative_viewport.h"
#include "runtime/viewport_conversion.h"
#include "core/input_pnext_copy.h"
#include "core/discard_state_repair.h"
#include "layer_manager.h"
#include "runtime/pipeline_cache_manager.h"
#include "shader/viewport_pipeline.h"
#include "shader_module_cache.h"
#include "vk_common.h"

#include <array>
#include <cstring>
#include <vector>

REGISTER_LAYER_MODULE(NegativeViewportModule);

namespace {
bool uses_dynamic_viewport(const VkGraphicsPipelineCreateInfo &createInfo) {
    const auto *dynamic = createInfo.pDynamicState;
    if (!dynamic || !dynamic->pDynamicStates) return false;
    for (uint32_t i = 0; i < dynamic->dynamicStateCount; ++i) {
        if (dynamic->pDynamicStates[i] == VK_DYNAMIC_STATE_VIEWPORT ||
            dynamic->pDynamicStates[i] == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
            return true;
    }
    return false;
}
} // namespace

bool NegativeViewportModule::has_negative_static_viewport(
    const VkGraphicsPipelineCreateInfo &createInfo) const {
    if (!createInfo.pViewportState || !createInfo.pViewportState->pViewports ||
        createInfo.pViewportState->viewportCount == 0 || uses_dynamic_viewport(createInfo))
        return false;
    for (uint32_t i = 0; i < createInfo.pViewportState->viewportCount; ++i)
        if (createInfo.pViewportState->pViewports[i].height < 0.0f) return true;
    return false;
}

bool NegativeViewportModule::has_dynamic_viewport(
    const VkGraphicsPipelineCreateInfo &createInfo) const {
    return createInfo.pViewportState && uses_dynamic_viewport(createInfo) &&
           createInfo.pStages && createInfo.stageCount > 0;
}

void NegativeViewportModule::on_post_create_device(VkPhysicalDevice,
                                                   VkDevice device, VkResult result,
                                                   void *) {
    if (result != VK_SUCCESS || device == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_devices.try_emplace(device);
}

bool NegativeViewportModule::is_device_emulating(VkDevice device) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_devices.count(device) != 0;
}

void NegativeViewportModule::on_destroy_device(VkDevice device) {
    decltype(m_devices)::node_type retired;
    {
        std::lock_guard lock(m_mutex);
        retired = m_devices.extract(device);
        for (auto it = m_recordings.begin(); it != m_recordings.end();) {
            if (it->second.device == device) it = m_recordings.erase(it);
            else ++it;
        }
    }
    if (retired.empty()) return;
    const auto& objects = retired.mapped();
    for (const auto& item : objects.variants)
        if (item.second.handle) objects.destroy_pipeline(device, item.second.handle, nullptr);
    for (const auto& item : objects.pending)
        objects.destroy_shader(device, item.second.module, nullptr);
}

bool NegativeViewportModule::needs_pipeline_interception(
    VkDevice device, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo *pCreateInfos) {
    if (!device || !pCreateInfos) return false;
    if (!is_device_emulating(device)) return false;
    for (uint32_t i = 0; i < createInfoCount; ++i)
        if (has_negative_static_viewport(pCreateInfos[i]) ||
            has_dynamic_viewport(pCreateInfos[i]))
            return true;
    return false;
}

void NegativeViewportModule::on_modify_pipeline_create_info(
    VkDevice device, uint32_t, VkGraphicsPipelineCreateInfo &createInfo,
    VkPipelineVertexInputStateCreateInfo &, std::vector<void *> &allocationsToFree) {
    const bool static_negative = has_negative_static_viewport(createInfo);
    const bool dynamic = has_dynamic_viewport(createInfo);
    if ((!static_negative && !dynamic) || !createInfo.pStages || createInfo.stageCount == 0)
        return;
    const auto position = vkfix::shader::viewport_position_stage(createInfo);
    if (!position) return;
    const auto& stage = createInfo.pStages[position->index];

    std::vector<uint32_t> code;
    if (!vkfix::ShaderModuleCache::get().copy(
            device, stage.module, code))
        return;

    if (!dynamic) {
        using vkfix::shader::StaticViewportAction;
        const auto action = vkfix::shader::static_viewport_action(*createInfo.pViewportState, code);
        if (action == StaticViewportAction::KeepOriginal) return;
        if (action == StaticViewportAction::AdjustUnusedSlots) {
            if (auto* state = vkfix::runtime::copy_positive_height_viewports(*createInfo.pViewportState, allocationsToFree))
                createInfo.pViewportState = state;
            return;
        }
    }

    if (!ShaderRewriter::get().flip_position_y(code,
            stage.pName, position->model)) return;

    VkPipelineShaderStageCreateInfo* stages = nullptr;
    VkPipelineViewportStateCreateInfo* viewport_state = nullptr;
    if (!dynamic) {
        allocationsToFree.reserve(allocationsToFree.size() + 3);
        viewport_state = vkfix::runtime::copy_positive_height_viewports(*createInfo.pViewportState, allocationsToFree);
        if (!viewport_state) return;
        stages = static_cast<VkPipelineShaderStageCreateInfo*>(std::calloc(createInfo.stageCount, sizeof(*stages)));
        if (!stages) return;
        memcpy(stages, createInfo.pStages, sizeof(*stages) * createInfo.stageCount);
        allocationsToFree.push_back(stages);
    }

    VkShaderModuleCreateInfo module_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_ci.codeSize = code.size() * sizeof(uint32_t);
    module_ci.pCode = code.data();
    const auto& native = LayerManager::get().get_dispatch_table(device);
    const auto create = native.CreateShaderModule;
    const auto destroy = native.DestroyShaderModule;
    if (!create || !destroy || (dynamic && (!native.CreateGraphicsPipelines || !native.DestroyPipeline))) return;
    const auto create_pipeline = native.CreateGraphicsPipelines;
    const auto destroy_pipeline = native.DestroyPipeline;
    VkShaderModule patched{};
    if (create(device, &module_ci, nullptr, &patched) != VK_SUCCESS || !patched) return;
    auto remember = [&](Pending pending) {
        try {
            std::lock_guard lock(m_mutex);
            auto& objects = m_devices.at(device);
            objects.destroy_shader = destroy;
            objects.destroy_pipeline = destroy_pipeline;
            objects.create_pipeline = create_pipeline;
            objects.pending.emplace(&createInfo, pending);
        } catch (...) {
            destroy(device, patched, nullptr);
            throw;
        }
    };
    if (dynamic) {
        const bool uses_index = ShaderRewriter::uses_viewport_index(code);
        uint32_t index = UINT32_MAX;
        if (uses_index) ShaderRewriter::constant_viewport_index(code, index);
        remember({patched, true, uses_index, index, stage.stage});
        return;
    }

    remember({patched});
    stages[position->index].module = patched;
    createInfo.pStages = stages;
    createInfo.pViewportState = viewport_state;
}

void NegativeViewportModule::on_post_create_graphics_pipelines(
    VkDevice device, uint32_t count, const VkGraphicsPipelineCreateInfo *pCreateInfos,
    const VkPipeline *pPipelines, VkPipelineCache cache) {
    if (!pCreateInfos) return;
    for (uint32_t i = 0; i < count; ++i) {
        Pending pending{};
        PFN_vkCreateGraphicsPipelines create{};
        PFN_vkDestroyShaderModule destroy{};
        PFN_vkDestroyPipeline destroy_pipeline{};
        {
            std::lock_guard lock(m_mutex);
            auto owner = m_devices.find(device);
            if (owner == m_devices.end()) return;
            auto& objects = owner->second;
            auto node = objects.pending.extract(&pCreateInfos[i]);
            if (node.empty()) continue;
            pending = node.mapped();
            create = objects.create_pipeline;
            destroy = objects.destroy_shader;
            destroy_pipeline = objects.destroy_pipeline;
        }
        if (pending.dynamic_variant && pPipelines && pPipelines[i] && create) {
            VkGraphicsPipelineCreateInfo ci = pCreateInfos[i];
            vkfix::InputPNextCopy private_chain;
            const auto copied = private_chain.private_graphics_chain(ci.pNext, ci.pNext);
            if (copied != VK_SUCCESS) {
                LOGW("NegativeViewport: cannot prepare private pipeline chain (%d)", int(copied));
                destroy(device, pending.module, nullptr);
                continue;
            }
            ci.flags &= ~VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            ci.basePipelineHandle = VK_NULL_HANDLE;
            ci.basePipelineIndex = -1;
            auto *stages = (VkPipelineShaderStageCreateInfo *)malloc(
                sizeof(VkPipelineShaderStageCreateInfo) * ci.stageCount);
            if (stages) {
                memcpy(stages, ci.pStages,
                       sizeof(VkPipelineShaderStageCreateInfo) * ci.stageCount);
                for (uint32_t s = 0; s < ci.stageCount; ++s)
                    if (stages[s].stage == pending.stage) {
                        stages[s].module = pending.module;
                        break;
                    }
                ci.pStages = stages;
                VkPipeline variant = VK_NULL_HANDLE;
                const VkResult variant_result =
                    create(device, cache, 1, &ci, nullptr, &variant);
                if (variant_result != VK_SUCCESS)
                    LOGW("NegativeViewport: dynamic variant creation failed (%d)",
                         int(variant_result));
                free(stages);
                if (variant_result == VK_SUCCESS && variant) {
                    PipelineCacheManager::get().on_pipelines_created(device, cache, 1);
                    try {
                        std::lock_guard lock(m_mutex);
                        m_devices.at(device).variants.emplace(pPipelines[i], Variant{
                            variant, pending.uses_viewport_index, pending.constant_viewport});
                    } catch (...) {
                        destroy_pipeline(device, variant, nullptr);
                        destroy(device, pending.module, nullptr);
                        throw;
                    }
                }
            }
        }
        if (destroy && pending.module) destroy(device, pending.module, nullptr);
    }
}

void NegativeViewportModule::on_destroy_pipeline(VkDevice device, VkPipeline pipeline) {
    VkPipeline variant{};
    PFN_vkDestroyPipeline destroy{};
    {
        std::lock_guard lock(m_mutex);
        auto owner = m_devices.find(device);
        if (owner == m_devices.end()) return;
        auto node = owner->second.variants.extract(pipeline);
        if (node.empty()) return;
        variant = node.mapped().handle;
        destroy = owner->second.destroy_pipeline;
    }
    destroy(device, variant, nullptr);
}

void NegativeViewportModule::on_begin_command_buffer(VkCommandBuffer commandBuffer,
                                                      const VkCommandBufferBeginInfo *) {
    forget_recording(commandBuffer);
}

void NegativeViewportModule::forget_recording(VkCommandBuffer commandBuffer) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_recordings.erase(commandBuffer);
}

void NegativeViewportModule::on_reset_command_buffer(VkCommandBuffer commandBuffer,
                                                      VkCommandBufferResetFlags) {
    forget_recording(commandBuffer);
}

void NegativeViewportModule::on_free_command_buffers(VkDevice, uint32_t count, const VkCommandBuffer* commands) {
    if (commands) for (uint32_t i = 0; i < count; ++i) forget_recording(commands[i]);
}

void NegativeViewportModule::on_cmd_bind_pipeline(VkCommandBuffer commandBuffer,
                                                   VkPipelineBindPoint bindPoint,
                                                   VkPipeline pipeline) {
    if (bindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) return;
    const auto device = LayerManager::get().get_device_for_cmd(commandBuffer);
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& record = m_recordings[commandBuffer];
    record.device = device;
    record.pipeline = pipeline;
}

bool NegativeViewportModule::on_cmd_set_viewport(VkCommandBuffer commandBuffer,
                                                  uint32_t firstViewport, uint32_t count,
                                                  const VkViewport *pViewports) {
    return apply_viewports(commandBuffer, firstViewport, count, pViewports, nullptr);
}

bool NegativeViewportModule::apply_viewports(VkCommandBuffer commandBuffer, uint32_t firstViewport, uint32_t count,
                                            const VkViewport* pViewports, PFN_vkCmdSetViewportWithCount counted) {
    if (!pViewports) return false;
    const auto device = LayerManager::get().get_device_for_cmd(commandBuffer);
    {
        std::lock_guard lock(m_mutex);
        const auto owner = m_devices.find(device);
        if (owner == m_devices.end()) return false;
        const auto record = m_recordings.find(commandBuffer);
        if (record != m_recordings.end() && record->second.pipeline) {
            const auto found = owner->second.variants.find(record->second.pipeline);
            if (found != owner->second.variants.end() && found->second.uses_index &&
                found->second.constant_index == UINT32_MAX &&
                record->second.would_mix(firstViewport, count, pViewports, counted != nullptr)) {
                if (counted) record->second.clear_viewports();
                return false;
            }
        }
    }
    std::array<VkViewport, 4> inline_viewports;
    std::vector<VkViewport> overflow;
    auto* adjusted = inline_viewports.data();
    if (count > inline_viewports.size()) {
        overflow.resize(count);
        adjusted = overflow.data();
    }
    for (uint32_t i = 0; i < count; ++i) adjusted[i] = vkfix::runtime::positive_height_viewport(pViewports[i]);
    if (counted) {
        counted(commandBuffer, count, adjusted);
    } else {
        const auto real = LayerManager::get().get_dispatch_table(device).CmdSetViewport;
        if (!real) return false;
        real(commandBuffer, firstViewport, count, adjusted);
        vkfix::DiscardStateRepair::get().viewport(device, commandBuffer, firstViewport, count, adjusted);
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& record = m_recordings[commandBuffer];
    record.device = device;
    record.update(firstViewport, count, pViewports, counted != nullptr);
    return true;
}

bool NegativeViewportModule::bind_variant(VkCommandBuffer commandBuffer, VkDevice &device,
                                           VkPipeline &original, VkPipeline &variant) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto record = m_recordings.find(commandBuffer);
    if (record == m_recordings.end() || !record->second.flipped_count) return false;
    device = record->second.device;
    original = record->second.pipeline;
    const auto owner = m_devices.find(device);
    if (owner == m_devices.end()) return false;
    const auto found = owner->second.variants.find(original);
    if (found == owner->second.variants.end()) return false;
    if (!record->second.needs_flip(found->second.uses_index, found->second.constant_index)) return false;
    variant = found->second.handle;
    return true;
}

template<class DrawMember, class... Args>
bool NegativeViewportModule::draw_with_variant(VkCommandBuffer command, DrawMember member, Args... args) {
    VkDevice device{};
    VkPipeline original{}, variant{};
    if (!bind_variant(command, device, original, variant)) return false;
    const auto& native = LayerManager::get().get_dispatch_table(device);
    const auto bind = native.CmdBindPipeline;
    const auto draw = native.*member;
    if (!bind || !draw) return false;
    bind(command, VK_PIPELINE_BIND_POINT_GRAPHICS, variant);
    draw(command, args...);
    bind(command, VK_PIPELINE_BIND_POINT_GRAPHICS, original);
    return true;
}

bool NegativeViewportModule::on_cmd_draw(VkCommandBuffer commandBuffer,
                                          uint32_t vertexCount, uint32_t instanceCount,
                                          uint32_t firstVertex, uint32_t firstInstance) {
    return draw_with_variant(commandBuffer, &vkfix::backend::DeviceDispatchTable::CmdDraw,
                             vertexCount, instanceCount, firstVertex, firstInstance);
}

bool NegativeViewportModule::on_cmd_draw_indexed(
    VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
    uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    return draw_with_variant(commandBuffer, &vkfix::backend::DeviceDispatchTable::CmdDrawIndexed,
                             indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}

bool NegativeViewportModule::on_cmd_draw_indirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    uint32_t drawCount, uint32_t stride) {
    return draw_with_variant(commandBuffer, &vkfix::backend::DeviceDispatchTable::CmdDrawIndirect,
                             buffer, offset, drawCount, stride);
}

bool NegativeViewportModule::on_cmd_draw_indexed_indirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    uint32_t drawCount, uint32_t stride) {
    return draw_with_variant(commandBuffer, &vkfix::backend::DeviceDispatchTable::CmdDrawIndexedIndirect,
                             buffer, offset, drawCount, stride);
}

bool NegativeViewportModule::on_cmd_draw_indirect_count(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    return draw_with_variant(commandBuffer, &vkfix::backend::DeviceDispatchTable::CmdDrawIndirectCount,
                             buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}

bool NegativeViewportModule::on_cmd_draw_indexed_indirect_count(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    return draw_with_variant(commandBuffer, &vkfix::backend::DeviceDispatchTable::CmdDrawIndexedIndirectCount,
                             buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}
