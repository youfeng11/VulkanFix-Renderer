#include "pipeline_preparation.h"
#include "core/specialized_shader_stages.h"
#include "core/multiview_pipelines.h"
#include "core/vertex_store_emulator.h"
#include "backend/shader_capabilities.h"
#include "modules/vulkan_1_3/dynamic_rendering.h"
#include <algorithm>
#include <new>

namespace vkfix::runtime {
VkResult PipelinePreparation::prepare_multiview(uint32_t count,
    const VkGraphicsPipelineCreateInfo* infos, std::vector<VkGraphicsPipelineCreateInfo>& prepared,
    std::vector<vkfix::InputPNextCopy>& chains) {
    const auto& context = context_;
    const auto device = context.device;
    if (!infos || !context.rendering_module || !context.rendering_module->is_enabled() ||
        (!context.replay_attachments && !VertexStoreEmulator::get().enabled(device)))
        return VK_SUCCESS;
    try {
        auto module = static_cast<DynamicRenderingModule*>(context.rendering_module);
        for (uint32_t i = 0; i < count; ++i) {
            VkRenderPass pass{};
            const auto result = module->prepare_software_multiview_pipeline(device, infos[i], pass);
            if (result != VK_SUCCESS) return result;
            if (!pass) continue;
            if (prepared.empty()) { prepared.assign(infos, infos + count); chains.resize(count); }
            const auto copied = chains[i].copy(infos[i].pNext, vkfix::InputChainKind::GraphicsPipeline,
                false, VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
            if (copied != VK_SUCCESS) return copied;
            prepared[i].renderPass = pass;
            prepared[i].subpass = 0;
            prepared[i].pNext = chains[i].head();
        }
        return VK_SUCCESS;
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
}

VkResult PipelinePreparation::create_graphics(
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator,
    VkPipeline* pPipelines
) {
    const auto device = context_.device;
    // Normalize dynamic view masks before the default shader specialization
    // can replace ViewIndex with zero. The original stages feed every view.
    std::vector<VkGraphicsPipelineCreateInfo> prepared;
    std::vector<vkfix::InputPNextCopy> chains;
    const auto prepared_result = prepare_multiview(createInfoCount, pCreateInfos, prepared, chains);
    if (prepared_result != VK_SUCCESS) {
        if (pPipelines) std::fill_n(pPipelines, createInfoCount, VK_NULL_HANDLE);
        return prepared_result;
    }
    if (!prepared.empty()) pCreateInfos = prepared.data();
    VkResult multiview_result = VK_SUCCESS;
    if (vkfix::MultiviewPipelines::get().create(device, pipelineCache, createInfoCount,
        pCreateInfos, pAllocator, pPipelines, multiview_result, context_.create_graphics_variant,
        context_.destroy_pipeline, context_.create_shader, context_.destroy_shader,
        context_.shader_routes)) return multiview_result;
    const bool native_group = (context_.shader_routes & vkfix::NativeDeviceGroup) != 0;
    // Input aspects and tessellation domain origin share maintenance2's route.
    const bool native_origin = (context_.shader_routes & vkfix::NativeInputAttachmentAspects) != 0;
    vkfix::SpecializedShaderStages stages(device,context_.create_shader,context_.destroy_shader,std::nullopt,native_group,native_origin);
    VkResult result;
    try {
        result=stages.prepare(createInfoCount,pCreateInfos);
    } catch (const std::bad_alloc&) {
        result=VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (result!=VK_SUCCESS) {
        if (pPipelines) std::fill_n(pPipelines,createInfoCount,VK_NULL_HANDLE);
        return result;
    }
    return context_.submit_graphics(
        device, pipelineCache, createInfoCount, stages.graphics(pCreateInfos), pAllocator, pPipelines);
}

VkResult PipelinePreparation::create_compute(
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkComputePipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator,
    VkPipeline* pPipelines
) {
    const auto device = context_.device;
    vkfix::SpecializedShaderStages stages(device,context_.create_shader,context_.destroy_shader);
    VkResult result;
    try {
        result=stages.prepare(createInfoCount,pCreateInfos);
    } catch (const std::bad_alloc&) {
        result=VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (result!=VK_SUCCESS) {
        if (pPipelines) std::fill_n(pPipelines,createInfoCount,VK_NULL_HANDLE);
        return result;
    }
    return context_.submit_compute(
        device, pipelineCache, createInfoCount, stages.compute(pCreateInfos), pAllocator, pPipelines);
}
}
