#include "pipeline_resources.h"
#include "core/input_pnext_copy.h"
#include "core/layer_module.h"
#include "core/vertex_store_emulator.h"
#include "pipeline_cache_manager.h"
#include "core/discard_state_repair.h"
#include "core/multiview_pipelines.h"
namespace vkfix::runtime {
VkResult PipelineResources::create_graphics(
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator,
    VkPipeline* pPipelines
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult emulated_result = VK_SUCCESS;
    if (VertexStoreEmulator::get().create_pipelines(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines, emulated_result)) return emulated_result;

    const auto& dt = (*context_.native);
    PFN_vkCreateGraphicsPipelines real_fn = dt.CreateGraphicsPipelines;
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCreateGraphicsPipelines>(device,"vkCreateGraphicsPipelines");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    VkPipelineCache effectiveCache = PipelineCacheManager::get().prepare_pipeline_cache(device, pipelineCache);

    // Hold shared access to the layer's internal cache for the entire call so the
    // background flusher can never query/flush the same VkPipelineCache at the
    // same time (Vulkan requires external synchronization on cache host access).
    auto cacheGuard = PipelineCacheManager::get().lock_cache_for_creation(device, effectiveCache);

    if (!context_.compatibility_enabled || createInfoCount == 0 || !pCreateInfos) {
        VkResult res = real_fn(device, effectiveCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
        vkfix::DiscardStateRepair::get().remember_pipelines(device, createInfoCount, pCreateInfos, pPipelines);
        if (res == VK_SUCCESS) {
            PipelineCacheManager::get().on_pipelines_created(device, effectiveCache, createInfoCount);
        }
        return res;
    }

    // Fast-path scan: Check if ANY module requires interception for this pipeline batch
    bool needs_interception = false;
    if (context_.fill_module && context_.fill_module->is_enabled() && context_.fill_module->needs_pipeline_interception(device, createInfoCount, pCreateInfos)) {
        needs_interception = true;
    } else if (context_.divisor_module && context_.divisor_module->is_enabled() && context_.divisor_module->needs_pipeline_interception(device, createInfoCount, pCreateInfos)) {
        needs_interception = true;
    } else if (context_.rendering_module && context_.rendering_module->is_enabled() && context_.rendering_module->needs_pipeline_interception(device, createInfoCount, pCreateInfos)) {
        needs_interception = true;
    } else if (context_.viewport_module && context_.viewport_module->is_enabled() && context_.viewport_module->needs_pipeline_interception(device, createInfoCount, pCreateInfos)) {
        needs_interception = true;
    }

    // FAST-PATH: Zero heap allocations, zero copies!
    if (!needs_interception) {
        VkResult res = real_fn(device, effectiveCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
        vkfix::DiscardStateRepair::get().remember_pipelines(device, createInfoCount, pCreateInfos, pPipelines);
        if (res == VK_SUCCESS) {
            PipelineCacheManager::get().on_pipelines_created(device, effectiveCache, createInfoCount);
        }
        return res;
    }

    // Small Buffer Optimization: use stack allocation for common small batches (<= 16 pipelines)
    constexpr uint32_t SBO_LIMIT = 16;
    VkGraphicsPipelineCreateInfo stackInfos[SBO_LIMIT];
    VkPipelineVertexInputStateCreateInfo stackVIStates[SBO_LIMIT];

    VkGraphicsPipelineCreateInfo* modInfos = (createInfoCount <= SBO_LIMIT) ?
        stackInfos : (VkGraphicsPipelineCreateInfo*) malloc(sizeof(VkGraphicsPipelineCreateInfo) * createInfoCount);
    if (!modInfos) return VK_ERROR_OUT_OF_HOST_MEMORY;

    VkPipelineVertexInputStateCreateInfo* modVIStates = (createInfoCount <= SBO_LIMIT) ?
        stackVIStates : (VkPipelineVertexInputStateCreateInfo*) malloc(sizeof(VkPipelineVertexInputStateCreateInfo) * createInfoCount);
    if (!modVIStates) {
        if (modInfos != stackInfos) free(modInfos);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    memcpy(modInfos, pCreateInfos, sizeof(VkGraphicsPipelineCreateInfo) * createInfoCount);

    std::vector<void*> allocationsToFree;

    for (uint32_t i = 0; i < createInfoCount; i++) {
        if (modInfos[i].pVertexInputState) {
            modVIStates[i] = *modInfos[i].pVertexInputState;
        }
        if (context_.fill_module && context_.fill_module->is_enabled()) {
            context_.fill_module->on_modify_pipeline_create_info(device, i, modInfos[i], modVIStates[i], allocationsToFree);
        }
        if (context_.divisor_module && context_.divisor_module->is_enabled()) {
            context_.divisor_module->on_modify_pipeline_create_info(device, i, modInfos[i], modVIStates[i], allocationsToFree);
        }
        if (context_.rendering_module && context_.rendering_module->is_enabled()) {
            context_.rendering_module->on_modify_pipeline_create_info(device, i, modInfos[i], modVIStates[i], allocationsToFree);
        }
        if (context_.viewport_module && context_.viewport_module->is_enabled()) {
            context_.viewport_module->on_modify_pipeline_create_info(device, i, modInfos[i], modVIStates[i], allocationsToFree);
        }
    }

    VkResult res = real_fn(device, effectiveCache, createInfoCount, modInfos, pAllocator, pPipelines);
    vkfix::DiscardStateRepair::get().remember_pipelines(device, createInfoCount, modInfos, pPipelines);

    // Vulkan can return live handles for a subset of a failed batch. Complete
    // every pending divisor record, including failures and early-return slots.
    if (context_.observers) for (const auto &mod : *context_.observers) {
        if (mod->is_enabled())
            mod->on_post_create_graphics_pipelines(device, createInfoCount, modInfos, pPipelines, effectiveCache);
    }
    if (res == VK_SUCCESS && pPipelines) {
        PipelineCacheManager::get().on_pipelines_created(device, effectiveCache, createInfoCount);
    } else if (res != VK_SUCCESS) {
        LOGE("vkCreateGraphicsPipelines failed with VkResult: %d", res);
    }

    for (void* ptr : allocationsToFree) {
        free(ptr);
    }
    if (modVIStates != stackVIStates) free(modVIStates);
    if (modInfos != stackInfos) free(modInfos);

    return res;
}

VkResult PipelineResources::create_compute(
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkComputePipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator,
    VkPipeline* pPipelines
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = (*context_.native);
    PFN_vkCreateComputePipelines real_fn = dt.CreateComputePipelines ? dt.CreateComputePipelines :
        context_.proc<PFN_vkCreateComputePipelines>(device,"vkCreateComputePipelines");
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    VkPipelineCache effectiveCache = PipelineCacheManager::get().prepare_pipeline_cache(device, pipelineCache);
    auto cacheGuard = PipelineCacheManager::get().lock_cache_for_creation(device, effectiveCache);
    std::vector<VkComputePipelineCreateInfo> nativeInfos;
    std::vector<InputPNextCopy> chains;
    if (context_.dispatch_module && context_.dispatch_module->is_enabled() && pCreateInfos && createInfoCount) {
        try {
            nativeInfos.assign(pCreateInfos, pCreateInfos + createInfoCount);
            const bool emulated = !context_.dispatch_module->is_device_native(device);
            for (uint32_t i = 0; i < createInfoCount; ++i) {
                auto& info = nativeInfos[i];
                context_.dispatch_module->on_modify_compute_pipeline_create_info(device, info);
                if (!emulated || !info.pNext) continue;
                if (chains.empty()) chains.resize(createInfoCount);
                const auto status = chains[i].compute_dispatch_chain(info.pNext, info.pNext);
                if (status != VK_SUCCESS) {
                    std::fill_n(pPipelines, createInfoCount, VK_NULL_HANDLE);
                    return status;
                }
            }
        } catch (const std::bad_alloc&) {
            std::fill_n(pPipelines, createInfoCount, VK_NULL_HANDLE);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    VkResult res = real_fn(device, effectiveCache, createInfoCount,
                          nativeInfos.empty() ? pCreateInfos : nativeInfos.data(), pAllocator, pPipelines);
    if (context_.dispatch_module && context_.dispatch_module->is_enabled())
        context_.dispatch_module->on_post_create_compute_pipelines(
            device, createInfoCount, pCreateInfos, pPipelines);
    if (res == VK_SUCCESS) {
        PipelineCacheManager::get().on_pipelines_created(device, effectiveCache, createInfoCount);
    }
    return res;
}

VkResult PipelineResources::create_cache(
    const VkPipelineCacheCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkPipelineCache* pPipelineCache
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = (*context_.native);
    PFN_vkCreatePipelineCache real_fn = dt.CreatePipelineCache ? dt.CreatePipelineCache :
        context_.proc<PFN_vkCreatePipelineCache>(device,"vkCreatePipelineCache");
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = real_fn(device, pCreateInfo, pAllocator, pPipelineCache);
    if (res == VK_SUCCESS && pPipelineCache && *pPipelineCache != VK_NULL_HANDLE) {
        PipelineCacheManager::get().on_post_create_app_pipeline_cache(device, *pPipelineCache);
    }
    return res;
}

void PipelineResources::destroy_cache(
    VkPipelineCache pipelineCache,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    if (!context_.native) return;
    if (pipelineCache == VK_NULL_HANDLE) return;

    PipelineCacheManager::get().on_pre_destroy_app_pipeline_cache(device, pipelineCache);

    const auto& dt = (*context_.native);
    PFN_vkDestroyPipelineCache real_fn = dt.DestroyPipelineCache ? dt.DestroyPipelineCache :
        context_.proc<PFN_vkDestroyPipelineCache>(device,"vkDestroyPipelineCache");
    if (real_fn) {
        real_fn(device, pipelineCache, pAllocator);
    }
}

VkResult PipelineResources::cache_data(
    VkPipelineCache pipelineCache,
    size_t* pDataSize,
    void* pData
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = (*context_.native);
    PFN_vkGetPipelineCacheData real_fn = dt.GetPipelineCacheData ? dt.GetPipelineCacheData :
        context_.proc<PFN_vkGetPipelineCacheData>(device,"vkGetPipelineCacheData");
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    return real_fn(device, pipelineCache, pDataSize, pData);
}

VkResult PipelineResources::merge_caches(
    VkPipelineCache dstCache,
    uint32_t srcCacheCount,
    const VkPipelineCache* pSrcCaches
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = (*context_.native);
    PFN_vkMergePipelineCaches real_fn = dt.MergePipelineCaches ? dt.MergePipelineCaches :
        context_.proc<PFN_vkMergePipelineCaches>(device,"vkMergePipelineCaches");
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    return real_fn(device, dstCache, srcCacheCount, pSrcCaches);
}

void PipelineResources::destroy(
    VkPipeline pipeline,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    if (!context_.native) return;
    vkfix::MultiviewPipelines::get().forget(device, pipeline);
    vkfix::DiscardStateRepair::get().forget_pipeline(device, pipeline);
    VertexStoreEmulator::get().erase_pipeline(device, pipeline);

    if (context_.divisor_module && context_.divisor_module->is_enabled()) {
        context_.divisor_module->on_destroy_pipeline(device, pipeline);
    }
    if (context_.dispatch_module && context_.dispatch_module->is_enabled()) {
        context_.dispatch_module->on_destroy_pipeline(device, pipeline);
    }
    if (context_.viewport_module && context_.viewport_module->is_enabled())
        context_.viewport_module->on_destroy_pipeline(device, pipeline);

    const auto& dt = (*context_.native);
    if (dt.DestroyPipeline) {
        dt.DestroyPipeline(device, pipeline, pAllocator);
    }
}

}
