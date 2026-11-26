#include "core/layer_manager.h"
extern "C" {
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache,
    uint32_t count, const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return LayerManager::get().create_graphics_pipelines(device,cache,count,infos,allocator,pipelines);
}
VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateComputePipelines(VkDevice device, VkPipelineCache cache,
    uint32_t count, const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return LayerManager::get().create_compute_pipelines(device,cache,count,infos,allocator,pipelines);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreatePipelineCache(
    VkDevice device,
    const VkPipelineCacheCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkPipelineCache* pPipelineCache
) {
    return LayerManager::get().dispatch_create_pipeline_cache(
        device, pCreateInfo, pAllocator, pPipelineCache);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyPipelineCache(
    VkDevice device,
    VkPipelineCache pipelineCache,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_pipeline_cache(
        device, pipelineCache, pAllocator);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkGetPipelineCacheData(
    VkDevice device,
    VkPipelineCache pipelineCache,
    size_t* pDataSize,
    void* pData
) {
    return LayerManager::get().dispatch_get_pipeline_cache_data(
        device, pipelineCache, pDataSize, pData);
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkMergePipelineCaches(
    VkDevice device,
    VkPipelineCache dstCache,
    uint32_t srcCacheCount,
    const VkPipelineCache* pSrcCaches
) {
    return LayerManager::get().dispatch_merge_pipeline_caches(
        device, dstCache, srcCacheCount, pSrcCaches);
}

VK_LAYER_EXPORT void VKAPI_CALL vkDestroyPipeline(
    VkDevice device,
    VkPipeline pipeline,
    const VkAllocationCallbacks* pAllocator
) {
    LayerManager::get().dispatch_destroy_pipeline(device, pipeline, pAllocator);
}
}
