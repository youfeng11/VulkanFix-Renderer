#include "pipeline_cache_dispatch.h"

namespace vkfix::backend {
PipelineCacheDispatch load_pipeline_cache_dispatch(VkDevice device, DeviceProcResolver resolve, void* context) {
    PipelineCacheDispatch result;
    result.device = device;
    if (!device || !resolve) return result;
    result.create = reinterpret_cast<PFN_vkCreatePipelineCache>(resolve(context, device, "vkCreatePipelineCache"));
    result.destroy = reinterpret_cast<PFN_vkDestroyPipelineCache>(resolve(context, device, "vkDestroyPipelineCache"));
    result.data = reinterpret_cast<PFN_vkGetPipelineCacheData>(resolve(context, device, "vkGetPipelineCacheData"));
    result.merge = reinterpret_cast<PFN_vkMergePipelineCaches>(resolve(context, device, "vkMergePipelineCaches"));
    return result;
}
}
