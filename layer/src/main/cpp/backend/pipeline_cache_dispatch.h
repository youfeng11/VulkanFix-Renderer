#pragma once
#include "device_proc.h"

namespace vkfix::backend {
// Owned by each persistent cache; no resolver context survives initialization.
struct PipelineCacheDispatch {
    VkDevice device{};
    PFN_vkCreatePipelineCache create = nullptr;
    PFN_vkDestroyPipelineCache destroy = nullptr;
    PFN_vkGetPipelineCacheData data = nullptr;
    PFN_vkMergePipelineCaches merge = nullptr;
};
PipelineCacheDispatch load_pipeline_cache_dispatch(VkDevice, DeviceProcResolver, void* context);
}
