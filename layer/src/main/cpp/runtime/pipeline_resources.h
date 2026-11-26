#pragma once
#include "device_context.h"
#include <memory>
#include <vector>
class IVulkanLayerModule;
namespace vkfix::runtime {
struct PipelineResourceDevice : DeviceContext {
    bool compatibility_enabled = false;
    IVulkanLayerModule* fill_module = nullptr;
    IVulkanLayerModule* divisor_module = nullptr;
    IVulkanLayerModule* rendering_module = nullptr;
    IVulkanLayerModule* viewport_module = nullptr;
    IVulkanLayerModule* dispatch_module = nullptr;
    // Borrowed for this immediate call, preserving registration order. Module
    // registration and ownership stay in the coordinator, not the service.
    const std::vector<std::unique_ptr<IVulkanLayerModule>>* observers = nullptr;
};
class PipelineResources {
public:
    explicit PipelineResources(PipelineResourceDevice device) : context_(device) {}
    VkResult create_graphics(VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
    VkResult create_compute(VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
    void destroy(VkPipeline, const VkAllocationCallbacks*);
    VkResult create_cache(const VkPipelineCacheCreateInfo*, const VkAllocationCallbacks*, VkPipelineCache*);
    void destroy_cache(VkPipelineCache, const VkAllocationCallbacks*);
    VkResult cache_data(VkPipelineCache, size_t*, void*);
    VkResult merge_caches(VkPipelineCache, uint32_t, const VkPipelineCache*);
private:
    PipelineResourceDevice context_;
};
}
