#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>
class IVulkanLayerModule;
namespace vkfix { class InputPNextCopy; }
namespace vkfix::runtime {
// Layer-owned callbacks are deliberately distinct from raw backend functions:
// private shader variants must pass through shader registration and emulators.
struct PipelinePreparationDevice {
    VkDevice device{};
    uint32_t shader_routes = 0;
    bool replay_attachments = false;
    IVulkanLayerModule* rendering_module = nullptr;
    PFN_vkCreateShaderModule create_shader = nullptr;
    PFN_vkDestroyShaderModule destroy_shader = nullptr;
    PFN_vkCreateGraphicsPipelines create_graphics_variant = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCreateGraphicsPipelines submit_graphics = nullptr;
    PFN_vkCreateComputePipelines submit_compute = nullptr;
};
class PipelinePreparation {
public:
    explicit PipelinePreparation(PipelinePreparationDevice device) : context_(device) {}
    VkResult create_graphics(VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
    VkResult create_compute(VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
private:
    VkResult prepare_multiview(uint32_t, const VkGraphicsPipelineCreateInfo*,
        std::vector<VkGraphicsPipelineCreateInfo>&, std::vector<InputPNextCopy>&);
    PipelinePreparationDevice context_;
};
}
