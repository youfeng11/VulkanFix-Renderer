#pragma once

#include "layer_module.h"
#include "state/compute_stage_snapshot.h"
#include <array>
#include <map>
namespace vkfix::backend { struct DeviceDispatchTable; }
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

class DispatchBaseModule : public IVulkanLayerModule {
public:
    DispatchBaseModule() = default;
    const char* get_name() const override { return "VK_FEATURE_dispatchBase"; }
    bool is_enabled() const override { return true; }
    bool is_device_native(VkDevice device) override;
    // Supplied after native device creation and Core/KHR route resolution.
    void set_native_route(VkDevice device, bool available);

    void on_post_create_device(VkPhysicalDevice physicalDevice, VkDevice device,
                               VkResult result, void* pUserData) override;
    void on_destroy_device(VkDevice device) override;
    void on_modify_compute_pipeline_create_info(VkDevice, VkComputePipelineCreateInfo&) override;
    void on_post_create_pipeline_layout(VkDevice, const VkPipelineLayoutCreateInfo*, VkResult, VkPipelineLayout) override;
    void on_destroy_pipeline_layout(VkDevice, VkPipelineLayout) override;
    void on_post_create_compute_pipelines(
        VkDevice device, uint32_t count,
        const VkComputePipelineCreateInfo* pCreateInfos,
        const VkPipeline* pPipelines) override;
    void on_destroy_pipeline(VkDevice device, VkPipeline pipeline) override;
    void on_begin_command_buffer(VkCommandBuffer commandBuffer,
                                 const VkCommandBufferBeginInfo*) override;
    void on_reset_command_buffer(VkCommandBuffer commandBuffer,
                                 VkCommandBufferResetFlags) override;
    void on_free_command_buffers(VkDevice, uint32_t, const VkCommandBuffer*) override;
    void forget_bound_pipeline(VkCommandBuffer);
    VkResult command_recording_error(VkCommandBuffer) override;
    void on_cmd_bind_pipeline(VkCommandBuffer commandBuffer,
                              VkPipelineBindPoint bindPoint, VkPipeline pipeline) override;
    bool on_cmd_dispatch_base(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                              uint32_t baseGroupY, uint32_t baseGroupZ,
                              uint32_t groupCountX, uint32_t groupCountY,
                              uint32_t groupCountZ) override;

private:
    struct Recording {
        VkDevice device{};
        VkPipeline pipeline{};
        VkResult error = VK_SUCCESS;
    };
    struct RetainedLayout {
        VkDevice device{};
        std::shared_ptr<const vkfix::backend::DeviceDispatchTable> native;
        VkPipelineLayout handle{};
        VkResult result = VK_ERROR_INITIALIZATION_FAILED;
        ~RetainedLayout();
    };
    struct ComputeInfo {
        std::shared_ptr<RetainedLayout> layout;
        VkPipelineCreateFlags flags = 0;
        std::optional<VkPipelineCreateFlags2> flags2;
        std::optional<VkPipelineRobustnessCreateInfo> robustness;
        explicit ComputeInfo(const VkPipelineShaderStageCreateInfo& source) : stage(source) {}
        vkfix::state::ComputeStageSnapshot stage;
        std::shared_ptr<const std::vector<uint32_t>> code;
    };
    struct PipelineRecord {
        explicit PipelineRecord(const VkPipelineShaderStageCreateInfo& stage) : info(stage) {}
        ComputeInfo info;
        std::map<std::array<uint32_t,3>,VkPipeline> variants;
        ~PipelineRecord();
    };
    struct DeviceObjects {
        bool emulate = false;
        std::unordered_map<VkPipeline,std::shared_ptr<PipelineRecord>> pipelines;
        std::unordered_map<VkPipelineLayout,std::shared_ptr<RetainedLayout>> layouts;
    };
    bool is_emulating(VkDevice device) const;
    VkPipeline variant_for(VkDevice device, VkPipeline pipeline,
                           const uint32_t base[3], bool* no_offset, VkResult& result);

    mutable std::mutex m_mutex;
    std::unordered_map<VkDevice,DeviceObjects> m_devices;
    std::unordered_map<VkCommandBuffer, Recording> m_recordings;
};
