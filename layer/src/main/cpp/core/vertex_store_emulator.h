#pragma once
#include "vk_common.h"
#include <memory>
#include <vector>

namespace vkfix {
class MultiviewPassResources;
namespace backend { struct DeviceDispatchTable; }
}

// Compute/replay fallback for devices without native vertex storage support.
class VertexStoreEmulator {
  public:
    struct MemoryStats {
        uint64_t scratch_bytes = 0, peak_scratch_bytes = 0;
        uint64_t total_draws = 0, copied_input_bytes = 0, live_draws = 0, command_buffers = 0;
        uint64_t cloned_set_layouts = 0, cloned_pipeline_layouts = 0;
    };
    static VertexStoreEmulator &get();
    MemoryStats memory_stats(VkDevice device);
    void on_present(VkDevice device);
    bool enabled(VkDevice device);
    void enable(VkDevice device, VkPhysicalDevice physical, bool tess_eval_capture = false,
                bool tess_point_size = false, bool float16 = false, bool int16 = false,
                VkDeviceSize feedback_capture_limit = 0, uint32_t feedback_record_limit = 0,
                bool indirect_first_instance = false, bool address_counters = false, bool geometry_shader = false,
                bool segment_occlusion = false);
    void destroy_device(VkDevice device);
    void shader(VkDevice, VkShaderModule, const VkShaderModuleCreateInfo *);
    void erase_shader(VkDevice, VkShaderModule);
    VkBufferCreateInfo buffer_info(VkDevice, const VkBufferCreateInfo &);
    void buffer(VkDevice, VkBuffer, const VkBufferCreateInfo *);
    void erase_buffer(VkDevice, VkBuffer);
    void set_layout(VkDevice, VkDescriptorSetLayout, const VkDescriptorSetLayoutCreateInfo* native,
                    const VkDescriptorSetLayoutCreateInfo* logical = nullptr);
    void erase_set_layout(VkDevice, VkDescriptorSetLayout);
    void layout(VkDevice, VkPipelineLayout, const VkPipelineLayoutCreateInfo *);
    void erase_layout(VkDevice, VkPipelineLayout);
    void framebuffer(VkDevice, VkFramebuffer, const VkFramebufferCreateInfo*);
    bool create_pipelines(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo *,
                          const VkAllocationCallbacks *, VkPipeline *, VkResult &);
    void erase_pipeline(VkDevice, VkPipeline);
    void allocate_commands(VkDevice, const VkCommandBufferAllocateInfo *, const VkCommandBuffer *);
    void clear_commands(VkCommandBuffer);
    void invalidate_bindings(VkCommandBuffer);
    bool secondary_command_buffer(VkCommandBuffer);
    void free_commands(VkDevice, uint32_t, const VkCommandBuffer *);
    void clear_pool(VkDevice, VkCommandPool);
    void destroy_pool(VkDevice, VkCommandPool);
    void pool(VkDevice, VkCommandPool, uint32_t family);
    void bind_pipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
    void bind_vertices(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer *, const VkDeviceSize *,
                       const VkDeviceSize *strides = nullptr, const VkDeviceSize *sizes = nullptr);
    void bind_feedback(VkCommandBuffer, uint32_t first, uint32_t count, const VkBuffer*, const VkDeviceSize*, const VkDeviceSize*);
    void bind_feedback(VkCommandBuffer, uint32_t first, uint32_t count, const VkBindTransformFeedbackBuffer2InfoEXT*,
                       PFN_vkCmdBindTransformFeedbackBuffers2EXT);
    bool defer_feedback(VkCommandBuffer, uint32_t first, uint32_t count, const VkBuffer*, const VkDeviceSize*,
                        PFN_vkCmdBeginTransformFeedbackEXT);
    bool defer_feedback(VkCommandBuffer, uint32_t first, uint32_t count, const VkBindTransformFeedbackBuffer2InfoEXT*,
                        PFN_vkCmdBeginTransformFeedback2EXT);
    bool finish_feedback(VkCommandBuffer, uint32_t first, uint32_t count, const VkBuffer*,
                         const VkDeviceSize*, PFN_vkCmdEndTransformFeedbackEXT);
    bool finish_feedback(VkCommandBuffer, uint32_t first, uint32_t count, const VkBindTransformFeedbackBuffer2InfoEXT*,
                         PFN_vkCmdEndTransformFeedback2EXT);
    void bind_index(VkCommandBuffer, VkBuffer, VkDeviceSize, VkIndexType,
                    VkDeviceSize size = VK_WHOLE_SIZE, const char* sized_command = nullptr);
    void primitive_restart_index(VkCommandBuffer, uint32_t index);
    void primitive_restart_enable(VkCommandBuffer, VkBool32 enabled, PFN_vkCmdSetPrimitiveRestartEnable native);
    void primitive_topology(VkCommandBuffer, VkPrimitiveTopology topology, PFN_vkCmdSetPrimitiveTopology native);
    void vertex_input(VkCommandBuffer, uint32_t binding_count, const VkVertexInputBindingDescription2EXT*,
                      uint32_t attribute_count, const VkVertexInputAttributeDescription2EXT*);
    void bind_sets(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t,
                   const VkDescriptorSet *, uint32_t, const uint32_t *);
    void push(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t,
              const void *);
    void viewport(VkCommandBuffer, uint32_t first, uint32_t count, const VkViewport*,
                  const char* with_count = nullptr);
    void scissor(VkCommandBuffer, uint32_t first, uint32_t count, const VkRect2D*,
                 const char* with_count = nullptr);
    const VkRenderingInfo *begin_rendering(VkCommandBuffer, const VkRenderingInfo *, bool depth_stencil_resolve_supported);
    bool end_rendering(VkCommandBuffer);
    VkRenderPass begin_legacy_rendering(VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents,
                                        bool native_render_pass2, bool resolved_framebuffer,
                                        const vkfix::backend::DeviceDispatchTable&,
                                        std::shared_ptr<vkfix::MultiviewPassResources>);
    bool end_legacy_rendering(VkCommandBuffer, const VkSubpassEndInfo* = nullptr);
    void occlusion_query_pool(VkDevice, VkQueryPool, uint32_t count);
    bool segmented_occlusion(VkCommandBuffer, VkQueryPool, uint32_t query, bool begin, VkQueryControlFlags flags = 0);
    void reset_occlusion_totals(VkDevice, VkCommandBuffer, VkQueryPool, uint32_t first, uint32_t count);
    bool segmented_occlusion_results(VkDevice, VkQueryPool, uint32_t first, uint32_t count, size_t size,
        void* data, VkDeviceSize stride, VkQueryResultFlags, PFN_vkGetQueryPoolResults, VkResult&);
    bool copy_segmented_occlusion(VkCommandBuffer, VkQueryPool, uint32_t first, uint32_t count,
                                  VkBuffer, VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags);
    void query(VkCommandBuffer, bool active, VkQueryPool pool = VK_NULL_HANDLE, uint32_t index = 0);
    VkConditionalRenderingBeginInfoEXT begin_conditional(VkCommandBuffer, const VkConditionalRenderingBeginInfoEXT&);
    void end_conditional(VkCommandBuffer);
    bool conditional_active(VkCommandBuffer);
    bool relocate_occlusion(VkCommandBuffer, VkQueryPool, uint32_t index, bool begin,
                            VkQueryControlFlags flags = 0);
    void close_deferred_occlusion(VkCommandBuffer);
    bool draw(VkCommandBuffer, uint32_t count, uint32_t instances, uint32_t first,
              int32_t vertex_offset, uint32_t first_instance, bool indexed);
    bool draw_multi(VkCommandBuffer, uint32_t draw_count, const void* draws, uint32_t instances,
                    uint32_t first_instance, uint32_t stride, bool indexed,
                    const int32_t* shared_vertex_offset = nullptr);
    bool draw_indirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t count, uint32_t stride,
                       bool indexed, VkBuffer count_buffer = VK_NULL_HANDLE,
                       VkDeviceSize count_offset = 0);
    bool draw_indirect_byte_count(VkCommandBuffer, uint32_t instances, uint32_t first_instance,
                                  VkBuffer, VkDeviceSize offset, uint32_t counter_offset, uint32_t vertex_stride,
                                  const VkDeviceAddressRangeKHR* counter_address = nullptr);
    void unsupported(VkCommandBuffer, const char *reason);
    VkResult recording_error(VkCommandBuffer);

  private:
    struct IndirectDraw;
    struct FeedbackEnd;
    bool finish_feedback(VkCommandBuffer, const FeedbackEnd&);
    bool record_draw(VkCommandBuffer, uint32_t count, uint32_t instances, uint32_t first,
                     int32_t vertex_offset, uint32_t first_instance, bool indexed,
                     const IndirectDraw*, uint32_t draw_index = 0);
    VertexStoreEmulator();
    ~VertexStoreEmulator();
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Read-only diagnostics for regression runners and native debugging tools.
extern "C" VK_LAYER_EXPORT VkBool32
vulkanfixGetVertexStoreMemoryStats(VkDevice device, VertexStoreEmulator::MemoryStats *out);
