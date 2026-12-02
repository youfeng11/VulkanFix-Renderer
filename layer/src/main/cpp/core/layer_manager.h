#ifndef LAYER_MANAGER_H
#define LAYER_MANAGER_H

#include "layer_module.h"
#include "backend/device_dispatch.h"
#include "state/execution_state.h"
#include "policy/image_commands.h"
#include "state/device_state.h"
#include "state/shader_device_state.h"
#include "state/swapchain_state.h"
#include "runtime/device_repairs.h"
#include "backend/shader_capabilities.h"
#include "device_object_key.h"
#include "shader/spirv_extensions.h"
#include <vector>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <atomic>
#include <unordered_set>
#include <unordered_map>
#include <optional>

namespace vkfix { class InputPNextCopy; namespace runtime { struct DeviceContext; struct ImageResourceDevice; struct MemoryResourceDevice; struct DescriptorResourceDevice; struct PipelineResourceDevice; struct ShaderResourceDevice; struct PipelinePreparationDevice; struct CommandResourceDevice; struct QueueExecutionDevice; struct DrawCommandsContext; struct BindingCommandsContext; struct ImageCommandContext; struct SynchronizationCommandsContext; struct RenderPassResourceDevice; struct RenderingCommandsContext; struct DeviceLifecycleContext; struct PhysicalQueryContext; struct HostSyncDevice; struct SamplerResourceDevice; struct QueryResourceDevice; struct InstanceLifecycleContext; struct SwapchainDevice; struct SurfaceContext; struct DeviceAddressContext; struct QueryCommandsContext; struct DebugToolsContext; struct DeviceGroupResourceDevice; } }

using DeviceDispatchTable = vkfix::backend::DeviceDispatchTable;

struct DeviceBypassFlags {
    bool bypass_draw = false;
    bool bypass_multi_draw = false;
    bool bypass_sync2 = false;
    bool bypass_submit2 = false;
    bool bypass_reset_event2 = false;
    bool bypass_dynamic_rendering = false;
    bool bypass_push_descriptor = false;
    bool bypass_timeline = false;
    bool bypass_renderpass2 = false;
    bool bypass_draw_indirect_count = false;
    bool bypass_device_group = false;
    bool bypass_bda = false;
    bool bypass_host_query_reset = false;
    bool bypass_negative_viewport = true;
};

class LayerManager {
public:
    static LayerManager& get();

    // Zero-Overhead Pass-Through / Trampoline Bypass:
    void update_device_bypass_flags(VkDevice device);
    void remove_device_bypass_flags(VkDevice device);
    bool should_intercept_device_proc(VkDevice device, const char* pName);
    inline bool is_divisor_bypass_active() const {
        return (m_single_device_bypass.load(std::memory_order_acquire) & kBypassDraw) != 0;
    }

    void register_module(std::unique_ptr<IVulkanLayerModule> module);

    void add_emulated_device(VkDevice device);
    void remove_emulated_device(VkDevice device);

    inline bool is_emulated_device(VkDevice device) {
        return m_devices.uses_compatibility(device);
    }

    VkPhysicalDevice get_physical_device_for(VkDevice device);

    VkResult dispatch_create_buffer_view(VkDevice device, const VkBufferViewCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkBufferView* pView);
    void dispatch_destroy_buffer_view(VkDevice device, VkBufferView bufferView, const VkAllocationCallbacks* pAllocator);
    VkResult dispatch_flush_mapped_memory(VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges);
    VkResult dispatch_invalidate_mapped_memory(VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges);
    void dispatch_memory_commitment(VkDevice device, VkDeviceMemory memory, VkDeviceSize* pCommittedMemoryInBytes);
    void dispatch_image_subresource_layout(VkDevice device, VkImage image, const VkImageSubresource* pSubresource, VkSubresourceLayout* pLayout);
    void dispatch_image_sparse_requirements(VkDevice device, VkImage image, uint32_t* pSparseMemoryRequirementCount, VkSparseImageMemoryRequirements* pSparseMemoryRequirements);
    VkResult dispatch_create_buffer(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*);
    void dispatch_destroy_buffer(VkDevice, VkBuffer, const VkAllocationCallbacks*);
    VkResult dispatch_allocate_memory(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*);
    void dispatch_free_memory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*);
    VkResult dispatch_map_memory(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void**);
    void dispatch_unmap_memory(VkDevice, VkDeviceMemory);
    VkResult dispatch_bind_buffer_memory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult dispatch_bind_image_memory(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize);
    void dispatch_get_buffer_memory_requirements(VkDevice, VkBuffer, VkMemoryRequirements*);
    void dispatch_get_image_memory_requirements(VkDevice, VkImage, VkMemoryRequirements*);
    VkResult dispatch_allocate_descriptor_sets(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
    VkResult dispatch_create_descriptor_pool(VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*, VkDescriptorPool*);
    void dispatch_destroy_descriptor_pool(VkDevice, VkDescriptorPool, const VkAllocationCallbacks*);
    VkResult dispatch_free_descriptor_sets(VkDevice, VkDescriptorPool, uint32_t, const VkDescriptorSet*);
    VkResult dispatch_reset_descriptor_pool(VkDevice, VkDescriptorPool, VkDescriptorPoolResetFlags);
    void dispatch_update_descriptor_sets(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*);
    void dispatch_update_template_descriptors_native(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*);
    // Intercepted dispatchers
    void dispatch_query_begin(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags);
    void dispatch_query_end(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query);
    void dispatch_query_reset(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
    void dispatch_query_begin_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags, uint32_t index);
    void dispatch_query_end_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, uint32_t index);
    void dispatch_query_bind_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* sizes);
    void dispatch_query_begin_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets);
    void dispatch_query_end_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets);
    void dispatch_query_bind_feedback_address(VkCommandBuffer, uint32_t, uint32_t, const VkBindTransformFeedbackBuffer2InfoEXT*);
    void dispatch_query_begin_feedback_address(VkCommandBuffer, uint32_t, uint32_t, const VkBindTransformFeedbackBuffer2InfoEXT*);
    void dispatch_query_end_feedback_address(VkCommandBuffer, uint32_t, uint32_t, const VkBindTransformFeedbackBuffer2InfoEXT*);
    void dispatch_query_begin_conditional(VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT* info);
    void dispatch_query_end_conditional(VkCommandBuffer cmd);
    void dispatch_state_blend_constants(VkCommandBuffer commandBuffer, const float blendConstants[4]);
    void dispatch_state_depth_bias(VkCommandBuffer commandBuffer, float depthBiasConstantFactor, float depthBiasClamp, float depthBiasSlopeFactor);
    void dispatch_state_depth_bounds(VkCommandBuffer commandBuffer, float minDepthBounds, float maxDepthBounds);
    void dispatch_state_line_width(VkCommandBuffer commandBuffer, float lineWidth);
    void dispatch_state_stencil_compare_mask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t compareMask);
    void dispatch_state_stencil_reference(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t reference);
    void dispatch_state_stencil_write_mask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t writeMask);
    void dispatch_execute_generated(VkCommandBuffer cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoEXT* info);
    void dispatch_execute_generated_nv(VkCommandBuffer cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoNV* info);
    VkResult dispatch_create_shader_objects(VkDevice, uint32_t, const VkShaderCreateInfoEXT*, const VkAllocationCallbacks*, VkShaderEXT*);
    VkResult dispatch_debug_create_messenger(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* info, const VkAllocationCallbacks* allocator, VkDebugUtilsMessengerEXT* messenger);
    void dispatch_debug_destroy_messenger(VkInstance instance, VkDebugUtilsMessengerEXT messenger, const VkAllocationCallbacks* allocator);
    void dispatch_debug_submit_message(VkInstance instance, VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types, const VkDebugUtilsMessengerCallbackDataEXT* data);
    VkResult command_recording_error(VkCommandBuffer cmd);
    void track_descriptor_binding(VkCommandBuffer cmd, VkPipelineBindPoint point,
        VkPipelineLayout layout, uint32_t first, uint32_t count);
    void track_command_pool_reset(VkDevice device, VkCommandPool pool, bool destroyed);
    void remember_command_pool_family(VkDevice, VkCommandPool, uint32_t family);
    void dispatch_format(VkPhysicalDevice physical, VkFormat format, VkFormatProperties* properties);
    void dispatch_format2(VkPhysicalDevice physical, VkFormat format, VkFormatProperties2* properties);
    VkResult dispatch_image_format(VkPhysicalDevice physical, VkFormat format, VkImageType type, VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* properties);
    VkResult dispatch_image_format2(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* properties);
    void dispatch_queue_families2(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties2* properties);
    void dispatch_memory2(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties2* properties);
    void dispatch_sparse_format2(VkPhysicalDevice physical, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* properties);
    void dispatch_external_buffer(VkPhysicalDevice physical, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* properties);
    void dispatch_external_fence(VkPhysicalDevice physical, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* properties);
    void dispatch_external_semaphore(VkPhysicalDevice physical, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* properties);
    void dispatch_queue_families(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties* values);
    void dispatch_memory(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties* values);
    void dispatch_sparse_format(VkPhysicalDevice physical, VkFormat format, VkImageType type, VkSampleCountFlagBits samples, VkImageUsageFlags usage, VkImageTiling tiling, uint32_t* count, VkSparseImageFormatProperties* values);
    VkResult dispatch_enumerate_device_extensions(
        VkPhysicalDevice physicalDevice,
        const char* pLayerName,
        uint32_t* pPropertyCount,
        VkExtensionProperties* pProperties);

    void dispatch_get_physical_device_features(
        VkPhysicalDevice physicalDevice,
        VkPhysicalDeviceFeatures* pFeatures);

    void dispatch_get_physical_device_features2(
        VkPhysicalDevice physicalDevice,
        VkPhysicalDeviceFeatures2* pFeatures);

    void dispatch_get_physical_device_properties2(
        VkPhysicalDevice physicalDevice,
        VkPhysicalDeviceProperties2* pProperties);

    void dispatch_get_physical_device_properties(
        VkPhysicalDevice physicalDevice,
        VkPhysicalDeviceProperties* pProperties);

    VkResult dispatch_instance_create(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator, VkInstance* instance);
    void dispatch_instance_destroy(VkInstance instance, const VkAllocationCallbacks* allocator);
    VkResult dispatch_instance_physicals(VkInstance instance, uint32_t* count, VkPhysicalDevice* physicals);
    VkResult dispatch_instance_extensions(const char* layer, uint32_t* count, VkExtensionProperties* properties);
    VkResult dispatch_instance_version(uint32_t* version);
    VkResult dispatch_instance_groups(VkInstance, uint32_t*, VkPhysicalDeviceGroupProperties*);
    VkResult dispatch_instance_device_extensions(VkInstance, std::vector<std::string>&);
    VkResult dispatch_instance_layers(uint32_t* count, VkLayerProperties* properties);
    VkResult dispatch_instance_device_layers(VkPhysicalDevice physical, uint32_t* count, VkLayerProperties* properties);
    VkResult dispatch_create_device(
        VkPhysicalDevice physicalDevice,
        const VkDeviceCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkDevice* pDevice);

    void dispatch_destroy_device(
        VkDevice device,
        const VkAllocationCallbacks* pAllocator);

    VkResult create_graphics_pipelines(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
    VkResult create_compute_pipelines(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
    VkResult dispatch_create_shader_module(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule*);
    void dispatch_destroy_shader_module(VkDevice, VkShaderModule, const VkAllocationCallbacks*);

    VkResult dispatch_create_graphics_pipelines(
        VkDevice device,
        VkPipelineCache pipelineCache,
        uint32_t createInfoCount,
        const VkGraphicsPipelineCreateInfo* pCreateInfos,
        const VkAllocationCallbacks* pAllocator,
        VkPipeline* pPipelines);

    VkResult dispatch_create_compute_pipelines(
        VkDevice device,
        VkPipelineCache pipelineCache,
        uint32_t createInfoCount,
        const VkComputePipelineCreateInfo* pCreateInfos,
        const VkAllocationCallbacks* pAllocator,
        VkPipeline* pPipelines);

    VkResult dispatch_create_pipeline_cache(
        VkDevice device,
        const VkPipelineCacheCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkPipelineCache* pPipelineCache);

    void dispatch_destroy_pipeline_cache(
        VkDevice device,
        VkPipelineCache pipelineCache,
        const VkAllocationCallbacks* pAllocator);

    VkResult dispatch_get_pipeline_cache_data(
        VkDevice device,
        VkPipelineCache pipelineCache,
        size_t* pDataSize,
        void* pData);

    VkResult dispatch_merge_pipeline_caches(
        VkDevice device,
        VkPipelineCache dstCache,
        uint32_t srcCacheCount,
        const VkPipelineCache* pSrcCaches);

    inline VkDevice get_primary_device() const {
        return m_devices.primary();
    }

    // Maximum SPIR-V version implied by the real driver API version of `device`
    // (1.0 -> SPIR-V 1.0, 1.1 -> 1.3, 1.2 -> 1.5, 1.3 -> 1.6). 0 when unknown.
    void set_device_max_spirv_version(VkDevice device, uint32_t version);
    uint32_t get_device_max_spirv_version(VkDevice device);
    uint32_t get_device_spirv_extensions(VkDevice device);
    bool uses_software_multiview(VkDevice device);
    vkfix::policy::ImageCommandPolicy image_command_policy(VkDevice device);

    vkfix::SubgroupBroadcastSupport get_device_subgroup_broadcast(VkDevice device);
    bool should_prune_uniform_members(VkDevice device);
    bool should_dedup_sampler_aliases(VkDevice device);
    bool should_repair_msaa_array_resolve(VkDevice device);

    VkResult dispatch_create_descriptor_set_layout(
        VkDevice device,
        const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkDescriptorSetLayout* pSetLayout);

    void dispatch_destroy_descriptor_set_layout(
        VkDevice device,
        VkDescriptorSetLayout descriptorSetLayout,
        const VkAllocationCallbacks* pAllocator);

    VkResult dispatch_create_pipeline_layout(
        VkDevice device,
        const VkPipelineLayoutCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkPipelineLayout* pPipelineLayout, bool internal_multiview = false);

    void dispatch_destroy_pipeline_layout(
        VkDevice device,
        VkPipelineLayout pipelineLayout,
        const VkAllocationCallbacks* pAllocator, bool internal_multiview = false);

    VkResult dispatch_create_command_pool(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool*);
    void dispatch_destroy_command_pool(VkDevice, VkCommandPool, const VkAllocationCallbacks*);
    VkResult dispatch_reset_command_pool(VkDevice, VkCommandPool, VkCommandPoolResetFlags);
    VkResult dispatch_end_command_buffer(VkCommandBuffer);
    VkResult dispatch_allocate_command_buffers(
        VkDevice device,
        const VkCommandBufferAllocateInfo* pAllocateInfo,
        VkCommandBuffer* pCommandBuffers);

    void dispatch_free_command_buffers(
        VkDevice device,
        VkCommandPool commandPool,
        uint32_t commandBufferCount,
        const VkCommandBuffer* pCommandBuffers);

    VkResult dispatch_begin_command_buffer(
        VkCommandBuffer commandBuffer,
        const VkCommandBufferBeginInfo* pBeginInfo);

    VkResult dispatch_reset_command_buffer(
        VkCommandBuffer commandBuffer,
        VkCommandBufferResetFlags flags);

    VkResult dispatch_create_descriptor_update_template(
        VkDevice device,
        const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate);

    void dispatch_destroy_descriptor_update_template(
        VkDevice device,
        VkDescriptorUpdateTemplate descriptorUpdateTemplate,
        const VkAllocationCallbacks* pAllocator);

    void dispatch_cmd_push_descriptor_set(
        VkCommandBuffer commandBuffer,
        VkPipelineBindPoint pipelineBindPoint,
        VkPipelineLayout layout,
        uint32_t set,
        uint32_t descriptorWriteCount,
        const VkWriteDescriptorSet* pDescriptorWrites);

    void dispatch_cmd_push_descriptor_set_with_template(
        VkCommandBuffer commandBuffer,
        VkDescriptorUpdateTemplate descriptorUpdateTemplate,
        VkPipelineLayout layout,
        uint32_t set,
        const void* pData);

    void dispatch_get_device_image_memory_requirements(VkDevice, const VkDeviceImageMemoryRequirements*, VkMemoryRequirements2*);
    VkResult dispatch_create_image(
        VkDevice device,
        const VkImageCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkImage* pImage);

    void dispatch_destroy_image(
        VkDevice device,
        VkImage image,
        const VkAllocationCallbacks* pAllocator);

    VkResult dispatch_create_image_view(
        VkDevice device,
        const VkImageViewCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkImageView* pView);

    void dispatch_destroy_image_view(
        VkDevice device,
        VkImageView imageView,
        const VkAllocationCallbacks* pAllocator);

    VkResult dispatch_create_conversion(VkDevice device, const VkSamplerYcbcrConversionCreateInfo* info, const VkAllocationCallbacks* allocator, VkSamplerYcbcrConversion* conversion);
    void dispatch_destroy_conversion(VkDevice device, VkSamplerYcbcrConversion conversion, const VkAllocationCallbacks* allocator);
    VkResult dispatch_create_fence(VkDevice device, const VkFenceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkFence* pFence);
    void dispatch_destroy_fence(VkDevice device, VkFence fence, const VkAllocationCallbacks* pAllocator);
    VkResult dispatch_reset_fences(VkDevice device, uint32_t fenceCount, const VkFence* pFences);
    VkResult dispatch_create_event(VkDevice device, const VkEventCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkEvent* pEvent);
    void dispatch_destroy_event(VkDevice device, VkEvent event, const VkAllocationCallbacks* pAllocator);
    VkResult dispatch_event_status(VkDevice device, VkEvent event);
    VkResult dispatch_set_event(VkDevice device, VkEvent event);
    VkResult dispatch_reset_event(VkDevice device, VkEvent event);
    VkResult dispatch_create_query_pool(VkDevice device, const VkQueryPoolCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkQueryPool* pQueryPool);
    void dispatch_destroy_query_pool(VkDevice device, VkQueryPool queryPool, const VkAllocationCallbacks* pAllocator);
    VkResult dispatch_query_results(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount, size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags flags);
    VkResult dispatch_create_sampler(
        VkDevice device,
        const VkSamplerCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSampler* pSampler);

    void dispatch_destroy_sampler(
        VkDevice device,
        VkSampler sampler,
        const VkAllocationCallbacks* pAllocator);

    void dispatch_cmd_begin_rendering(
        VkCommandBuffer commandBuffer,
        const VkRenderingInfo* pRenderingInfo);

    void dispatch_cmd_end_rendering(
        VkCommandBuffer commandBuffer);

    // Module auto-registration
    using ModuleFactory = std::function<std::unique_ptr<IVulkanLayerModule>()>;
    static void register_module_factory(ModuleFactory factory);
    void init_registered_modules();

    void dispatch_destroy_pipeline(
        VkDevice device,
        VkPipeline pipeline,
        const VkAllocationCallbacks* pAllocator);

    void dispatch_cmd_bind_sets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count, const VkDescriptorSet* sets, uint32_t dynamic_count, const uint32_t* offsets);
    void dispatch_cmd_bind_index(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type);
    void dispatch_cmd_push_constants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* data);
    void dispatch_cmd_viewport_count(VkCommandBuffer cmd, uint32_t count, const VkViewport* values, const char* name);
    void dispatch_cmd_scissor_count(VkCommandBuffer cmd, uint32_t count, const VkRect2D* values, const char* name);
    void dispatch_cmd_discard_enable(VkCommandBuffer cmd, VkBool32 value, const char* name);
    void dispatch_cmd_bind_shaders(VkCommandBuffer cmd, uint32_t count, const VkShaderStageFlagBits* stages, const VkShaderEXT* shaders);
    void dispatch_cmd_shader_group(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline, uint32_t group);
    void dispatch_cmd_bind_sets2(VkCommandBuffer cmd, const VkBindDescriptorSetsInfo* info, const char* name);
    void dispatch_cmd_push_constants2(VkCommandBuffer cmd, const VkPushConstantsInfo* info, const char* name);
    void dispatch_cmd_bind_index2(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType type, const char* name);
    void dispatch_cmd_set_primitive_restart_index(VkCommandBuffer cmd, uint32_t index);
    void dispatch_cmd_set_primitive_restart_enable(VkCommandBuffer cmd, VkBool32 enabled, const char* name);
    void dispatch_cmd_set_primitive_topology(VkCommandBuffer cmd, VkPrimitiveTopology topology, const char* name);
    void dispatch_cmd_set_vertex_input(VkCommandBuffer cmd, uint32_t binding_count,
        const VkVertexInputBindingDescription2EXT*, uint32_t attribute_count,
        const VkVertexInputAttributeDescription2EXT*);
    void dispatch_cmd_set_scissor(VkCommandBuffer, uint32_t, uint32_t, const VkRect2D*);
    void dispatch_cmd_bind_pipeline(
        VkCommandBuffer commandBuffer,
        VkPipelineBindPoint pipelineBindPoint,
        VkPipeline pipeline);

    void dispatch_cmd_set_viewport(
        VkCommandBuffer commandBuffer,
        uint32_t firstViewport,
        uint32_t viewportCount,
        const VkViewport* pViewports);

    void dispatch_cmd_bind_vertex_buffers(
        VkCommandBuffer commandBuffer,
        uint32_t firstBinding,
        uint32_t bindingCount,
        const VkBuffer* pBuffers,
        const VkDeviceSize* pOffsets);

    void dispatch_cmd_bind_vertex_buffers2(
        VkCommandBuffer commandBuffer,
        uint32_t firstBinding,
        uint32_t bindingCount,
        const VkBuffer* pBuffers,
        const VkDeviceSize* pOffsets,
        const VkDeviceSize* pSizes,
        const VkDeviceSize* pStrides);

    void block_tiler_split(VkCommandBuffer commandBuffer, bool begin);
    void track_render_pass(VkDevice device, const VkRenderPassCreateInfo* info, VkRenderPass pass);
    void forget_render_pass(VkDevice device, VkRenderPass pass);
    void dispatch_cmd_draw_multi(VkCommandBuffer, uint32_t, const VkMultiDrawInfoEXT*, uint32_t, uint32_t, uint32_t);
    void dispatch_cmd_draw_multi_indexed(VkCommandBuffer, uint32_t, const VkMultiDrawIndexedInfoEXT*, uint32_t, uint32_t, uint32_t, const int32_t*);
    void dispatch_cmd_draw(
        VkCommandBuffer commandBuffer,
        uint32_t vertexCount,
        uint32_t instanceCount,
        uint32_t firstVertex,
        uint32_t firstInstance);

    void dispatch_cmd_draw_indexed(
        VkCommandBuffer commandBuffer,
        uint32_t indexCount,
        uint32_t instanceCount,
        uint32_t firstIndex,
        int32_t vertexOffset,
        uint32_t firstInstance);

    void dispatch_cmd_draw_indirect(
        VkCommandBuffer commandBuffer,
        VkBuffer buffer,
        VkDeviceSize offset,
        uint32_t drawCount,
        uint32_t stride);

    void dispatch_cmd_draw_indexed_indirect(
        VkCommandBuffer commandBuffer,
        VkBuffer buffer,
        VkDeviceSize offset,
        uint32_t drawCount,
        uint32_t stride);

    void dispatch_cmd_begin_render_pass(
        VkCommandBuffer commandBuffer,
        const VkRenderPassBeginInfo* pRenderPassBegin,
        VkSubpassContents contents);

    void dispatch_cmd_next_subpass(
        VkCommandBuffer commandBuffer,
        VkSubpassContents contents);

    void dispatch_cmd_end_render_pass(
        VkCommandBuffer commandBuffer);

    void dispatch_cmd_dispatch(
        VkCommandBuffer commandBuffer,
        uint32_t groupCountX,
        uint32_t groupCountY,
        uint32_t groupCountZ);

    void dispatch_cmd_dispatch_indirect(
        VkCommandBuffer commandBuffer,
        VkBuffer buffer,
        VkDeviceSize offset);

    void dispatch_cmd_buffer_to_image(VkCommandBuffer command, VkBuffer source, VkImage target, VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions);
    void dispatch_cmd_image_to_buffer(VkCommandBuffer command, VkImage source, VkImageLayout layout, VkBuffer target, uint32_t count, const VkBufferImageCopy* regions);
    void dispatch_cmd_fill_buffer(VkCommandBuffer command, VkBuffer target, VkDeviceSize offset, VkDeviceSize size, uint32_t value);
    void dispatch_cmd_update_buffer(VkCommandBuffer command, VkBuffer target, VkDeviceSize offset, VkDeviceSize size, const void* values);
    void dispatch_cmd_resolve_image(VkCommandBuffer command, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageResolve* regions);
    void dispatch_cmd_copy_query_results(VkCommandBuffer command, VkQueryPool pool, uint32_t first, uint32_t count, VkBuffer target, VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags);
    void dispatch_cmd_set_event(VkCommandBuffer command, VkEvent event, VkPipelineStageFlags stages);
    void dispatch_cmd_reset_event(VkCommandBuffer command, VkEvent event, VkPipelineStageFlags stages);
    void dispatch_cmd_wait_events(VkCommandBuffer command, uint32_t count, const VkEvent* events, VkPipelineStageFlags source, VkPipelineStageFlags target, uint32_t memory_count, const VkMemoryBarrier* memory, uint32_t buffer_count, const VkBufferMemoryBarrier* buffers, uint32_t image_count, const VkImageMemoryBarrier* images);
    void dispatch_cmd_write_timestamp(VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t);
    void dispatch_cmd_copy_buffer(
        VkCommandBuffer commandBuffer,
        VkBuffer srcBuffer,
        VkBuffer dstBuffer,
        uint32_t regionCount,
        const VkBufferCopy* pRegions);

    void dispatch_cmd_copy_image(
        VkCommandBuffer commandBuffer,
        VkImage srcImage,
        VkImageLayout srcImageLayout,
        VkImage dstImage,
        VkImageLayout dstImageLayout,
        uint32_t regionCount,
        const VkImageCopy* pRegions);

    void dispatch_cmd_blit_image(
        VkCommandBuffer commandBuffer,
        VkImage srcImage,
        VkImageLayout srcImageLayout,
        VkImage dstImage,
        VkImageLayout dstImageLayout,
        uint32_t regionCount,
        const VkImageBlit* pRegions,
        VkFilter filter);

    void dispatch_cmd_clear_attachments(
        VkCommandBuffer commandBuffer,
        uint32_t attachmentCount,
        const VkClearAttachment* pAttachments,
        uint32_t rectCount,
        const VkClearRect* pRects);

    void dispatch_cmd_clear_color_image(
        VkCommandBuffer commandBuffer,
        VkImage image,
        VkImageLayout imageLayout,
        const VkClearColorValue* pColor,
        uint32_t rangeCount,
        const VkImageSubresourceRange* pRanges);

    void dispatch_cmd_clear_depth_stencil_image(
        VkCommandBuffer commandBuffer,
        VkImage image,
        VkImageLayout imageLayout,
        const VkClearDepthStencilValue* pDepthStencil,
        uint32_t rangeCount,
        const VkImageSubresourceRange* pRanges);

    void dispatch_cmd_execute_commands(
        VkCommandBuffer commandBuffer,
        uint32_t commandBufferCount,
        const VkCommandBuffer* pCommandBuffers);

    inline VkDevice get_device_for_cmd(VkCommandBuffer cmd) {
        const VkDevice device = m_single_device.load(std::memory_order_acquire);
        if (__builtin_expect(device != VK_NULL_HANDLE, 1)) return device;
        return get_device_for_cmd_slow(cmd);
    }

    inline VkDevice get_device_for_queue(VkQueue queue) {
        const VkDevice device = m_single_device.load(std::memory_order_acquire);
        if (__builtin_expect(device != VK_NULL_HANDLE, 1)) return device;
        return get_device_for_queue_slow(queue);
    }

    inline const DeviceDispatchTable& get_dispatch_table(VkDevice device) {
        // Retain an immutable snapshot when vkDestroyDevice erases the map entry.
        // A generation also invalidates another thread's cache on handle reuse.
        thread_local VkDevice cached_device = VK_NULL_HANDLE;
        thread_local uint64_t cached_generation = 0;
        thread_local std::shared_ptr<const DeviceDispatchTable> cached_table;
        const uint64_t generation = m_table_generation.load(std::memory_order_acquire);
        if (__builtin_expect(device != cached_device || cached_generation != generation, 0)) {
            cached_table = get_dispatch_table_slow(device);
            cached_device = device;
            cached_generation = generation;
        }
        return *cached_table;
    }

    void init_device_dispatch_table(VkDevice device,
        uint32_t nativeApi = VK_API_VERSION_1_0,
        const std::vector<const char*>& nativeExtensions = {},
        const VkAllocationCallbacks* hostAllocator = nullptr);
    void remove_device_dispatch_table(VkDevice device);

    VkDevice get_device_for_cmd_slow(VkCommandBuffer cmd);
    VkDevice get_device_for_queue_slow(VkQueue queue);
    std::shared_ptr<const DeviceDispatchTable> get_dispatch_table_slow(VkDevice device);

    void dispatch_get_device_queue(
        VkDevice device,
        uint32_t queueFamilyIndex,
        uint32_t queueIndex,
        VkQueue* pQueue);

    void dispatch_get_device_queue2(
        VkDevice device,
        const VkDeviceQueueInfo2* pQueueInfo,
        VkQueue* pQueue);

    bool get_device_queue_info(VkDevice device, VkQueue& outQueue, uint32_t& outQueueFamily);

    void dispatch_cmd_set_event2(
        VkCommandBuffer commandBuffer,
        VkEvent event,
        const VkDependencyInfo* pDependencyInfo);

    void dispatch_cmd_reset_event2(
        VkCommandBuffer commandBuffer,
        VkEvent event,
        VkPipelineStageFlags2 stageMask);

    void dispatch_cmd_wait_events2(
        VkCommandBuffer commandBuffer,
        uint32_t eventCount,
        const VkEvent* pEvents,
        const VkDependencyInfo* pDependencyInfos);

    void dispatch_cmd_pipeline_barrier(
        VkCommandBuffer commandBuffer,
        VkPipelineStageFlags srcStageMask,
        VkPipelineStageFlags dstStageMask,
        VkDependencyFlags dependencyFlags,
        uint32_t memoryBarrierCount,
        const VkMemoryBarrier* pMemoryBarriers,
        uint32_t bufferMemoryBarrierCount,
        const VkBufferMemoryBarrier* pBufferMemoryBarriers,
        uint32_t imageMemoryBarrierCount,
        const VkImageMemoryBarrier* pImageMemoryBarriers);

    void dispatch_cmd_pipeline_barrier2(
        VkCommandBuffer commandBuffer,
        const VkDependencyInfo* pDependencyInfo);

    void dispatch_cmd_write_timestamp2(
        VkCommandBuffer commandBuffer,
        VkPipelineStageFlags2 stage,
        VkQueryPool queryPool,
        uint32_t query);

    VkResult dispatch_queue_bind_sparse(VkQueue, uint32_t, const VkBindSparseInfo*, VkFence);
    VkResult dispatch_get_fence_status(VkDevice, VkFence);
    VkResult dispatch_wait_for_fences(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
    VkResult dispatch_queue_submit2(
        VkQueue queue,
        uint32_t submitCount,
        const VkSubmitInfo2* pSubmits,
        VkFence fence);

    VkResult dispatch_queue_submit(
        VkQueue queue,
        uint32_t submitCount,
        const VkSubmitInfo* pSubmits,
        VkFence fence);

    VkResult dispatch_queue_wait_idle(VkQueue queue);
    VkResult dispatch_device_wait_idle(VkDevice device);
    bool is_timeline_semaphore(VkDevice device, VkSemaphore semaphore);
    bool has_native_timeline_submit(VkDevice device);

    VkResult dispatch_create_semaphore(
        VkDevice device,
        const VkSemaphoreCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSemaphore* pSemaphore);

    void dispatch_destroy_semaphore(
        VkDevice device,
        VkSemaphore semaphore,
        const VkAllocationCallbacks* pAllocator);

    VkResult dispatch_get_semaphore_counter_value(
        VkDevice device,
        VkSemaphore semaphore,
        uint64_t* pValue);

    VkResult dispatch_wait_semaphores(
        VkDevice device,
        const VkSemaphoreWaitInfo* pWaitInfo,
        uint64_t timeout);

    VkResult dispatch_signal_semaphore(
        VkDevice device,
        const VkSemaphoreSignalInfo* pSignalInfo);

    void dispatch_reset_query_pool(
        VkDevice device,
        VkQueryPool queryPool,
        uint32_t firstQuery,
        uint32_t queryCount);

    VkResult dispatch_create_render_pass(VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass);
    void dispatch_destroy_render_pass(VkDevice device, VkRenderPass pass, const VkAllocationCallbacks* allocator);
    VkResult dispatch_create_framebuffer(VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkFramebuffer* framebuffer);
    void dispatch_destroy_framebuffer(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator);
    void dispatch_get_render_area_granularity(VkDevice, VkRenderPass, VkExtent2D*);
    VkResult dispatch_create_render_pass2(
        VkDevice device,
        const VkRenderPassCreateInfo2* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkRenderPass* pRenderPass);

    void dispatch_cmd_begin_render_pass2(
        VkCommandBuffer commandBuffer,
        const VkRenderPassBeginInfo* pRenderPassBegin,
        const VkSubpassBeginInfo* pSubpassBeginInfo);

    void dispatch_cmd_next_subpass2(
        VkCommandBuffer commandBuffer,
        const VkSubpassBeginInfo* pSubpassBeginInfo,
        const VkSubpassEndInfo* pSubpassEndInfo);

    void dispatch_cmd_end_render_pass2(
        VkCommandBuffer commandBuffer,
        const VkSubpassEndInfo* pSubpassEndInfo);

    void dispatch_cmd_draw_indirect_byte_count(VkCommandBuffer, uint32_t instances, uint32_t first_instance,
                                             VkBuffer, VkDeviceSize offset, uint32_t counter_offset, uint32_t stride);
    void dispatch_cmd_draw_indirect_byte_count_address(VkCommandBuffer, uint32_t, uint32_t,
        const VkBindTransformFeedbackBuffer2InfoEXT*, uint32_t, uint32_t);
    void dispatch_cmd_draw_indirect_count(
        VkCommandBuffer commandBuffer,
        VkBuffer buffer,
        VkDeviceSize offset,
        VkBuffer countBuffer,
        VkDeviceSize countBufferOffset,
        uint32_t maxDrawCount,
        uint32_t stride);

    void dispatch_cmd_draw_indexed_indirect_count(
        VkCommandBuffer commandBuffer,
        VkBuffer buffer,
        VkDeviceSize offset,
        VkBuffer countBuffer,
        VkDeviceSize countBufferOffset,
        uint32_t maxDrawCount,
        uint32_t stride);

    VkDeviceAddress dispatch_get_buffer_device_address(
        VkDevice device,
        const VkBufferDeviceAddressInfo* pInfo);

    uint64_t dispatch_get_buffer_opaque_capture_address(
        VkDevice device,
        const VkBufferDeviceAddressInfo* pInfo);

    uint64_t dispatch_get_device_memory_opaque_capture_address(
        VkDevice device,
        const VkDeviceMemoryOpaqueCaptureAddressInfo* pInfo);

    // Swapchain and Surface (VK_KHR_swapchain, VK_KHR_surface, VK_KHR_android_surface)
    VkResult dispatch_group_capabilities(VkDevice device, VkDeviceGroupPresentCapabilitiesKHR* capabilities);
    VkResult dispatch_group_modes(VkDevice device, VkSurfaceKHR surface, VkDeviceGroupPresentModeFlagsKHR* modes);
    VkResult dispatch_create_swapchain(
        VkDevice device,
        const VkSwapchainCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSwapchainKHR* pSwapchain);

    void dispatch_destroy_swapchain(
        VkDevice device,
        VkSwapchainKHR swapchain,
        const VkAllocationCallbacks* pAllocator);

    VkResult dispatch_get_swapchain_images(
        VkDevice device,
        VkSwapchainKHR swapchain,
        uint32_t* pSwapchainImageCount,
        VkImage* pSwapchainImages);

    VkResult dispatch_acquire_next_image(
        VkDevice device,
        VkSwapchainKHR swapchain,
        uint64_t timeout,
        VkSemaphore semaphore,
        VkFence fence,
        uint32_t* pImageIndex);

    VkResult dispatch_acquire_next_image2(
        VkDevice device,
        const VkAcquireNextImageInfoKHR* pAcquireInfo,
        uint32_t* pImageIndex);

    VkResult dispatch_queue_present(
        VkQueue queue,
        const VkPresentInfoKHR* pPresentInfo);

    void dispatch_cmd_begin_debug_utils_label(
        VkCommandBuffer commandBuffer,
        const VkDebugUtilsLabelEXT* pLabelInfo);

    void dispatch_cmd_end_debug_utils_label(
        VkCommandBuffer commandBuffer);

    void dispatch_cmd_insert_debug_utils_label(
        VkCommandBuffer commandBuffer,
        const VkDebugUtilsLabelEXT* pLabelInfo);

    VkResult dispatch_set_debug_utils_object_name(
        VkDevice device,
        const VkDebugUtilsObjectNameInfoEXT* pNameInfo);

    VkResult dispatch_set_debug_utils_object_tag(
        VkDevice device,
        const VkDebugUtilsObjectTagInfoEXT* pTagInfo);

    VkResult dispatch_get_physical_device_surface_support(
        VkPhysicalDevice physicalDevice,
        uint32_t queueFamilyIndex,
        VkSurfaceKHR surface,
        VkBool32* pSupported);

    VkResult dispatch_get_physical_device_surface_capabilities(
        VkPhysicalDevice physicalDevice,
        VkSurfaceKHR surface,
        VkSurfaceCapabilitiesKHR* pSurfaceCapabilities);

    VkResult dispatch_get_physical_device_surface_capabilities2(
        VkPhysicalDevice physicalDevice,
        const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
        VkSurfaceCapabilities2KHR* pSurfaceCapabilities);

    VkResult dispatch_get_physical_device_surface_formats(
        VkPhysicalDevice physicalDevice,
        VkSurfaceKHR surface,
        uint32_t* pSurfaceFormatCount,
        VkSurfaceFormatKHR* pSurfaceFormats);

    VkResult dispatch_get_physical_device_surface_formats2(
        VkPhysicalDevice physicalDevice,
        const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
        uint32_t* pSurfaceFormatCount,
        VkSurfaceFormat2KHR* pSurfaceFormats);

    VkResult dispatch_get_physical_device_surface_present_modes(
        VkPhysicalDevice physicalDevice,
        VkSurfaceKHR surface,
        uint32_t* pPresentModeCount,
        VkPresentModeKHR* pPresentModes);

    VkResult dispatch_create_android_surface(
        VkInstance instance,
        const VkAndroidSurfaceCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSurfaceKHR* pSurface);

    void dispatch_destroy_surface(
        VkInstance instance,
        VkSurfaceKHR surface,
        const VkAllocationCallbacks* pAllocator);

    // Vulkan 1.1 Core / Promoted Features
    VkResult dispatch_bind_buffer_memory2(
        VkDevice device,
        uint32_t bindInfoCount,
        const VkBindBufferMemoryInfo* pBindInfos);

    VkResult dispatch_bind_image_memory2(
        VkDevice device,
        uint32_t bindInfoCount,
        const VkBindImageMemoryInfo* pBindInfos);

    void dispatch_get_buffer_memory_requirements2(
        VkDevice device,
        const VkBufferMemoryRequirementsInfo2* pInfo,
        VkMemoryRequirements2* pMemoryRequirements);

    void dispatch_get_image_memory_requirements2(
        VkDevice device,
        const VkImageMemoryRequirementsInfo2* pInfo,
        VkMemoryRequirements2* pMemoryRequirements);

    void dispatch_get_image_sparse_memory_requirements2(
        VkDevice device,
        const VkImageSparseMemoryRequirementsInfo2* pInfo,
        uint32_t* pSparseMemoryRequirementCount,
        VkSparseImageMemoryRequirements2* pSparseMemoryRequirements);

    void dispatch_update_descriptor_set_with_template(
        VkDevice device,
        VkDescriptorSet descriptorSet,
        VkDescriptorUpdateTemplate descriptorUpdateTemplate,
        const void* pData);

    void dispatch_get_descriptor_set_layout_support(
        VkDevice device,
        const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
        VkDescriptorSetLayoutSupport* pSupport);

    void dispatch_cmd_dispatch_base(
        VkCommandBuffer commandBuffer,
        uint32_t baseGroupX,
        uint32_t baseGroupY,
        uint32_t baseGroupZ,
        uint32_t groupCountX,
        uint32_t groupCountY,
        uint32_t groupCountZ);

    VkResult dispatch_enumerate_physical_device_groups(
        VkInstance instance,
        uint32_t* pPhysicalDeviceGroupCount,
        VkPhysicalDeviceGroupProperties* pPhysicalDeviceGroupProperties);

    void dispatch_trim_command_pool(
        VkDevice device,
        VkCommandPool commandPool,
        VkCommandPoolTrimFlags flags);

    void dispatch_cmd_set_device_mask(
        VkCommandBuffer commandBuffer,
        uint32_t deviceMask);

    void dispatch_get_device_group_peer_memory_features(
        VkDevice device,
        uint32_t heapIndex,
        uint32_t localDeviceIndex,
        uint32_t remoteDeviceIndex,
        VkPeerMemoryFeatureFlags* pPeerMemoryFeatures);

    // Custom procedure address registry (allows modules to dynamically export Vulkan entry points)
    void register_custom_proc(const char* name, PFN_vkVoidFunction proc);
    PFN_vkVoidFunction get_custom_proc_slow(const char* name);
    inline PFN_vkVoidFunction get_custom_proc(const char* name) {
        if (__builtin_expect(!m_has_custom_procs.load(std::memory_order_relaxed), 1)) {
            return nullptr;
        }
        return get_custom_proc_slow(name);
    }

private:
    friend struct DynamicRenderingTestAccess;
    friend struct DeviceRoutingTestAccess;
    friend struct CommandPoolTestAccess;
    LayerManager() = default;
    ~LayerManager() = default;
    LayerManager(const LayerManager&) = delete;
    LayerManager& operator=(const LayerManager&) = delete;

    std::vector<std::unique_ptr<IVulkanLayerModule>> m_modules;
    std::recursive_mutex m_modules_mutex;

    std::shared_mutex m_proc_rw_mutex;
    std::atomic<bool> m_has_custom_procs{false};
    std::unordered_map<std::string, PFN_vkVoidFunction> m_custom_procs;

    vkfix::runtime::PipelineResourceDevice pipeline_resource_device(VkDevice);
    vkfix::runtime::ShaderResourceDevice shader_resource_device(VkDevice);
    vkfix::runtime::PipelinePreparationDevice pipeline_preparation_device(VkDevice);
    vkfix::runtime::CommandResourceDevice command_resource_device(VkDevice);
    vkfix::runtime::QueueExecutionDevice queue_execution_device(VkDevice);
    vkfix::runtime::DrawCommandsContext draw_commands_context();
    vkfix::runtime::BindingCommandsContext binding_commands_context();
    vkfix::runtime::ImageCommandContext image_command_context();
    vkfix::runtime::SynchronizationCommandsContext synchronization_commands_context();
    vkfix::runtime::RenderPassResourceDevice render_pass_resource_device(VkDevice);
    vkfix::runtime::RenderingCommandsContext rendering_commands_context();
    vkfix::runtime::DeviceLifecycleContext device_lifecycle_context(VkPhysicalDevice);
    vkfix::runtime::PhysicalQueryContext physical_query_context(VkPhysicalDevice);
    vkfix::runtime::HostSyncDevice host_sync_device(VkDevice);
    vkfix::runtime::SamplerResourceDevice sampler_resource_device(VkDevice);
    vkfix::runtime::QueryResourceDevice query_resource_device(VkDevice);
    vkfix::runtime::InstanceLifecycleContext instance_lifecycle_context();
    vkfix::runtime::SwapchainDevice swapchain_device(VkDevice);
    vkfix::runtime::SurfaceContext surface_context(VkInstance, VkPhysicalDevice);
    vkfix::runtime::DeviceAddressContext device_address_context(VkDevice);
    vkfix::runtime::QueryCommandsContext query_commands_context();
    vkfix::runtime::DebugToolsContext debug_tools_context();
    vkfix::runtime::DeviceGroupResourceDevice device_group_resource_device(VkDevice);
    vkfix::runtime::DescriptorResourceDevice descriptor_resource_device(VkDevice);
    vkfix::runtime::DeviceContext resource_device(VkDevice);
    vkfix::runtime::MemoryResourceDevice memory_resource_device(VkDevice);
    vkfix::runtime::ImageResourceDevice image_resource_device(VkDevice);
    vkfix::state::DeviceState m_devices;
    vkfix::state::ExecutionState m_execution;

    // Lifecycle diagnostics only; this counter does not select command owners.
    std::atomic<uint32_t> m_device_count{0};
    // A non-null owner is published only for a one-entry dispatch map. A
    // separate device-count read must never select an unrelated cached owner.
    std::atomic<VkDevice> m_single_device{VK_NULL_HANDLE};
    enum : uint32_t { kBypassDraw = 1, kBypassMultiDraw = 2 };
    std::atomic<uint32_t> m_single_device_bypass{0};
    void refresh_single_device_state_locked();

    std::atomic<uint64_t> m_table_generation{1};
    std::shared_mutex m_table_rw_mutex;
    std::unordered_map<uint64_t, std::shared_ptr<const DeviceDispatchTable>> m_device_tables;

    // Per-device SPIR-V version ceiling, used by the shader rewriter.
    vkfix::state::ShaderDeviceState m_shader_devices;
    vkfix::runtime::DeviceRepairs m_device_repairs;

    IVulkanLayerModule* m_divisor_mod = nullptr;
    IVulkanLayerModule* m_dyn_rendering_mod = nullptr;
    IVulkanLayerModule* m_sync2_mod = nullptr;
    IVulkanLayerModule* m_push_desc_mod = nullptr;
    IVulkanLayerModule* m_fill_mode_mod = nullptr;
    IVulkanLayerModule* m_negative_viewport_mod = nullptr;
    IVulkanLayerModule* m_dispatch_base_mod = nullptr;
    IVulkanLayerModule* m_multi_draw_indirect_mod = nullptr;
    IVulkanLayerModule* m_draw_indirect_first_instance_mod = nullptr;
    IVulkanLayerModule* m_sampler_anisotropy_mod = nullptr;
    IVulkanLayerModule* m_timeline_mod = nullptr;
    IVulkanLayerModule* m_renderpass2_mod = nullptr;
    IVulkanLayerModule* m_draw_indirect_count_mod = nullptr;
    IVulkanLayerModule* m_device_group_mod = nullptr;
    IVulkanLayerModule* m_swapchain_mod = nullptr;
    IVulkanLayerModule* m_bda_mod = nullptr;
    IVulkanLayerModule* m_host_query_reset_mod = nullptr;
    IVulkanLayerModule* m_maintenance_mod = nullptr;
    IVulkanLayerModule* m_get_mem_reqs2_mod = nullptr;
    IVulkanLayerModule* m_desc_template_mod = nullptr;
    IVulkanLayerModule* m_bind_mem2_mod = nullptr;

    std::unordered_map<uint64_t, DeviceBypassFlags> m_device_bypass_flags;

    vkfix::state::SwapchainState m_swapchains;
};

/**
 * Macro to automatically register a layer module at startup.
 * Usage in any module source file:
 *   REGISTER_LAYER_MODULE(MyCustomModule);
 */
#define REGISTER_LAYER_MODULE(ModuleClass) \
    namespace { \
        struct AutoRegister_##ModuleClass { \
            AutoRegister_##ModuleClass() { \
                LayerManager::register_module_factory([]() -> std::unique_ptr<IVulkanLayerModule> { \
                    return std::make_unique<ModuleClass>(); \
                }); \
            } \
        } s_auto_register_##ModuleClass; \
    }

#endif // LAYER_MANAGER_H
