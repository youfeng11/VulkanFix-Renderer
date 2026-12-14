#include "vertex_store_emulator.h"
#include "driver_loader.h"
#include "layer_manager.h"
#include "backend/shader_capabilities.h"
#include "shader/vertex_store_lowering.h"
#include "shader/specialize_constants.h"
#include "vertex_input_snapshot.h"
#include "multiview_render_pass.h"
#include "tbdr_barrier_optimizer.h"
#include "vk_pnext.h"
#include "pipe/command_replay.h"
#include <algorithm>
#include <cstdlib>
#include <array>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <tuple>

namespace {
bool test_segmented_occlusion_enabled() {
    static const bool enabled = std::getenv("VKFIX_TEST_SEGMENTED_OCCLUSION") != nullptr;
    return enabled;
}
thread_local bool internal_call = false;
struct Internal {
    bool previous = internal_call;
    Internal() {
        internal_call = true;
    }
    ~Internal() {
        internal_call = previous;
    }
};
template <class T> T fn(VkDevice d, const char *name) {
    return reinterpret_cast<T>(get_real_proc(get_last_instance(), d, name));
}
#define REAL(name) fn<PFN_vk##name>(device, "vk" #name)
struct SetInfo {
    struct Binding {
        VkDescriptorType type;
        uint32_t count;
        VkShaderStageFlags stages;
        VkDescriptorBindingFlags flags;
        std::vector<VkSampler> samplers;
        bool operator==(const Binding& other) const {
            return std::tie(type, count, stages, flags, samplers) ==
                std::tie(other.type, other.count, other.stages, other.flags, other.samplers);
        }
    };
    VkDevice device{};
    std::shared_ptr<VertexStoreEmulator::MemoryStats> stats;
    VkDescriptorSetLayout clone{};
    VkDescriptorSetLayoutCreateFlags flags = 0;
    std::map<uint32_t, Binding> bindings;
    uint32_t dynamic_count = 0;
    bool empty = false;
    bool comparable = false;
    bool supported = true;
    ~SetInfo() {
        if (clone) {
            fn<PFN_vkDestroyDescriptorSetLayout>(device, "vkDestroyDescriptorSetLayout")(
                device, clone, nullptr);
            --stats->cloned_set_layouts;
        }
    }
};
struct Layout {
    VkDevice device{};
    std::shared_ptr<VertexStoreEmulator::MemoryStats> stats;
    std::vector<std::shared_ptr<SetInfo>> sets;
    std::vector<VkPushConstantRange> pushes;
    VkPipelineLayoutCreateFlags flags = 0;
    VkPipelineLayout clone{};
    ~Layout() {
        if (clone) {
            fn<PFN_vkDestroyPipelineLayout>(device, "vkDestroyPipelineLayout")(device, clone,
                                                                               nullptr);
            --stats->cloned_pipeline_layouts;
        }
    }
};
auto push_range_fields(const VkPushConstantRange& range) {
    return std::tie(range.stageFlags, range.offset, range.size);
}
bool compatible_for_set(const Layout& a, const Layout& b, uint32_t set) {
    if (set >= a.sets.size() || set >= b.sets.size()) return false;
    if (&a == &b) return true;
    if (a.device != b.device ||
        ((a.flags ^ b.flags) & VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT) ||
        a.pushes.size() != b.pushes.size() ||
        !std::all_of(a.pushes.begin(), a.pushes.end(), [&](const auto& x) {
            return std::any_of(b.pushes.begin(), b.pushes.end(),
                [&](const auto& y) { return push_range_fields(x) == push_range_fields(y); });
        }))
        return false;
    for (uint32_t i = 0; i <= set; ++i) {
        const auto& left = a.sets[i];
        const auto& right = b.sets[i];
        if (left == right) continue;
        if (!left->comparable || !right->comparable || left->flags != right->flags ||
            left->bindings != right->bindings)
            return false;
    }
    return true;
}
struct ShaderCode;
struct DynamicVertexPipeline {
    struct Variant {
        VkPipeline compute{};
        std::vector<uint32_t> input_bindings;
    };
    std::shared_ptr<const ShaderCode> source;
    std::string entry;
    VkPipelineShaderStageCreateFlags flags{};
    std::vector<VkSpecializationMapEntry> specialization_entries;
    std::vector<uint8_t> specialization_data;
    std::vector<uint32_t> locations;
    uint32_t direct_slots = 0;
    vkfix::VertexStoreRestart restart = vkfix::VertexStoreRestart::Disabled;
    std::map<std::vector<vkfix::VertexStoreAttribute>, Variant> variants;
};
struct Pipeline {
    VkPipeline compute{}, stage_compute{};
    VkPipeline evaluation_compute{}, evaluation_capture{}, evaluation_count_feedback{}, tess_capture{};
    VkPipeline evaluation_color_compact{}, evaluation_color_verify{};
    VkPipeline geometry_color_compact{}, geometry_color_verify{};
    VkExtent2D geometry_color_extent{};
    VkPipeline capture_order{}, capture_prepare{}, capture_prepare_address{}, capture_geometry_compute{};
    VkPipeline capture_points{};
    VkPipelineLayout graphics_layout{}, compute_layout{};
    VkDescriptorSetLayout private_layout{};
    std::shared_ptr<Layout> original;
    uint32_t output_words = 0, private_set = 0;
    VkPushConstantRange vertex_push{}, stage_push{}, evaluation_push{}, capture_geometry_push{};
    VkShaderStageFlagBits replay_stage{};
    vkfix::GeometryStorePrimitiveLayout primitive_layout{};
    uint32_t stage_invocations = 0, stage_record_words = 0;
    uint32_t replay_vertices_per_record = 1;
    uint32_t evaluation_words = 0;
    uint32_t capture_stride = 0;
    uint32_t capture_geometry_words = 0, capture_geometry_invocations = 0;
    uint32_t input_binding_base = 0;
    std::vector<uint32_t> input_bindings;
    VkDynamicState viewport_state = VK_DYNAMIC_STATE_MAX_ENUM, scissor_state = VK_DYNAMIC_STATE_MAX_ENUM;
    uint32_t viewport_count = 0, scissor_count = 0;
    bool rasterizer_discard = false;
    bool capture_instance_tag = false;
    bool batch_indirect = false;
    bool replay_feedback = false;
    bool feedback_uses_query = false;
    std::vector<std::pair<uint32_t, uint32_t>> feedback_primitive_bytes;
    bool primitive_restart = false;
    bool dynamic_restart = false;
    bool dynamic_topology = false;
    VkPrimitiveTopology replay_topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    std::vector<vkfix::VertexStoreAttribute> attributes;
    std::map<uint32_t, uint32_t> strides;
    std::unique_ptr<DynamicVertexPipeline> dynamic_vertex;
    bool dynamic_stride = false;
    std::vector<uint32_t> resource_sets;
};
struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    VkDeviceSize size = 0;
    VkDeviceSize allocation_size = 0;
    std::shared_ptr<VertexStoreEmulator::MemoryStats> stats;
    void* mapped{};
};
struct VertexScratch {
    explicit VertexScratch(VkDevice owner) : device(owner) {}
    ~VertexScratch();
    VkDevice device;
    Buffer input, output;
    uint64_t snapshot_sequence = 0;
};
struct VertexInputSet {
    std::vector<VkDescriptorBufferInfo> sources;
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
};
struct DrawResources {
    std::shared_ptr<VertexScratch> vertex;
    Buffer stage_input, stage_output, indirect;
    Buffer tess_samples, tess_output, geometry_samples, geometry_output;
    VkDescriptorPool pool{};
    VkDescriptorSet sets[4]{};
    VkDescriptorSetLayout private_layout{};
    std::vector<VertexInputSet> vertex_sets;
    VkRenderPass legacy_resume{};
    uint32_t batch_slot = 0;
    bool indexed_replay = false, segmented = false;
};
void release_pipeline(VkDevice device, const Pipeline& pipeline) {
    if (pipeline.capture_points)
        REAL(DestroyPipeline)(device, pipeline.capture_points, nullptr);
    if (pipeline.capture_geometry_compute)
        REAL(DestroyPipeline)(device, pipeline.capture_geometry_compute, nullptr);
    if (pipeline.capture_prepare)
        REAL(DestroyPipeline)(device, pipeline.capture_prepare, nullptr);
    if (pipeline.capture_prepare_address)
        REAL(DestroyPipeline)(device, pipeline.capture_prepare_address, nullptr);
    if (pipeline.capture_order)
        REAL(DestroyPipeline)(device, pipeline.capture_order, nullptr);
    if (pipeline.tess_capture)
        REAL(DestroyPipeline)(device, pipeline.tess_capture, nullptr);
    if (pipeline.evaluation_capture)
        REAL(DestroyPipeline)(device, pipeline.evaluation_capture, nullptr);
    if (pipeline.evaluation_count_feedback)
        REAL(DestroyPipeline)(device, pipeline.evaluation_count_feedback, nullptr);
    if (pipeline.evaluation_color_compact)
        REAL(DestroyPipeline)(device, pipeline.evaluation_color_compact, nullptr);
    if (pipeline.evaluation_color_verify)
        REAL(DestroyPipeline)(device, pipeline.evaluation_color_verify, nullptr);
    if (pipeline.geometry_color_compact)
        REAL(DestroyPipeline)(device, pipeline.geometry_color_compact, nullptr);
    if (pipeline.geometry_color_verify)
        REAL(DestroyPipeline)(device, pipeline.geometry_color_verify, nullptr);
    if (pipeline.evaluation_compute)
        REAL(DestroyPipeline)(device, pipeline.evaluation_compute, nullptr);
    if (pipeline.stage_compute)
        REAL(DestroyPipeline)(device, pipeline.stage_compute, nullptr);
    if (pipeline.compute)
        REAL(DestroyPipeline)(device, pipeline.compute, nullptr);
    if (pipeline.dynamic_vertex)
        for (const auto& [attributes, variant] : pipeline.dynamic_vertex->variants)
            REAL(DestroyPipeline)(device, variant.compute, nullptr);
    if (pipeline.compute_layout)
        REAL(DestroyPipelineLayout)(device, pipeline.compute_layout, nullptr);
    if (pipeline.graphics_layout)
        REAL(DestroyPipelineLayout)(device, pipeline.graphics_layout, nullptr);
}
struct BoundSet {
    VkDescriptorSet set{};
    std::shared_ptr<Layout> layout;
    std::vector<uint32_t> offsets;
};
struct Push {
    std::shared_ptr<Layout> layout;
    VkShaderStageFlags stages;
    uint32_t offset;
    std::vector<uint8_t> bytes;
};
struct Rendering {
    VkRenderingInfo info{};
    std::vector<VkRenderingAttachmentInfo> colors;
    VkRenderingAttachmentInfo depth{}, stencil{};
    bool has_depth = false, has_stencil = false, supported = true;
    void reset(const VkRenderingInfo& source) {
        info = source;
        colors.clear();
        depth = {};
        stencil = {};
        has_depth = false;
        has_stencil = false;
        supported = true;
    }
    void pointers() {
        info.pColorAttachments = colors.empty() ? nullptr : colors.data();
        info.pDepthAttachment = has_depth ? &depth : nullptr;
        info.pStencilAttachment = has_stencil ? &stencil : nullptr;
    }
};
struct CommandBindings {
    VkPipeline graphics{}, compute{};
    std::array<VkBuffer, vkfix::kVertexStoreBindings> vertices{};
    std::array<VkDeviceSize, vkfix::kVertexStoreBindings> offsets{};
    std::array<VkDeviceSize, vkfix::kVertexStoreBindings> sizes = [] {
        std::array<VkDeviceSize, vkfix::kVertexStoreBindings> values;
        values.fill(VK_WHOLE_SIZE);
        return values;
    }();
    std::map<uint32_t, uint32_t> dynamic_strides;
    std::map<uint32_t, uint32_t> vertex_input_strides;
    std::vector<vkfix::VertexStoreAttribute> vertex_attributes;
    bool vertex_input_set = false;
    VkBuffer index{};
    VkDeviceSize index_offset = 0;
    VkDeviceSize index_size = VK_WHOLE_SIZE;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    const char* sized_index_command = nullptr;
    std::optional<uint32_t> restart_index;
    PFN_vkCmdSetPrimitiveRestartEnable set_restart_enable{};
    VkBool32 restart_enabled = VK_FALSE;
    PFN_vkCmdSetPrimitiveTopology set_topology{};
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    std::vector<BoundSet> graphics_sets, compute_sets;
    VkShaderStageFlags push_restore_stages = VK_SHADER_STAGE_COMPUTE_BIT;
    std::vector<Push> replay_pushes;
    std::vector<uint8_t> vertex_push, geometry_push, control_push, evaluation_push;
    std::array<std::vector<std::optional<VkViewport>>, 2> viewports;
    std::array<std::vector<std::optional<VkRect2D>>, 2> scissors;
    const char* viewport_count_command = nullptr;
    const char* scissor_count_command = nullptr;
    struct FeedbackBinding {
        VkBuffer buffer{};
        VkDeviceSize offset = 0, size = VK_WHOLE_SIZE;
        VkBindTransformFeedbackBuffer2InfoEXT address{};
        PFN_vkCmdBindTransformFeedbackBuffers2EXT bind_address{};

        void restore(VkCommandBuffer cmd, PFN_vkCmdBindTransformFeedbackBuffersEXT bind_buffer) const {
            if (bind_address)
                bind_address(cmd, 0, 1, &address);
            else if (buffer)
                bind_buffer(cmd, 0, 1, &buffer, &offset, &size);
        }
    } feedback_zero;
    std::vector<bool> feedback_bindings;
};
struct FeedbackStart {
    uint32_t first = 0, count = 0;
    std::vector<VkBuffer> buffers;
    std::vector<VkDeviceSize> offsets;
    std::vector<VkBindTransformFeedbackBuffer2InfoEXT> addresses;
    PFN_vkCmdBeginTransformFeedbackEXT begin{};
    PFN_vkCmdBeginTransformFeedback2EXT begin_address{};
    VkBuffer checkpoint{};
    VkDeviceAddress checkpoint_address{};
    VkDeviceSize counter_offset = 0;
    std::vector<uint32_t> primitive_bytes;
    VkQueryPool query{};
    VkDescriptorSet query_set{};
    PFN_vkCmdBeginQueryIndexedEXT begin_query{};
    PFN_vkCmdEndQueryIndexedEXT end_query{};
    VkPipeline query_advance{};
    VkPipelineLayout query_layout{};
    VkBuffer replay_arguments{};
    VkDeviceSize replay_offset = 0;
    bool replay_recorded = false;
    bool checkpoint_bank = false;
    bool preserve_empty = false;
    bool started = false;

    void start(VkCommandBuffer cmd) {
        if (begin_address)
            begin_address(cmd, first, count, addresses.empty() ? nullptr : addresses.data());
        else
            begin(cmd, first, count, buffers.empty() ? nullptr : buffers.data(), offsets.empty() ? nullptr : offsets.data());
        started = true;
    }
};
struct DescriptorBuffer {
    Buffer arguments;
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
};
struct FeedbackQueryScratch {
    VkQueryPool query{};
    VkDescriptorPool pool{};
};
struct OcclusionSegment {
    static constexpr uint32_t queries_per_pool = 32;
    size_t completed = 0;
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    Buffer sample;
    VkPipeline pipeline{};
    VkPipelineLayout layout{};
    VkQueryControlFlags flags{};
    bool recording = false;
};
struct Command : CommandBindings {
    struct Conditional {
        VkConditionalRenderingBeginInfoEXT info{};
        VkBuffer snapshot{};
        VkBuffer* replay_snapshot = nullptr;
        bool inside = false;
    };
    struct CaptureTarget {
        VkImage image{};
        VkImageView view{};
        VkDeviceMemory memory{};
        VkFramebuffer framebuffer{};
    } tess_target, tess_atlas;
    Buffer tess_atlas_pixels;
    VkDevice device{};
    VkCommandPool pool{};
    bool primary = true, compute_queue = true;
    std::vector<DrawResources> resources;
    std::vector<Buffer> conditional_buffers;
    std::optional<Conditional> conditional;
    uint64_t indirect_sequence = 0;
    Rendering rendering;
    std::vector<VkRenderingAttachmentInfo> color_resolves;
    VkRenderPassBeginInfo legacy_begin{};
    VkRenderPass legacy_finish{};
    std::vector<VkClearValue> legacy_clear_values;
    std::vector<std::shared_ptr<vkfix::MultiviewPassResources>> legacy_passes;
    bool native_render_pass2 = false;
    bool restore_after_resume = false;
    bool active = false, legacy = false;
    uint32_t queries = 0;
    std::optional<FeedbackStart> feedback;
    std::vector<Buffer> feedback_checkpoints;
    std::vector<DescriptorBuffer> feedback_copy_scratch;
    std::vector<DescriptorBuffer> occlusion_copy_scratch;
    std::vector<FeedbackQueryScratch> feedback_query_scratch;
    std::optional<std::pair<VkQueryPool, uint32_t>> outside_occlusion;
    std::vector<VkQueryPool> occlusion_queries;
    std::map<VkQueryPool, OcclusionSegment> occlusion_segments;
    std::optional<VkQueryPool> active_occlusion_segment;
    bool relocated_occlusion = false, close_occlusion_at_pass_end = false;
    VkResult error = VK_SUCCESS;
};
struct ShaderCode {
    ShaderCode(const uint32_t* begin, const uint32_t* end) : words(begin, end) {}
    explicit ShaderCode(std::vector<uint32_t> code) : words(std::move(code)) {}
    bool has_storage_effects() const {
        std::call_once(reflected, [&] { storage_effects = vkfix::vertex_has_storage_effects(words); });
        return storage_effects;
    }
    const std::vector<uint32_t> words;
    mutable std::once_flag reflected;
    mutable bool storage_effects = false;
};

bool replayable_stage_chain(const VkPipelineShaderStageCreateInfo& stage) {
    const auto* head = static_cast<const VkBaseInStructure*>(stage.pNext);
    return !head || (!stage.module && head->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO &&
                     !head->pNext);
}

struct Device {
    std::shared_ptr<VertexStoreEmulator::MemoryStats> stats =
        std::make_shared<VertexStoreEmulator::MemoryStats>();
    uint64_t presents = 0;
    uint64_t render_splits = 0;
    bool reported_emulated_draws = false;
    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    std::optional<VkPhysicalDeviceDescriptorIndexingProperties> descriptor_indexing;
    VkDescriptorSetLayout private_set{}, geometry_set{}, control_set{}, evaluation_set{}, evaluation_color_set{};
    VkDescriptorSetLayout geometry_triangle_set{}, tess_geometry_set{}, tess_geometry_compute_set{}, tess_geometry_evaluation_set{};
    std::map<std::pair<VkDescriptorSetLayout, uint32_t>, VkDescriptorSetLayout> input_layouts;
    bool tess_eval_capture = false, tess_point_size = false;
    bool geometry_shader = false;
    bool indirect_first_instance = false;
    bool address_counters = false;
    VkDeviceSize feedback_capture_limit = 0;
    uint32_t feedback_record_limit = 0;
    PFN_vkCmdBindTransformFeedbackBuffersEXT bind_feedback{};
    PFN_vkCmdBeginTransformFeedbackEXT begin_feedback{};
    PFN_vkCmdEndTransformFeedbackEXT end_feedback{};
    bool tess_capture_color = false;
    bool tess_evaluation_atlas = false;
    vkfix::VertexStore16BitArithmetic arithmetic16;
    VkRenderPass tess_capture_pass{};
    VkRenderPass tess_atlas_pass{};
    VkFramebuffer tess_capture_framebuffer{};
    VkDescriptorSetLayout indirect_set{};
    VkPipelineLayout indirect_layout{};
    VkPipeline indirect_pipeline{}, indirect_address_pipeline{}, assembly_pipeline{};
    VkPipelineLayout feedback_copy_layout{};
    VkPipeline feedback_copy_pipeline{};
    VkPipeline feedback_query_pipeline{};
    VkDescriptorSetLayout feedback_copy_set{};
    bool shader_feedback_uses_query = false;
    std::map<VkShaderModule, std::shared_ptr<const ShaderCode>> shaders;
    std::set<VkFramebuffer> framebuffers;
    std::set<VkQueryPool> occlusion_pools;
    std::map<VkQueryPool, Buffer> occlusion_totals;
    bool segment_occlusion = false;
    VkDescriptorSetLayout occlusion_sum_set{};
    VkPipelineLayout occlusion_sum_layout{};
    VkPipeline occlusion_sum_pipeline{};
    VkPipelineLayout occlusion_copy_layout{};
    VkPipeline occlusion_copy_pipeline{};
    struct BufferInfo {
        VkDeviceSize size;
        bool storage;
        bool transfer_source;
        bool transfer_destination;
    };
    std::map<VkBuffer, BufferInfo> buffers;
    std::map<VkDescriptorSetLayout, std::shared_ptr<SetInfo>> sets;
    std::map<VkPipelineLayout, std::shared_ptr<Layout>> layouts;
    std::map<VkPipeline, Pipeline> pipelines;
    std::map<VkCommandPool, bool> pools;
};
void release_buffer(VkDevice device, const Buffer& b) {
    if (b.mapped)
        REAL(UnmapMemory)(device, b.memory);
    if (b.handle)
        REAL(DestroyBuffer)(device, b.handle, nullptr);
    if (b.memory) {
        REAL(FreeMemory)(device, b.memory, nullptr);
        b.stats->scratch_bytes -= b.allocation_size;
    }
}
VertexScratch::~VertexScratch() {
    release_buffer(device, input);
    release_buffer(device, output);
}
void release(VkDevice device, DrawResources &r) {
    for (const auto& vertex : r.vertex_sets)
        if (vertex.pool)
            REAL(DestroyDescriptorPool)(device, vertex.pool, nullptr);
    if (r.pool)
        REAL(DestroyDescriptorPool)(device, r.pool, nullptr);
    if (r.indirect.mapped &&
        static_cast<const vkfix::VertexStoreIndirectParameters*>(r.indirect.mapped)->overflow)
        LOGE("vertex stores: indirect draw exceeded the allocated compute/replay range");
    if (r.tess_samples.mapped) {
        const auto& header = *static_cast<const vkfix::TessEvalCaptureHeader*>(r.tess_samples.mapped);
        if (header.count > header.capacity)
            LOGE("vertex stores: tessellation capture could not produce a complete sample stream");
    }
    const auto* captured_geometry = r.vertex ? r.geometry_samples.mapped : r.stage_input.mapped;
    if (captured_geometry && static_cast<const vkfix::GeometryStoreCaptureHeader*>(captured_geometry)->overflow)
        LOGE("vertex stores: tessellated geometry capture exceeded the indirect replay range");
    for (const auto* buffer : {&r.stage_input, &r.stage_output, &r.indirect, &r.tess_samples, &r.tess_output,
                               &r.geometry_samples, &r.geometry_output})
        release_buffer(device, *buffer);
    r = {};
}
void release_tess_capture_target(VkDevice device, Command::CaptureTarget& target) {
    if (target.framebuffer) REAL(DestroyFramebuffer)(device, target.framebuffer, nullptr);
    if (target.view) REAL(DestroyImageView)(device, target.view, nullptr);
    if (target.image) REAL(DestroyImage)(device, target.image, nullptr);
    if (target.memory) REAL(FreeMemory)(device, target.memory, nullptr);
    target = {};
}
void release_command_resources(Command& c) {
    for (auto& resource : c.resources) release(c.device, resource);
    for (const auto& buffer : c.conditional_buffers) release_buffer(c.device, buffer);
    for (const auto& buffer : c.feedback_checkpoints) release_buffer(c.device, buffer);
    for (const auto* buffers : {&c.feedback_copy_scratch, &c.occlusion_copy_scratch})
        for (const auto& scratch : *buffers) {
            const auto device = c.device;
            if (scratch.pool) REAL(DestroyDescriptorPool)(device, scratch.pool, nullptr);
            release_buffer(device, scratch.arguments);
        }
    for (const auto& scratch : c.feedback_query_scratch) {
        const auto device = c.device;
        if (scratch.query) REAL(DestroyQueryPool)(device, scratch.query, nullptr);
        if (scratch.pool) REAL(DestroyDescriptorPool)(device, scratch.pool, nullptr);
    }
    for (const auto query : c.occlusion_queries) {
        const auto device = c.device;
        REAL(DestroyQueryPool)(device, query, nullptr);
    }
    for (const auto& entry : c.occlusion_segments) {
        const auto device = c.device;
        const auto& segment = entry.second;
        if (segment.pool) REAL(DestroyDescriptorPool)(device, segment.pool, nullptr);
        release_buffer(device, segment.sample);
    }
    release_tess_capture_target(c.device, c.tess_target);
    release_tess_capture_target(c.device, c.tess_atlas);
    release_buffer(c.device, c.tess_atlas_pixels);
}
uint32_t scratch_memory_type(const Device& d, uint32_t bits, VkMemoryPropertyFlags required) {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < d.memory.memoryTypeCount; ++i) {
        const auto flags = d.memory.memoryTypes[i].propertyFlags;
        if (!(bits & (1u << i)) || (flags & required) != required) continue;
        if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) return i;
        if (fallback == UINT32_MAX) fallback = i;
    }
    return fallback;
}
bool allocate(VkDevice device, const Device &d, VkDeviceSize size, Buffer &b,
              VkBufferUsageFlags usage = 0, VkMemoryPropertyFlags required = 0) {
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (REAL(CreateBuffer)(device, &ci, nullptr, &b.handle) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    REAL(GetBufferMemoryRequirements)(device, b.handle, &req);
    const auto index = scratch_memory_type(d, req.memoryTypeBits, required);
    if (index == UINT32_MAX)
        return false;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    const VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                         VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ai.pNext = &flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = index;
    if (REAL(AllocateMemory)(device, &ai, nullptr, &b.memory) != VK_SUCCESS)
        return false;
    b.allocation_size = req.size;
    b.stats = d.stats;
    b.stats->scratch_bytes += req.size;
    b.stats->peak_scratch_bytes = std::max(b.stats->peak_scratch_bytes, b.stats->scratch_bytes);
    b.size = size;
    if (REAL(BindBufferMemory)(device, b.handle, b.memory, 0) != VK_SUCCESS)
        return false;
    if (required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        if (REAL(MapMemory)(device, b.memory, 0, size, 0, &b.mapped) != VK_SUCCESS)
            return false;
        memset(b.mapped, 0, size_t(size));
    }
    return true;
}
void barrier(VkDevice device, VkCommandBuffer cmd, VkPipelineStageFlags src,
             VkPipelineStageFlags dst, VkAccessFlags sa, VkAccessFlags da) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = sa;
    b.dstAccessMask = da;
    REAL(CmdPipelineBarrier)(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
}
bool create_internal_compute(VkDevice device, VkPipelineLayout layout, const std::vector<uint32_t>& code,
                             VkPipeline& pipeline) {
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = code.size() * sizeof(uint32_t);
    mi.pCode = code.data();
    VkShaderModule module{};
    if (REAL(CreateShaderModule)(device, &mi, nullptr, &module) != VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = layout;
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                module, "main", nullptr};
    if (LayerManager::get().dispatch_create_compute_pipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline) != VK_SUCCESS) {
        if (pipeline) REAL(DestroyPipeline)(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
    }
    REAL(DestroyShaderModule)(device, module, nullptr);
    return pipeline != VK_NULL_HANDLE;
}

bool prepare_feedback_counter_pipeline(VkDevice device, Device& d, bool query = false) {
    if (!query && !d.address_counters) return false;
    auto& pipeline = query ? d.feedback_query_pipeline : d.feedback_copy_pipeline;
    if (pipeline) return true;
    std::vector<uint32_t> code;
    std::string error;
    const auto build = query ? vkfix::build_feedback_query_advance_shader : vkfix::build_feedback_counter_copy_shader;
    if (!build(code, error)) {
        LOGE("vertex stores: feedback counter shader: %s", error.c_str());
        return false;
    }
    if (!d.feedback_copy_layout) {
        const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set.bindingCount = 1;
        set.pBindings = &binding;
        if (REAL(CreateDescriptorSetLayout)(device, &set, nullptr, &d.feedback_copy_set) != VK_SUCCESS)
            return false;
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &d.feedback_copy_set;
        if (REAL(CreatePipelineLayout)(device, &layout, nullptr, &d.feedback_copy_layout) != VK_SUCCESS) {
            REAL(DestroyDescriptorSetLayout)(device, d.feedback_copy_set, nullptr);
            d.feedback_copy_set = VK_NULL_HANDLE;
            return false;
        }
    }
    return create_internal_compute(device, d.feedback_copy_layout, code, pipeline);
}

bool prepare_occlusion_pipeline(VkDevice device, Device& d, bool copy = false) {
    auto& pipeline = copy ? d.occlusion_copy_pipeline : d.occlusion_sum_pipeline;
    auto& layout = copy ? d.occlusion_copy_layout : d.occlusion_sum_layout;
    if (pipeline) return true;
    if (!d.occlusion_sum_set) {
        const VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        const VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
        if (REAL(CreateDescriptorSetLayout)(device, &set, nullptr, &d.occlusion_sum_set) != VK_SUCCESS)
            return false;
    }
    if (!layout) {
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 3 * sizeof(uint32_t)};
        const VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            nullptr, 0, 1, &d.occlusion_sum_set, uint32_t(copy), copy ? &push : nullptr};
        if (REAL(CreatePipelineLayout)(device, &info, nullptr, &layout) != VK_SUCCESS)
            return false;
    }
    std::vector<uint32_t> code;
    std::string error;
    const auto build = copy ? vkfix::build_occlusion_query_copy_shader : vkfix::build_occlusion_query_sum_shader;
    return build(code, error) && create_internal_compute(device, layout, code, pipeline);
}

bool bind_occlusion_buffers(VkDevice device, const Device& d, const Buffer& totals, const Buffer& sample,
                            VkDescriptorPool& descriptor_pool, VkDescriptorSet& descriptor_set) {
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    const VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &size};
    if (REAL(CreateDescriptorPool)(device, &pool, nullptr, &descriptor_pool) != VK_SUCCESS) return false;
    const VkDescriptorSetAllocateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        nullptr, descriptor_pool, 1, &d.occlusion_sum_set};
    if (REAL(AllocateDescriptorSets)(device, &set, &descriptor_set) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo infos[]{{totals.handle, 0, totals.size}, {sample.handle, 0, sample.size}};
    const VkWriteDescriptorSet writes[]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[0]},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[1]},
    };
    REAL(UpdateDescriptorSets)(device, 2, writes, 0, nullptr);
    return true;
}

bool prepare_occlusion_segment(Command& c, Device& d, const Buffer& totals, OcclusionSegment& segment) {
    const auto device = c.device;
    if (!prepare_occlusion_pipeline(device, d) || !allocate(device, d, 3 * sizeof(uint32_t), segment.sample) ||
        !bind_occlusion_buffers(device, d, totals, segment.sample, segment.pool, segment.set)) return false;
    segment.pipeline = d.occlusion_sum_pipeline;
    segment.layout = d.occlusion_sum_layout;
    return true;
}

VkResult reserve_occlusion_query(VkCommandBuffer cmd, Command& c, const OcclusionSegment& segment) {
    constexpr auto slots = OcclusionSegment::queries_per_pool;
    if (segment.completed % slots) return VK_SUCCESS;
    const auto block = segment.completed / slots;
    const auto device = c.device;
    if (block == c.occlusion_queries.size()) {
        try {
            c.occlusion_queries.emplace_back();
        } catch (const std::bad_alloc&) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        const VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_OCCLUSION, slots};
        const auto result = REAL(CreateQueryPool)(device, &info, nullptr, &c.occlusion_queries.back());
        if (result != VK_SUCCESS) {
            c.occlusion_queries.pop_back();
            return result;
        }
    }
    // Result copies for the preceding logical query precede this reset in
    // the same command buffer, so only its maximum segment count is needed.
    REAL(CmdResetQueryPool)(cmd, c.occlusion_queries[block], 0, slots);
    return VK_SUCCESS;
}

VkResult begin_occlusion_segment(VkCommandBuffer cmd, Command& c) {
    if (!c.active_occlusion_segment || c.error != VK_SUCCESS) return c.error;
    auto& segment = c.occlusion_segments.at(*c.active_occlusion_segment);
    if (segment.recording) return VK_SUCCESS;
    constexpr auto slots = OcclusionSegment::queries_per_pool;
    const auto device = c.device;
    const auto status = reserve_occlusion_query(cmd, c, segment);
    if (status != VK_SUCCESS) return status;
    REAL(CmdBeginQuery)(cmd, c.occlusion_queries[segment.completed / slots], uint32_t(segment.completed % slots), segment.flags);
    segment.recording = true;
    return VK_SUCCESS;
}

void end_occlusion_segment(VkCommandBuffer cmd, Command& c) {
    if (!c.active_occlusion_segment) return;
    auto& segment = c.occlusion_segments.at(*c.active_occlusion_segment);
    if (!segment.recording) return;
    constexpr auto slots = OcclusionSegment::queries_per_pool;
    const auto device = c.device;
    REAL(CmdEndQuery)(cmd, c.occlusion_queries[segment.completed / slots], uint32_t(segment.completed % slots));
    segment.recording = false;
    ++segment.completed;
}

void sum_occlusion_segments(VkCommandBuffer cmd, const Command& c, const OcclusionSegment& segment) {
    if (!segment.completed) return;
    const auto device = c.device;
    constexpr auto slots = OcclusionSegment::queries_per_pool;
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, segment.pipeline);
    REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, segment.layout, 0, 1, &segment.set, 0, nullptr);
    for (size_t i = 0; i < segment.completed; ++i) {
        REAL(CmdCopyQueryPoolResults)(cmd, c.occlusion_queries[i / slots], uint32_t(i % slots), 1, segment.sample.handle,
            0, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        REAL(CmdDispatch)(cmd, 1, 1, 1);
        barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
}

bool prepare_parameter_pipeline(VkDevice device, Device& d, bool assembly = false, bool address_counter = false) {
    auto& pipeline = assembly ? d.assembly_pipeline :
        address_counter ? d.indirect_address_pipeline : d.indirect_pipeline;
    if (pipeline)
        return true;
    std::vector<uint32_t> code;
    std::string error;
    if (!(assembly ? vkfix::build_vertex_store_assembly_shader(code, error) :
                     vkfix::build_vertex_store_indirect_shader(code, error, address_counter))) {
        LOGE("vertex stores: %s parameter shader: %s", assembly ? "primitive assembly" : "indirect draw", error.c_str());
        return false;
    }
    if (!d.indirect_layout) {
        const VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        si.bindingCount = uint32_t(std::size(bindings));
        si.pBindings = bindings;
        if (REAL(CreateDescriptorSetLayout)(device, &si, nullptr, &d.indirect_set) != VK_SUCCESS)
            return false;
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1;
        li.pSetLayouts = &d.indirect_set;
        if (REAL(CreatePipelineLayout)(device, &li, nullptr, &d.indirect_layout) != VK_SUCCESS) {
            REAL(DestroyDescriptorSetLayout)(device, d.indirect_set, nullptr);
            d.indirect_set = VK_NULL_HANDLE;
            return false;
        }
    }
    return create_internal_compute(device, d.indirect_layout, code, pipeline);
}

constexpr VkFormat tess_capture_color_format = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat tess_atlas_format = VK_FORMAT_R32G32B32A32_UINT;
constexpr VkExtent2D tess_atlas_storage_extent{512, 64};
constexpr VkExtent2D tess_atlas_extent = tess_atlas_storage_extent;
constexpr VkDeviceSize tess_atlas_bytes = VkDeviceSize(tess_atlas_storage_extent.width) * tess_atlas_storage_extent.height * 16;
constexpr uint32_t tess_atlas_collection_passes = 16;
constexpr VkDeviceSize capture_hash_stride = sizeof(uint32_t) * vkfix::capture_hash_slots_per_record;

bool prepare_tess_capture_pass(VkDevice device, Device& d, bool atlas = false) {
    auto& render_pass = atlas ? d.tess_atlas_pass : d.tess_capture_pass;
    if (render_pass)
        return true;
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    const VkAttachmentDescription color{0, atlas ? tess_atlas_format : tess_capture_color_format, VK_SAMPLE_COUNT_1_BIT,
        atlas ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        atlas ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDependency reuse{VK_SUBPASS_EXTERNAL, 0,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | (atlas ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u),
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | (atlas ? VK_ACCESS_TRANSFER_READ_BIT : 0u),
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0};
    if (d.tess_capture_color || atlas) {
        pass.attachmentCount = 1;
        pass.pAttachments = &color;
        pass.dependencyCount = 1;
        pass.pDependencies = &reuse;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &color_ref;
    }
    if (REAL(CreateRenderPass)(device, &pass, nullptr, &render_pass) != VK_SUCCESS)
        return false;
    if (d.tess_capture_color || atlas) return true;
    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = d.tess_capture_pass;
    fb.width = fb.height = fb.layers = 1;
    if (REAL(CreateFramebuffer)(device, &fb, nullptr, &d.tess_capture_framebuffer) == VK_SUCCESS)
        return true;
    REAL(DestroyRenderPass)(device, d.tess_capture_pass, nullptr);
    d.tess_capture_pass = VK_NULL_HANDLE;
    return false;
}

VkFramebuffer tess_capture_framebuffer(Command& c, const Device& d, bool atlas = false) {
    if (!atlas && !d.tess_capture_color) return d.tess_capture_framebuffer;
    auto& target = atlas ? c.tess_atlas : c.tess_target;
    if (target.framebuffer) return target.framebuffer;
    const auto device = c.device;
    const auto failed = [&] {
        release_tess_capture_target(device, target);
        return VkFramebuffer{};
    };
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = atlas ? tess_atlas_format : tess_capture_color_format;
    const auto extent = atlas ? tess_atlas_storage_extent : VkExtent2D{1, 1};
    image.extent = {extent.width, extent.height, 1};
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (atlas ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (REAL(CreateImage)(device, &image, nullptr, &target.image) != VK_SUCCESS) return failed();
    VkMemoryRequirements requirements{};
    REAL(GetImageMemoryRequirements)(device, target.image, &requirements);
    const auto type = scratch_memory_type(d, requirements.memoryTypeBits, 0);
    if (type == UINT32_MAX) return failed();
    const VkMemoryAllocateInfo memory{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
    if (REAL(AllocateMemory)(device, &memory, nullptr, &target.memory) != VK_SUCCESS ||
        REAL(BindImageMemory)(device, target.image, target.memory, 0) != VK_SUCCESS) return failed();
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = target.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = image.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (REAL(CreateImageView)(device, &view, nullptr, &target.view) != VK_SUCCESS) return failed();
    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = atlas ? d.tess_atlas_pass : d.tess_capture_pass;
    fb.width = extent.width;
    fb.height = extent.height;
    fb.layers = 1;
    fb.attachmentCount = 1;
    fb.pAttachments = &target.view;
    if (REAL(CreateFramebuffer)(device, &fb, nullptr, &target.framebuffer) != VK_SUCCESS) return failed();
    return target.framebuffer;
}

bool private_storage_fits(Device& d, const Layout& layout, VkShaderStageFlags stages,
                          uint64_t stage_count, uint64_t layout_count) {
    struct DescriptorCounts {
        uint64_t stage_resources, stage_storage, all_storage;
    };
    DescriptorCounts regular{stage_count, stage_count, layout_count};
    DescriptorCounts all = regular;
    bool has_update_after_bind = false;
    for (const auto& set : layout.sets) {
        const auto& info = *set;
        const bool update = (info.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0;
        has_update_after_bind |= update;
        for (const auto& item : info.bindings) {
            const auto& binding = item.second;
            const bool storage = binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                 binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            const bool visible = (binding.stages & stages) != 0;
            const auto add = [&](DescriptorCounts& counts) {
                if (visible)
                    counts.stage_resources += binding.count;
                if (storage) {
                    counts.all_storage += binding.count;
                    if (visible)
                        counts.stage_storage += binding.count;
                }
            };
            add(all);
            if (!update)
                add(regular);
        }
    }
    const auto& limit = d.properties.limits;
    if (regular.stage_storage > limit.maxPerStageDescriptorStorageBuffers ||
        regular.all_storage > limit.maxDescriptorSetStorageBuffers ||
        regular.stage_resources > limit.maxPerStageResources)
        return false;
    if (has_update_after_bind) {
        if (!d.descriptor_indexing) {
            auto& indexing = d.descriptor_indexing.emplace();
            indexing.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &indexing};
            auto query = fn<PFN_vkGetPhysicalDeviceProperties2>(VK_NULL_HANDLE, "vkGetPhysicalDeviceProperties2");
            if (!query)
                query = fn<PFN_vkGetPhysicalDeviceProperties2>(VK_NULL_HANDLE, "vkGetPhysicalDeviceProperties2KHR");
            if (query)
                query(d.physical, &properties);
        }
        const auto& indexing = *d.descriptor_indexing;
        if (all.stage_storage > std::max(limit.maxPerStageDescriptorStorageBuffers,
                                          indexing.maxPerStageDescriptorUpdateAfterBindStorageBuffers) ||
            all.all_storage > std::max(limit.maxDescriptorSetStorageBuffers,
                                      indexing.maxDescriptorSetUpdateAfterBindStorageBuffers) ||
            all.stage_resources > std::max(limit.maxPerStageResources, indexing.maxPerStageUpdateAfterBindResources))
            return false;
    }
    return true;
}

void prepare_vertex_input_layout(VkDevice device, Device& d, Pipeline& p,
                                 const VkDescriptorSetLayoutBinding* base, uint32_t base_count) {
    std::array<bool, vkfix::kVertexStoreBindings> used{};
    for (const auto& attr : p.attributes)
        used[attr.binding] = true;
    std::vector<uint32_t> input_bindings;
    for (uint32_t binding = 0; binding < used.size(); ++binding)
        if (used[binding])
            input_bindings.push_back(binding);
    input_bindings.push_back(vkfix::kVertexStoreBindings); // The index stream.
    constexpr VkShaderStageFlags compute_stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
        VK_SHADER_STAGE_GEOMETRY_BIT;
    uint32_t slots = uint32_t(input_bindings.size());
    const auto fits = [&](uint32_t count) {
        const uint64_t total = base_count + count;
        return private_storage_fits(d, *p.original, compute_stages, total, total);
    };
    if (p.dynamic_vertex) {
        slots = std::min(d.properties.limits.maxVertexInputBindings, vkfix::kVertexStoreBindings) + 1;
        while (slots && !fits(slots)) --slots;
    } else if (!fits(slots)) {
        return;
    }
    if (!slots)
        return;
    const auto key = std::make_pair(p.private_layout, slots);
    auto cached = d.input_layouts.find(key);
    if (cached == d.input_layouts.end()) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(base, base + base_count);
        for (uint32_t i = 0; i < slots; ++i)
            bindings.push_back({base_count + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = uint32_t(bindings.size());
        info.pBindings = bindings.data();
        VkDescriptorSetLayout layout{};
        if (REAL(CreateDescriptorSetLayout)(device, &info, nullptr, &layout) != VK_SUCCESS)
            return;
        cached = d.input_layouts.emplace(key, layout).first;
    }
    p.private_layout = cached->second;
    p.input_binding_base = base_count;
    if (p.dynamic_vertex)
        p.dynamic_vertex->direct_slots = slots;
    else
        p.input_bindings = std::move(input_bindings);
}

VkDescriptorSet vertex_input_set(VkDevice device, const Pipeline& p, DrawResources& resources,
                                 const std::vector<VkDescriptorBufferInfo>& sources) {
    if (sources.empty())
        return resources.sets[0];
    const auto equal = [](const VkDescriptorBufferInfo& a, const VkDescriptorBufferInfo& b) {
        return a.buffer == b.buffer && a.offset == b.offset && a.range == b.range;
    };
    for (const auto& entry : resources.vertex_sets)
        if (std::equal(sources.begin(), sources.end(), entry.sources.begin(), entry.sources.end(), equal))
            return entry.set;

    VertexInputSet entry;
    entry.sources = sources;
    entry.set = resources.sets[0];
    if (!resources.vertex_sets.empty()) {
        // The arena can be reused with different source buffers. Previously
        // recorded dispatches keep immutable descriptors for their bindings.
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p.input_binding_base + (p.dynamic_vertex ? p.dynamic_vertex->direct_slots : uint32_t(sources.size()))};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 1;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        if (REAL(CreateDescriptorPool)(device, &pool, nullptr, &entry.pool) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo allocate_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate_info.descriptorPool = entry.pool;
        allocate_info.descriptorSetCount = 1;
        allocate_info.pSetLayouts = &p.private_layout;
        if (REAL(AllocateDescriptorSets)(device, &allocate_info, &entry.set) != VK_SUCCESS) {
            REAL(DestroyDescriptorPool)(device, entry.pool, nullptr);
            return VK_NULL_HANDLE;
        }
    }
    const auto& scratch = *resources.vertex;
    const VkDescriptorBufferInfo input{scratch.input.handle, 0, scratch.input.size};
    std::vector<VkDescriptorBufferInfo> infos{{scratch.output.handle, 0, scratch.output.size}, input};
    infos.reserve(2 + sources.size());
    for (const auto& source : sources)
        infos.push_back(source.buffer ? source : input);
    std::vector<VkWriteDescriptorSet> writes(infos.size());
    for (uint32_t i = 0; i < infos.size(); ++i) {
        auto& write = writes[i];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = entry.set;
        write.dstBinding = i < 2 ? i : p.input_binding_base + i - 2;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &infos[i];
    }
    REAL(UpdateDescriptorSets)(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
    const auto set = entry.set;
    resources.vertex_sets.push_back(std::move(entry));
    return set;
}

VkResult compile_compute_stage(VkDevice device, VkPipelineCache cache, VkPipelineLayout layout,
                               VkPipelineShaderStageCreateInfo stage, VkPipeline* out) {
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = layout;
    ci.stage = stage;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.pName = "main";
    return LayerManager::get().dispatch_create_compute_pipelines(device, cache, 1, &ci, nullptr, out);
}

const DynamicVertexPipeline::Variant* vertex_variant(VkDevice device, Pipeline& p, vkfix::VertexStore16BitArithmetic arithmetic,
    const std::vector<vkfix::VertexStoreAttribute>& attributes, std::string& error) {
    auto& dynamic = *p.dynamic_vertex;
    const auto found = dynamic.variants.find(attributes);
    if (found != dynamic.variants.end())
        return &found->second;
    DynamicVertexPipeline::Variant variant;
    if (dynamic.direct_slots) {
        std::array<bool, vkfix::kVertexStoreBindings> used{};
        for (const auto& attr : attributes)
            used[attr.binding] = true;
        for (uint32_t i = 0; i < used.size() && variant.input_bindings.size() + 1 < dynamic.direct_slots; ++i)
            if (used[i]) variant.input_bindings.push_back(i);
        variant.input_bindings.push_back(vkfix::kVertexStoreBindings);
    }
    vkfix::VertexStoreProgram program;
    if (!vkfix::lower_vertex_stores(dynamic.source->words, dynamic.entry.c_str(), p.private_set, attributes,
            program, p.input_binding_base, variant.input_bindings, dynamic.restart,
            vkfix::VertexStoreLowering::DynamicCompute, arithmetic)) {
        error = std::move(program.error);
        return nullptr;
    }
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = program.compute.size() * sizeof(uint32_t);
    mi.pCode = program.compute.data();
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.flags = dynamic.flags;
    if (REAL(CreateShaderModule)(device, &mi, nullptr, &stage.module) != VK_SUCCESS) {
        error = "dynamic vertex input shader module creation failed";
        return nullptr;
    }
    const VkSpecializationInfo specialization{uint32_t(dynamic.specialization_entries.size()),
        dynamic.specialization_entries.data(), dynamic.specialization_data.size(), dynamic.specialization_data.data()};
    if (specialization.mapEntryCount)
        stage.pSpecializationInfo = &specialization;
    Internal guard;
    const auto result = compile_compute_stage(device, VK_NULL_HANDLE, p.compute_layout, stage, &variant.compute);
    REAL(DestroyShaderModule)(device, stage.module, nullptr);
    if (result != VK_SUCCESS) {
        if (variant.compute)
            REAL(DestroyPipeline)(device, variant.compute, nullptr);
        error = "dynamic vertex input compute pipeline creation failed";
        return nullptr;
    }
    return &dynamic.variants.emplace(attributes, std::move(variant)).first->second;
}

template<class T>
void remember_bounds(std::vector<std::optional<T>>& saved, uint32_t first, uint32_t count,
                     const T* values, bool replace) {
    if (replace)
        saved.clear();
    saved.resize(std::max(saved.size(), size_t(first) + count));
    for (uint32_t i = 0; i < count; ++i)
        saved[first + i] = values[i];
}

template<class T>
bool copy_bounds(const std::vector<std::optional<T>>& saved, size_t count, std::vector<T>& copied) {
    if (!count || saved.size() < count)
        return false;
    copied.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!saved[i])
            return false;
        copied.push_back(*saved[i]);
    }
    return true;
}

VkResult create_tess_capture_pipeline(VkDevice device, const Device& d,
    const Pipeline& replay, const VkPipelineTessellationStateCreateInfo* tessellation,
    uint32_t stage_count, const VkPipelineShaderStageCreateInfo* stages, VkPipeline* pipeline,
    const VkGraphicsPipelineCreateInfo* native_inputs = nullptr, bool rasterizer_discard = false,
    VkExtent2D atlas_extent = {}) {
    const bool atlas = atlas_extent.width != 0;
    const auto extent = atlas ? atlas_extent : VkExtent2D{1, 1};
    const VkViewport viewport{0, 0, float(extent.width), float(extent.height), 0, 1};
    const VkRect2D scissor{{0, 0}, extent};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vs.viewportCount = vs.scissorCount = 1;
    vs.pViewports = &viewport;
    vs.pScissors = &scissor;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.lineWidth = 1;
    rs.rasterizerDiscardEnable = rasterizer_discard;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState color{};
    if (atlas) color.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (d.tess_capture_color || atlas) {
        cb.attachmentCount = 1;
        cb.pAttachments = &color;
    }
    VkDynamicState dynamic_states[4]{};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    if (replay.dynamic_vertex) dynamic_states[dynamic.dynamicStateCount++] = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
    if (replay.dynamic_stride) dynamic_states[dynamic.dynamicStateCount++] = VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE;
    if (native_inputs && replay.dynamic_topology)
        dynamic_states[dynamic.dynamicStateCount++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
    if (native_inputs && replay.dynamic_restart)
        dynamic_states[dynamic.dynamicStateCount++] = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
    dynamic.pDynamicStates = dynamic_states;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.stageCount = stage_count;
    ci.pStages = stages;
    ci.pVertexInputState = native_inputs ? native_inputs->pVertexInputState : &vi;
    ci.pInputAssemblyState = native_inputs ? native_inputs->pInputAssemblyState : &ia;
    ci.pTessellationState = tessellation;
    ci.pViewportState = &vs;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = dynamic.dynamicStateCount ? &dynamic : nullptr;
    ci.layout = replay.graphics_layout;
    ci.renderPass = atlas ? d.tess_atlas_pass : d.tess_capture_pass;
    Internal guard;
    return LayerManager::get().dispatch_create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &ci,
                                                                  nullptr, pipeline);
}
} // namespace
struct VertexStoreEmulator::Impl {
    std::atomic<uint32_t> active{0};
    std::atomic<size_t> replay_pipeline_count{0};
    std::recursive_mutex mutex;
    std::map<VkDevice, Device> devices;
    std::map<VkCommandBuffer, Command> commands;
    Command *command(VkCommandBuffer cmd) {
        if (internal_call)
            return nullptr;
        auto it = commands.find(cmd);
        return it == commands.end() ? nullptr : &it->second;
    }
    void fail(Command &c, const char *message) {
        if (c.error == VK_SUCCESS)
            LOGE("vertex store emulation: %s", message);
        c.error = VK_ERROR_FEATURE_NOT_PRESENT;
    }
};
VertexStoreEmulator::VertexStoreEmulator() : impl(std::make_unique<Impl>()) {}
VertexStoreEmulator::~VertexStoreEmulator() = default;
VertexStoreEmulator &VertexStoreEmulator::get() {
    static VertexStoreEmulator instance;
    return instance;
}
VertexStoreEmulator::MemoryStats VertexStoreEmulator::memory_stats(VkDevice device) {
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto d = impl->devices.find(device);
    if (d == impl->devices.end())
        return {};
    auto result = *d->second.stats;
    for (auto &c : impl->commands)
        if (c.second.device == device) {
            result.live_draws += c.second.resources.size();
            ++result.command_buffers;
        }
    return result;
}
void VertexStoreEmulator::on_present(VkDevice device) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto d = impl->devices.find(device);
    if (d == impl->devices.end())
        return;
    auto& state = d->second;
    const bool first_emulated_present = state.stats->total_draws && !state.reported_emulated_draws;
    if (++state.presents % 300 && !first_emulated_present)
        return;
    state.reported_emulated_draws |= first_emulated_present;
    auto stats = memory_stats(device);
    LOGI("vertex stores: frames=%llu draws=%llu renderSplits=%llu liveDraws=%llu scratch=%llu peak=%llu "
         "copiedInput=%llu clonedSetLayouts=%llu clonedPipelineLayouts=%llu",
         (unsigned long long)d->second.presents, (unsigned long long)stats.total_draws,
         (unsigned long long)state.render_splits,
         (unsigned long long)stats.live_draws, (unsigned long long)stats.scratch_bytes,
         (unsigned long long)stats.peak_scratch_bytes, (unsigned long long)stats.copied_input_bytes,
         (unsigned long long)stats.cloned_set_layouts,
         (unsigned long long)stats.cloned_pipeline_layouts);
}
bool VertexStoreEmulator::enabled(VkDevice device) {
    if (internal_call || !impl->active.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    return impl->devices.count(device) != 0;
}
void VertexStoreEmulator::enable(VkDevice device, VkPhysicalDevice physical, bool tess_eval_capture,
                                    bool tess_point_size, bool float16, bool int16, VkDeviceSize feedback_capture_limit,
                                    uint32_t feedback_record_limit, bool indirect_first_instance, bool address_counters,
                                    bool geometry_shader, bool segment_occlusion) {
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto &d = impl->devices[device];
    d.physical = physical;
    d.geometry_shader = geometry_shader;
    d.indirect_first_instance = indirect_first_instance;
    d.address_counters = address_counters;
    if (feedback_capture_limit && feedback_record_limit >= sizeof(vkfix::TessEvalCaptureSample)) {
        d.bind_feedback = REAL(CmdBindTransformFeedbackBuffersEXT);
        d.begin_feedback = REAL(CmdBeginTransformFeedbackEXT);
        d.end_feedback = REAL(CmdEndTransformFeedbackEXT);
        if (d.bind_feedback && d.begin_feedback && d.end_feedback) {
            d.feedback_capture_limit = feedback_capture_limit;
            d.feedback_record_limit = feedback_record_limit;
        }
    }
    d.tess_eval_capture = tess_eval_capture || d.feedback_capture_limit != 0;
    if (!d.tess_eval_capture) {
        const auto properties = fn<PFN_vkGetPhysicalDeviceImageFormatProperties>(VK_NULL_HANDLE,
            "vkGetPhysicalDeviceImageFormatProperties");
        VkImageFormatProperties format{};
        d.tess_evaluation_atlas = properties && properties(physical, tess_atlas_format, VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            0, &format) == VK_SUCCESS && format.maxExtent.width >= tess_atlas_storage_extent.width &&
            format.maxExtent.height >= tess_atlas_storage_extent.height && (format.sampleCounts & VK_SAMPLE_COUNT_1_BIT);
    }
    d.segment_occlusion = segment_occlusion && (d.tess_eval_capture || d.tess_evaluation_atlas);
    d.tess_point_size = tess_point_size;
    d.arithmetic16 = {float16, int16};
    fn<PFN_vkGetPhysicalDeviceProperties>(VK_NULL_HANDLE,
                                          "vkGetPhysicalDeviceProperties")(physical, &d.properties);
    // G610 can lose the device when a draw in an attachment-less pass is
    // followed by a draw with multisample depth. A masked 1x1 color target
    // keeps the capture on the working render path without changing its SSBO writes.
    const bool mali_g610 = d.properties.vendorID == 0x13b5 && std::strstr(d.properties.deviceName, "Mali-G610");
    d.tess_capture_color = mali_g610;
    // Data capture works on this driver, but TES and GS leave the byte counter unchanged.
    d.shader_feedback_uses_query = mali_g610;
    fn<PFN_vkGetPhysicalDeviceMemoryProperties>(
        VK_NULL_HANDLE, "vkGetPhysicalDeviceMemoryProperties")(physical, &d.memory);
    VkDescriptorSetLayoutBinding bindings[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = 2;
    ci.pBindings = bindings;
    if (REAL(CreateDescriptorSetLayout)(device, &ci, nullptr, &d.private_set) != VK_SUCCESS)
        d.private_set = VK_NULL_HANDLE;
    impl->active.store(uint32_t(impl->devices.size()), std::memory_order_release);
    LOGI("vertex stores: compute/replay enabled in splittable render scopes");
}
void VertexStoreEmulator::destroy_device(VkDevice device) {
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto it = impl->devices.find(device);
    if (it == impl->devices.end())
        return;
    for (auto c = impl->commands.begin(); c != impl->commands.end();) {
        if (c->second.device != device) {
            ++c;
            continue;
        }
        release_command_resources(c->second);
        c = impl->commands.erase(c);
    }
    auto &d = it->second;
    for (const auto &p : d.pipelines)
        release_pipeline(device, p.second);
    if (d.private_set)
        REAL(DestroyDescriptorSetLayout)(device, d.private_set, nullptr);
    if (d.geometry_set)
        REAL(DestroyDescriptorSetLayout)(device, d.geometry_set, nullptr);
    if (d.geometry_triangle_set)
        REAL(DestroyDescriptorSetLayout)(device, d.geometry_triangle_set, nullptr);
    if (d.tess_geometry_set)
        REAL(DestroyDescriptorSetLayout)(device, d.tess_geometry_set, nullptr);
    if (d.tess_geometry_compute_set)
        REAL(DestroyDescriptorSetLayout)(device, d.tess_geometry_compute_set, nullptr);
    if (d.tess_geometry_evaluation_set)
        REAL(DestroyDescriptorSetLayout)(device, d.tess_geometry_evaluation_set, nullptr);
    if (d.control_set)
        REAL(DestroyDescriptorSetLayout)(device, d.control_set, nullptr);
    if (d.evaluation_set)
        REAL(DestroyDescriptorSetLayout)(device, d.evaluation_set, nullptr);
    if (d.evaluation_color_set)
        REAL(DestroyDescriptorSetLayout)(device, d.evaluation_color_set, nullptr);
    for (const auto& item : d.input_layouts)
        REAL(DestroyDescriptorSetLayout)(device, item.second, nullptr);
    if (d.tess_capture_framebuffer)
        REAL(DestroyFramebuffer)(device, d.tess_capture_framebuffer, nullptr);
    if (d.tess_capture_pass)
        REAL(DestroyRenderPass)(device, d.tess_capture_pass, nullptr);
    if (d.tess_atlas_pass)
        REAL(DestroyRenderPass)(device, d.tess_atlas_pass, nullptr);
    if (d.indirect_pipeline)
        REAL(DestroyPipeline)(device, d.indirect_pipeline, nullptr);
    if (d.indirect_address_pipeline)
        REAL(DestroyPipeline)(device, d.indirect_address_pipeline, nullptr);
    if (d.feedback_copy_pipeline)
        REAL(DestroyPipeline)(device, d.feedback_copy_pipeline, nullptr);
    if (d.feedback_query_pipeline)
        REAL(DestroyPipeline)(device, d.feedback_query_pipeline, nullptr);
    if (d.feedback_copy_layout)
        REAL(DestroyPipelineLayout)(device, d.feedback_copy_layout, nullptr);
    if (d.feedback_copy_set)
        REAL(DestroyDescriptorSetLayout)(device, d.feedback_copy_set, nullptr);
    if (d.occlusion_sum_pipeline) REAL(DestroyPipeline)(device, d.occlusion_sum_pipeline, nullptr);
    if (d.occlusion_sum_layout) REAL(DestroyPipelineLayout)(device, d.occlusion_sum_layout, nullptr);
    if (d.occlusion_copy_pipeline) REAL(DestroyPipeline)(device, d.occlusion_copy_pipeline, nullptr);
    if (d.occlusion_copy_layout) REAL(DestroyPipelineLayout)(device, d.occlusion_copy_layout, nullptr);
    if (d.occlusion_sum_set) REAL(DestroyDescriptorSetLayout)(device, d.occlusion_sum_set, nullptr);
    for (const auto& [pool, totals] : d.occlusion_totals) release_buffer(device, totals);
    if (d.assembly_pipeline)
        REAL(DestroyPipeline)(device, d.assembly_pipeline, nullptr);
    if (d.indirect_layout)
        REAL(DestroyPipelineLayout)(device, d.indirect_layout, nullptr);
    if (d.indirect_set)
        REAL(DestroyDescriptorSetLayout)(device, d.indirect_set, nullptr);
    impl->replay_pipeline_count.fetch_sub(d.pipelines.size(), std::memory_order_release);
    impl->devices.erase(it);
    impl->active.store(uint32_t(impl->devices.size()), std::memory_order_release);
}
void VertexStoreEmulator::shader(VkDevice device, VkShaderModule module,
                                 const VkShaderModuleCreateInfo *ci) {
    if (!impl->active.load(std::memory_order_acquire))
        return;

    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (!enabled(device) || !ci || !ci->pCode || ci->codeSize % 4)
        return;
    impl->devices.at(device).shaders[module] =
        std::make_shared<ShaderCode>(ci->pCode, ci->pCode + ci->codeSize / sizeof(uint32_t));
}
void VertexStoreEmulator::erase_shader(VkDevice device, VkShaderModule module) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (enabled(device))
        impl->devices.at(device).shaders.erase(module);
}
VkBufferCreateInfo VertexStoreEmulator::buffer_info(VkDevice device, const VkBufferCreateInfo &ci) {
    if (!impl->active.load(std::memory_order_acquire))
        return ci;

    auto out = ci;
    if (enabled(device) && !ci.flags && !ci.pNext) {
        if (ci.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT))
            out.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (ci.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
            out.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (ci.usage & VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT)
            out.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    return out;
}
void VertexStoreEmulator::buffer(VkDevice device, VkBuffer b, const VkBufferCreateInfo *ci) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (enabled(device) && ci && !ci->flags && !ci->pNext)
        impl->devices.at(device).buffers[b] = {ci->size, (ci->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0,
            (ci->usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) != 0, (ci->usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) != 0};
}
void VertexStoreEmulator::erase_buffer(VkDevice device, VkBuffer b) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (enabled(device))
        impl->devices.at(device).buffers.erase(b);
}

void VertexStoreEmulator::set_layout(VkDevice device, VkDescriptorSetLayout set,
                                     const VkDescriptorSetLayoutCreateInfo *ci,
                                     const VkDescriptorSetLayoutCreateInfo *logical_info) {
    if (!impl->active.load(std::memory_order_acquire))
        return;

    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (!enabled(device) || !ci)
        return;
    auto s = std::make_shared<SetInfo>();
    auto &d = impl->devices.at(device);
    s->device = device;
    s->stats = d.stats;
    const auto& logical = logical_info ? *logical_info : *ci;
    s->flags = logical.flags;
    s->empty = logical.bindingCount == 0;
    // Reuse the native layout definition, including descriptor indexing flags.
    // The native create consumes the chain synchronously.
    const auto* chain = static_cast<const VkBaseInStructure*>(ci->pNext);
    s->supported = !(ci->flags & ~VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) &&
        (!chain || (chain->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO &&
            !chain->pNext));
    // Push emulation clears the native push-layout flag. Compatibility still
    // compares the logical definitions, including that flag and stage masks.
    const auto* logical_chain = static_cast<const VkBaseInStructure*>(logical.pNext);
    s->comparable = !logical_chain ||
        (logical_chain->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO &&
         !logical_chain->pNext);
    const auto* binding_flags = logical_chain && s->comparable
        ? reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(logical_chain) : nullptr;
    for (uint32_t i = 0; i < logical.bindingCount; ++i) {
        const auto& binding = logical.pBindings[i];
        if (binding.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
            binding.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
            s->dynamic_count += binding.descriptorCount;
        if (!s->comparable) continue;
        SetInfo::Binding definition{binding.descriptorType, binding.descriptorCount, binding.stageFlags,
            binding_flags && i < binding_flags->bindingCount ? binding_flags->pBindingFlags[i] : 0, {}};
        if (binding.descriptorCount && binding.pImmutableSamplers &&
            (binding.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
            binding.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
            definition.samplers.assign(binding.pImmutableSamplers,
                binding.pImmutableSamplers + binding.descriptorCount);
        }
        s->bindings.emplace(binding.binding, std::move(definition));
    }
    if (s->supported &&
        REAL(CreateDescriptorSetLayout)(device, ci, nullptr, &s->clone) != VK_SUCCESS)
        s->supported = false;
    if (s->clone)
        ++d.stats->cloned_set_layouts;
    d.sets[set] = s;
}
void VertexStoreEmulator::erase_set_layout(VkDevice device, VkDescriptorSetLayout set) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (enabled(device))
        impl->devices.at(device).sets.erase(set);
}
void VertexStoreEmulator::layout(VkDevice device, VkPipelineLayout handle,
                                 const VkPipelineLayoutCreateInfo *ci) {
    if (!impl->active.load(std::memory_order_acquire))
        return;

    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (!enabled(device) || !ci)
        return;
    auto &d = impl->devices.at(device);
    auto l = std::make_shared<Layout>();
    l->device = device;
    l->stats = d.stats;
    l->flags = ci->flags;
    std::vector<VkDescriptorSetLayout> sets;
    bool valid = !ci->pNext && !ci->flags;
    for (uint32_t i = 0; i < ci->setLayoutCount; ++i) {
        auto it = d.sets.find(ci->pSetLayouts[i]);
        if (it == d.sets.end()) {
            valid = false;
            break;
        }
        l->sets.push_back(it->second);
        sets.push_back(it->second->clone);
        valid &= it->second->supported;
    }
    if (ci->pushConstantRangeCount)
        l->pushes.assign(ci->pPushConstantRanges,
                         ci->pPushConstantRanges + ci->pushConstantRangeCount);
    auto copy = *ci;
    copy.pSetLayouts = sets.data();
    if (valid)
        REAL(CreatePipelineLayout)(device, &copy, nullptr, &l->clone);
    if (l->clone)
        ++d.stats->cloned_pipeline_layouts;
    d.layouts[handle] = l;
}
void VertexStoreEmulator::erase_layout(VkDevice device, VkPipelineLayout handle) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (enabled(device))
        impl->devices.at(device).layouts.erase(handle);
}
void VertexStoreEmulator::framebuffer(VkDevice device, VkFramebuffer handle,
                                      const VkFramebufferCreateInfo* info) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    const auto found = impl->devices.find(device);
    if (found == impl->devices.end())
        return;
    auto& d = found->second;
    if (!info) {
        d.framebuffers.erase(handle);
        return;
    }
    if (info->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT)
        return;
    d.framebuffers.insert(handle);
}

bool VertexStoreEmulator::create_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                           const VkGraphicsPipelineCreateInfo *infos,
                                           const VkAllocationCallbacks *allocator, VkPipeline *out,
                                           VkResult &result) {
    if (!impl->active.load(std::memory_order_acquire))
        return false;

    if (!enabled(device) || !infos || !count)
        return false;
    std::unique_lock<std::recursive_mutex> lock(impl->mutex);
    auto &d = impl->devices.at(device);
    std::vector<VkGraphicsPipelineCreateInfo> copies(infos, infos + count);
    std::vector<VkPipelineInputAssemblyStateCreateInfo> assemblies(count);
    std::vector<std::vector<VkPipelineShaderStageCreateInfo>> stages(count);
    std::vector<Pipeline> prepared(count);
    std::vector<VkShaderModule> temporary;
    VkPipelineVertexInputStateCreateInfo no_inputs{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    bool any = false;
    auto fail = [&](const char *why) {
        LOGE("vertex store pipeline rejected: %s", why);
        result = VK_ERROR_FEATURE_NOT_PRESENT;
    };
    result = VK_SUCCESS;
    for (uint32_t i = 0; i < count && result == VK_SUCCESS; ++i) {
        const auto &ci = infos[i];
        constexpr VkShaderStageFlags preraster = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
        std::vector<std::shared_ptr<const ShaderCode>> shaders(ci.stageCount);
        for (uint32_t s = 0; s < ci.stageCount; ++s) {
            const auto& stage = ci.pStages[s];
            if (!(stage.stage & (preraster | VK_SHADER_STAGE_FRAGMENT_BIT)))
                continue;
            if (!stage.module) {
                const auto* inline_shader = vku::find_pnext<VkShaderModuleCreateInfo>(
                    stage.pNext, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
                if (inline_shader && inline_shader->pCode &&
                    inline_shader->codeSize >= 5 * sizeof(uint32_t) &&
                    inline_shader->codeSize % sizeof(uint32_t) == 0) {
                    shaders[s] = std::make_shared<ShaderCode>(
                        inline_shader->pCode, inline_shader->pCode + inline_shader->codeSize / sizeof(uint32_t));
                    continue;
                }
            }
            auto code = d.shaders.find(stage.module);
            if (code == d.shaders.end()) {
                if (stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                    continue;
                fail("pre-raster shader code unavailable");
                break;
            }
            shaders[s] = code->second;
        }
        if (result != VK_SUCCESS)
            break;
        // The modules and layout references remain stable while their
        // pipelines are being created. Driver compilation must not block
        // unrelated command recording on this mutex.
        lock.unlock();
        for (uint32_t s = 0; s < ci.stageCount; ++s) {
            if (!shaders[s]) continue;
            const auto& stage = ci.pStages[s];
            std::vector<uint32_t> code;
            std::string error;
            if (!vkfix::prepare_vertex_store_shader(shaders[s]->words, stage.stage, stage.pName, code, error)) {
                fail(error.c_str());
                break;
            }
            if (!code.empty())
                shaders[s] = std::make_shared<ShaderCode>(std::move(code));
        }
        if (result != VK_SUCCESS) break;
        const VkPipelineShaderStageCreateInfo passthrough{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            nullptr, 0, VK_SHADER_STAGE_GEOMETRY_BIT, VK_NULL_HANDLE, "main", nullptr};
        std::vector<uint32_t> passthrough_code;
        std::vector<uint32_t> passthrough_fragment;
        bool passthrough_points = false;
        const auto code = [&](const VkPipelineShaderStageCreateInfo* stage) -> const std::vector<uint32_t>& {
            return stage == &passthrough ? passthrough_code : shaders[size_t(stage - ci.pStages)]->words;
        };
        const VkPipelineShaderStageCreateInfo *vertex = nullptr;
        const VkPipelineShaderStageCreateInfo *geometry = nullptr;
        const VkPipelineShaderStageCreateInfo *control = nullptr;
        const VkPipelineShaderStageCreateInfo *control_source = nullptr;
        const VkPipelineShaderStageCreateInfo *evaluation = nullptr;
        std::optional<vkfix::TessGeometryCaptureStage> fragment;
        bool vertex_effect = false, tessellation = false, evaluation_effect = false, has_geometry = false;
        for (uint32_t s = 0; s < ci.stageCount; ++s) {
            const auto &stage = ci.pStages[s];
            if (stage.stage == VK_SHADER_STAGE_VERTEX_BIT)
                vertex = &stage;
            if (stage.stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
                evaluation = &stage;
            if (stage.stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT)
                control_source = &stage;
            if (stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT && shaders[s] && replayable_stage_chain(stage))
                fragment.emplace(vkfix::TessGeometryCaptureStage{shaders[s]->words, stage.pName});
            has_geometry |= stage.stage == VK_SHADER_STAGE_GEOMETRY_BIT;
            tessellation |= (stage.stage & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) != 0;
            if (!(stage.stage & preraster) || !shaders[s] || !shaders[s]->has_storage_effects())
                continue;
            switch (stage.stage) {
            case VK_SHADER_STAGE_VERTEX_BIT:
                vertex_effect = true;
                break;
            case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
                control = &stage;
                break;
            case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
                evaluation_effect = true;
                break;
            case VK_SHADER_STAGE_GEOMETRY_BIT:
                geometry = &stage;
                break;
            default:
                break;
            }
            if (result != VK_SUCCESS)
                break;
        }
        if (result != VK_SUCCESS || (!vertex_effect && !geometry && !control && !evaluation_effect)) {
            lock.lock();
            continue;
        }
        if (evaluation_effect && !has_geometry && control_source && d.geometry_shader &&
            (d.segment_occlusion || test_segmented_occlusion_enabled())) {
            auto pass = ci.renderPass ? vkfix::ScopedVertexStorePass::acquire(device, ci.renderPass) : nullptr;
            if (!pass && ci.renderPass) pass = vkfix::MultiviewRenderPasses::get().acquire(device, ci.renderPass);
            const auto* rendering = vku::find_pnext<VkPipelineRenderingCreateInfo>(
                ci.pNext, VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
            const bool multiview = (pass && pass->native_view_mask()) || (rendering && rendering->viewMask);
            std::string error;
            if (!multiview && vkfix::build_tessellation_passthrough_geometry({code(control_source), control_source->pName},
                    {code(evaluation), evaluation->pName}, fragment ? &*fragment : nullptr,
                    d.properties.limits, passthrough_code, passthrough_fragment, passthrough_points, error)) {
                geometry = &passthrough;
            } else if (!error.empty()) {
                LOGW("vertex stores: tessellation passthrough unavailable: %s", error.c_str());
            }
        }
        bool batch_indirect = true;
        for (uint32_t s = 0; s < ci.stageCount; ++s)
            if (ci.pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT &&
                (!shaders[s] || shaders[s]->has_storage_effects()))
                batch_indirect = false;
        any = true;
        const bool tess_geometry = geometry && tessellation;
        const bool point_capture = geometry == &passthrough && passthrough_points;
        const bool evaluation_geometry = tess_geometry && evaluation_effect;
        const bool composed_geometry = tess_geometry && (vertex_effect || control || evaluation_effect);
        const bool native_geometry_capture = tess_geometry && !composed_geometry;
        const bool geometry_atlas = tess_geometry && !point_capture && d.tess_evaluation_atlas;
        const bool evaluation_atlas = evaluation_effect && d.tess_evaluation_atlas;
        if (tess_geometry && ((!d.tess_eval_capture && !d.tess_evaluation_atlas) || !control_source || !evaluation || !ci.pTessellationState ||
            !ci.pTessellationState->patchControlPoints)) {
            fail("tessellated geometry replay requires a capture route and both tessellation shaders");
            break;
        }
        if (composed_geometry) control = control_source;
        if (evaluation_effect) {
            if ((!d.tess_eval_capture && !evaluation_atlas) || !control_source || !replayable_stage_chain(*evaluation)) {
                fail("tessellation evaluation replay requires a capture route and a control shader");
                break;
            }
            control = control_source;
        }
        const auto* flags2 = vku::find_pnext<VkPipelineCreateFlags2CreateInfo>(
            ci.pNext, VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO);
        const VkPipelineCreateFlags2 flags = flags2 ? flags2->flags : ci.flags;
        if (!vertex || !replayable_stage_chain(*vertex) || (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)) {
            fail("vertex store replay requires a complete pipeline and a supported vertex stage chain");
            break;
        }
        if (geometry && (!replayable_stage_chain(*geometry) ||
                        (ci.pInputAssemblyState && ci.pInputAssemblyState->pNext))) {
            fail("geometry store replay requires a supported stage and input assembly chain");
            break;
        }
        if (control && (!replayable_stage_chain(*control) || !evaluation || !ci.pTessellationState ||
                        !ci.pTessellationState->patchControlPoints)) {
            fail("tessellation control replay requires a fixed input patch size");
            break;
        }
        const auto* replay = control ? control : geometry;
        bool dynamic_restart = false;
        bool dynamic_topology = false;
        bool dynamic_vertex = false, dynamic_stride = false;
        VkDynamicState viewport_state = VK_DYNAMIC_STATE_MAX_ENUM;
        VkDynamicState scissor_state = VK_DYNAMIC_STATE_MAX_ENUM;
        // Stages that do not need this feature still run on the graphics
        // pipeline and consume the outputs produced by the replay vertex shader.
        if (ci.renderPass) {
            auto pass = vkfix::ScopedVertexStorePass::acquire(device, ci.renderPass);
            if (!pass) pass = vkfix::MultiviewRenderPasses::get().acquire(device, ci.renderPass);
            vkfix::MultiviewPassResources::VertexStorePasses variants{};
            if (ci.subpass || !pass || pass->emulated() || (tess_geometry && pass->native_view_mask())) {
                fail("legacy render pass cannot be resumed for vertex stores");
                break;
            }
            const auto routes = LayerManager::get().get_device_spirv_extensions(device);
            const auto& dt = LayerManager::get().get_dispatch_table(device);
            result = pass->vertex_store_passes(variants, (routes & vkfix::NativeInputAttachmentAspects) != 0,
                dt.CreateRenderPass2, dt.depth_stencil_resolve);
            if (result != VK_SUCCESS || !variants.resume) {
                if (result == VK_ERROR_FEATURE_NOT_PRESENT || result == VK_SUCCESS)
                    fail("legacy render pass attachments cannot be preserved for vertex stores");
                break;
            }
        }
        if (tess_geometry) {
            const auto* info = vku::find_pnext<VkPipelineRenderingCreateInfo>(
                ci.pNext, VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
            if (info && info->viewMask) {
                fail("tessellated geometry capture requires a single native view");
                break;
            }
        }
        if (ci.pDynamicState)
            for (uint32_t s = 0; s < ci.pDynamicState->dynamicStateCount; ++s) {
                const auto state = ci.pDynamicState->pDynamicStates[s];
                dynamic_restart |= state == VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
                dynamic_topology |= state == VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
                dynamic_vertex |= state == VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
                dynamic_stride |= state == VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE;
                if ((control || tess_geometry) && state == VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT)
                    fail("unsupported dynamic patch size");
                if (evaluation_effect || tess_geometry) {
                    switch (state) {
                    case VK_DYNAMIC_STATE_VIEWPORT:
                    case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:
                        viewport_state = state;
                        break;
                    case VK_DYNAMIC_STATE_SCISSOR:
                    case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:
                        scissor_state = state;
                        break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:
                    case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT:
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:
                        break;
                    default:
                        fail("tessellation capture cannot restore the requested dynamic state");
                        break;
                    }
                }
            }
        if (result != VK_SUCCESS)
            break;
        const auto* assembly = ci.pInputAssemblyState;
        if (!assembly && !(dynamic_topology && dynamic_restart)) {
            fail("missing input assembly state");
            break;
        }
        const auto topology = assembly ? assembly->topology : VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
        if ((control || tess_geometry) && !dynamic_topology && topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
            fail("tessellation control replay requires patch topology");
            break;
        }
        const bool primitive_restart = dynamic_restart || (assembly && assembly->primitiveRestartEnable);
        lock.lock();
        auto layout_it = d.layouts.find(ci.layout);
        if (layout_it == d.layouts.end() || !layout_it->second->clone) {
            fail("pipeline layout has no compatible descriptor layout clone");
            break;
        }
        const uint32_t base_bindings = evaluation_geometry ? 7u : native_geometry_capture ? 2u :
            (composed_geometry || evaluation_effect) ? 5u : replay ? 3u : 2u;
        const uint32_t private_bindings = base_bindings + uint32_t(evaluation_atlas || geometry_atlas);
        if (!d.private_set ||
            d.properties.limits.maxPerStageDescriptorStorageBuffers < private_bindings) {
            fail("device descriptor limits cannot fit the private replay buffers");
            break;
        }
        const bool allow_vertex_replay = geometry &&
            private_storage_fits(d, *layout_it->second, VK_SHADER_STAGE_VERTEX_BIT, 1, private_bindings);
        auto& private_layout = evaluation_geometry ? d.tess_geometry_evaluation_set :
            composed_geometry ? d.tess_geometry_compute_set : native_geometry_capture ? d.tess_geometry_set :
            evaluation_effect ? (evaluation_atlas ? d.evaluation_color_set : d.evaluation_set) :
            geometry ? (allow_vertex_replay ? d.geometry_triangle_set : d.geometry_set) :
            control ? d.control_set : d.private_set;
        const auto graphics_stage = VkShaderStageFlags(replay ? replay->stage : VK_SHADER_STAGE_VERTEX_BIT) |
            ((native_geometry_capture || (allow_vertex_replay && !composed_geometry)) ? VK_SHADER_STAGE_VERTEX_BIT : 0u);
        const auto header_stage = VkShaderStageFlags(native_geometry_capture ? (VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT) : !replay ? VK_SHADER_STAGE_VERTEX_BIT :
                                                      control ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT : 0u);
        constexpr VkShaderStageFlags geometry_replay_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | graphics_stage, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | header_stage |
             (native_geometry_capture && geometry_atlas ? VK_SHADER_STAGE_GEOMETRY_BIT : 0u), nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
             VK_SHADER_STAGE_COMPUTE_BIT | (composed_geometry && !evaluation_effect ?
                geometry_replay_stages : VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT), nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT |
             (composed_geometry && !evaluation_effect ? (geometry_atlas ? VK_SHADER_STAGE_GEOMETRY_BIT : 0u) :
                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
             VK_SHADER_STAGE_COMPUTE_BIT | (evaluation_atlas && !evaluation_geometry ? 0u : geometry_replay_stages), nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
             (geometry_atlas ? VK_SHADER_STAGE_GEOMETRY_BIT : 0u), nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (replay && !private_layout) {
            VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            si.bindingCount = private_bindings;
            si.pBindings = bindings;
            VkDescriptorSetLayout layout{};
            if (REAL(CreateDescriptorSetLayout)(device, &si, nullptr, &layout) != VK_SUCCESS) {
                fail("pre-raster replay descriptor layout creation failed");
                break;
            }
            private_layout = layout;
        }
        auto &p = prepared[i];
        p.private_layout = private_layout;
        // Keep the original per-draw ordering for fragment storage writers:
        // their side effects can participate in shader-level communication.
        p.batch_indirect = batch_indirect && !tess_geometry;
        p.viewport_state = viewport_state;
        p.scissor_state = scissor_state;
        if (evaluation_effect || tess_geometry) {
            p.rasterizer_discard = ci.pRasterizationState && ci.pRasterizationState->rasterizerDiscardEnable;
            if (ci.pViewportState) {
                p.viewport_count = ci.pViewportState->viewportCount;
                p.scissor_count = ci.pViewportState->scissorCount;
            }
        }
        if (replay)
            p.replay_stage = replay->stage;
        p.original = layout_it->second;
        p.private_set = uint32_t(p.original->sets.size());
        if (p.private_set >= d.properties.limits.maxBoundDescriptorSets) {
            // A trailing empty set has no shader resources, and replacing it
            // leaves all earlier application bindings layout-compatible.
            if (p.private_set != d.properties.limits.maxBoundDescriptorSets ||
                p.original->sets.empty() || !p.original->sets.back()->empty) {
                fail("device descriptor set limit leaves no slot for vertex replay");
                break;
            }
            --p.private_set;
        }
        p.dynamic_stride = dynamic_stride;
        if (dynamic_vertex)
            p.dynamic_vertex = std::make_unique<DynamicVertexPipeline>();
        if (!native_geometry_capture && !dynamic_vertex && ci.pVertexInputState) {
            const auto &vi = *ci.pVertexInputState;
            const auto* extension = static_cast<const VkBaseInStructure*>(vi.pNext);
            if (extension && (extension->sType != VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO ||
                              extension->pNext)) {
                fail("unsupported vertex input extension");
                break;
            }
            std::map<uint32_t, uint32_t> binding_divisors;
            if (const auto* divisors = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfo*>(extension))
                for (uint32_t b = 0; b < divisors->vertexBindingDivisorCount; ++b) {
                    const auto& divisor = divisors->pVertexBindingDivisors[b];
                    binding_divisors.emplace(divisor.binding, divisor.divisor);
                }
            for (uint32_t b = 0; b < vi.vertexBindingDescriptionCount; ++b) {
                const auto &binding = vi.pVertexBindingDescriptions[b];
                p.strides[binding.binding] = binding.stride;
            }
            for (uint32_t a = 0; a < vi.vertexAttributeDescriptionCount; ++a) {
                const auto &attr = vi.pVertexAttributeDescriptions[a];
                auto binding =
                    std::find_if(vi.pVertexBindingDescriptions,
                                 vi.pVertexBindingDescriptions + vi.vertexBindingDescriptionCount,
                                 [&](const auto &b) { return b.binding == attr.binding; });
                if (binding == vi.pVertexBindingDescriptions + vi.vertexBindingDescriptionCount ||
                    attr.binding >= vkfix::kVertexStoreBindings) {
                    fail("missing vertex binding");
                    break;
                }
                const auto divisor = binding_divisors.find(attr.binding);
                p.attributes.push_back({attr.location, attr.binding, attr.offset, attr.format,
                                        binding->inputRate, divisor == binding_divisors.end() ? 1 : divisor->second});
            }
        }
        if (result != VK_SUCCESS)
            break;
        if (!native_geometry_capture)
            prepare_vertex_input_layout(device, d, p, bindings, private_bindings);
        lock.unlock();
        p.primitive_restart = primitive_restart;
        p.dynamic_restart = dynamic_restart;
        p.dynamic_topology = dynamic_topology;
        const auto restart = !primitive_restart ? vkfix::VertexStoreRestart::Disabled :
            replay ? vkfix::VertexStoreRestart::ComputeAssembly : vkfix::VertexStoreRestart::IndexReplay;
        vkfix::VertexStoreProgram program;
        if (!native_geometry_capture && !vkfix::lower_vertex_stores(code(vertex), vertex->pName,
                                        p.private_set, p.attributes, program,
                                        p.input_binding_base, p.input_bindings, restart,
                                        dynamic_vertex ? vkfix::VertexStoreLowering::ReplayOnly :
                                                         vkfix::VertexStoreLowering::ComputeAndReplay,
                                        d.arithmetic16)) {
            fail(program.error.c_str());
            break;
        }
        p.output_words = program.output_words;
        p.replay_feedback = !replay && program.transform_feedback;
        p.resource_sets = program.resource_sets;
        if (p.dynamic_vertex && !native_geometry_capture) {
            auto& vi = *p.dynamic_vertex;
            vi.source = shaders[size_t(vertex - ci.pStages)];
            vi.entry = vertex->pName;
            vi.flags = vertex->flags;
            vi.locations = std::move(program.input_locations);
            vi.restart = restart;
            if (const auto* spec = vertex->pSpecializationInfo; spec && spec->mapEntryCount) {
                vi.specialization_entries.assign(spec->pMapEntries, spec->pMapEntries + spec->mapEntryCount);
                const auto* bytes = static_cast<const uint8_t*>(spec->pData);
                vi.specialization_data.assign(bytes, bytes + spec->dataSize);
            }
        }
        vkfix::GeometryStoreProgram geometry_program;
        std::vector<uint32_t> specialized_geometry;
        VkPipelineShaderStageCreateInfo geometry_stage{};
        vkfix::TessGeometryCaptureInputs capture_inputs;
        vkfix::TessControlStoreProgram control_program;
        vkfix::TessEvalStoreProgram evaluation_program;
        constexpr uint32_t instance_location = 0;
        if (control) {
            const auto width = ci.pTessellationState->patchControlPoints;
            p.primitive_layout = {width, width};
            const auto output_vertices = vkfix::tessellation_output_vertices(code(evaluation), evaluation->pName);
            if (!vkfix::lower_tess_control_stores(code(control), control->pName, p.private_set, width, program,
                    control_program, output_vertices, evaluation_effect ? instance_location : UINT32_MAX, d.arithmetic16)) {
                fail(control_program.error.c_str());
                break;
            }
            const auto& limits = d.properties.limits;
            if (control_program.output_vertices > limits.maxComputeWorkGroupInvocations ||
                control_program.output_vertices > limits.maxComputeWorkGroupSize[0]) {
                fail("tessellation output patch exceeds compute workgroup limits");
                break;
            }
            p.stage_invocations = 1;
            p.stage_record_words = control_program.patch_words;
        }
        auto replay_instance_location = UINT32_MAX;
        if (evaluation_effect) {
            std::string error;
            if (evaluation_geometry && !vkfix::find_tess_geometry_capture_location(
                {code(evaluation), evaluation->pName}, {code(geometry), geometry->pName}, d.properties.limits,
                replay_instance_location, error)) {
                fail(error.c_str());
                break;
            }
            if (!vkfix::lower_tess_evaluation_stores(code(evaluation), evaluation->pName,
                    p.private_set, instance_location, control_program, evaluation_program, 3, 0,
                    d.tess_point_size, d.arithmetic16, replay_instance_location, d.feedback_capture_limit != 0,
                    evaluation_atlas ? tess_atlas_extent : VkExtent2D{}, base_bindings, evaluation_atlas)) {
                fail(evaluation_program.error.c_str());
                break;
            }
            p.evaluation_words = evaluation_program.output_words;
        }
        if (geometry) {
            geometry_stage = *geometry;
            const auto& original_geometry = code(geometry);
            if (vkfix::geometry_declares_streams(original_geometry)) {
                specialized_geometry = original_geometry;
                std::string error;
                if (!vkfix::specialize_constants(specialized_geometry, geometry->pSpecializationInfo, error)) {
                    fail(error.c_str());
                    break;
                }
                geometry_stage.pSpecializationInfo = nullptr;
            }
            const auto& geometry_code = specialized_geometry.empty() ? original_geometry : specialized_geometry;
            const vkfix::GeometryStoreVertexStream vertices{program, topology, dynamic_topology};
            const auto input = tess_geometry ? vkfix::GeometryStoreInput::TessellatedPrimitives :
                                              vkfix::GeometryStoreInput::PackedPrimitives;
            p.capture_instance_tag = evaluation_geometry || (tess_geometry &&
                (composed_geometry || replayable_stage_chain(*control_source)) && replayable_stage_chain(*evaluation) &&
                vkfix::build_tess_geometry_capture_inputs(
                    {composed_geometry ? control_program.replay_vertex : code(vertex), composed_geometry ? "main" : vertex->pName},
                    {composed_geometry ? control_program.replay_control : code(control_source), composed_geometry ? "main" : control_source->pName},
                    {code(evaluation), evaluation->pName}, {geometry_code, geometry->pName},
                    ci.pTessellationState->patchControlPoints, p.private_set, d.properties.limits, capture_inputs));
            const auto geometry_instance_location = evaluation_geometry ? replay_instance_location :
                p.capture_instance_tag ? capture_inputs.geometry_instance_location : UINT32_MAX;
            auto geometry_bindings = evaluation_geometry ? vkfix::GeometryStoreBufferBindings{5, 6} :
                composed_geometry ? vkfix::GeometryStoreBufferBindings{3, 4} : vkfix::GeometryStoreBufferBindings{};
            geometry_bindings.transform_feedback = tess_geometry && !point_capture && d.feedback_capture_limit != 0;
            if (geometry_atlas) {
                if (!p.capture_instance_tag) {
                    fail("tessellated geometry color capture requires a native instance tag");
                    break;
                }
                auto& evaluation_code = evaluation_geometry ? evaluation_program.replay : capture_inputs.evaluation;
                std::vector<uint32_t> tagged;
                std::string error;
                if (!vkfix::build_tess_geometry_color_coordinates(
                        {composed_geometry ? control_program.replay_control : code(control_source),
                         composed_geometry ? "main" : control_source->pName},
                        {evaluation_code, evaluation_geometry ? "main" : evaluation->pName},
                        {geometry_code, geometry->pName}, d.properties.limits,
                        tagged, geometry_bindings.color_coordinate_location, error)) {
                    fail(error.c_str());
                    break;
                }
                evaluation_code = std::move(tagged);
                geometry_bindings.color_tiles = tess_atlas_storage_extent;
                geometry_bindings.color_row_pixels = tess_atlas_storage_extent.width;
                geometry_bindings.color_texel_binding = base_bindings;
                geometry_bindings.color_hash_table = true;
            }
            if (!vkfix::lower_geometry_stores(geometry_code, geometry->pName,
                                              p.private_set, geometry_program, tess_geometry ? nullptr : &vertices, allow_vertex_replay,
                                              d.arithmetic16, input, d.tess_point_size,
                                              geometry_instance_location, geometry_bindings, evaluation_geometry,
                                              geometry == &passthrough || test_segmented_occlusion_enabled())) {
                fail(geometry_program.error.c_str());
                break;
            }
            p.replay_vertices_per_record = geometry_program.replay_vertices_per_record;
            const auto geometry_words = 1 + geometry_program.max_output_vertices * (1 + geometry_program.output_words);
            if (!composed_geometry) {
                p.primitive_layout = dynamic_topology ? vkfix::GeometryStorePrimitiveLayout{geometry_program.input_vertices, 0}
                                                      : vkfix::geometry_store_primitive_layout(topology);
                p.stage_invocations = geometry_program.invocation_count;
                p.stage_record_words = geometry_words;
            }
            if (tess_geometry) {
                const auto width = ci.pTessellationState->patchControlPoints;
                p.primitive_layout = {width, width};
                p.capture_stride = geometry_program.captured_stride;
                p.capture_geometry_words = geometry_words;
                p.capture_geometry_invocations = geometry_program.invocation_count;
                const auto& limits = d.properties.limits;
                const uint32_t components = p.capture_stride / sizeof(uint32_t);
                const uint32_t packets = components / 4;
                const uint32_t output_components = (geometry_atlas ? 4u : components) + 4 + uint32_t(d.tess_point_size);
                if (!point_capture && (output_components > limits.maxGeometryOutputComponents ||
                    (geometry_atlas ? (packets > limits.maxGeometryOutputVertices ||
                        packets * output_components > limits.maxGeometryTotalOutputComponents) :
                     geometry_bindings.transform_feedback ? p.capture_stride > d.feedback_record_limit :
                        components > limits.maxFragmentInputComponents))) {
                    fail("geometry capture varyings exceed the native stage limits");
                    break;
                }
                if (geometry_atlas) p.geometry_color_extent = geometry_program.color_extent;
            }
        }
        const auto add_resource_sets = [&](const std::vector<uint32_t>& resources) {
            for (auto set : resources)
                if (std::find(p.resource_sets.begin(), p.resource_sets.end(), set) ==
                    p.resource_sets.end())
                    p.resource_sets.push_back(set);
        };
        add_resource_sets(geometry_program.resource_sets);
        add_resource_sets(control_program.resource_sets);
        add_resource_sets(evaluation_program.resource_sets);
        std::vector<VkDescriptorSetLayout> sets;
        for (auto &set : p.original->sets)
            sets.push_back(set->clone);
        if (p.private_set == sets.size())
            sets.push_back(p.private_layout);
        else
            sets[p.private_set] = p.private_layout;
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = uint32_t(sets.size());
        li.pSetLayouts = sets.data();
        // Keep the exact graphics push ranges so descriptor sets and push
        // constants bound with the application layout still apply to replay.
        li.pushConstantRangeCount = uint32_t(p.original->pushes.size());
        li.pPushConstantRanges = p.original->pushes.data();
        if (REAL(CreatePipelineLayout)(device, &li, nullptr, &p.graphics_layout) != VK_SUCCESS) {
            fail("graphics replay layout creation failed");
            break;
        }
        for (const auto &range : p.original->pushes) {
            if (range.stageFlags & VK_SHADER_STAGE_VERTEX_BIT)
                p.vertex_push = range;
            if (range.stageFlags & p.replay_stage)
                p.stage_push = range;
            if (evaluation_effect && (range.stageFlags & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT))
                p.evaluation_push = range;
            if (composed_geometry && (range.stageFlags & VK_SHADER_STAGE_GEOMETRY_BIT))
                p.capture_geometry_push = range;
        }
        const auto compute_push_size = std::max({p.vertex_push.offset + p.vertex_push.size,
            p.stage_push.offset + p.stage_push.size, p.evaluation_push.offset + p.evaluation_push.size,
            p.capture_geometry_push.offset + p.capture_geometry_push.size});
        const VkPushConstantRange compute_push{VK_SHADER_STAGE_COMPUTE_BIT, 0, compute_push_size};
        li.pushConstantRangeCount = compute_push_size ? 1u : 0u;
        li.pPushConstantRanges = compute_push_size ? &compute_push : nullptr;
        if (REAL(CreatePipelineLayout)(device, &li, nullptr, &p.compute_layout) != VK_SUCCESS) {
            fail("compute replay layout creation failed");
            break;
        }
        auto make_module = [&](const std::vector<uint32_t>& code, VkShaderModule& module) {
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = code.size() * sizeof(uint32_t);
            mi.pCode = code.data();
            if (REAL(CreateShaderModule)(device, &mi, nullptr, &module) != VK_SUCCESS)
                return false;
            temporary.push_back(module);
            return true;
        };
        auto make_compute = [&](const VkPipelineShaderStageCreateInfo& stage,
                                const std::vector<uint32_t>& code, VkPipeline& pipeline) {
            auto lowered_stage = stage;
            lowered_stage.pNext = nullptr;
            if (!make_module(code, lowered_stage.module))
                return false;
            return compile_compute_stage(device, cache, p.compute_layout, lowered_stage, &pipeline) == VK_SUCCESS;
        };
        VkShaderModule replay_vertex{}, replay_stage{}, replay_evaluation{};
        const auto& vertex_code = geometry ? geometry_program.replay_vertex :
            control ? control_program.replay_vertex : program.replay;
        if ((!native_geometry_capture && !dynamic_vertex && !make_compute(*vertex, program.compute, p.compute)) ||
            !make_module(vertex_code, replay_vertex)) {
            fail("vertex compute/replay pipeline compilation failed");
            break;
        }
        if (replay) {
            const auto& compute_code = control ? control_program.compute : geometry_program.compute;
            const auto& replay_code = geometry ? geometry_program.replay_geometry : control_program.replay_control;
            if (!make_compute(control ? *control : geometry_stage, compute_code, p.stage_compute) ||
                (!replay_code.empty() && !make_module(replay_code, replay_stage))) {
                fail("pre-raster compute/replay pipeline compilation failed");
                break;
            }
        }
        const auto stage_for = [](VkShaderStageFlagBits type, VkShaderModule module) {
            return VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                   nullptr, 0, type, module, "main", nullptr};
        };
        if (geometry_program.transform_feedback || (evaluation_program.transform_feedback && !geometry)) {
            p.replay_feedback = true;
            p.feedback_uses_query = d.shader_feedback_uses_query;
            if (p.feedback_uses_query)
                p.feedback_primitive_bytes = geometry ? geometry_program.feedback_primitive_bytes :
                                                       evaluation_program.feedback_primitive_bytes;
        }
        if (tess_geometry || evaluation_effect) {
            std::lock_guard<std::recursive_mutex> capture_lock(impl->mutex);
            if (!prepare_tess_capture_pass(device, d, evaluation_atlas || geometry_atlas)) {
                fail("tessellation capture target creation failed");
                break;
            }
        }
        auto evaluation_vertex = replay_vertex;
        auto evaluation_control = replay_stage;
        if (evaluation_effect) {
            const bool feedback = d.feedback_capture_limit != 0;
            VkShaderModule capture_evaluation{}, capture_fragment{};
            if (!make_compute(*evaluation, evaluation_program.compute, p.evaluation_compute) ||
                !make_module(evaluation_program.replay, replay_evaluation) ||
                !make_module(evaluation_program.capture, capture_evaluation) ||
                (feedback ? !make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), evaluation_program.count_feedback,
                                          p.evaluation_count_feedback) :
                            !make_module(evaluation_program.capture_fragment, capture_fragment)) ||
                (evaluation_atlas &&
                    (!make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), evaluation_program.compact_color,
                                   p.evaluation_color_compact) ||
                     !make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), evaluation_program.verify_color,
                                   p.evaluation_color_verify))) ||
                (evaluation_geometry && (!make_module(control_program.replay_vertex, evaluation_vertex) ||
                                         !make_module(control_program.replay_control, evaluation_control)))) {
                fail("tessellation evaluation capture or replay setup failed");
                break;
            }
            const VkPipelineShaderStageCreateInfo capture_stages[]{
                stage_for(VK_SHADER_STAGE_VERTEX_BIT, evaluation_vertex),
                stage_for(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, evaluation_control),
                stage_for(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, capture_evaluation),
                stage_for(VK_SHADER_STAGE_FRAGMENT_BIT, capture_fragment),
            };
            if (create_tess_capture_pipeline(device, d, p, ci.pTessellationState,
                    feedback ? 3u : uint32_t(std::size(capture_stages)), capture_stages, &p.evaluation_capture,
                    nullptr, feedback, evaluation_atlas ? tess_atlas_extent : VkExtent2D{}) != VK_SUCCESS) {
                fail("tessellation evaluation capture pipeline compilation failed");
                break;
            }
        }
        if (tess_geometry) {
            const bool feedback = !point_capture && d.feedback_capture_limit != 0;
            VkShaderModule capture_geometry{}, capture_fragment{};
            VkPipelineShaderStageCreateInfo capture_stages[]{*vertex, *control_source, *evaluation,
                stage_for(VK_SHADER_STAGE_GEOMETRY_BIT, {}), stage_for(VK_SHADER_STAGE_FRAGMENT_BIT, {})};
            if (composed_geometry) {
                capture_stages[0] = stage_for(VK_SHADER_STAGE_VERTEX_BIT, {});
                capture_stages[1].pName = "main";
                if (!make_compute(geometry_stage, geometry_program.compute, p.capture_geometry_compute)) {
                    fail("tessellated geometry compute pipeline compilation failed");
                    break;
                }
            }
            if (evaluation_geometry) {
                capture_stages[0] = stage_for(VK_SHADER_STAGE_VERTEX_BIT, evaluation_vertex);
                capture_stages[1] = stage_for(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, evaluation_control);
                capture_stages[2] = stage_for(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, replay_evaluation);
            } else if (p.capture_instance_tag || composed_geometry) {
                if (!make_module(p.capture_instance_tag ? capture_inputs.vertex : control_program.replay_vertex, capture_stages[0].module) ||
                    !make_module(p.capture_instance_tag ? capture_inputs.control : control_program.replay_control, capture_stages[1].module) ||
                    (p.capture_instance_tag && !make_module(capture_inputs.evaluation, capture_stages[2].module))) {
                    fail("tessellated geometry instance tag shader setup failed");
                    break;
                }
                capture_stages[0].pNext = capture_stages[1].pNext = nullptr;
                if (p.capture_instance_tag) capture_stages[2].pNext = nullptr;
            }
            if (!make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), geometry_program.capture_order, p.capture_order) ||
                !make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), geometry_program.capture_prepare, p.capture_prepare) ||
                (!point_capture && (!make_module(geometry_program.capture_geometry, capture_geometry) ||
                    (!feedback && !make_module(geometry_program.capture_fragment, capture_fragment)))) ||
                (geometry_atlas &&
                    (!make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), geometry_program.compact_color,
                                   p.geometry_color_compact) ||
                     !make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), geometry_program.verify_color,
                                   p.geometry_color_verify)))) {
                fail("tessellated geometry capture shader setup failed");
                break;
            }
            if (point_capture) {
                std::vector<uint32_t> pack_points;
                std::string error;
                if (!vkfix::build_tess_point_geometry_capture(p.private_set, geometry_program,
                        evaluation_program, pack_points, error) ||
                    !make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), pack_points, p.capture_points)) {
                    fail(error.empty() ? "tessellated point capture pipeline compilation failed" : error.c_str());
                    break;
                }
            }
            if (d.address_counters && native_geometry_capture) {
                std::vector<uint32_t> address_prepare;
                std::string error;
                if (!vkfix::build_tess_geometry_address_prepare(p.private_set, 1, address_prepare, error) ||
                    !make_compute(stage_for(VK_SHADER_STAGE_COMPUTE_BIT, {}), address_prepare, p.capture_prepare_address)) {
                    fail("tessellated geometry address counter shader setup failed");
                    break;
                }
            }
            capture_stages[3].module = capture_geometry;
            capture_stages[4].module = capture_fragment;
            if (!point_capture && create_tess_capture_pipeline(device, d, p, ci.pTessellationState,
                    feedback ? 4u : uint32_t(std::size(capture_stages)), capture_stages, &p.tess_capture,
                    native_geometry_capture ? &ci : nullptr, feedback, p.geometry_color_extent) != VK_SUCCESS) {
                fail("tessellated geometry capture pipeline compilation failed");
                break;
            }
            copies[i].pTessellationState = nullptr;
        }
        const bool vertex_geometry_replay = geometry && geometry_program.replay_geometry.empty();
        if (geometry || (control && (primitive_restart || dynamic_topology))) {
            auto& replay_assembly = assemblies[i];
            replay_assembly = assembly ? *assembly : VkPipelineInputAssemblyStateCreateInfo{
                VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            p.replay_topology = geometry ? geometry_program.replay_topology : VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
            replay_assembly.topology = p.replay_topology;
            replay_assembly.primitiveRestartEnable = VK_FALSE;
            copies[i].pInputAssemblyState = &replay_assembly;
        }
        stages[i].assign(ci.pStages, ci.pStages + ci.stageCount);
        if (geometry == &passthrough && !vertex_geometry_replay)
            stages[i].push_back(passthrough);
        if (geometry && (vertex_geometry_replay || tess_geometry)) {
            auto& native_stages = stages[i];
            native_stages.erase(std::remove_if(native_stages.begin(), native_stages.end(),
                [&](const auto& s) {
                    return (vertex_geometry_replay && s.stage == VK_SHADER_STAGE_GEOMETRY_BIT) ||
                        (tess_geometry && (s.stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ||
                                           s.stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT));
                }), native_stages.end());
        }
        VkShaderModule replay_fragment{};
        if (geometry == &passthrough && !passthrough_fragment.empty() &&
            !make_module(passthrough_fragment, replay_fragment)) {
            fail("could not compile fragment primitive ID replay");
            break;
        }
        for (auto &s : stages[i])
            if (s.stage == VK_SHADER_STAGE_VERTEX_BIT) {
                s.pNext = nullptr;
                s.module = replay_vertex;
                s.pName = "main";
                s.pSpecializationInfo = nullptr;
            } else if (replay && s.stage == (geometry ? geometry->stage : replay->stage)) {
                s.pNext = nullptr;
                s.module = replay_stage;
                s.pName = "main";
                if (geometry) s.pSpecializationInfo = geometry_stage.pSpecializationInfo;
            } else if (evaluation_effect && s.stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
                s.pNext = nullptr;
                s.module = replay_evaluation;
                s.pName = "main";
            } else if (replay_fragment && s.stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                s.pNext = nullptr;
                s.module = replay_fragment;
            }
        copies[i].pStages = stages[i].data();
        copies[i].stageCount = uint32_t(stages[i].size());
        copies[i].pVertexInputState = &no_inputs;
        copies[i].layout = p.graphics_layout;
        lock.lock();
    }
    if (!any && result == VK_SUCCESS)
        return false;
    if (lock.owns_lock())
        lock.unlock();
    if (result == VK_SUCCESS) {
        Internal guard;
        result = LayerManager::get().dispatch_create_graphics_pipelines(
            device, cache, count, copies.data(), allocator, out);
    } else
        for (uint32_t i = 0; i < count; ++i)
            out[i] = VK_NULL_HANDLE;
    for (auto module : temporary)
        REAL(DestroyShaderModule)(device, module, nullptr);
    lock.lock();
    for (uint32_t i = 0; i < count; ++i) {
        auto &p = prepared[i];
        if ((p.compute || p.dynamic_vertex || p.capture_order) && out[i]) {
            if (d.pipelines.insert_or_assign(out[i], std::move(p)).second)
                impl->replay_pipeline_count.fetch_add(1, std::memory_order_release);
        } else {
            release_pipeline(device, p);
        }
    }
    return true;
}
void VertexStoreEmulator::erase_pipeline(VkDevice device, VkPipeline handle) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (!enabled(device))
        return;
    auto &map = impl->devices.at(device).pipelines;
    auto it = map.find(handle);
    if (it == map.end())
        return;
    release_pipeline(device, it->second);
    map.erase(it);
    impl->replay_pipeline_count.fetch_sub(1, std::memory_order_release);
}

void VertexStoreEmulator::pool(VkDevice device, VkCommandPool pool, uint32_t family) {
    if (!impl->active.load(std::memory_order_acquire))
        return;

    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (!enabled(device))
        return;
    auto query = fn<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        VK_NULL_HANDLE, "vkGetPhysicalDeviceQueueFamilyProperties");
    uint32_t count = 0;
    query(impl->devices.at(device).physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> props(count);
    query(impl->devices.at(device).physical, &count, props.data());
    impl->devices.at(device).pools[pool] =
        family < count && (props[family].queueFlags & VK_QUEUE_COMPUTE_BIT);
}
void VertexStoreEmulator::allocate_commands(VkDevice device, const VkCommandBufferAllocateInfo *ci,
                                            const VkCommandBuffer *buffers) {
    if (!impl->active.load(std::memory_order_acquire))
        return;

    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (!enabled(device) || !ci || !buffers)
        return;
    for (uint32_t i = 0; i < ci->commandBufferCount; ++i) {
        auto &c = impl->commands[buffers[i]];
        c.device = device;
        c.pool = ci->commandPool;
        c.primary = ci->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        c.compute_queue = impl->devices.at(device).pools[ci->commandPool];
    }
}
void VertexStoreEmulator::clear_commands(VkCommandBuffer cmd) {
    if (!impl->active.load(std::memory_order_acquire))
        return;

    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return;
    release_command_resources(*c);
    auto device = c->device;
    auto pool = c->pool;
    auto primary = c->primary;
    auto compute = c->compute_queue;
    *c = {};
    c->device = device;
    c->pool = pool;
    c->primary = primary;
    c->compute_queue = compute;
}
void VertexStoreEmulator::free_commands(VkDevice device, uint32_t count,
                                        const VkCommandBuffer *cmds) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    for (uint32_t i = 0; cmds && i < count; ++i) {
        clear_commands(cmds[i]);
        impl->commands.erase(cmds[i]);
    }
}

void VertexStoreEmulator::invalidate_bindings(VkCommandBuffer cmd) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (auto c = impl->command(cmd))
        static_cast<CommandBindings&>(*c) = {};
}

bool VertexStoreEmulator::secondary_command_buffer(VkCommandBuffer cmd) {
    if (!impl->active.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    return c && !c->primary;
}
void VertexStoreEmulator::clear_pool(VkDevice device, VkCommandPool pool) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    for (auto &c : impl->commands)
        if (c.second.device == device && c.second.pool == pool)
            clear_commands(c.first);
}
void VertexStoreEmulator::destroy_pool(VkDevice device, VkCommandPool pool) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    for (auto c = impl->commands.begin(); c != impl->commands.end();) {
        if (c->second.device == device && c->second.pool == pool) {
            clear_commands(c->first);
            c = impl->commands.erase(c);
        } else
            ++c;
    }
    auto d = impl->devices.find(device);
    if (d != impl->devices.end())
        d->second.pools.erase(pool);
}
void VertexStoreEmulator::bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint point,
                                        VkPipeline pipeline) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (c)
        (point == VK_PIPELINE_BIND_POINT_GRAPHICS ? c->graphics : c->compute) = pipeline;
}
void VertexStoreEmulator::bind_vertices(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                        const VkBuffer *buffers, const VkDeviceSize *offsets,
                                        const VkDeviceSize *strides, const VkDeviceSize *sizes) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return;
    for (uint32_t i = 0; buffers && offsets && i < count && first + i < vkfix::kVertexStoreBindings;
         ++i) {
        c->vertices[first + i] = buffers[i];
        c->offsets[first + i] = offsets[i];
        c->sizes[first + i] = sizes ? sizes[i] : VK_WHOLE_SIZE;
        if (strides)
            c->dynamic_strides[first + i] = uint32_t(strides[i]);
    }
}
void VertexStoreEmulator::bind_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers,
                                       const VkDeviceSize* offsets, const VkDeviceSize* sizes) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (auto c = impl->command(cmd)) {
        if (first == 0 && count)
            c->feedback_zero = {buffers[0], offsets[0], sizes ? sizes[0] : VK_WHOLE_SIZE};
        c->feedback_bindings.resize(std::max(c->feedback_bindings.size(), size_t(first) + count));
        for (uint32_t i = 0; i < count; ++i)
            c->feedback_bindings[first + i] = buffers[i] != VK_NULL_HANDLE;
    }
}
void VertexStoreEmulator::bind_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count,
    const VkBindTransformFeedbackBuffer2InfoEXT* infos, PFN_vkCmdBindTransformFeedbackBuffers2EXT native) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (!infos) return;
    if (auto c = impl->command(cmd)) {
        if (first == 0 && count)
            c->feedback_zero = {{}, 0, VK_WHOLE_SIZE, infos[0], native};
        c->feedback_bindings.resize(std::max(c->feedback_bindings.size(), size_t(first) + count));
        for (uint32_t i = 0; i < count; ++i)
            c->feedback_bindings[first + i] = infos[i].addressRange.address != 0;
    }
}

bool VertexStoreEmulator::defer_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count,
    const VkBuffer* buffers, const VkDeviceSize* offsets, PFN_vkCmdBeginTransformFeedbackEXT native) {
    if (!native || !impl->active.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c) return false;
    const auto& pipelines = impl->devices.at(c->device).pipelines;
    const auto p = pipelines.find(c->graphics);
    if (p == pipelines.end() || !p->second.replay_feedback) return false;
    auto& feedback = c->feedback.emplace();
    feedback.first = first;
    feedback.count = count;
    feedback.begin = native;
    if (buffers && count) feedback.buffers.assign(buffers, buffers + count);
    if (offsets && count) feedback.offsets.assign(offsets, offsets + count);
    return true;
}
bool VertexStoreEmulator::defer_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count,
    const VkBindTransformFeedbackBuffer2InfoEXT* infos, PFN_vkCmdBeginTransformFeedback2EXT native) {
    if (!native || !impl->active.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c) return false;
    const auto& pipelines = impl->devices.at(c->device).pipelines;
    const auto p = pipelines.find(c->graphics);
    if (p == pipelines.end() || !p->second.replay_feedback) return false;
    auto& feedback = c->feedback.emplace();
    feedback.first = first;
    feedback.count = count;
    feedback.begin_address = native;
    if (infos && count) feedback.addresses.assign(infos, infos + count);
    return true;
}

void VertexStoreEmulator::bind_index(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset,
                                     VkIndexType type, VkDeviceSize size, const char* sized_command) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (c) {
        c->index = buffer;
        c->index_offset = offset;
        c->index_size = size;
        c->index_type = type;
        c->sized_index_command = sized_command;
        c->restart_index.reset();
    }
}
void VertexStoreEmulator::primitive_restart_index(VkCommandBuffer cmd, uint32_t index) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (auto c = impl->command(cmd))
        c->restart_index = index;
}
void VertexStoreEmulator::primitive_restart_enable(VkCommandBuffer cmd, VkBool32 enabled,
                                                   PFN_vkCmdSetPrimitiveRestartEnable native) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (auto c = impl->command(cmd)) {
        c->restart_enabled = enabled;
        c->set_restart_enable = native;
    }
}
void VertexStoreEmulator::primitive_topology(VkCommandBuffer cmd, VkPrimitiveTopology topology,
                                             PFN_vkCmdSetPrimitiveTopology native) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (auto c = impl->command(cmd)) {
        c->topology = topology;
        c->set_topology = native;
    }
}
void VertexStoreEmulator::vertex_input(VkCommandBuffer cmd, uint32_t binding_count,
    const VkVertexInputBindingDescription2EXT* bindings, uint32_t attribute_count,
    const VkVertexInputAttributeDescription2EXT* attributes) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return;
    c->vertex_input_set = true;
    c->vertex_input_strides.clear();
    c->vertex_attributes.clear();
    for (uint32_t i = 0; i < binding_count; ++i) {
        const auto& binding = bindings[i];
        c->vertex_input_strides[binding.binding] = binding.stride;
        c->dynamic_strides[binding.binding] = binding.stride;
    }
    c->vertex_attributes.reserve(attribute_count);
    for (uint32_t i = 0; i < attribute_count && binding_count; ++i) {
        const auto& attr = attributes[i];
        const auto* binding = std::find_if(bindings, bindings + binding_count,
            [&](const auto& b) { return b.binding == attr.binding; });
        if (binding != bindings + binding_count)
            c->vertex_attributes.push_back({attr.location, attr.binding, attr.offset, attr.format,
                                            binding->inputRate, binding->divisor});
    }
    std::sort(c->vertex_attributes.begin(), c->vertex_attributes.end());
}
void VertexStoreEmulator::bind_sets(VkCommandBuffer cmd, VkPipelineBindPoint point,
                                    VkPipelineLayout layout, uint32_t first, uint32_t count,
                                    const VkDescriptorSet *sets, uint32_t dynamic_count,
                                    const uint32_t *offsets) {
    if (!sets || !count ||
        (point != VK_PIPELINE_BIND_POINT_GRAPHICS && point != VK_PIPELINE_BIND_POINT_COMPUTE) ||
        !impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return;
    auto &d = impl->devices.at(c->device);
    auto l = d.layouts.find(layout);
    if (l == d.layouts.end())
        return;
    auto &bound = point == VK_PIPELINE_BIND_POINT_GRAPHICS ? c->graphics_sets : c->compute_sets;
    const auto& binding_layout = l->second;
    if (first >= binding_layout->sets.size() || count > binding_layout->sets.size() - first)
        return;
    const size_t end = size_t(first) + count;
    if (bound.size() < end)
        bound.resize(end);
    const auto disturb = [&](BoundSet& slot) {
        slot.set = VK_NULL_HANDLE;
        slot.layout = binding_layout;
        slot.offsets.clear();
    };
    // Vulkan assigns the disturbing layout even to slots that no longer
    // contain a valid set. An unbound slot still has no layout.
    for (uint32_t index = 0; index < first; ++index) {
        auto& slot = bound[index];
        if (slot.layout && slot.layout != binding_layout &&
            !compatible_for_set(*slot.layout, *binding_layout, index))
            disturb(slot);
    }
    uint32_t next = 0;
    bool disturb_higher = false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t index = first + i;
        const auto n = binding_layout->sets[index]->dynamic_count;
        if (n > dynamic_count - next || (n && !offsets)) {
            impl->fail(*c, "invalid dynamic descriptor offsets");
            return;
        }
        auto& slot = bound[index];
        if (slot.layout != binding_layout) {
            if (slot.layout && !compatible_for_set(*slot.layout, *binding_layout, index))
                disturb_higher = true;
            slot.layout = binding_layout;
        }
        slot.set = sets[i];
        if (n)
            slot.offsets.assign(offsets + next, offsets + next + n);
        else
            slot.offsets.clear();
        next += n;
    }
    if (disturb_higher)
        for (size_t index = end; index < bound.size(); ++index)
            if (bound[index].layout)
                disturb(bound[index]);
}
void VertexStoreEmulator::push(VkCommandBuffer cmd, VkPipelineLayout layout,
                               VkShaderStageFlags stages, uint32_t offset, uint32_t size,
                               const void *data) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || !data ||
        offset + uint64_t(size) >
            impl->devices.at(c->device).properties.limits.maxPushConstantsSize)
        return;
    auto &d = impl->devices.at(c->device);
    auto l = d.layouts.find(layout);
    if (l == d.layouts.end())
        return;
    const auto bytes = static_cast<const uint8_t *>(data);
    if (stages & VK_SHADER_STAGE_VERTEX_BIT) {
        c->vertex_push.resize(d.properties.limits.maxPushConstantsSize);
        memcpy(c->vertex_push.data() + offset, data, size);
    }
    if (stages & VK_SHADER_STAGE_GEOMETRY_BIT) {
        c->geometry_push.resize(d.properties.limits.maxPushConstantsSize);
        memcpy(c->geometry_push.data() + offset, data, size);
    }
    if (stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
        c->control_push.resize(d.properties.limits.maxPushConstantsSize);
        memcpy(c->control_push.data() + offset, data, size);
    }
    if (stages & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
        c->evaluation_push.resize(d.properties.limits.maxPushConstantsSize);
        memcpy(c->evaluation_push.data() + offset, data, size);
    }
    if (stages & c->push_restore_stages) {
        // A shared range must be restored with the original stage mask.
        // Preserve later writes to every stage that restoration can touch.
        c->push_restore_stages |= stages;
        auto& pushes = c->replay_pushes;
        pushes.erase(std::remove_if(pushes.begin(), pushes.end(), [&](const Push& prior) {
            return (prior.stages & stages) == prior.stages && prior.offset >= offset &&
                prior.offset + prior.bytes.size() <= offset + size;
        }), pushes.end());
        pushes.push_back({l->second, stages, offset, {bytes, bytes + size}});
    }
}

void VertexStoreEmulator::viewport(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                    const VkViewport* data, const char* with_count) {
    if (internal_call || !data || !impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return;
    const auto& d = impl->devices.at(c->device);
    if ((!d.tess_eval_capture && !d.tess_evaluation_atlas) || uint64_t(first) + count > d.properties.limits.maxViewports)
        return;
    remember_bounds(c->viewports[with_count != nullptr], first, count, data, with_count != nullptr);
    if (with_count)
        c->viewport_count_command = with_count;
}

void VertexStoreEmulator::scissor(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                   const VkRect2D* data, const char* with_count) {
    if (internal_call || !data || !impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return;
    const auto& d = impl->devices.at(c->device);
    if ((!d.tess_eval_capture && !d.tess_evaluation_atlas) || uint64_t(first) + count > d.properties.limits.maxViewports)
        return;
    remember_bounds(c->scissors[with_count != nullptr], first, count, data, with_count != nullptr);
    if (with_count)
        c->scissor_count_command = with_count;
}
const VkRenderingInfo *VertexStoreEmulator::begin_rendering(VkCommandBuffer cmd,
                                                            const VkRenderingInfo *info,
                                                            bool depth_stencil_resolve_supported) {
    if (!impl->active.load(std::memory_order_acquire))
        return info;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || !info)
        return info;
    c->active = true;
    auto &r = c->rendering;
    c->color_resolves.clear();
    // These scopes can never be split by draw(). Keep the application's store
    // operations and avoid building a snapshot that replay cannot consume.
    if (!c->primary || !c->compute_queue || info->pNext || info->flags || info->viewMask) {
        r.supported = false;
        return info;
    }
    r.reset(*info);
    const auto without_resolve = [](VkRenderingAttachmentInfo &a) {
        a.resolveMode = VK_RESOLVE_MODE_NONE;
        a.resolveImageView = VK_NULL_HANDLE;
        a.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    };
    auto attach = [&](VkRenderingAttachmentInfo &a) {
        r.supported &= !a.pNext;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    };
    if (info->colorAttachmentCount) {
        r.colors.assign(info->pColorAttachments,
                        info->pColorAttachments + info->colorAttachmentCount);
        for (auto &a : r.colors) {
            if (a.resolveMode != VK_RESOLVE_MODE_NONE) {
                r.supported &= a.imageView && a.resolveImageView &&
                    (a.resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT ||
                     a.resolveMode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT);
                auto resolve = a;
                resolve.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                c->color_resolves.push_back(resolve);
            }
            without_resolve(a);
            attach(a);
        }
    }
    const auto depth_stencil = [&](const VkRenderingAttachmentInfo& source, VkRenderingAttachmentInfo& stored) {
        stored = source;
        if (source.imageView && source.resolveMode != VK_RESOLVE_MODE_NONE) {
            constexpr VkResolveModeFlags modes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
                VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT;
            r.supported &= depth_stencil_resolve_supported && source.resolveImageView &&
                (modes & source.resolveMode);
        }
        // A fixed-function resolve destination can be written at any time
        // within the application scope. Resolve each physical pass, so a
        // draw-less LOAD pass need not resolve depth/stencil tile contents.
        attach(stored);
    };
    if (info->pDepthAttachment) {
        r.has_depth = true;
        depth_stencil(*info->pDepthAttachment, r.depth);
    }
    if (info->pStencilAttachment) {
        r.has_stencil = true;
        depth_stencil(*info->pStencilAttachment, r.stencil);
    }
    r.pointers();
    return r.supported ? &r.info : info;
}
bool VertexStoreEmulator::end_rendering(VkCommandBuffer cmd) {
    if (!impl->active.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || !c->active)
        return false;
    c->active = false;
    const auto& rendering = c->rendering;
    if (!rendering.supported || c->color_resolves.empty())
        return false;

    // Each intermediate pass preserved the multisample image. Only this last
    // pass writes the resolve destination and applies the original store op.
    auto finish = rendering.info;
    finish.colorAttachmentCount = uint32_t(c->color_resolves.size());
    finish.pColorAttachments = c->color_resolves.data();
    finish.pDepthAttachment = nullptr;
    finish.pStencilAttachment = nullptr;
    Internal guard;
    auto& manager = LayerManager::get();
    manager.dispatch_cmd_end_rendering(cmd);
    barrier(c->device, cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    manager.dispatch_cmd_begin_rendering(cmd, &finish);
    manager.dispatch_cmd_end_rendering(cmd);
    return true;
}
bool VertexStoreEmulator::end_legacy_rendering(VkCommandBuffer cmd, const VkSubpassEndInfo* app_end) {
    if (!impl->active.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return false;
    c->legacy = false;
    auto finish = c->legacy_begin;
    finish.renderPass = c->legacy_finish;
    finish.clearValueCount = uint32_t(c->legacy_clear_values.size());
    finish.pClearValues = c->legacy_clear_values.data();
    c->legacy_begin = {};
    c->legacy_finish = VK_NULL_HANDLE;
    c->restore_after_resume = false;
    if (!finish.renderPass)
        return false;

    const auto& dt = LayerManager::get().get_dispatch_table(c->device);
    const VkSubpassBeginInfo begin{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO, nullptr, VK_SUBPASS_CONTENTS_INLINE};
    const VkSubpassEndInfo end{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    if (c->native_render_pass2)
        dt.CmdEndRenderPass2(cmd, &end);
    else
        dt.CmdEndRenderPass(cmd);
    barrier(c->device, cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    if (c->native_render_pass2) {
        dt.CmdBeginRenderPass2(cmd, &finish, &begin);
        dt.CmdEndRenderPass2(cmd, app_end ? app_end : &end);
    } else {
        dt.CmdBeginRenderPass(cmd, &finish, VK_SUBPASS_CONTENTS_INLINE);
        dt.CmdEndRenderPass(cmd);
    }
    return true;
}
VkRenderPass VertexStoreEmulator::begin_legacy_rendering(VkCommandBuffer cmd,
    const VkRenderPassBeginInfo* info, VkSubpassContents contents, bool native_render_pass2, bool resolved_framebuffer,
    const vkfix::backend::DeviceDispatchTable& dt, std::shared_ptr<vkfix::MultiviewPassResources> native_pass) {
    if (!impl->active.load(std::memory_order_acquire))
        return VK_NULL_HANDLE;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c) return VK_NULL_HANDLE;
    c->legacy = true;
    c->legacy_begin = {};
    c->legacy_finish = VK_NULL_HANDLE;
    c->legacy_clear_values.clear();
    c->native_render_pass2 = native_render_pass2;
    c->restore_after_resume = false;
    if (!info || info->pNext || contents != VK_SUBPASS_CONTENTS_INLINE ||
        !c->primary || !c->compute_queue)
        return VK_NULL_HANDLE;
    if (native_render_pass2 ? !dt.CmdBeginRenderPass2 || !dt.CmdEndRenderPass2 :
                              !dt.CmdBeginRenderPass || !dt.CmdEndRenderPass)
        return VK_NULL_HANDLE;
    auto pass = vkfix::ScopedVertexStorePass::acquire(c->device, info->renderPass);
    const bool private_framebuffer_storable = bool(pass);
    if (!pass) pass = native_pass ? std::move(native_pass) :
        vkfix::MultiviewRenderPasses::get().acquire(c->device, info->renderPass);
    const bool restore_after_resume = pass && pass->native_view_mask();
    vkfix::MultiviewPassResources::VertexStorePasses variants{};
    const auto routes = LayerManager::get().get_device_spirv_extensions(c->device);
    if (!pass || pass->emulated() ||
        pass->vertex_store_passes(variants, (routes & vkfix::NativeInputAttachmentAspects) != 0,
            dt.CreateRenderPass2, dt.depth_stencil_resolve) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    const auto& framebuffers = impl->devices.at(c->device).framebuffers;
    if (variants.start && !private_framebuffer_storable && !resolved_framebuffer && !framebuffers.count(info->framebuffer))
        return VK_NULL_HANDLE;
    try {
        if (std::find(c->legacy_passes.begin(), c->legacy_passes.end(), pass) == c->legacy_passes.end())
            c->legacy_passes.push_back(std::move(pass));
        if (variants.finish && info->clearValueCount)
            c->legacy_clear_values.assign(info->pClearValues, info->pClearValues + info->clearValueCount);
    } catch (const std::bad_alloc&) {
        c->error = VK_ERROR_OUT_OF_HOST_MEMORY;
        return VK_NULL_HANDLE;
    }
    c->legacy_begin = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    c->legacy_begin.renderPass = variants.resume;
    c->legacy_begin.framebuffer = info->framebuffer;
    c->legacy_begin.renderArea = info->renderArea;
    c->legacy_finish = variants.finish;
    c->restore_after_resume = restore_after_resume;
    return variants.start;
}
void VertexStoreEmulator::occlusion_query_pool(VkDevice device, VkQueryPool pool, uint32_t count) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    const auto found = impl->devices.find(device);
    if (found == impl->devices.end()) return;
    auto& d = found->second;
    if (count) {
        d.occlusion_pools.insert(pool);
        const auto bytes = VkDeviceSize(count) * sizeof(uint64_t);
        if ((d.segment_occlusion || test_segmented_occlusion_enabled()) &&
            bytes <= d.properties.limits.maxStorageBufferRange) {
            auto& totals = d.occlusion_totals[pool];
            constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (!allocate(device, d, bytes, totals, 0, host)) {
                release_buffer(device, totals);
                d.occlusion_totals.erase(pool);
            }
        }
    } else {
        d.occlusion_pools.erase(pool);
        auto totals = d.occlusion_totals.find(pool);
        if (totals != d.occlusion_totals.end()) {
            release_buffer(device, totals->second);
            d.occlusion_totals.erase(totals);
        }
    }
}

void VertexStoreEmulator::query(VkCommandBuffer cmd, bool active, VkQueryPool pool, uint32_t index) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c) return;
    const auto identity = std::make_pair(pool, index);
    if (active) {
        if (pool && !c->outside_occlusion && !c->active && !c->legacy &&
            impl->devices.at(c->device).occlusion_pools.count(pool)) {
            // A query begun outside rendering may encompass multiple render
            // passes. Compute replay does not contribute raster samples.
            c->outside_occlusion = identity;
        } else {
            ++c->queries;
        }
    } else if (c->outside_occlusion == identity) {
        c->outside_occlusion.reset();
    } else if (c->queries) {
        --c->queries;
    }
}
VkResult VertexStoreEmulator::recording_error(VkCommandBuffer cmd) {
    if (!impl->active.load(std::memory_order_acquire))
        return VK_SUCCESS;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    return c ? c->error : VK_SUCCESS;
}

VkConditionalRenderingBeginInfoEXT VertexStoreEmulator::begin_conditional(
    VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT& input) {
    if (!impl->active.load(std::memory_order_acquire)) return input;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto* c = impl->command(cmd);
    if (!c) return input;
    auto info = input;
    auto* shared = vkfix::pipe::replay_conditional_snapshot(cmd);
    const auto snapshot = shared ? *shared : VK_NULL_HANDLE;
    if (snapshot) {
        info.buffer = snapshot;
        info.offset = 0;
    }
    c->conditional = Command::Conditional{info, snapshot, shared, c->active || c->legacy};
    return info;
}
bool VertexStoreEmulator::conditional_active(VkCommandBuffer cmd) {
    if (!impl->active.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    const auto* c = impl->command(cmd);
    return c && c->conditional.has_value();
}

void VertexStoreEmulator::end_conditional(VkCommandBuffer cmd) {
    if (!impl->active.load(std::memory_order_acquire)) return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (auto* c = impl->command(cmd)) c->conditional.reset();
}

namespace {
using CounterCopy = std::array<uint32_t, 4>;

bool bind_feedback_storage(VkDevice device, const Device& d, VkBuffer buffer, VkDeviceSize size,
                           VkDescriptorPool& descriptor_pool, VkDescriptorSet& descriptor_set) {
    const VkDescriptorPoolSize storage{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = pool.poolSizeCount = 1;
    pool.pPoolSizes = &storage;
    if (REAL(CreateDescriptorPool)(device, &pool, nullptr, &descriptor_pool) != VK_SUCCESS)
        return false;
    VkDescriptorSetAllocateInfo sets{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sets.descriptorPool = descriptor_pool;
    sets.descriptorSetCount = 1;
    sets.pSetLayouts = &d.feedback_copy_set;
    if (REAL(AllocateDescriptorSets)(device, &sets, &descriptor_set) != VK_SUCCESS)
        return false;
    const VkDescriptorBufferInfo args{buffer, 0, size};
    const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 0, 0, 1,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &args, nullptr};
    REAL(UpdateDescriptorSets)(device, 1, &write, 0, nullptr);
    return true;
}

CounterCopy counter_copy(VkDeviceAddress source, VkDeviceAddress destination) {
    return {uint32_t(source), uint32_t(source >> 32), uint32_t(destination), uint32_t(destination >> 32)};
}

const DescriptorBuffer* prepare_counter_copy_scratch(Command& c, Device& d, size_t count) {
    const auto device = c.device;
    const auto size = count * sizeof(CounterCopy);
    if (!count || size > 65536 || size > d.properties.limits.maxStorageBufferRange ||
        count > d.properties.limits.maxComputeWorkGroupCount[0] || !prepare_feedback_counter_pipeline(device, d))
        return nullptr;
    if (!c.feedback_copy_scratch.empty() && c.feedback_copy_scratch.back().arguments.size >= size)
        return &c.feedback_copy_scratch.back();

    auto& scratch = c.feedback_copy_scratch.emplace_back();
    const auto fail = [&]() -> const DescriptorBuffer* {
        if (scratch.pool) REAL(DestroyDescriptorPool)(device, scratch.pool, nullptr);
        release_buffer(device, scratch.arguments);
        c.feedback_copy_scratch.pop_back();
        return nullptr;
    };
    if (!allocate(device, d, size, scratch.arguments) ||
        !bind_feedback_storage(device, d, scratch.arguments.handle, size, scratch.pool, scratch.set))
        return fail();
    return &scratch;
}

void copy_address_counters(VkDevice device, VkCommandBuffer cmd, VkPipeline pipeline, VkPipelineLayout layout,
    VkBuffer arguments, VkDescriptorSet set, const std::vector<CounterCopy>& copies) {
    if (copies.empty()) return;
    barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    REAL(CmdUpdateBuffer)(cmd, arguments, 0, copies.size() * sizeof(CounterCopy), copies.data());
    barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    REAL(CmdDispatch)(cmd, uint32_t(copies.size()), 1, 1);
}

struct RenderSplit {
    VkRenderPassBeginInfo legacy_resume{};
    PFN_vkCmdBeginRenderPass begin_pass = nullptr;
    PFN_vkCmdEndRenderPass end_pass = nullptr;
    PFN_vkCmdBeginRenderPass2 begin_pass2 = nullptr;
    PFN_vkCmdEndRenderPass2 end_pass2 = nullptr;
    PFN_vkCmdBeginConditionalRenderingEXT begin_conditional = nullptr;
    PFN_vkCmdEndConditionalRenderingEXT end_conditional = nullptr;
    PFN_vkCmdBeginTransformFeedbackEXT begin_feedback{};
    PFN_vkCmdEndTransformFeedbackEXT end_feedback{};
    std::vector<VkBuffer> feedback_buffers;
    std::vector<VkDeviceSize> feedback_offsets;
    VkPipeline feedback_copy{};
    VkPipelineLayout feedback_copy_layout{};
    VkBuffer feedback_copy_arguments{};
    VkDescriptorSet feedback_copy_set{};
    bool seed_feedback = false;
    bool capture_predicate = false;
};

bool valid_feedback_address(const VkBindTransformFeedbackBuffer2InfoEXT& info) {
    return !info.addressRange.size ||
        (info.addressRange.size >= sizeof(uint32_t) && info.addressRange.address &&
         info.addressRange.address % sizeof(uint32_t) == 0);
}

bool prepare_feedback_query(Command& c, Device& d, VkDeviceSize size) {
    auto& feedback = *c.feedback;
    const auto device = c.device;
    const auto begin = REAL(CmdBeginQueryIndexedEXT);
    const auto end = REAL(CmdEndQueryIndexedEXT);
    auto properties = fn<PFN_vkGetPhysicalDeviceProperties2>(VK_NULL_HANDLE, "vkGetPhysicalDeviceProperties2");
    if (!properties)
        properties = fn<PFN_vkGetPhysicalDeviceProperties2>(VK_NULL_HANDLE, "vkGetPhysicalDeviceProperties2KHR");
    VkPhysicalDeviceTransformFeedbackPropertiesEXT support{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 physical{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &support};
    if (properties) properties(d.physical, &physical);
    if (!begin || !end || !support.transformFeedbackQueries || !prepare_feedback_counter_pipeline(device, d, true))
        return false;
    auto& native = c.feedback_query_scratch.emplace_back();
    VkQueryPoolCreateInfo pool{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    pool.queryType = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
    pool.queryCount = 1;
    if (REAL(CreateQueryPool)(device, &pool, nullptr, &native.query) != VK_SUCCESS ||
        !bind_feedback_storage(device, d, feedback.checkpoint, size, native.pool, feedback.query_set))
        return false;
    feedback.query = native.query;
    feedback.begin_query = begin;
    feedback.end_query = end;
    feedback.query_advance = d.feedback_query_pipeline;
    feedback.query_layout = d.feedback_copy_layout;
    return true;
}

const char* prepare_split(Command& c, Device& d, RenderSplit& split) {
    const auto device = c.device;
    if (c.legacy) {
        split.legacy_resume = c.legacy_begin;
        const auto& dispatch = LayerManager::get().get_dispatch_table(device);
        if (c.native_render_pass2) {
            split.begin_pass2 = dispatch.CmdBeginRenderPass2;
            split.end_pass2 = dispatch.CmdEndRenderPass2;
            if (!split.begin_pass2 || !split.end_pass2)
                return "missing native render pass 2 entry points for vertex stores";
        } else {
            split.begin_pass = dispatch.CmdBeginRenderPass;
            split.end_pass = dispatch.CmdEndRenderPass;
            if (!split.begin_pass || !split.end_pass)
                return "missing native render pass entry points for vertex stores";
        }
        if (!split.legacy_resume.renderPass)
            return "active legacy render pass cannot be resumed for vertex stores";
    }
    if (c.feedback && (c.feedback->started || c.feedback->preserve_empty)) {
        const auto& feedback = *c.feedback;
        split.begin_feedback = REAL(CmdBeginTransformFeedbackEXT);
        if (feedback.started) split.end_feedback = REAL(CmdEndTransformFeedbackEXT);
        if (!split.begin_feedback || (feedback.started && !split.end_feedback))
            return "missing transform feedback counter continuation commands";
        if (!feedback.started && feedback.preserve_empty) {
            if (std::any_of(feedback.addresses.begin(), feedback.addresses.end(),
                            [](const auto& info) { return info.addressRange.size != 0; })) {
                if (!std::all_of(feedback.addresses.begin(), feedback.addresses.end(), valid_feedback_address))
                    return "invalid device-address transform feedback start counter";
                const auto* scratch = prepare_counter_copy_scratch(c, d, c.feedback_bindings.size());
                if (!scratch)
                    return "device-address transform feedback start counter cannot be copied";
                split.feedback_copy = d.feedback_copy_pipeline;
                split.feedback_copy_layout = d.feedback_copy_layout;
                split.feedback_copy_arguments = scratch->arguments.handle;
                split.feedback_copy_set = scratch->set;
            }
            for (auto buffer : feedback.buffers) {
                if (!buffer) continue;
                const auto found = d.buffers.find(buffer);
                if (found == d.buffers.end() || !found->second.transfer_source)
                    return "transform feedback start counter cannot be copied";
            }
        }
        const auto size = c.feedback_bindings.size();
        const auto checkpoint_size = feedback.counter_offset + 2 * size * sizeof(uint32_t);
        if (size && !c.feedback->checkpoint) {
            c.feedback_checkpoints.emplace_back();
            auto& scratch = c.feedback_checkpoints.back();
            // Alternate between two ranges so one capture never overwrites the
            // very counter from which it started.
            const auto usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                (d.address_counters ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
            if (!allocate(device, d, checkpoint_size, scratch, usage)) {
                release_buffer(device, scratch);
                c.feedback_checkpoints.pop_back();
                return "allocating transform feedback continuation counters failed";
            }
            if (d.address_counters) {
                const auto get_address = LayerManager::get().get_dispatch_table(device).GetBufferDeviceAddress;
                const VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, scratch.handle};
                if (!get_address || !(c.feedback->checkpoint_address = get_address(device, &info))) {
                    release_buffer(device, scratch);
                    c.feedback_checkpoints.pop_back();
                    return "transform feedback continuation buffer has no device address";
                }
            }
            c.feedback->checkpoint = scratch.handle;
        }
        if (!feedback.primitive_bytes.empty() && !feedback.query && !prepare_feedback_query(c, d, checkpoint_size))
            return "transform feedback primitive query could not be prepared";
        split.feedback_buffers.resize(size);
        split.feedback_offsets.resize(size);
        split.seed_feedback = feedback.preserve_empty && size;
        const VkDeviceSize base = feedback.counter_offset + (feedback.checkpoint_bank ? size * sizeof(uint32_t) : 0);
        for (size_t i = 0; i < size; ++i) {
            if (c.feedback_bindings[i]) split.feedback_buffers[i] = c.feedback->checkpoint;
            split.feedback_offsets[i] = base + i * sizeof(uint32_t);
        }
    }
    if (!c.conditional) return nullptr;
    auto& scope = *c.conditional;
    split.begin_conditional = REAL(CmdBeginConditionalRenderingEXT);
    split.end_conditional = REAL(CmdEndConditionalRenderingEXT);
    if (!split.begin_conditional || !split.end_conditional || scope.info.pNext)
        return "conditional rendering cannot be resumed for vertex stores";
    if (!scope.snapshot) {
        const auto found = d.buffers.find(scope.info.buffer);
        if (found == d.buffers.end() || !found->second.transfer_source)
            return "conditional rendering predicate cannot be copied for vertex stores";
        try {
            c.conditional_buffers.emplace_back();
        } catch (const std::bad_alloc&) {
            c.error = VK_ERROR_OUT_OF_HOST_MEMORY;
            return "allocating conditional rendering snapshot bookkeeping failed";
        }
        auto& snapshot = c.conditional_buffers.back();
        if (!allocate(device, d, sizeof(uint32_t), snapshot, VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT)) {
            release_buffer(device, snapshot);
            c.conditional_buffers.pop_back();
            c.error = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            return "allocating conditional rendering snapshot failed";
        }
        scope.snapshot = snapshot.handle;
    }
    split.capture_predicate = scope.info.buffer != scope.snapshot;
    return nullptr;
}

void seed_feedback_checkpoint(VkCommandBuffer cmd, Command& c, const RenderSplit& split) {
    const auto device = c.device;
    auto& feedback = *c.feedback;
    const auto bank = split.feedback_offsets[0];
    const VkDeviceSize bytes = split.feedback_offsets.size() * sizeof(uint32_t);
    const auto copy_stages = VK_PIPELINE_STAGE_TRANSFER_BIT | (split.feedback_copy ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u);
    const auto copy_writes = VK_ACCESS_TRANSFER_WRITE_BIT | (split.feedback_copy ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
    barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, copy_stages, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | copy_writes | (split.feedback_copy ? VK_ACCESS_SHADER_READ_BIT : 0u));
    if (!feedback.started) {
        if (feedback.query)
            REAL(CmdUpdateBuffer)(cmd, feedback.checkpoint, 5 * sizeof(uint32_t), bytes, feedback.primitive_bytes.data());
        std::vector<CounterCopy> copies;
        for (size_t slot = 0; slot < split.feedback_offsets.size(); ++slot) {
            const auto relative = slot - feedback.first;
            const auto source = relative < feedback.buffers.size() ? feedback.buffers[relative] : VK_NULL_HANDLE;
            const auto address = relative < feedback.addresses.size() && feedback.addresses[relative].addressRange.size ?
                feedback.addresses[relative].addressRange.address : VkDeviceAddress(0);
            const auto dst = split.feedback_offsets[slot];
            if (address && split.feedback_buffers[slot]) {
                copies.push_back(counter_copy(address, feedback.checkpoint_address + dst));
            } else if (source && split.feedback_buffers[slot]) {
                const VkBufferCopy copy{feedback.offsets.empty() ? 0 : feedback.offsets[relative], dst, sizeof(uint32_t)};
                REAL(CmdCopyBuffer)(cmd, source, feedback.checkpoint, 1, &copy);
            } else {
                REAL(CmdFillBuffer)(cmd, feedback.checkpoint, dst, sizeof(uint32_t), 0);
            }
        }
        copy_address_counters(device, cmd, split.feedback_copy, split.feedback_copy_layout,
            split.feedback_copy_arguments, split.feedback_copy_set, copies);
        feedback.checkpoint_bank = !feedback.checkpoint_bank;
        barrier(device, cmd, copy_stages, VK_PIPELINE_STAGE_TRANSFER_BIT, copy_writes, VK_ACCESS_TRANSFER_READ_BIT);
    }
    // A driver can leave the next counter untouched if no native draw runs.
    const VkBufferCopy carry{bank, feedback.counter_offset + (feedback.checkpoint_bank ? bytes : 0), bytes};
    REAL(CmdCopyBuffer)(cmd, feedback.checkpoint, feedback.checkpoint, 1, &carry);
    barrier(device, cmd, copy_stages,
        VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        copy_writes, VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
            VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT);
}

void advance_feedback_query(VkCommandBuffer cmd, const Command& c, const RenderSplit& split) {
    const auto device = c.device;
    const auto& feedback = *c.feedback;
    if (!feedback.replay_recorded) return;
    barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    constexpr VkDeviceSize result_bytes = 2 * sizeof(uint32_t);
    // The first result is primitives written, including any buffer-capacity limit.
    REAL(CmdCopyQueryPoolResults)(cmd, feedback.query, 0, 1, feedback.checkpoint, 0, result_bytes, VK_QUERY_RESULT_WAIT_BIT);
    const uint32_t first_counter = uint32_t(split.feedback_offsets.front() / sizeof(uint32_t));
    const uint32_t parameters[]{first_counter, 1, 1};
    if (feedback.replay_arguments) {
        REAL(CmdUpdateBuffer)(cmd, feedback.checkpoint, result_bytes, sizeof(first_counter), &first_counter);
        const VkBufferCopy draw{feedback.replay_offset, result_bytes + sizeof(uint32_t), 2 * sizeof(uint32_t)};
        REAL(CmdCopyBuffer)(cmd, feedback.replay_arguments, feedback.checkpoint, 1, &draw);
    } else {
        REAL(CmdUpdateBuffer)(cmd, feedback.checkpoint, result_bytes, sizeof(parameters), parameters);
    }
    barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, feedback.query_advance);
    REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, feedback.query_layout, 0, 1, &feedback.query_set, 0, nullptr);
    REAL(CmdDispatch)(cmd, uint32_t(split.feedback_offsets.size()), 1, 1);
}

void suspend_rendering(VkCommandBuffer cmd, Command& c, const RenderSplit& split,
                       bool exclude_capture_draws = false) {
    const auto device = c.device;
    if (split.end_feedback) {
        if (c.feedback->query) {
            c.feedback->end_query(cmd, c.feedback->query, 0, 0);
            split.end_feedback(cmd, 0, 0, nullptr, nullptr);
        } else {
            split.end_feedback(cmd, 0, uint32_t(split.feedback_buffers.size()),
                split.feedback_buffers.empty() ? nullptr : split.feedback_buffers.data(),
                split.feedback_offsets.empty() ? nullptr : split.feedback_offsets.data());
        }
        c.feedback->checkpoint_bank = !c.feedback->checkpoint_bank;
    }
    const bool inside = c.conditional && c.conditional->inside;
    if (inside) split.end_conditional(cmd);
    if (!split.legacy_resume.renderPass) {
        LayerManager::get().dispatch_cmd_end_rendering(cmd);
    } else {
        TBDRBarrierOptimizer::get().on_cmd_action(cmd);
        if (split.end_pass2) {
            const VkSubpassEndInfo end{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
            split.end_pass2(cmd, &end);
        } else {
            split.end_pass(cmd);
        }
    }
    // The private query began outside rendering. It may span normal passes
    // and compute-only splits, but must exclude internal rasterization.
    if (exclude_capture_draws) end_occlusion_segment(cmd, c);
    if (split.end_feedback && !split.feedback_buffers.empty()) {
        constexpr auto stage = VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
        constexpr auto writes = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
        barrier(device, cmd, stage, stage, writes, writes | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT);
        if (c.feedback->query) advance_feedback_query(cmd, c, split);
    }
    if (split.seed_feedback) seed_feedback_checkpoint(cmd, c, split);
    if (split.seed_feedback && c.feedback->query)
        REAL(CmdResetQueryPool)(cmd, c.feedback->query, 0, 1);
    if (split.capture_predicate) {
        if (!inside) split.end_conditional(cmd);
        auto& scope = *c.conditional;
        // Capture once so the dispatches and graphics replay of an
        // application draw cannot observe different predicate values.
        barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        const VkBufferCopy copy{scope.info.offset, 0, sizeof(uint32_t)};
        REAL(CmdCopyBuffer)(cmd, scope.info.buffer, scope.snapshot, 1, &copy);
        barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT);
        scope.info.buffer = scope.snapshot;
        scope.info.offset = 0;
        if (scope.replay_snapshot) *scope.replay_snapshot = scope.snapshot;
    }
    if (inside || split.capture_predicate) split.begin_conditional(cmd, &c.conditional->info);
}

VkResult resume_rendering(VkCommandBuffer cmd, Command& c, const RenderSplit& split) {
    const bool inside = c.conditional && c.conditional->inside;
    if (inside) split.end_conditional(cmd);
    c.error = begin_occlusion_segment(cmd, c);
    if (split.begin_pass2) {
        const VkSubpassBeginInfo begin{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO, nullptr, VK_SUBPASS_CONTENTS_INLINE};
        split.begin_pass2(cmd, &split.legacy_resume, &begin);
    } else if (split.begin_pass) {
        split.begin_pass(cmd, &split.legacy_resume, VK_SUBPASS_CONTENTS_INLINE);
    } else {
        auto resume = c.rendering;
        for (auto& a : resume.colors)
            a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        if (resume.has_depth)
            resume.depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        if (resume.has_stencil)
            resume.stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        resume.pointers();
        LayerManager::get().dispatch_cmd_begin_rendering(cmd, &resume.info);
    }
    const auto status = c.restore_after_resume ? vkfix::pipe::restore_replay_state(cmd) : VK_SUCCESS;
    if (inside) split.begin_conditional(cmd, &c.conditional->info);
    if (status == VK_SUCCESS && c.feedback) {
        if (split.begin_feedback) {
            split.begin_feedback(cmd, 0, uint32_t(split.feedback_buffers.size()),
                split.feedback_buffers.empty() ? nullptr : split.feedback_buffers.data(),
                split.feedback_offsets.empty() ? nullptr : split.feedback_offsets.data());
            c.feedback->started = true;
        }
        else if (!c.feedback->started)
            c.feedback->start(cmd);
        if (c.feedback->query) {
            c.feedback->replay_recorded = false;
            c.feedback->replay_arguments = VK_NULL_HANDLE;
            c.feedback->begin_query(cmd, c.feedback->query, 0, 0, 0);
        }
    }
    return c.error == VK_SUCCESS ? status : c.error;
}

void finish_compute(VkCommandBuffer cmd, const Command& c, bool indirect, bool evaluation,
                    bool indexed_replay = false) {
    const auto device = c.device;
    barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
            (evaluation ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0u),
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | ((indirect || evaluation) ? VK_PIPELINE_STAGE_HOST_BIT : 0u),
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
                ((indirect || evaluation) ? VK_ACCESS_HOST_READ_BIT : 0u) |
                (indirect ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u) |
                (indexed_replay ? VK_ACCESS_INDEX_READ_BIT : 0u));
    if (c.compute)
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.compute);
    for (uint32_t index = 0; index < c.compute_sets.size(); ++index) {
        const auto& b = c.compute_sets[index];
        if (b.set && b.layout->clone)
            REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b.layout->clone,
                index, 1, &b.set, uint32_t(b.offsets.size()), b.offsets.data());
    }
    for (const auto& push : c.replay_pushes)
        if (push.layout->clone)
            REAL(CmdPushConstants)(cmd, push.layout->clone, push.stages, push.offset,
                uint32_t(push.bytes.size()), push.bytes.data());
}

void note_feedback_draw(Command& c, VkBuffer arguments = VK_NULL_HANDLE, VkDeviceSize offset = 0) {
    if (c.feedback && c.feedback->query) {
        c.feedback->replay_recorded = true;
        c.feedback->replay_arguments = arguments;
        c.feedback->replay_offset = offset;
    }
}

void restore_graphics_sets(VkCommandBuffer cmd, const Command& c) {
    const auto device = c.device;
    for (uint32_t index = 0; index < c.graphics_sets.size(); ++index) {
        const auto& b = c.graphics_sets[index];
        if (b.set && b.layout->clone)
            REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, b.layout->clone,
                index, 1, &b.set, uint32_t(b.offsets.size()), b.offsets.data());
    }
}

constexpr uint32_t indirect_batch_size = 4;
bool restart_active(const Pipeline& pipeline, const Command& command) {
    return pipeline.dynamic_restart ? command.restart_enabled : pipeline.primitive_restart;
}

void set_replay_assembly(VkCommandBuffer cmd, const Command& c, const Pipeline& p, bool replay) {
    if (!p.stage_compute)
        return;
    if (p.dynamic_topology)
        c.set_topology(cmd, replay ? p.replay_topology : c.topology);
    if (p.dynamic_restart)
        c.set_restart_enable(cmd, replay ? VK_FALSE : c.restart_enabled);
}

void restore_capture_bounds(VkCommandBuffer cmd, const Command& c, const Pipeline& p,
                            const std::vector<VkViewport>& viewports, const std::vector<VkRect2D>& scissors) {
    auto& layer = LayerManager::get();
    if (!viewports.empty()) {
        const auto count = uint32_t(viewports.size());
        if (p.viewport_state == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
            layer.dispatch_cmd_viewport_count(cmd, count, viewports.data(), c.viewport_count_command);
        else
            layer.dispatch_cmd_set_viewport(cmd, 0, count, viewports.data());
    }
    if (!scissors.empty()) {
        const auto count = uint32_t(scissors.size());
        if (p.scissor_state == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
            layer.dispatch_cmd_scissor_count(cmd, count, scissors.data(), c.scissor_count_command);
        else
            layer.dispatch_cmd_set_scissor(cmd, 0, count, scissors.data());
    }
}

struct ByteCountDraw {
    uint32_t offset = 0, stride = 0;
    VkDeviceAddress address = 0;
};

void write_indirect_draw(VkDevice device, VkCommandBuffer cmd, VkBuffer source, VkDeviceSize source_offset,
                        VkBuffer destination, VkDeviceSize destination_offset, bool indexed,
                        ByteCountDraw byte_count, uint32_t instances, uint32_t first_instance) {
    if (byte_count.address) {
        // The address variant uses the first and unused fifth words for the
        // 64-bit pointer. The GPU reads the counter before decoding the draw.
        const uint32_t args[]{uint32_t(byte_count.address), instances, 0, first_instance,
                              uint32_t(byte_count.address >> 32)};
        REAL(CmdUpdateBuffer)(cmd, destination, destination_offset, sizeof(args), args);
        return;
    }
    if (byte_count.stride) {
        // The first word comes from the GPU counter. Only write the three
        // explicit draw arguments here so the transfer writes do not overlap.
        const uint32_t args[]{instances, 0, first_instance};
        REAL(CmdUpdateBuffer)(cmd, destination, destination_offset + sizeof(uint32_t), sizeof(args), args);
    }
    const VkBufferCopy region{source_offset, destination_offset, byte_count.stride ? sizeof(uint32_t) :
        indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand)};
    REAL(CmdCopyBuffer)(cmd, source, destination, 1, &region);
}

struct TessGeometryDrawSource {
    VkBuffer arguments{}, count{};
    VkDeviceSize offset = 0, count_offset = 0;
    uint32_t draw_index = 0, max_draws = 0;
    ByteCountDraw byte_count{};
    bool indirect() const { return arguments || byte_count.address; }
};

struct TessGeometryBudget {
    uint32_t buckets = 0, capacity = 0;
    VkDeviceSize input_size = 0, output_size = 0;
};

const char* size_tess_geometry(const Device& d, const Pipeline& p, uint32_t patches, uint32_t instances,
                               bool indirect, TessGeometryBudget& out) {
    using Header = vkfix::GeometryStoreCaptureHeader;
    const auto& limits = d.properties.limits;
    constexpr VkDeviceSize indirect_budget = 8 * 1024 * 1024;
    const auto storage = indirect ? std::min<VkDeviceSize>(limits.maxStorageBufferRange, indirect_budget) :
                                    VkDeviceSize(limits.maxStorageBufferRange);
    const bool feedback = !p.capture_points && d.feedback_capture_limit != 0;
    const auto extra_record = VkDeviceSize(feedback);
    const auto feedback_slots = feedback ? d.feedback_capture_limit / p.capture_stride : UINT64_MAX;
    const auto bucket_stride = feedback ? VkDeviceSize(0) : sizeof(uint32_t);
    const auto capture_stride = p.capture_stride + (p.geometry_color_compact ? capture_hash_stride : 0);
    const auto fixed_bytes = sizeof(Header) + extra_record * p.capture_stride;
    const VkDeviceSize record = VkDeviceSize(p.capture_geometry_words) * sizeof(uint32_t) * p.capture_geometry_invocations;
    if (storage <= fixed_bytes || feedback_slots <= extra_record ||
        p.capture_geometry_invocations > limits.maxComputeWorkGroupCount[1])
        return "tessellated geometry replay cannot fit the device limits";
    const auto limit = std::min({storage / record,
        VkDeviceSize(limits.maxComputeWorkGroupCount[0]) * vkfix::kVertexStoreWorkGroupSize,
        VkDeviceSize(UINT32_MAX) / p.capture_geometry_invocations / p.replay_vertices_per_record,
        feedback_slots - extra_record});
    auto buckets = VkDeviceSize(patches) * instances;
    uint32_t capacity = 0;
    if (indirect) {
        // The GPU bounds the number of active patch/instance pairs before capture.
        capacity = uint32_t(std::min(limit, (storage - fixed_bytes) / (bucket_stride + capture_stride)));
        if (!capacity) return "indirect tessellated geometry capture has no space for records";
        buckets = capacity;
    } else {
        if (bucket_stride && buckets >= (storage - fixed_bytes) / bucket_stride)
            return "tessellated geometry instance buckets exceed the storage range";
        const auto max_records = std::min(limit, (storage - fixed_bytes - buckets * bucket_stride) / capture_stride);
        // A maximum-size quad grid bounds the triangles, lines and points from one patch.
        const VkDeviceSize edge = VkDeviceSize(limits.maxTessellationGenerationLevel) + 1;
        if (edge > max_records / edge / 2 || buckets > max_records / (2 * edge * edge))
            return "draw exceeds tessellated geometry capture capacity";
        capacity = uint32_t(2 * edge * edge * buckets);
    }
    const auto input_size = fixed_bytes + buckets * bucket_stride + VkDeviceSize(capacity) * capture_stride;
    const auto output_size = VkDeviceSize(capacity) * record;
    out = {uint32_t(buckets), capacity, input_size, output_size};
    return nullptr;
}

uint32_t tess_atlas_pass_budget(const Device& d, uint32_t capacity, uint32_t tiles) {
    // Reserve rounds for collisions on top of the ideal number of full atlases.
    const auto required = (capacity - 1) / tiles + 1;
    const auto max_passes = 2 * d.properties.limits.maxTessellationGenerationLevel + tess_atlas_collection_passes;
    return std::clamp(required + 8, tess_atlas_collection_passes, max_passes);
}

template <typename Draw>
void collect_tess_color_atlas(VkCommandBuffer cmd, const Command& c, const Pipeline& p, VkDescriptorSet set,
                             VkExtent2D extent, uint32_t groups, VkPipeline compact, VkPipeline verify,
                             VkPipelineStageFlags capture_stage, Draw draw,
                             uint32_t collection_passes = tess_atlas_collection_passes) {
    const auto device = c.device;
    VkImageMemoryBarrier image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    image.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    image.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    image.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    image.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image.image = c.tess_atlas.image;
    image.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const VkMemoryBarrier overwrite{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    VkBufferImageCopy texels{};
    texels.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    texels.imageExtent = {extent.width, extent.height, 1};
    const bool geometry = capture_stage == VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT;
    for (uint32_t pass = 0; pass <= collection_passes; ++pass) {
        draw();
        REAL(CmdPipelineBarrier)(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &overwrite, 0, nullptr, 1, &image);
        REAL(CmdCopyImageToBuffer)(cmd, c.tess_atlas.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            c.tess_atlas_pixels.handle, 1, &texels);
        barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | (geometry ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0u),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | (geometry ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u),
            VK_ACCESS_SHADER_READ_BIT | (geometry ? VK_ACCESS_SHADER_WRITE_BIT : 0u));
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass == collection_passes ? verify : compact);
        REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout, p.private_set, 1, &set, 0, nullptr);
        REAL(CmdDispatch)(cmd, groups, 1, 1);
        barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            capture_stage | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (geometry ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0u),
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                (geometry ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u));
    }
}

void capture_tess_geometry(VkCommandBuffer cmd, Command& c, Device& d, const Pipeline& p, const RenderSplit& split,
                           VkBuffer captured, VkDescriptorSet local_set, const TessGeometryBudget& budget,
                           const TessGeometryDrawSource& source, const VkDrawIndexedIndirectCommand& draw,
                           bool indexed, bool initialize_overflow, const std::vector<VkViewport>& viewports,
                           const std::vector<VkRect2D>& scissors, VkBuffer point_samples = VK_NULL_HANDLE) {
    using Header = vkfix::GeometryStoreCaptureHeader;
    const auto device = c.device;
    const bool indirect = source.indirect();
    const bool atlas = p.geometry_color_compact != VK_NULL_HANDLE;
    const bool capture_indirect = indirect || (atlas && (!draw.firstInstance || d.indirect_first_instance));
    const bool feedback = !p.capture_points && d.feedback_capture_limit != 0;
    const auto patches = p.primitive_layout.count(draw.indexCount);
    const auto buckets = budget.buckets;
    const auto capture_bytes = feedback ? budget.input_size - sizeof(Header) : VkDeviceSize(buckets) * sizeof(uint32_t);
    Header header{0, 0, budget.capacity, indirect ? 0u : uint32_t(buckets), indirect ? 1u : patches, draw.firstInstance};
    header.draw_index = source.draw_index;
    header.max_draws = source.max_draws;
    header.patch_vertices = p.primitive_layout.width;
    header.bucket_limit = uint32_t(buckets);
    header.byte_count_offset = source.byte_count.offset;
    header.byte_count_stride = source.byte_count.stride;
    header.flags = (indexed ? vkfix::GeometryCaptureIndexed : 0u) |
        (source.count ? vkfix::GeometryCaptureCounted : 0u) |
        (p.capture_instance_tag ? vkfix::GeometryCaptureInstances : 0u);
    constexpr auto native_draw = offsetof(Header, native_draw);
    REAL(CmdUpdateBuffer)(cmd, captured, 0, native_draw, &header);
    if (initialize_overflow)
        REAL(CmdFillBuffer)(cmd, captured, offsetof(Header, overflow), sizeof(uint32_t), 0);
    REAL(CmdFillBuffer)(cmd, captured, sizeof(header), capture_bytes, feedback ? UINT32_MAX : 0u);
    if (atlas) {
        const VkDeviceSize table_bytes = capture_hash_stride * budget.capacity;
        REAL(CmdFillBuffer)(cmd, captured, budget.input_size - table_bytes, table_bytes, 0);
        REAL(CmdFillBuffer)(cmd, captured, offsetof(Header, color_previous_count), sizeof(uint32_t), 0);
        if (!indirect) {
            if (indexed) {
                REAL(CmdUpdateBuffer)(cmd, captured, native_draw, sizeof(draw), &draw);
            } else {
                const VkDrawIndirectCommand args{draw.indexCount, draw.instanceCount, draw.firstIndex, draw.firstInstance};
                REAL(CmdUpdateBuffer)(cmd, captured, native_draw, sizeof(args), &args);
            }
        }
    }
    if (indirect) {
        barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        write_indirect_draw(device, cmd, source.arguments, source.offset, captured, native_draw, indexed,
                           source.byte_count, draw.instanceCount, draw.firstInstance);
        if (source.count) {
            const VkBufferCopy count_copy{source.count_offset, offsetof(Header, native_count), sizeof(uint32_t)};
            REAL(CmdCopyBuffer)(cmd, source.count, captured, 1, &count_copy);
        } else {
            REAL(CmdFillBuffer)(cmd, captured, offsetof(Header, native_count), sizeof(uint32_t), 0);
        }
        if (!indexed && !source.byte_count.address)
            REAL(CmdFillBuffer)(cmd, captured, native_draw + offsetof(VkDrawIndexedIndirectCommand, firstInstance), sizeof(uint32_t), 0);
        barrier(device, cmd, source.byte_count.address ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, source.byte_count.address ? VK_ACCESS_MEMORY_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              source.byte_count.address ? p.capture_prepare_address : p.capture_prepare);
        REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout, p.private_set, 1, &local_set, 0, nullptr);
        REAL(CmdDispatch)(cmd, 1, 1, 1);
    }
    if (p.capture_points) {
        barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.capture_points);
        REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout, p.private_set, 1, &local_set, 0, nullptr);
        REAL(CmdDispatchIndirect)(cmd, point_samples, offsetof(vkfix::TessEvalCaptureHeader, dispatch));
        barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    } else {
        barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                (feedback ? VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT : 0u),
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | (feedback ? VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT : 0u));
        if (feedback) {
            const VkDeviceSize offset = sizeof(Header);
            d.bind_feedback(cmd, 0, 1, &captured, &offset, &capture_bytes);
        }

        const VkClearValue clear{};
        VkRenderPassBeginInfo capture{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        capture.renderPass = atlas ? d.tess_atlas_pass : d.tess_capture_pass;
        capture.framebuffer = atlas ? c.tess_atlas.framebuffer :
            d.tess_capture_color ? c.tess_target.framebuffer : d.tess_capture_framebuffer;
        capture.renderArea.extent = atlas ? p.geometry_color_extent : VkExtent2D{1, 1};
        capture.clearValueCount = uint32_t(atlas);
        capture.pClearValues = atlas ? &clear : nullptr;
        const auto draw_capture = [&] {
            REAL(CmdBeginRenderPass)(cmd, &capture, VK_SUBPASS_CONTENTS_INLINE);
            REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.tess_capture);
            REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.graphics_layout, p.private_set, 1, &local_set, 0, nullptr);
            if (feedback) d.begin_feedback(cmd, 0, 0, nullptr, nullptr);
            if (capture_indirect && indexed)
                REAL(CmdDrawIndexedIndirect)(cmd, captured, native_draw, 1, sizeof(VkDrawIndexedIndirectCommand));
            else if (capture_indirect)
                REAL(CmdDrawIndirect)(cmd, captured, native_draw, 1, sizeof(VkDrawIndirectCommand));
            else if (indexed)
                REAL(CmdDrawIndexed)(cmd, draw.indexCount, draw.instanceCount, draw.firstIndex, draw.vertexOffset, draw.firstInstance);
            else
                REAL(CmdDraw)(cmd, draw.indexCount, draw.instanceCount, draw.firstIndex, draw.firstInstance);
            if (feedback) d.end_feedback(cmd, 0, 0, nullptr, nullptr);
            REAL(CmdEndRenderPass)(cmd);
        };
        if (atlas) {
            constexpr auto group_size = vkfix::kVertexStoreWorkGroupSize;
            const auto groups = (p.geometry_color_extent.height + group_size - 1) / group_size;
            const auto tiles = p.geometry_color_extent.width / (p.capture_stride / 16) * p.geometry_color_extent.height;
            const auto passes = tess_atlas_pass_budget(d, budget.capacity, tiles);
            collect_tess_color_atlas(cmd, c, p, local_set, p.geometry_color_extent, groups,
                p.geometry_color_compact, p.geometry_color_verify, VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT, draw_capture, passes);
        } else {
            draw_capture();
            if (feedback) c.feedback_zero.restore(cmd, d.bind_feedback);
            barrier(device, cmd, feedback ? VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, feedback ? VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT : VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    }
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.capture_order);
    for (auto index : p.resource_sets) {
        const auto& bound = c.graphics_sets.at(index);
        REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout, index, 1, &bound.set,
                                    uint32_t(bound.offsets.size()), bound.offsets.data());
    }
    REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout, p.private_set, 1, &local_set, 0, nullptr);
    REAL(CmdDispatch)(cmd, 1, 1, 1);
    barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
    const auto geometry = p.capture_geometry_compute ? p.capture_geometry_compute : p.stage_compute;
    const auto& range = p.capture_geometry_compute ? p.capture_geometry_push : p.stage_push;
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, geometry);
    if (range.size) {
        std::vector<uint8_t> bytes(range.size);
        if (c.geometry_push.size() >= range.offset + range.size)
            memcpy(bytes.data(), c.geometry_push.data() + range.offset, range.size);
        REAL(CmdPushConstants)(cmd, p.compute_layout, VK_SHADER_STAGE_COMPUTE_BIT, range.offset, range.size, bytes.data());
    }
    REAL(CmdDispatchIndirect)(cmd, captured, offsetof(Header, dispatch));
    finish_compute(cmd, c, true, p.evaluation_compute != VK_NULL_HANDLE);
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, c.graphics);
    restore_capture_bounds(cmd, c, p, viewports, scissors);
    c.error = resume_rendering(cmd, c, split);
    if (c.error == VK_SUCCESS) {
        set_replay_assembly(cmd, c, p, true);
        REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.graphics_layout, p.private_set, 1, &local_set, 0, nullptr);
        REAL(CmdDrawIndirect)(cmd, captured, offsetof(Header, draw), 1, sizeof(VkDrawIndirectCommand));
        note_feedback_draw(c, captured, offsetof(Header, draw));
        set_replay_assembly(cmd, c, p, false);
        restore_graphics_sets(cmd, c);
        ++d.stats->total_draws;
    }
}

const char* record_tess_geometry(VkCommandBuffer cmd, Command& c, Device& d, const Pipeline& p,
                                const RenderSplit& split, uint32_t count, uint32_t instances, uint32_t first,
                                int32_t vertex_offset, uint32_t first_instance, bool indexed,
                                const TessGeometryDrawSource& source) {
    const bool indirect = source.indirect();
    const auto patches = p.primitive_layout.count(count);
    if (!indirect && !patches) return nullptr;
    if (p.dynamic_topology && c.topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST)
        return "tessellated geometry capture requires patch topology";
    if (!c.legacy && c.rendering.info.viewMask)
        return "tessellated geometry capture requires a single native view";
    for (auto index : p.resource_sets) {
        if (index >= p.original->sets.size() || index >= c.graphics_sets.size() ||
            !c.graphics_sets[index].set ||
            !compatible_for_set(*c.graphics_sets[index].layout, *p.original, index))
            return "missing or incompatible graphics descriptors for tessellated geometry";
    }

    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    if (!p.rasterizer_discard) {
        const bool viewport_count = p.viewport_state == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT;
        const bool scissor_count = p.scissor_state == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT;
        const auto& vp = c.viewports[viewport_count];
        const auto& sc = c.scissors[scissor_count];
        if (p.viewport_state != VK_DYNAMIC_STATE_MAX_ENUM && !copy_bounds(vp, viewport_count ? vp.size() : p.viewport_count, viewports))
            return "tessellation capture cannot resume the dynamic viewport";
        if (p.scissor_state != VK_DYNAMIC_STATE_MAX_ENUM && !copy_bounds(sc, scissor_count ? sc.size() : p.scissor_count, scissors))
            return "tessellation capture cannot resume the dynamic scissor";
    }

    TessGeometryBudget budget;
    if (const auto* error = size_tess_geometry(d, p, patches, instances, indirect, budget))
        return error;
    const auto device = c.device;
    const auto input_size = budget.input_size;
    const auto output_size = budget.output_size;
    const auto available = std::find_if(c.resources.begin(), c.resources.end(), [&](const auto& item) {
        return !item.vertex && item.private_layout == p.private_layout &&
            (!indirect || item.stage_input.mapped) &&
            item.stage_input.size >= input_size && item.stage_output.size >= output_size;
    });
    const bool reuse = available != c.resources.end();
    auto& scratch = reuse ? *available : c.resources.emplace_back();
    if (!reuse) {
        const auto cleanup = [&] {
            release(device, scratch);
            c.resources.pop_back();
            return "tessellated geometry scratch allocation failed";
        };
        constexpr VkMemoryPropertyFlags coherent_host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const auto usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            (p.feedback_uses_query ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0u) |
            (d.feedback_capture_limit ? VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT : 0u);
        if (!allocate(device, d, input_size, scratch.stage_input, usage,
                      indirect ? coherent_host : 0u) ||
            !allocate(device, d, output_size, scratch.stage_output))
            return cleanup();
        const uint32_t private_bindings = 2 + uint32_t(p.geometry_color_compact != VK_NULL_HANDLE);
        const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, private_bindings};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &pool_size;
        if (REAL(CreateDescriptorPool)(device, &pi, nullptr, &scratch.pool) != VK_SUCCESS)
            return cleanup();
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = scratch.pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &p.private_layout;
        if (REAL(AllocateDescriptorSets)(device, &ai, scratch.sets) != VK_SUCCESS)
            return cleanup();
        const VkDescriptorBufferInfo infos[]{
            {scratch.stage_output.handle, 0, scratch.stage_output.size},
            {scratch.stage_input.handle, 0, scratch.stage_input.size},
            {c.tess_atlas_pixels.handle, 0, c.tess_atlas_pixels.size},
        };
        VkWriteDescriptorSet writes[std::size(infos)]{};
        for (uint32_t binding = 0; binding < private_bindings; ++binding)
            writes[binding] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scratch.sets[0], binding, 0, 1,
                               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[binding], nullptr};
        REAL(UpdateDescriptorSets)(device, private_bindings, writes, 0, nullptr);
        scratch.private_layout = p.private_layout;
    }

    Internal guard;
    suspend_rendering(cmd, c, split, true);
    ++d.render_splits;
    if (reuse || indirect)
        barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    const VkDrawIndexedIndirectCommand draw{count, instances, first, vertex_offset, first_instance};
    capture_tess_geometry(cmd, c, d, p, split, scratch.stage_input.handle, scratch.sets[0], budget,
                          source, draw, indexed, !reuse, viewports, scissors);
    return nullptr;
}

struct IndirectReplayBatch {
    struct Replay {
        VkDescriptorSet set{};
        VkBuffer arguments{};
    };
    std::array<Replay, indirect_batch_size> replays;
    RenderSplit split;
    std::shared_ptr<VertexScratch> shared_vertex;
    uint32_t size = 0;
};

void replay_indirect(VkCommandBuffer cmd, const Command& c, const Pipeline& pipeline,
                     VkDescriptorSet set, VkBuffer arguments, bool indexed_replay = false) {
    const auto device = c.device;
    REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.graphics_layout,
        pipeline.private_set, 1, &set, 0, nullptr);
    constexpr auto offset = offsetof(vkfix::VertexStoreIndirectParameters, replay);
    if (indexed_replay)
        REAL(CmdDrawIndexedIndirect)(cmd, arguments, offset, 1, sizeof(VkDrawIndexedIndirectCommand));
    else
        REAL(CmdDrawIndirect)(cmd, arguments, offset, 1, sizeof(VkDrawIndirectCommand));
}
} // namespace

struct VertexStoreEmulator::FeedbackEnd {
    uint32_t first, count;
    const VkBuffer* buffers = nullptr;
    const VkDeviceSize* offsets = nullptr;
    PFN_vkCmdEndTransformFeedbackEXT native{};
    const VkBindTransformFeedbackBuffer2InfoEXT* addresses = nullptr;
    PFN_vkCmdEndTransformFeedback2EXT native_address{};

    bool has_result(uint32_t i) const {
        return addresses ? addresses[i].addressRange.size != 0 : buffers && buffers[i];
    }
    void forward(VkCommandBuffer cmd) const {
        if (native_address) native_address(cmd, first, count, addresses);
        else if (native) native(cmd, first, count, buffers, offsets);
    }
};

bool VertexStoreEmulator::finish_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count,
    const VkBuffer* buffers, const VkDeviceSize* offsets, PFN_vkCmdEndTransformFeedbackEXT native) {
    return finish_feedback(cmd, {first, count, buffers, offsets, native});
}

bool VertexStoreEmulator::finish_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count,
    const VkBindTransformFeedbackBuffer2InfoEXT* addresses, PFN_vkCmdEndTransformFeedback2EXT native) {
    return finish_feedback(cmd, {first, count, nullptr, nullptr, nullptr, addresses, native});
}

bool VertexStoreEmulator::finish_feedback(VkCommandBuffer cmd, const FeedbackEnd& out) {
    if (!impl->active.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || !c->feedback) return false;

    bool has_results = false;
    for (uint32_t i = 0; i < out.count && !has_results; ++i) has_results = out.has_result(i);
    if (c->feedback->started && c->feedback->preserve_empty && has_results && c->error == VK_SUCCESS) {
        const auto device = c->device;
        auto& d = impl->devices.at(device);
        const auto can_copy = [&](VkBuffer buffer) {
            if (!buffer) return true;
            const auto found = d.buffers.find(buffer);
            return found != d.buffers.end() && found->second.transfer_destination;
        };
        RenderSplit split;
        const DescriptorBuffer* address_scratch = nullptr;
        if (c->queries)
            impl->fail(*c, "an active query prevents publishing transform feedback counters");
        else if (out.addresses &&
                 (!std::all_of(out.addresses, out.addresses + out.count, valid_feedback_address) ||
                  !(address_scratch = prepare_counter_copy_scratch(*c, d, out.count))))
            impl->fail(*c, "a device-address transform feedback result counter cannot be copied");
        else if (out.buffers && !std::all_of(out.buffers, out.buffers + out.count, can_copy))
            impl->fail(*c, "a transform feedback result counter cannot be copied");
        else if (const auto* error = prepare_split(*c, d, split))
            impl->fail(*c, error);
        else {
            Internal guard;
            split.seed_feedback = false;
            suspend_rendering(cmd, *c, split);
            const auto stages = out.addresses ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
            const auto access = out.addresses ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT :
                                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stages,
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, access);
            std::vector<CounterCopy> copies;
            for (uint32_t i = 0; i < out.count; ++i) {
                if (!out.has_result(i)) continue;
                const auto slot = out.first + i;
                const bool bound = slot < split.feedback_buffers.size() && split.feedback_buffers[slot];
                if (out.addresses) {
                    const auto source = bound ? c->feedback->checkpoint_address + split.feedback_offsets[slot] : 0;
                    copies.push_back(counter_copy(source, out.addresses[i].addressRange.address));
                } else {
                    const auto destination = out.offsets ? out.offsets[i] : 0;
                    if (bound) {
                        const VkBufferCopy region{split.feedback_offsets[slot], destination, sizeof(uint32_t)};
                        REAL(CmdCopyBuffer)(cmd, c->feedback->checkpoint, out.buffers[i], 1, &region);
                    } else {
                        REAL(CmdFillBuffer)(cmd, out.buffers[i], destination, sizeof(uint32_t), 0);
                    }
                }
            }
            // Subsequent application commands can use the counters as native
            // feedback writes, regardless of the original barrier's stages.
            if (address_scratch) {
                copy_address_counters(device, cmd, d.feedback_copy_pipeline, d.feedback_copy_layout,
                    address_scratch->arguments.handle, address_scratch->set, copies);
                finish_compute(cmd, *c, false, false);
            } else {
                if (c->feedback->query) finish_compute(cmd, *c, false, false);
                barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
            }
            c->feedback.reset();
            c->error = resume_rendering(cmd, *c, split);
            return true;
        }
    }
    if (!c->feedback->started) c->feedback->start(cmd);
    if (c->feedback->query) c->feedback->end_query(cmd, c->feedback->query, 0, 0);
    out.forward(cmd);
    c->feedback.reset();
    return true;
}

static bool open_segmented_occlusion(VkCommandBuffer cmd, Command& c, Device& d, VkQueryPool pool,
                                     uint32_t index, VkQueryControlFlags flags) {
    const auto totals = d.occlusion_totals.find(pool);
    if (totals == d.occlusion_totals.end() || index >= totals->second.size / sizeof(uint64_t)) return false;
    std::map<VkQueryPool, OcclusionSegment>::iterator entry;
    bool inserted;
    try {
        std::tie(entry, inserted) = c.occlusion_segments.try_emplace(pool);
    } catch (const std::bad_alloc&) {
        return false;
    }
    const auto device = c.device;
    auto& segment = entry->second;
    if (inserted && !prepare_occlusion_segment(c, d, totals->second, segment)) {
        if (segment.pool) REAL(DestroyDescriptorPool)(device, segment.pool, nullptr);
        release_buffer(device, segment.sample);
        c.occlusion_segments.erase(entry);
        return false;
    }
    segment.completed = 0;
    segment.flags = flags;
    c.active_occlusion_segment = pool;
    if (begin_occlusion_segment(cmd, c) != VK_SUCCESS) {
        c.active_occlusion_segment.reset();
        return false;
    }
    REAL(CmdUpdateBuffer)(cmd, segment.sample.handle, sizeof(uint64_t), sizeof(index), &index);
    return true;
}

static bool publish_segmented_occlusion(VkCommandBuffer cmd, Command& c, VkQueryPool pool, uint32_t index) {
    end_occlusion_segment(cmd, c);
    const auto& segment = c.occlusion_segments.at(*c.active_occlusion_segment);
    if (test_segmented_occlusion_enabled() && c.queries) return false;
    if (c.error == VK_SUCCESS) {
        const auto device = c.device;
        const auto begin_conditional = c.conditional ? REAL(CmdBeginConditionalRenderingEXT) : nullptr;
        const auto end_conditional = c.conditional ? REAL(CmdEndConditionalRenderingEXT) : nullptr;
        // The physical render pass has ended. Aggregation must run even if
        // the application's predicate would suppress a dispatch or draw.
        const vkfix::pipe::ScopedConditionalPause pause(cmd, c.conditional ? &c.conditional->info : nullptr,
            begin_conditional, end_conditional);
        if (!pause.valid()) return false;
        sum_occlusion_segments(cmd, c, segment);
        if (segment.completed) finish_compute(cmd, c, false, false);
        // Publish availability only after the combined count is visible.
        REAL(CmdBeginQuery)(cmd, pool, index, 0);
        REAL(CmdEndQuery)(cmd, pool, index);
    }
    return true;
}

bool VertexStoreEmulator::relocate_occlusion(VkCommandBuffer cmd, VkQueryPool pool, uint32_t index,
                                            bool begin, VkQueryControlFlags flags) {
    if (!impl->active.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c) return false;
    auto& d = impl->devices.at(c->device);
    const auto identity = std::make_pair(pool, index);
    const bool inside = c->legacy || c->active;
    const bool splittable = c->primary && c->compute_queue && !c->queries && !c->feedback &&
        (c->legacy ? bool(c->legacy_begin.renderPass) : c->active && c->rendering.supported);
    if (begin) {
        if (!splittable || c->outside_occlusion ||
            !d.occlusion_pools.count(pool))
            return false;
    } else if (!c->relocated_occlusion || c->outside_occlusion != identity) {
        return false;
    }

    RenderSplit split;
    if (inside && (!splittable || prepare_split(*c, d, split))) {
        if (begin) return false;
        // An overlapping native query may have to remain inside this pass.
        // Close the physical occlusion query after the pass ends, while
        // rejecting the recording so extra samples can never be submitted.
        c->close_occlusion_at_pass_end = true;
        impl->fail(*c, "an overlapping query prevents ending an emulated in-pass occlusion query");
        return true;
    }
    Internal guard;
    if (inside) {
        suspend_rendering(cmd, *c, split);
        barrier(c->device, cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }
    const auto device = c->device;
    if (begin) {
        if (!open_segmented_occlusion(cmd, *c, d, pool, index, flags)) REAL(CmdBeginQuery)(cmd, pool, index, flags);
    } else if (c->active_occlusion_segment) {
        if (!publish_segmented_occlusion(cmd, *c, pool, index))
            impl->fail(*c, "segmented occlusion query cannot publish while another query or conditional rendering is active");
        c->active_occlusion_segment.reset();
    } else {
        REAL(CmdEndQuery)(cmd, pool, index);
    }
    c->relocated_occlusion = begin;
    if (begin) c->outside_occlusion = identity;
    else c->outside_occlusion.reset();
    if (inside) {
        const auto status = resume_rendering(cmd, *c, split);
        if (status != VK_SUCCESS) c->error = status;
        ++d.render_splits;
    }
    return true;
}

bool VertexStoreEmulator::segmented_occlusion(VkCommandBuffer cmd, VkQueryPool pool, uint32_t index,
                                               bool begin, VkQueryControlFlags flags) {
    if (!impl->active.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || c->legacy || c->active) return false;
    const auto device = c->device;
    auto& d = impl->devices.at(device);
    const auto identity = std::make_pair(pool, index);
    if (begin) {
        if (!c->primary || !c->compute_queue || c->outside_occlusion || c->queries ||
            !open_segmented_occlusion(cmd, *c, d, pool, index, flags)) return false;
        c->outside_occlusion = identity;
    } else {
        if (!c->active_occlusion_segment || c->outside_occlusion != identity) return false;
        if (!publish_segmented_occlusion(cmd, *c, pool, index))
            impl->fail(*c, "segmented occlusion query did not finish its native render pass or overlaps another scope");
        c->active_occlusion_segment.reset();
        c->outside_occlusion.reset();
    }
    return true;
}

void VertexStoreEmulator::reset_occlusion_totals(VkDevice device, VkCommandBuffer cmd, VkQueryPool pool,
                                                  uint32_t first, uint32_t count) {
    if (!impl->active.load(std::memory_order_acquire) || !count) return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    const auto d = impl->devices.find(device);
    if (d == impl->devices.end()) return;
    const auto totals = d->second.occlusion_totals.find(pool);
    if (totals == d->second.occlusion_totals.end()) return;
    const VkDeviceSize offset = VkDeviceSize(first) * sizeof(uint64_t);
    const VkDeviceSize size = VkDeviceSize(count) * sizeof(uint64_t);
    if (offset > totals->second.size || size > totals->second.size - offset) return;
    if (cmd) {
        barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        REAL(CmdFillBuffer)(cmd, totals->second.handle, offset, size, 0);
        barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    } else {
        memset(static_cast<uint8_t*>(totals->second.mapped) + offset, 0, size_t(size));
    }
}

bool VertexStoreEmulator::segmented_occlusion_results(VkDevice device, VkQueryPool pool, uint32_t first, uint32_t count,
    size_t size, void* data, VkDeviceSize stride, VkQueryResultFlags flags, PFN_vkGetQueryPoolResults read, VkResult& result) {
    const uint64_t* totals = nullptr;
    if (!impl->active.load(std::memory_order_acquire) || !count || !data) return false;
    {
        std::lock_guard<std::recursive_mutex> lock(impl->mutex);
        auto d = impl->devices.find(device);
        if (d == impl->devices.end()) return false;
        const auto found = d->second.occlusion_totals.find(pool);
        if (found == d->second.occlusion_totals.end() || uint64_t(first) + count > found->second.size / sizeof(uint64_t))
            return false;
        totals = static_cast<const uint64_t*>(found->second.mapped) + first;
    }
    const size_t word = flags & VK_QUERY_RESULT_64_BIT ? sizeof(uint64_t) : sizeof(uint32_t);
    const bool availability = flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
    const auto width = word * (availability ? 2u : 1u);
    if (size < width || (count > 1 && (stride < width || stride > (size - width) / (count - 1)))) return false;
    std::vector<std::array<uint64_t, 2>> native;
    try {
        native.resize(count);
    } catch (const std::bad_alloc&) {
        result = VK_ERROR_OUT_OF_HOST_MEMORY;
        return true;
    }
    result = read(device, pool, first, count, native.size() * sizeof(native[0]), native.data(), sizeof(native[0]),
        flags | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_64_BIT);
    if (result < VK_SUCCESS) return true;
    auto* dst = static_cast<uint8_t*>(data);
    const auto store = [&](uint8_t* target, uint64_t value) {
        if (word == sizeof(uint64_t)) memcpy(target, &value, word);
        else {
            const auto low = uint32_t(value);
            memcpy(target, &low, word);
        }
    };
    for (uint32_t i = 0; i < count; ++i) {
        auto* element = dst + i * stride;
        if (native[i][1] || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
            store(element, native[i][0] + (native[i][1] ? totals[i] : 0));
        if (availability) store(element + word, native[i][1]);
    }
    return true;
}

bool VertexStoreEmulator::copy_segmented_occlusion(VkCommandBuffer cmd, VkQueryPool pool, uint32_t first,
    uint32_t count, VkBuffer destination, VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!impl->active.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || !count) return false;
    const auto device = c->device;
    auto& d = impl->devices.at(device);
    const auto totals = d.occlusion_totals.find(pool);
    if (totals == d.occlusion_totals.end()) return false;
    const auto fail = [&](const char* reason) {
        impl->fail(*c, reason);
        return true;
    };
    if (c->error != VK_SUCCESS) return true;
    if (!c->compute_queue)
        return test_segmented_occlusion_enabled()
            ? fail("segmented occlusion result copy needs a compute-capable queue") : false;
    if (c->active || c->legacy || (test_segmented_occlusion_enabled() && c->queries))
        return fail("segmented occlusion result copy needs a compute-capable queue outside rendering and other queries");
    const bool wide = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    const VkDeviceSize word = wide ? 8 : 4;
    const VkDeviceSize row_bytes = word * ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? 2 : 1);
    if (uint64_t(first) + count > totals->second.size / sizeof(uint64_t) || offset % word ||
        offset > UINT64_MAX - row_bytes || (count > 1 &&
        (stride < row_bytes || stride % word || stride > (UINT64_MAX - offset - row_bytes) / (count - 1))))
        return fail("invalid segmented occlusion result copy range");
    const auto end = offset + (count - 1) * stride + row_bytes;
    const auto dst = d.buffers.find(destination);
    if (!destination || (dst != d.buffers.end() && (!dst->second.transfer_destination || end > dst->second.size)))
        return fail("invalid segmented occlusion result destination");

    const auto begin_conditional = c->conditional ? REAL(CmdBeginConditionalRenderingEXT) : nullptr;
    const auto end_conditional = c->conditional ? REAL(CmdEndConditionalRenderingEXT) : nullptr;
    if (c->conditional && (!begin_conditional || !end_conditional || c->conditional->inside))
        return fail("segmented occlusion copy cannot suspend the conditional rendering scope");
    constexpr VkDeviceSize native_stride = 4 * sizeof(uint32_t);
    constexpr uint32_t max_batch = 256;
    const auto limit = uint32_t(std::min({VkDeviceSize(max_batch), VkDeviceSize(count),
        d.properties.limits.maxStorageBufferRange / native_stride,
        VkDeviceSize(d.properties.limits.maxComputeWorkGroupCount[0]) * vkfix::kVertexStoreWorkGroupSize}));
    if (!limit || !prepare_occlusion_pipeline(device, d, true))
        return fail("cannot create the segmented occlusion copy pipeline");
    try {
        c->occlusion_copy_scratch.emplace_back();
    } catch (const std::bad_alloc&) {
        c->error = VK_ERROR_OUT_OF_HOST_MEMORY;
        return true;
    }
    auto& scratch = c->occlusion_copy_scratch.back();
    if (!allocate(device, d, limit * native_stride, scratch.arguments, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !bind_occlusion_buffers(device, d, totals->second, scratch.arguments, scratch.pool, scratch.set))
        return fail("cannot allocate the segmented occlusion copy scratch buffer");

    const vkfix::pipe::ScopedConditionalPause pause(cmd, c->conditional ? &c->conditional->info : nullptr,
        begin_conditional, end_conditional);
    barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    const auto native_flags = (flags & VK_QUERY_RESULT_WAIT_BIT) |
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_PARTIAL_BIT;
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.occlusion_copy_pipeline);
    REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.occlusion_copy_layout, 0, 1, &scratch.set, 0, nullptr);
    std::array<VkBufferCopy, max_batch> regions;
    for (uint32_t written = 0; written < count;) {
        const auto batch = std::min(limit, count - written);
        if (written)
            barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        REAL(CmdCopyQueryPoolResults)(cmd, pool, first + written, batch, scratch.arguments.handle,
            0, native_stride, native_flags);
        barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const uint32_t parameters[]{first + written, batch, uint32_t(wide)};
        REAL(CmdPushConstants)(cmd, d.occlusion_copy_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(parameters), parameters);
        REAL(CmdDispatch)(cmd, (batch - 1) / vkfix::kVertexStoreWorkGroupSize + 1, 1, 1);
        barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        for (uint32_t i = 0; i < batch; ++i)
            regions[i] = {i * native_stride, offset + (written + i) * stride, row_bytes};
        REAL(CmdCopyBuffer)(cmd, scratch.arguments.handle, destination, batch, regions.data());
        written += batch;
    }
    finish_compute(cmd, *c, false, false);
    return true;
}

void VertexStoreEmulator::close_deferred_occlusion(VkCommandBuffer cmd) {
    if (internal_call || !impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || !c->close_occlusion_at_pass_end) return;
    const auto device = c->device;
    const auto [pool, index] = *c->outside_occlusion;
    if (c->active_occlusion_segment) {
        end_occlusion_segment(cmd, *c);
        c->active_occlusion_segment.reset();
    } else {
        REAL(CmdEndQuery)(cmd, pool, index);
    }
    c->outside_occlusion.reset();
    c->relocated_occlusion = c->close_occlusion_at_pass_end = false;
}

struct VertexStoreEmulator::IndirectDraw {
    VkBuffer buffer{}, count_buffer{};
    VkDeviceSize offset = 0, count_offset = 0;
    uint32_t count = 0, index = 0;
    uint64_t sequence = 0;
    IndirectReplayBatch* batch = nullptr;
    ByteCountDraw byte_count{};
};

bool VertexStoreEmulator::draw_indirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset,
                                       uint32_t count, uint32_t stride, bool indexed,
                                       VkBuffer count_buffer, VkDeviceSize count_offset) {
    if (!impl->replay_pipeline_count.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return false;
    auto& d = impl->devices.at(c->device);
    const auto pipeline = d.pipelines.find(c->graphics);
    if (pipeline == d.pipelines.end())
        return false;
    if (!count || c->error != VK_SUCCESS)
        return true;
    const VkDeviceSize command_size = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                               : sizeof(VkDrawIndirectCommand);
    const auto contains = [&](VkBuffer handle, VkDeviceSize start, VkDeviceSize size) {
        const auto it = d.buffers.find(handle);
        return handle && it != d.buffers.end() && start % sizeof(uint32_t) == 0 &&
               start <= it->second.size && size <= it->second.size - start;
    };
    if ((count > 1 && (stride < command_size || stride % sizeof(uint32_t))) ||
        !contains(buffer, offset, uint64_t(count - 1) * stride + command_size) ||
        (count_buffer && !contains(count_buffer, count_offset, sizeof(uint32_t)))) {
        impl->fail(*c, "indirect draw arguments are unavailable or out of range");
        return true;
    }
    const auto sequence = ++c->indirect_sequence;
    const auto batch_size = pipeline->second.evaluation_compute ? 2u : indirect_batch_size;
    const bool batch_draws = count > 1 && pipeline->second.batch_indirect &&
                             !(c->feedback && pipeline->second.feedback_uses_query) &&
                             !(indexed && restart_active(pipeline->second, *c));
    for (uint32_t first = 0; first < count && c->error == VK_SUCCESS;) {
        IndirectReplayBatch batch;
        const auto end = first + std::min(count - first, batch_size);
        for (uint32_t index = first; index < end && c->error == VK_SUCCESS; ++index) {
            const IndirectDraw indirect{buffer, count_buffer, offset + uint64_t(index) * stride,
                                        count_offset, count, index, sequence, batch_draws ? &batch : nullptr};
            record_draw(cmd, 0, 0, 0, 0, 0, indexed, &indirect);
        }
        if (batch.size) {
            // Multi-draw retains its rasterization order. Its records share
            // bindings and have no intervening API synchronization command.
            Internal guard;
            finish_compute(cmd, *c, true, pipeline->second.evaluation_compute != VK_NULL_HANDLE);
            const auto status = resume_rendering(cmd, *c, batch.split);
            if (status != VK_SUCCESS) {
                c->error = status;
                break;
            }
            set_replay_assembly(cmd, *c, pipeline->second, true);
            for (uint32_t i = 0; i < batch.size; ++i) {
                const auto& replay = batch.replays[i];
                replay_indirect(cmd, *c, pipeline->second, replay.set, replay.arguments);
            }
            set_replay_assembly(cmd, *c, pipeline->second, false);
            restore_graphics_sets(cmd, *c);
        }
        first = end;
    }
    return true;
}

bool VertexStoreEmulator::draw_indirect_byte_count(VkCommandBuffer cmd, uint32_t instances, uint32_t first_instance,
                                                   VkBuffer buffer, VkDeviceSize offset,
                                                   uint32_t counter_offset, uint32_t vertex_stride,
                                                   const VkDeviceAddressRangeKHR* counter_address) {
    if (!impl->replay_pipeline_count.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c) return false;
    auto& d = impl->devices.at(c->device);
    if (!d.pipelines.count(c->graphics)) return false;
    if (!instances || c->error != VK_SUCCESS) return true;
    const auto found = d.buffers.find(buffer);
    const bool available = counter_address ?
        d.address_counters && counter_address->address && counter_address->address % sizeof(uint32_t) == 0 &&
            counter_address->size >= sizeof(uint32_t) :
        found != d.buffers.end() && found->second.transfer_source && offset % sizeof(uint32_t) == 0 &&
            offset <= found->second.size && sizeof(uint32_t) <= found->second.size - offset;
    if (!vertex_stride || !available) {
        impl->fail(*c, "indirect byte counter is unavailable or out of range");
        return true;
    }
    const IndirectDraw indirect{buffer, {}, offset, 0, 1, 0, ++c->indirect_sequence, nullptr,
                                {counter_offset, vertex_stride, counter_address ? counter_address->address : 0}};
    return record_draw(cmd, 0, instances, 0, 0, first_instance, false, &indirect);
}

bool VertexStoreEmulator::draw(VkCommandBuffer cmd, uint32_t count, uint32_t instances,
                               uint32_t first, int32_t vertex_offset, uint32_t first_instance,
                               bool indexed) {
    return record_draw(cmd, count, instances, first, vertex_offset, first_instance, indexed, nullptr);
}

bool VertexStoreEmulator::draw_multi(VkCommandBuffer cmd, uint32_t draw_count, const void* draws,
                                    uint32_t instances, uint32_t first_instance, uint32_t stride,
                                    bool indexed, const int32_t* shared_vertex_offset) {
    if (!impl->replay_pipeline_count.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c || !impl->devices.at(c->device).pipelines.count(c->graphics))
        return false;
    if (!draw_count || !instances || c->error != VK_SUCCESS)
        return true;

    const auto* data = static_cast<const uint8_t*>(draws);
    const int32_t default_offset = shared_vertex_offset ? *shared_vertex_offset : 0;
    for (uint32_t index = 0; index < draw_count && c->error == VK_SUCCESS; ++index) {
        const auto* entry = data + size_t(index) * stride;
        if (indexed) {
            VkMultiDrawIndexedInfoEXT draw{};
            const auto size = shared_vertex_offset ? offsetof(VkMultiDrawIndexedInfoEXT, vertexOffset)
                                                   : sizeof(draw);
            std::memcpy(&draw, entry, size);
            record_draw(cmd, draw.indexCount, instances, draw.firstIndex,
                        shared_vertex_offset ? default_offset : draw.vertexOffset,
                        first_instance, true, nullptr, index);
        } else {
            VkMultiDrawInfoEXT draw{};
            std::memcpy(&draw, entry, sizeof(draw));
            record_draw(cmd, draw.vertexCount, instances, draw.firstVertex, 0,
                        first_instance, false, nullptr, index);
        }
    }
    return true;
}

bool VertexStoreEmulator::record_draw(VkCommandBuffer cmd, uint32_t count, uint32_t instances,
                                      uint32_t first, int32_t vertex_offset, uint32_t first_instance,
                                      bool indexed, const IndirectDraw* indirect, uint32_t draw_index) {
    if (!impl->replay_pipeline_count.load(std::memory_order_acquire))
        return false;

    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    auto c = impl->command(cmd);
    if (!c)
        return false;
    const VkDevice device = c->device;
    auto &d = impl->devices.at(device);
    auto pipeline = d.pipelines.find(c->graphics);
    if (pipeline == d.pipelines.end())
        return false;
    if (!indirect && (!count || !instances))
        return true;
    auto &p = pipeline->second;
    auto fail = [&](const char *why) {
        impl->fail(*c, why);
        return true;
    };
    if (c->error != VK_SUCCESS)
        return true;
    if (c->feedback) {
        if (!p.replay_feedback)
            return fail("transform feedback continuation requires a capture-capable replay shader");
        if (indirect || c->conditional || p.stage_compute || p.tess_capture)
            c->feedback->preserve_empty = true;
        if (p.feedback_uses_query && !c->feedback->started && !c->feedback_bindings.empty()) {
            auto& feedback = *c->feedback;
            feedback.primitive_bytes.assign(c->feedback_bindings.size(), 0);
            for (const auto& [slot, bytes] : p.feedback_primitive_bytes) {
                if (slot < c->feedback_bindings.size() && c->feedback_bindings[slot])
                    feedback.primitive_bytes[slot] = bytes;
            }
            feedback.counter_offset = (5 + feedback.primitive_bytes.size()) * sizeof(uint32_t);
            feedback.preserve_empty = true;
        }
    }
    if (p.dynamic_restart && !c->set_restart_enable)
        return fail("dynamic primitive restart state has not been set");
    if (p.dynamic_topology && !c->set_topology)
        return fail("dynamic primitive topology has not been set");
    if (c->outside_occlusion && !c->active_occlusion_segment && (p.tess_capture || p.evaluation_capture))
        return fail("tessellation capture cannot run inside an active occlusion query");
    if (c->active_occlusion_segment && p.evaluation_capture && !p.capture_geometry_compute &&
        !test_segmented_occlusion_enabled())
        return fail("segmented occlusion requires geometry-assisted tessellation evaluation replay");
    if (!c->primary || !c->compute_queue || c->queries ||
        (c->legacy ? !c->legacy_begin.renderPass : (!c->active || !c->rendering.supported)))
        return fail("requires a primary compute-capable command buffer and splittable rendering without blocking queries");
    if (p.capture_order && !p.capture_instance_tag && (instances > 1 || (indirect ? indirect->index : draw_index)))
        return fail("tessellated geometry capture cannot transport the instance or draw index through the native stages");
    const bool evaluation_atlas = p.evaluation_color_compact != VK_NULL_HANDLE;
    const bool geometry_atlas = p.geometry_color_compact != VK_NULL_HANDLE;
    const bool color_atlas = evaluation_atlas || geometry_atlas;
    const bool needs_capture = (p.tess_capture || p.evaluation_capture) && (indirect || p.primitive_layout.count(count));
    if (needs_capture && !tess_capture_framebuffer(*c, d, color_atlas))
        return fail("tessellation capture framebuffer allocation failed");
    if (needs_capture && color_atlas && !c->tess_atlas_pixels.handle &&
        !allocate(device, d, tess_atlas_bytes, c->tess_atlas_pixels)) {
        release_buffer(device, c->tess_atlas_pixels);
        c->tess_atlas_pixels = {};
        return fail("tessellation color texel buffer allocation failed");
    }
    auto* batch = indirect ? indirect->batch : nullptr;
    const auto batch_slot = batch ? batch->size : 0;
    RenderSplit single;
    auto& split = batch ? batch->split : single;
    if (!batch_slot) {
        if (const auto* error = prepare_split(*c, d, split))
            return fail(error);
    }
    if (p.capture_order && !p.capture_geometry_compute) {
        if (indirect && indirect->byte_count.stride && first_instance && !d.indirect_first_instance)
            return fail("native tessellated geometry replay needs indirect firstInstance for this byte-count draw");
        const auto source = indirect ? TessGeometryDrawSource{indirect->buffer, indirect->count_buffer,
            indirect->offset, indirect->count_offset, indirect->index, indirect->count, indirect->byte_count} :
            TessGeometryDrawSource{{}, {}, 0, 0, draw_index, 0};
        if (const auto* error = record_tess_geometry(cmd, *c, d, p, split, count, instances, first, vertex_offset, first_instance,
                                                    indexed, source))
            return fail(error);
        return true;
    }
    uint32_t index_bits = 0;
    if (indexed) {
        switch (c->index_type) {
        case VK_INDEX_TYPE_UINT8: index_bits = 8; break;
        case VK_INDEX_TYPE_UINT16: index_bits = 16; break;
        case VK_INDEX_TYPE_UINT32: index_bits = 32; break;
        default: return fail("unsupported index type");
        }
    }
    const auto& limits = d.properties.limits;
    const bool extra_stage = p.stage_compute != VK_NULL_HANDLE;
    const bool restart = indexed && restart_active(p, *c);
    const bool segmented = restart && extra_stage;
    const bool indexed_replay = restart && !extra_stage;
    const VkDeviceSize index_bytes_per_vertex = indexed_replay ? sizeof(uint32_t) : 0;
    const uint32_t max_replay_index = std::min(limits.maxDrawIndexedIndexValue, UINT32_MAX - 1);
    const bool geometry = p.replay_stage == VK_SHADER_STAGE_GEOMETRY_BIT;
    const bool tess_control = p.replay_stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    const bool evaluation = p.evaluation_compute != VK_NULL_HANDLE;
    const bool composed_geometry = p.capture_geometry_compute != VK_NULL_HANDLE;
    constexpr auto group_size = vkfix::kVertexStoreWorkGroupSize;
    const uint64_t bytes_per_vertex = uint64_t(p.output_words) * sizeof(uint32_t);
    const uint32_t vertex_groups = count ? 1 + (count - 1) / group_size : 0;
    auto primitive_layout = p.primitive_layout;
    if (p.dynamic_topology && geometry) {
        primitive_layout = vkfix::geometry_store_primitive_layout(c->topology);
        if (primitive_layout.width != p.primitive_layout.width)
            return fail("dynamic primitive topology does not match the geometry shader input");
    }
    if (p.dynamic_topology && tess_control && c->topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST)
        return fail("dynamic primitive topology does not assemble tessellation patches");
    const auto primitives = primitive_layout.count(count);
    if (composed_geometry && !indirect && !primitives)
        return true;
    const bool run_stage = primitives || (extra_stage && indirect);
    const bool assemble_restart = segmented && run_stage;
    const bool gpu_replay = indirect || assemble_restart;
    uint32_t record_count = 0, stage_groups = 0;
    uint32_t vertex_dispatch_y = 0, vertex_dispatch_z = 1;
    VkDeviceSize stage_output_size = 0;
    const uint64_t bytes_per_record = uint64_t(p.stage_record_words) * sizeof(uint32_t);
    VkDeviceSize output_size = 0;
    uint32_t replay_prefix_words = 0;
    vkfix::VertexStoreIndirectParameters parameters;
    if (!bytes_per_vertex)
        return fail("vertex replay has no output record");
    const auto bitmap_words = [](uint64_t vertices) { return uint32_t((vertices + 31) / 32); };
    if (indirect) {
        // Allocate once for a run of draws and reuse the arenas between them.
        // The GPU checks the live argument sizes before writing any records.
        constexpr VkDeviceSize scratch_bytes_per_stream = 8 * 1024 * 1024;
        const auto capacity = std::min<VkDeviceSize>(limits.maxStorageBufferRange,
                                                    scratch_bytes_per_stream);
        const auto reserved = segmented ? bitmap_words(capacity / bytes_per_vertex) * sizeof(uint32_t) : 0;
        parameters.vertex_slots = uint32_t((capacity - reserved) / (bytes_per_vertex + index_bytes_per_vertex));
        if (indexed_replay) {
            parameters.vertex_slots = std::min(parameters.vertex_slots, max_replay_index + 1);
            replay_prefix_words = parameters.vertex_slots;
        }
        if (segmented)
            replay_prefix_words = bitmap_words(parameters.vertex_slots);
        parameters.stage_slots = extra_stage ? uint32_t(capacity / bytes_per_record) : 0;
        parameters.max_vertex_groups = limits.maxComputeWorkGroupCount[0];
        parameters.max_vertex_instances = limits.maxComputeWorkGroupCount[1];
        parameters.max_vertex_instance_rows = limits.maxComputeWorkGroupCount[2];
        parameters.max_stage_instances = limits.maxComputeWorkGroupCount[tess_control ? 1 : 2];
        parameters.draw_count = indirect->count;
        parameters.draw_index = indirect->index;
        parameters.byte_count_offset = indirect->byte_count.offset;
        parameters.byte_count_stride = indirect->byte_count.stride;
        output_size = parameters.vertex_slots * bytes_per_vertex + replay_prefix_words * sizeof(uint32_t);
        stage_output_size = parameters.stage_slots * bytes_per_record;
        if (!output_size || (extra_stage && (!stage_output_size ||
            p.stage_invocations > limits.maxComputeWorkGroupCount[1])))
            return fail("indirect replay cannot fit the device's storage or dispatch limits");
    } else {
        vertex_dispatch_y = std::min(instances, limits.maxComputeWorkGroupCount[1]);
        vertex_dispatch_z = (instances - 1) / vertex_dispatch_y + 1;
        const uint64_t vertices = uint64_t(count) * instances;
        replay_prefix_words = indexed_replay ? count : segmented ? bitmap_words(count) : 0;
        const VkDeviceSize prefix_bytes = replay_prefix_words * sizeof(uint32_t);
        if (prefix_bytes > limits.maxStorageBufferRange ||
            vertices > (limits.maxStorageBufferRange - prefix_bytes) / bytes_per_vertex ||
            (indexed_replay && count - 1 > max_replay_index) ||
            vertex_groups > limits.maxComputeWorkGroupCount[0] ||
            vertex_dispatch_z > limits.maxComputeWorkGroupCount[2])
            return fail("draw exceeds compute/replay limits");
        output_size = vertices * bytes_per_vertex + prefix_bytes;
    }
    parameters.primitive_count = primitives;
    parameters.vertex_count = count;
    parameters.instance_count = instances;
    parameters.stage_invocations = p.stage_invocations;
    parameters.replay_vertices_per_record = p.replay_vertices_per_record;
    parameters.primitive_width = primitive_layout.width;
    parameters.primitive_step = primitive_layout.step;
    parameters.input_topology = uint32_t(c->topology);
    parameters.tess_control = tess_control;
    parameters.restart_words = segmented ? replay_prefix_words : 0;
    if (primitives) {
        stage_groups = tess_control ? primitives : 1 + (primitives - 1) / group_size;
        const uint64_t instances_and_invocations = uint64_t(instances) * p.stage_invocations;
        if (stage_groups > limits.maxComputeWorkGroupCount[0] ||
            p.stage_invocations > limits.maxComputeWorkGroupCount[1] ||
            instances > limits.maxComputeWorkGroupCount[tess_control ? 1 : 2] ||
            uint64_t(primitives) > limits.maxStorageBufferRange / bytes_per_record /
                instances_and_invocations)
            return fail("draw exceeds pre-raster replay limits");
        record_count = uint32_t(primitives * instances_and_invocations);
        stage_output_size = bytes_per_record * record_count;
    }
    const bool run_evaluation = evaluation && run_stage;
    const bool feedback_capture = run_evaluation && p.evaluation_count_feedback;
    const bool run_geometry_capture = composed_geometry && run_stage;
    std::vector<VkViewport> resume_viewports;
    std::vector<VkRect2D> resume_scissors;
    const bool viewport_with_count = p.viewport_state == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT;
    const bool scissor_with_count = p.scissor_state == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT;
    if ((run_evaluation || run_geometry_capture) && !p.rasterizer_discard) {
        const auto& vp = c->viewports[viewport_with_count];
        const auto& scissors = c->scissors[scissor_with_count];
        if (p.viewport_state != VK_DYNAMIC_STATE_MAX_ENUM &&
            !copy_bounds(vp, viewport_with_count ? vp.size() : p.viewport_count, resume_viewports))
            return fail("tessellation capture cannot resume the dynamic viewport");
        if (p.scissor_state != VK_DYNAMIC_STATE_MAX_ENUM &&
            !copy_bounds(scissors, scissor_with_count ? scissors.size() : p.scissor_count, resume_scissors))
            return fail("tessellation capture cannot resume the dynamic scissor");
    }
    vkfix::TessEvalCaptureHeader capture_header;
    TessGeometryBudget geometry_budget;
    VkDeviceSize capture_size = 0, evaluation_size = 0;
    if (run_evaluation) {
        const auto storage_range = VkDeviceSize(limits.maxStorageBufferRange);
        constexpr auto header_size = sizeof(vkfix::TessEvalCaptureHeader);
        constexpr auto sample_size = sizeof(vkfix::TessEvalCaptureSample);
        const auto indexed_sample_size = sample_size + (evaluation_atlas ? capture_hash_stride : 0);
        const auto output_stride = VkDeviceSize(p.evaluation_words) * sizeof(uint32_t);
        const auto output_budget = indirect ? std::min<VkDeviceSize>(storage_range, 8 * 1024 * 1024)
                                            : storage_range;
        const auto extra_sample = VkDeviceSize(feedback_capture);
        const auto feedback_slots = feedback_capture ? d.feedback_capture_limit / sample_size : UINT64_MAX;
        if (output_budget <= header_size + extra_sample * sample_size || feedback_slots <= extra_sample)
            return fail("tessellation capture cannot fit the device storage range");
        const auto limit = std::min({(output_budget - header_size) / indexed_sample_size - extra_sample,
            output_budget / output_stride, VkDeviceSize(limits.maxComputeWorkGroupCount[0]) * group_size,
            feedback_slots - extra_sample});
        // The maximum quad grid also bounds the point count of triangular
        // patches and isolines for any spacing mode at this generation limit.
        const VkDeviceSize edge_points = VkDeviceSize(limits.maxTessellationGenerationLevel) + 1;
        if (!indirect && (edge_points > limit / edge_points ||
            record_count > limit / (edge_points * edge_points)))
            return fail("draw exceeds tessellation capture capacity");
        const auto capacity = indirect ? limit : record_count * edge_points * edge_points;
        if (!capacity)
            return fail("tessellation capture has no space for samples");
        capture_header.capacity = uint32_t(capacity);
        capture_header.patch_count = primitives;
        capture_header.instances = instances;
        capture_size = header_size + capacity * indexed_sample_size + extra_sample * sample_size;
        evaluation_size = capacity * output_stride;
    }
    if (run_geometry_capture) {
        if (const auto* error = size_tess_geometry(d, p, primitives, instances, indirect != nullptr, geometry_budget))
            return fail(error);
    }
    for (auto i : p.resource_sets) {
        if (i >= p.original->sets.size())
            return fail("shader descriptor set exceeds layout");
        if (i >= c->graphics_sets.size() || !c->graphics_sets[i].set ||
            !compatible_for_set(*c->graphics_sets[i].layout, *p.original, i))
            return fail("missing or incompatible graphics descriptors");
    }
    std::array<uint32_t, vkfix::kVertexStoreHeaderWords> header{};
    header[0] = count;
    header[1] = instances;
    header[2] = indexed ? uint32_t(vertex_offset) : first;
    header[3] = first_instance;
    header[4] = index_bits;
    header[5] = indexed ? first : 0;
    header[vkfix::kVertexStoreDrawIndex] = draw_index;
    header[vkfix::kVertexStoreReplayPrefixWords] = replay_prefix_words;
    if (indexed_replay || segmented)
        header[vkfix::kVertexStoreRestartIndex] = c->restart_index.value_or(UINT32_MAX >> (32 - index_bits));
    VkPipeline vertex_compute = p.compute;
    std::vector<vkfix::VertexStoreAttribute> dynamic_attributes;
    const auto* attributes = &p.attributes;
    const auto* input_bindings = &p.input_bindings;
    if (p.dynamic_vertex) {
        if (!c->vertex_input_set)
            return fail("dynamic vertex input state has not been set");
        const auto& locations = p.dynamic_vertex->locations;
        for (const auto& attr : c->vertex_attributes) {
            if (!std::binary_search(locations.begin(), locations.end(), attr.location))
                continue;
            if (attr.binding >= vkfix::kVertexStoreBindings)
                return fail("dynamic vertex input needs a binding outside the replay range");
            dynamic_attributes.push_back(attr);
        }
        std::string error;
        const auto* variant = vertex_variant(device, p, d.arithmetic16, dynamic_attributes, error);
        if (!variant)
            return fail(error.c_str());
        vertex_compute = variant->compute;
        input_bindings = &variant->input_bindings;
        attributes = &dynamic_attributes;
    }
    const auto& strides = p.dynamic_stride ? c->dynamic_strides : p.dynamic_vertex ? c->vertex_input_strides : p.strides;
    vkfix::VertexInputSnapshot snapshot(d.properties.limits.maxStorageBufferRange);
    std::array<VkDescriptorBufferInfo, vkfix::kVertexStoreBindings + 1> native_inputs{};
    auto append = [&](VkBuffer buffer, VkDeviceSize offset, VkDeviceSize bound_size, uint32_t binding,
                      uint32_t& destination, uint32_t& length) {
        if (buffer == VK_NULL_HANDLE) {
            destination = length = 0;
            return true;
        }
        const auto found = d.buffers.find(buffer);
        if (found == d.buffers.end() || offset >= found->second.size)
            return false;
        const auto& info = found->second;
        const auto bound = std::min(bound_size, info.size - offset);
        if (!bound) {
            destination = length = 0;
            return true;
        }
        if (info.storage && std::find(input_bindings->begin(), input_bindings->end(), binding) != input_bindings->end()) {
            const auto alignment = std::max<VkDeviceSize>(sizeof(uint32_t),
                limits.minStorageBufferOffsetAlignment);
            const auto descriptor_offset = offset / alignment * alignment;
            const auto prefix = offset - descriptor_offset;
            // The fetch shader reads a complete uint32_t even for an 8- or
            // 16-bit attribute. Use the packed fallback for a partial tail.
            if (prefix <= limits.maxStorageBufferRange &&
                bound <= limits.maxStorageBufferRange - prefix) {
                const auto bytes = std::max<VkDeviceSize>(sizeof(uint32_t), (prefix + bound + 3) & ~VkDeviceSize(3));
                if (bytes <= info.size - descriptor_offset && bytes <= limits.maxStorageBufferRange) {
                    native_inputs[binding] = {buffer, descriptor_offset, bytes};
                    destination = uint32_t(prefix);
                    length = uint32_t(bound);
                    return true;
                }
            }
        }
        if (!snapshot.append(buffer, offset, bound, destination))
            return false;
        length = uint32_t(bound);
        return true;
    };
    std::array<bool, vkfix::kVertexStoreBindings> bindings{};
    for (const auto& attr : *attributes)
        bindings[attr.binding] = true;
    for (uint32_t binding = 0; binding < bindings.size(); ++binding) {
        if (!bindings[binding]) continue;
        if (!append(c->vertices[binding], c->offsets[binding], c->sizes[binding], binding,
                    header[8 + 2 * binding],
                    header[vkfix::kVertexStoreBindingLengths + binding]))
            return fail("vertex buffer is unavailable or too large");
        const auto stride = strides.find(binding);
        if (stride == strides.end())
            return fail("vertex input stride has not been set");
        header[9 + 2 * binding] = stride->second;
    }
    if (indexed) {
        if (!append(c->index, c->index_offset, c->index_size, vkfix::kVertexStoreBindings,
                    header[6], header[7]))
            return fail("index buffer is unavailable or too large");
    }
    std::vector<VkDescriptorBufferInfo> input_sources;
    input_sources.reserve(input_bindings->size());
    for (auto binding : *input_bindings)
        input_sources.push_back(native_inputs[binding]);
    const auto input_size = snapshot.size;
    if (input_size > d.properties.limits.maxStorageBufferRange)
        return fail("input buffers exceed storage buffer range");
    Internal guard;
    using Parameters = vkfix::VertexStoreIndirectParameters;
    VkDeviceSize control_size = sizeof(Parameters);
    if (assemble_restart) {
        const uint64_t max_vertices = indirect ? parameters.vertex_slots : count;
        const auto segments = (max_vertices + 1) / (primitive_layout.width + 1);
        control_size += segments * sizeof(vkfix::VertexStoreSegment);
        if (control_size > limits.maxStorageBufferRange)
            return fail("primitive assembly segments exceed the device storage range");
    }
    const auto stage_header_size = p.primitive_restart || p.dynamic_topology ? sizeof(Parameters) : 4 * sizeof(uint32_t);
    const auto reusable = indirect ? std::find_if(c->resources.begin(), c->resources.end(),
        [&](const DrawResources& scratch) {
            return scratch.indirect.handle && scratch.batch_slot == batch_slot &&
                   scratch.indexed_replay == indexed_replay && scratch.segmented == segmented &&
                   scratch.indirect.size >= control_size &&
                   scratch.legacy_resume == split.legacy_resume.renderPass &&
                   scratch.private_layout == p.private_layout &&
                   scratch.vertex->input.size >= input_size && scratch.vertex->output.size >= output_size &&
                   (!batch || !batch->shared_vertex || scratch.vertex == batch->shared_vertex) &&
                   (scratch.stage_output.handle != VK_NULL_HANDLE) == run_stage &&
                   scratch.stage_output.size >= stage_output_size &&
                   scratch.tess_samples.size >= capture_size && scratch.tess_output.size >= evaluation_size &&
                   scratch.geometry_samples.size >= geometry_budget.input_size && scratch.geometry_output.size >= geometry_budget.output_size;
        }) : c->resources.end();
    DrawResources allocated;
    auto& resources = reusable == c->resources.end() ? allocated : *reusable;
    const uint32_t prepare_set = run_stage ? 2u : 1u;
    const uint32_t assembly_set = prepare_set + uint32_t(indirect != nullptr);
    const bool address_counter = indirect && indirect->byte_count.address;
    if (indirect && !prepare_parameter_pipeline(device, d, false, address_counter))
        return fail("indirect argument pipeline creation failed");
    if (reusable == c->resources.end()) {
        resources.legacy_resume = split.legacy_resume.renderPass;
        resources.batch_slot = batch_slot;
        resources.indexed_replay = indexed_replay;
        resources.segmented = segmented;
        resources.private_layout = p.private_layout;
        const auto cleanup = [&](const char* reason) {
            release(device, resources);
            return fail(reason);
        };
        if (assemble_restart && !prepare_parameter_pipeline(device, d, true))
            return cleanup("primitive assembly pipeline creation failed");
        constexpr VkMemoryPropertyFlags coherent_host =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (batch && batch->shared_vertex) {
            resources.vertex = batch->shared_vertex;
        } else {
            resources.vertex = std::make_shared<VertexScratch>(device);
            if (!allocate(device, d, input_size, resources.vertex->input) ||
                !allocate(device, d, output_size, resources.vertex->output,
                          indexed_replay ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT : 0u))
                return cleanup("vertex scratch buffer allocation failed");
        }
        const auto& vertex = *resources.vertex;
        if ((gpu_replay && !allocate(device, d, control_size, resources.indirect,
                                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                    ((evaluation || composed_geometry || p.feedback_uses_query) ?
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0u), coherent_host)) ||
            (run_stage && ((!gpu_replay && !allocate(device, d, stage_header_size,
                                                       resources.stage_input)) ||
                              !allocate(device, d, stage_output_size, resources.stage_output))) ||
            (run_evaluation && (!allocate(device, d, capture_size, resources.tess_samples,
                                         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                            (feedback_capture ? VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT : 0u), coherent_host) ||
                                !allocate(device, d, evaluation_size, resources.tess_output))) ||
            (run_geometry_capture && (!allocate(device, d, geometry_budget.input_size, resources.geometry_samples,
                                        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                            (p.feedback_uses_query ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0u) |
                                            (d.feedback_capture_limit ? VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT : 0u),
                                        indirect ? coherent_host : 0u) ||
                                      !allocate(device, d, geometry_budget.output_size, resources.geometry_output))))
            return cleanup("scratch buffer allocation failed");
        const uint32_t base_bindings = evaluation && composed_geometry ? 7u :
            (evaluation || composed_geometry) ? 5u : extra_stage ? 3u : 2u;
        const uint32_t private_bindings = base_bindings + uint32_t(color_atlas);
        const uint32_t stage_bindings = private_bindings +
            (p.dynamic_vertex ? p.dynamic_vertex->direct_slots : uint32_t(p.input_bindings.size()));
        const uint32_t parameter_sets = uint32_t(indirect != nullptr) + uint32_t(assemble_restart);
        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            stage_bindings * (run_stage ? 2u : 1u) + 2 * parameter_sets};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1 + uint32_t(run_stage) + parameter_sets;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &pool_size;
        if (REAL(CreateDescriptorPool)(device, &pi, nullptr, &resources.pool) != VK_SUCCESS)
            return cleanup("descriptor pool allocation failed");
        const VkDescriptorSetLayout layouts[]{p.private_layout,
            run_stage ? p.private_layout : d.indirect_set, d.indirect_set, d.indirect_set};
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = resources.pool;
        ai.descriptorSetCount = pi.maxSets;
        ai.pSetLayouts = layouts;
        if (REAL(AllocateDescriptorSets)(device, &ai, resources.sets) != VK_SUCCESS)
            return cleanup("descriptor allocation failed");
        const auto write = [&](uint32_t set, std::initializer_list<const Buffer*> buffers, bool atlas = false) {
            VkDescriptorBufferInfo infos[8]{};
            VkWriteDescriptorSet writes[8]{};
            uint32_t binding = 0;
            const auto add = [&](const Buffer* buffer) {
                infos[binding] = {buffer->handle, 0, buffer->size};
                auto& entry = writes[binding];
                entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                entry.dstSet = resources.sets[set];
                entry.dstBinding = binding;
                entry.descriptorCount = 1;
                entry.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                entry.pBufferInfo = &infos[binding++];
            };
            for (auto buffer : buffers) add(buffer);
            if (atlas) add(&c->tess_atlas_pixels);
            REAL(UpdateDescriptorSets)(device, binding, writes, 0, nullptr);
        };
        if (input_sources.empty())
            write(0, {&vertex.output, &vertex.input});
        if (run_stage) {
            const auto* params = gpu_replay ? &resources.indirect : &resources.stage_input;
            if (run_evaluation && run_geometry_capture)
                write(1, {&resources.stage_output, params, &vertex.output, &resources.tess_output,
                          &resources.tess_samples, &resources.geometry_output, &resources.geometry_samples}, color_atlas);
            else if (run_evaluation)
                write(1, {&resources.stage_output, params, &vertex.output, &resources.tess_output,
                          &resources.tess_samples}, evaluation_atlas);
            else if (run_geometry_capture)
                write(1, {&resources.stage_output, params, &vertex.output, &resources.geometry_output,
                          &resources.geometry_samples}, geometry_atlas);
            else
                write(1, {&resources.stage_output, params, &vertex.output});
        }
        if (indirect)
            write(prepare_set, {&resources.indirect, &vertex.input});
        if (assemble_restart)
            write(assembly_set, {&resources.indirect, &vertex.output});
    }
    const auto vertex_set = vertex_input_set(device, p, resources, input_sources);
    if (!vertex_set) {
        if (reusable == c->resources.end())
            release(device, resources);
        return fail("vertex input descriptor allocation failed");
    }
    if (batch && run_stage && !batch->shared_vertex)
        batch->shared_vertex = resources.vertex;
    auto& vertex = *resources.vertex;
    // Each record has independent arguments. The bound index and vertex data
    // can share a snapshot for the duration of the application's multi-draw.
    const bool copy_snapshot = !indirect || vertex.snapshot_sequence != indirect->sequence;
    if (!batch_slot) {
        suspend_rendering(cmd, *c, split, run_evaluation || run_geometry_capture);
        ++d.render_splits;
    }
    barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    REAL(CmdUpdateBuffer)(cmd, vertex.input.handle, 0, sizeof(header), header.data());
    if (segmented)
        REAL(CmdFillBuffer)(cmd, vertex.output.handle, 0, replay_prefix_words * sizeof(uint32_t), 0);
    if (primitives && !gpu_replay)
        REAL(CmdUpdateBuffer)(cmd, resources.stage_input.handle, 0, stage_header_size, &parameters);
    if (assemble_restart && !indirect)
        REAL(CmdUpdateBuffer)(cmd, resources.indirect.handle, 0, sizeof(parameters), &parameters);
    if (run_evaluation)
        REAL(CmdUpdateBuffer)(cmd, resources.tess_samples.handle, 0, sizeof(capture_header), &capture_header);
    if (run_evaluation && evaluation_atlas) {
        const auto table_bytes = capture_hash_stride * capture_header.capacity;
        REAL(CmdFillBuffer)(cmd, resources.tess_samples.handle, capture_size - table_bytes, table_bytes, 0);
    }
    if (feedback_capture)
        REAL(CmdFillBuffer)(cmd, resources.tess_samples.handle, sizeof(capture_header),
            capture_size - sizeof(capture_header), UINT32_MAX);
    if (copy_snapshot) {
        for (uint32_t i = 0; i < snapshot.copy_count; ++i) {
            const auto& copy = snapshot.copies[i];
            VkBufferCopy region{copy.offset, copy.destination, copy.size};
            REAL(CmdCopyBuffer)(cmd, copy.source, vertex.input.handle, 1, &region);
            d.stats->copied_input_bytes += copy.size;
        }
        if (indirect)
            vertex.snapshot_sequence = indirect->sequence;
    }
    if (indirect) {
        const VkDeviceSize params_offset = indirect->count_buffer ? offsetof(Parameters, draw_index)
                                                                 : offsetof(Parameters, draw_count);
        REAL(CmdUpdateBuffer)(cmd, resources.indirect.handle, params_offset,
                              sizeof(parameters) - params_offset,
                              reinterpret_cast<const uint8_t*>(&parameters) + params_offset);
        write_indirect_draw(device, cmd, indirect->buffer, indirect->offset, resources.indirect.handle,
                           offsetof(Parameters, draw), indexed, indirect->byte_count, instances, first_instance);
        if (indirect->count_buffer) {
            const VkBufferCopy draw_count{indirect->count_offset, offsetof(Parameters, draw_count),
                                          sizeof(uint32_t)};
            REAL(CmdCopyBuffer)(cmd, indirect->count_buffer, resources.indirect.handle, 1, &draw_count);
        }
    }
    barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (indirect) {
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              address_counter ? d.indirect_address_pipeline : d.indirect_pipeline);
        REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.indirect_layout, 0, 1,
                                   &resources.sets[prepare_set], 0, nullptr);
        REAL(CmdDispatch)(cmd, 1, 1, 1);
        barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
    }
    const auto bind_application_sets = [&] {
        for (auto index : p.resource_sets) {
            const auto& b = c->graphics_sets.at(index);
            REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout,
                index, 1, &b.set, uint32_t(b.offsets.size()), b.offsets.data());
        }
    };
    REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vertex_compute);
    bind_application_sets();
    const auto bind_stage = [&](VkDescriptorSet set, const VkPushConstantRange& range,
                                const std::vector<uint8_t>& push_values) {
        REAL(CmdBindDescriptorSets)
        (cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout, p.private_set, 1, &set, 0, nullptr);
        if (!range.size)
            return;
        std::vector<uint8_t> bytes(range.size);
        if (push_values.size() >= range.offset + range.size)
            memcpy(bytes.data(), push_values.data() + range.offset, range.size);
        REAL(CmdPushConstants)
        (cmd, p.compute_layout, VK_SHADER_STAGE_COMPUTE_BIT, range.offset, range.size, bytes.data());
    };
    bind_stage(vertex_set, p.vertex_push, c->vertex_push);
    if (indirect)
        REAL(CmdDispatchIndirect)(cmd, resources.indirect.handle, offsetof(Parameters, vertex_dispatch));
    else
        REAL(CmdDispatch)(cmd, vertex_groups, vertex_dispatch_y, vertex_dispatch_z);
    if (assemble_restart) {
        barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.assembly_pipeline);
        REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.indirect_layout, 0, 1,
                                   &resources.sets[assembly_set], 0, nullptr);
        REAL(CmdDispatch)(cmd, 1, 1, 1);
    }
    if (run_stage) {
        barrier(device, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (assemble_restart ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0u),
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                    (assemble_restart ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u));
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.stage_compute);
        if (assemble_restart)
            bind_application_sets();
        bind_stage(resources.sets[1], p.stage_push, tess_control ? c->control_push : c->geometry_push);
        if (gpu_replay)
            REAL(CmdDispatchIndirect)(cmd, resources.indirect.handle, offsetof(Parameters, stage_dispatch));
        else
            REAL(CmdDispatch)(cmd, stage_groups, tess_control ? instances : p.stage_invocations,
                              tess_control ? 1 : instances);
    }
    if (run_evaluation) {
        using Capture = vkfix::TessEvalCaptureHeader;
        if (gpu_replay) {
            barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            const VkBufferCopy counts[]{
                {offsetof(Parameters, primitive_count), offsetof(Capture, patch_count), sizeof(uint32_t)},
                {offsetof(Parameters, instance_count), offsetof(Capture, instances), sizeof(uint32_t)},
            };
            REAL(CmdCopyBuffer)(cmd, resources.indirect.handle, resources.tess_samples.handle,
                                uint32_t(std::size(counts)), counts);
        }
        barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                (evaluation_atlas ? VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT : 0u) |
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | (feedback_capture ? VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT : 0u),
                VK_ACCESS_MEMORY_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                    (feedback_capture ? VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT : 0u));
        if (feedback_capture) {
            const VkDeviceSize offset = sizeof(Capture);
            const auto size = capture_size - offset;
            d.bind_feedback(cmd, 0, 1, &resources.tess_samples.handle, &offset, &size);
        }
        const VkClearValue clear{};
        VkRenderPassBeginInfo capture{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        capture.renderPass = evaluation_atlas ? d.tess_atlas_pass : d.tess_capture_pass;
        capture.framebuffer = evaluation_atlas ? c->tess_atlas.framebuffer :
            d.tess_capture_color ? c->tess_target.framebuffer : d.tess_capture_framebuffer;
        capture.renderArea.extent = evaluation_atlas ? tess_atlas_extent : VkExtent2D{1, 1};
        capture.clearValueCount = evaluation_atlas ? 1 : 0;
        capture.pClearValues = evaluation_atlas ? &clear : nullptr;
        const auto draw_capture = [&] {
            REAL(CmdBeginRenderPass)(cmd, &capture, VK_SUBPASS_CONTENTS_INLINE);
            REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.evaluation_capture);
            REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.graphics_layout,
                                        p.private_set, 1, &resources.sets[1], 0, nullptr);
            if (feedback_capture) d.begin_feedback(cmd, 0, 0, nullptr, nullptr);
            if (gpu_replay)
                REAL(CmdDrawIndirect)(cmd, resources.indirect.handle, offsetof(Parameters, replay),
                                      1, sizeof(VkDrawIndirectCommand));
            else
                REAL(CmdDraw)(cmd, count, instances, 0, 0);
            if (feedback_capture) d.end_feedback(cmd, 0, 0, nullptr, nullptr);
            REAL(CmdEndRenderPass)(cmd);
        };
        if (evaluation_atlas) {
            constexpr auto tiles = tess_atlas_extent.width * tess_atlas_extent.height;
            constexpr auto groups = tiles / vkfix::kVertexStoreWorkGroupSize;
            const auto passes = tess_atlas_pass_budget(d, capture_header.capacity, tiles);
            collect_tess_color_atlas(cmd, *c, p, resources.sets[1], tess_atlas_extent, groups,
                p.evaluation_color_compact, p.evaluation_color_verify,
                VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT, draw_capture, passes);
        } else {
            draw_capture();
        }
        if (feedback_capture) {
            c->feedback_zero.restore(cmd, d.bind_feedback);
            barrier(device, cmd, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT,
                    VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT, VK_ACCESS_SHADER_READ_BIT);
            REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.evaluation_count_feedback);
            bind_stage(resources.sets[1], {}, {});
            REAL(CmdDispatch)(cmd, 1, 1, 1);
        }
        barrier(device, cmd, (feedback_capture || evaluation_atlas) ?
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.evaluation_compute);
        bind_stage(resources.sets[1], p.evaluation_push, c->evaluation_push);
        REAL(CmdDispatchIndirect)(cmd, resources.tess_samples.handle, offsetof(Capture, dispatch));
        if (!run_geometry_capture) {
            REAL(CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, c->graphics);
            restore_capture_bounds(cmd, *c, p, resume_viewports, resume_scissors);
        }
    }
    if (run_geometry_capture) {
        const bool fresh = reusable == c->resources.end();
        if (!fresh)
            barrier(device, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const auto source = gpu_replay ? TessGeometryDrawSource{resources.indirect.handle, {},
            offsetof(Parameters, replay), 0, 0, 1} : TessGeometryDrawSource{};
        const VkDrawIndexedIndirectCommand draw{count, instances, 0, 0, 0};
        capture_tess_geometry(cmd, *c, d, p, split, resources.geometry_samples.handle, resources.sets[1], geometry_budget,
                              source, draw, false, fresh, resume_viewports, resume_scissors, resources.tess_samples.handle);
        if (fresh) c->resources.push_back(std::move(allocated));
        return true;
    }
    const auto replay_set = extra_stage ? resources.sets[1] : vertex_set;
    if (batch) {
        batch->replays[batch->size++] = {replay_set, resources.indirect.handle};
    } else {
        finish_compute(cmd, *c, gpu_replay, run_evaluation, indexed_replay);
        const auto resume_status = resume_rendering(cmd, *c, split);
        if (resume_status != VK_SUCCESS)
            c->error = resume_status;
        else {
            // The replacement pipeline assembles points, triangles or patches from complete records.
            set_replay_assembly(cmd, *c, p, true);
            if (indexed_replay)
                REAL(CmdBindIndexBuffer)(cmd, vertex.output.handle, 0, VK_INDEX_TYPE_UINT32);
            if (gpu_replay) {
                replay_indirect(cmd, *c, p, replay_set, resources.indirect.handle, indexed_replay);
                note_feedback_draw(*c, resources.indirect.handle, offsetof(Parameters, replay));
            }
            else if (!extra_stage || record_count) {
                REAL(CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.graphics_layout,
                    p.private_set, 1, &replay_set, 0, nullptr);
                if (indexed_replay)
                    REAL(CmdDrawIndexed)(cmd, count, instances, 0, 0, 0);
                else
                    REAL(CmdDraw)(cmd, geometry ? record_count * p.replay_vertices_per_record : count,
                                  geometry ? 1 : instances, 0, 0);
                note_feedback_draw(*c);
            }
            if (indexed_replay) {
                if (c->sized_index_command)
                    fn<PFN_vkCmdBindIndexBuffer2>(device, c->sized_index_command)(cmd, c->index,
                        c->index_offset, c->index_size, c->index_type);
                else
                    REAL(CmdBindIndexBuffer)(cmd, c->index, c->index_offset, c->index_type);
                if (c->restart_index)
                    REAL(CmdSetPrimitiveRestartIndexEXT)(cmd, *c->restart_index);
            }
            set_replay_assembly(cmd, *c, p, false);
            restore_graphics_sets(cmd, *c);
        }
    }
    if (reusable == c->resources.end())
        c->resources.push_back(std::move(allocated));
    ++d.stats->total_draws;
    return true;
}

void VertexStoreEmulator::unsupported(VkCommandBuffer cmd, const char *reason) {
    if (!impl->active.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::recursive_mutex> lock(impl->mutex);
    if (auto c = impl->command(cmd))
        impl->fail(*c, reason);
}
extern "C" VK_LAYER_EXPORT VkBool32
vulkanfixGetVertexStoreMemoryStats(VkDevice device, VertexStoreEmulator::MemoryStats *out) {
    if (!out)
        return VK_FALSE;
    auto &emulator = VertexStoreEmulator::get();
    *out = emulator.memory_stats(device);
    return emulator.enabled(device) ? VK_TRUE : VK_FALSE;
}
