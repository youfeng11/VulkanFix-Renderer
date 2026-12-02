#pragma once
#include "core/vk_common.h"
#include <string>
#include <tuple>
#include <vector>

namespace vkfix {
// The private input buffer begins with eight draw parameters followed by
// {byteOffset, stride} pairs, then each binding's remaining byte length.
// Parameter 7 holds the index binding's remaining byte length. The draw
// index follows the binding lengths. The replay prefix and restart value
// follow it, then any copied vertex and index data.
constexpr uint32_t kVertexStoreBindings = 16;
constexpr uint32_t kVertexStoreBindingLengths = 8 + 2 * kVertexStoreBindings;
constexpr uint32_t kVertexStoreDrawIndex = kVertexStoreBindingLengths + kVertexStoreBindings;
constexpr uint32_t kVertexStoreReplayPrefixWords = kVertexStoreDrawIndex + 1;
constexpr uint32_t kVertexStoreRestartIndex = kVertexStoreReplayPrefixWords + 1;
constexpr uint32_t kVertexStoreHeaderWords = kVertexStoreRestartIndex + 1;
constexpr uint32_t kVertexStoreWorkGroupSize = 64;
struct VertexStoreAttribute {
    uint32_t location, binding, offset;
    VkFormat format;
    VkVertexInputRate rate;
    uint32_t divisor = 1;
    bool operator<(const VertexStoreAttribute& other) const {
        return std::tie(location, binding, offset, format, rate, divisor) <
            std::tie(other.location, other.binding, other.offset, other.format, other.rate, other.divisor);
    }
};
// One 32-bit lane in the packed pre-raster interface. The shader's SPIR-V
// IDs and declaration order do not affect compatibility between stages.
struct VertexStoreInterfaceWord {
    uint32_t location = UINT32_MAX;
    uint32_t builtin = UINT32_MAX;
    uint32_t component = 0;
    uint32_t scalar_type = 0;
    bool operator==(const VertexStoreInterfaceWord& other) const {
        return location == other.location && builtin == other.builtin &&
            component == other.component && scalar_type == other.scalar_type;
    }
};
struct VertexStoreProgram {
    std::vector<uint32_t> compute;
    std::vector<uint32_t> replay;
    uint32_t output_words = 0;
    std::vector<uint32_t> resource_sets;
    std::vector<uint32_t> input_locations;
    std::vector<VertexStoreInterfaceWord> output_interface;
    std::string error;
    bool segmented = false, transform_feedback = false;
};
enum class VertexStoreRestart { Disabled, IndexReplay, ComputeAssembly };
enum class VertexStoreLowering { ComputeAndReplay, ReplayOnly, DynamicCompute };
struct VertexStore16BitArithmetic {
    bool float16 = false;
    bool int16 = false;
};
// Lowers the complete vertex invocation, including image/SSBO side effects and
// atomic return values, to compute. The replay shader only reads saved outputs.
// Unsupported interfaces are rejected before either program reaches a driver.
bool lower_vertex_stores(const std::vector<uint32_t> &source, const char *entry,
                         uint32_t private_set, const std::vector<VertexStoreAttribute> &attributes,
                         VertexStoreProgram &result, uint32_t first_input_binding = 0,
                         const std::vector<uint32_t>& input_bindings = {},
                         VertexStoreRestart restart = VertexStoreRestart::Disabled,
                         VertexStoreLowering parts = VertexStoreLowering::ComputeAndReplay,
                         VertexStore16BitArithmetic arithmetic = {});
bool vertex_has_storage_effects(const std::vector<uint32_t> &source);
// Selects one entry and flattens decoration groups. Empty output means the original module can be used.
bool prepare_vertex_store_shader(const std::vector<uint32_t>& source, VkShaderStageFlagBits stage, const char* entry,
                                 std::vector<uint32_t>& prepared, std::string& error);

struct GeometryStoreProgram {
    std::vector<uint32_t> compute;
    std::vector<uint32_t> replay_vertex;
    std::vector<uint32_t> replay_geometry;
    std::vector<uint32_t> capture_geometry, capture_fragment, capture_order, capture_prepare;
    std::vector<uint32_t> compact_color, verify_color;
    uint32_t input_vertices = 0;
    uint32_t invocation_count = 1;
    uint32_t max_output_vertices = 0;
    uint32_t replay_vertices_per_record = 1;
    uint32_t input_words = 0;
    std::vector<VertexStoreInterfaceWord> input_interface;
    uint32_t captured_stride = 0;
    VkExtent2D color_extent{};
    uint32_t output_words = 0;
    VkPrimitiveTopology output_topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    VkPrimitiveTopology replay_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    std::vector<uint32_t> resource_sets;
    std::string error;
    bool transform_feedback = false;
    std::vector<uint32_t> output_streams;
    std::vector<std::pair<uint32_t, uint32_t>> feedback_primitive_bytes;
};
struct GeometryStoreVertexStream {
    const VertexStoreProgram& vertex;
    VkPrimitiveTopology topology;
    bool dynamic_topology = false;
};
bool geometry_declares_streams(const std::vector<uint32_t>& source);
struct GeometryStoreBufferBindings {
    uint32_t output = 0, input = 1;
    bool transform_feedback = false;
    // Color capture uses consecutive texels for the packets of each primitive.
    // A tile occupies captured_stride / 16 texels in the render target.
    // The tile retains the last primitive. Supply a coordinate key location
    // and a texel buffer binding to generate the recovery passes.
    VkExtent2D color_tiles{};
    uint32_t color_coordinate_location = UINT32_MAX;
    uint32_t color_texel_binding = UINT32_MAX;
    uint32_t color_row_pixels = 0;
    bool color_hash_table = false;
};
constexpr uint32_t capture_hash_slots_per_record = 2;
enum class GeometryStoreInput { PackedPrimitives, TessellatedPrimitives };
enum GeometryStoreCaptureFlags : uint32_t {
    GeometryCaptureIndexed = 1, GeometryCaptureCounted = 2, GeometryCaptureInstances = 4,
};
struct GeometryStoreCaptureHeader {
    uint32_t primitive_count = 0, first_primitive = 0, capacity = 0, bucket_count = 0;
    uint32_t patch_count = 0, first_instance = 0;
    VkDispatchIndirectCommand dispatch{};
    VkDrawIndirectCommand draw{};
    uint32_t draw_index = 0, max_draws = 0, patch_vertices = 0, bucket_limit = 0, flags = 0;
    uint32_t byte_count_offset = 0, byte_count_stride = 0;
    // The first four words also hold the original non-indexed arguments.
    VkDrawIndexedIndirectCommand native_draw{};
    uint32_t native_count = 0, overflow = 0;
    uint32_t color_previous_count = 0;
};
struct GeometryStoreCaptureRecord {
    uint32_t patch, bucket, ordinal;
};
struct TessGeometryCaptureStage {
    const std::vector<uint32_t>& code;
    const char* entry;
};
struct TessGeometryCaptureInputs {
    std::vector<uint32_t> vertex, control, evaluation;
    uint32_t geometry_instance_location = UINT32_MAX;
    std::string error;
};
bool build_tess_geometry_capture_inputs(const TessGeometryCaptureStage& vertex,
                                        const TessGeometryCaptureStage& control,
                                        const TessGeometryCaptureStage& evaluation,
                                        const TessGeometryCaptureStage& geometry,
                                        uint32_t patch_vertices, uint32_t private_set, const VkPhysicalDeviceLimits& limits,
                                        TessGeometryCaptureInputs& result);
bool find_tess_geometry_capture_location(const TessGeometryCaptureStage& evaluation,
                                         const TessGeometryCaptureStage& geometry, const VkPhysicalDeviceLimits& limits,
                                         uint32_t& location, std::string& error);
// Adds an unsigned vec3 carrying the coordinate bits at a free TES output location.
bool build_tess_geometry_color_coordinates(const TessGeometryCaptureStage& control, const TessGeometryCaptureStage& evaluation,
    const TessGeometryCaptureStage& geometry, const VkPhysicalDeviceLimits& limits,
    std::vector<uint32_t>& code, uint32_t& location, std::string& error);
bool build_tessellation_passthrough_geometry(const TessGeometryCaptureStage& control,
    const TessGeometryCaptureStage& evaluation, const TessGeometryCaptureStage* fragment,
    const VkPhysicalDeviceLimits& limits, std::vector<uint32_t>& code,
    std::vector<uint32_t>& fragment_replay, bool& point_mode, std::string& error);

// Compute bindings in private_set: 1 reads {primitiveCount, firstPrimitiveId}
// then input_words scalars per primitive, in SPIR-V interface declaration
// order. With a linked vertex stream, binding 1 instead reads
// {primitiveCount, firstPrimitiveId, verticesPerInstance, instanceCount},
// and binding 2 reads the packed vertex outputs. Binding 0 writes one
// record per (instance, primitive, invocation). A record
// begins with the emitted vertex count, then max_output_vertices slots, each
// containing {startsNewPrimitive, output_words scalars}. Native graphics
// replay draws one point per record, in record order, with a single draw
// instance. The generated geometry stage reads binding 0 and emits the
// saved strips without running the effects or atomics a second time.
// TessellatedPrimitives captures each native input primitive as one fragment.
// Binding 1 contains the header, one initially zero counter per patch bucket,
// then captured_stride bytes per record (record prefix, inputs, padding).
// Dispatch capture_order once after capture to publish indirect commands and
// replace the counters with exclusive offsets. Geometry compute writes replay
// records in bucket order. Transform feedback appends in primitive order and
// places the records immediately after the header, without bucket counters.
bool lower_geometry_stores(const std::vector<uint32_t>& source, const char* entry,
                           uint32_t private_set, GeometryStoreProgram& result,
                           const GeometryStoreVertexStream* vertices = nullptr,
                           bool allow_vertex_replay = false,
                           VertexStore16BitArithmetic arithmetic = {},
                           GeometryStoreInput input = GeometryStoreInput::PackedPrimitives,
                           bool capture_point_size = false,
                           uint32_t capture_instance_location = UINT32_MAX,
                           GeometryStoreBufferBindings bindings = {},
                           bool filter_incomplete_tessellation = false, bool allow_point_replay = false);
struct GeometryStorePrimitiveLayout {
    uint32_t width = 0, step = 0;
    uint32_t count(uint32_t vertices) const {
        return width && vertices >= width ? 1 + (vertices - width) / step : 0;
    }
};
GeometryStorePrimitiveLayout geometry_store_primitive_layout(VkPrimitiveTopology topology);

struct TessControlStoreProgram {
    std::vector<uint32_t> compute;
    std::vector<uint32_t> replay_vertex;
    std::vector<uint32_t> replay_control;
    uint32_t output_vertices = 0;
    uint32_t patch_words = 0;
    std::vector<uint32_t> resource_sets;
    std::vector<VertexStoreInterfaceWord> patch_interface, vertex_interface;
    std::string error;
};

// Each workgroup runs one input patch. Binding 2 is the packed vertex stream,
// binding 1 is {patchCount, firstPatchId, verticesPerInstance, instanceCount},
// and binding 0 receives patch_words scalars per (instance, patch).
// The replay shaders deliver these scalars to the native tessellator.
bool lower_tess_control_stores(const std::vector<uint32_t>& source, const char* entry,
                               uint32_t private_set, uint32_t input_vertices,
                               const VertexStoreProgram& vertices, TessControlStoreProgram& result,
                               uint32_t evaluation_output_vertices = 0,
                               uint32_t instance_location = UINT32_MAX,
                               VertexStore16BitArithmetic arithmetic = {});
uint32_t tessellation_output_vertices(const std::vector<uint32_t>& source, const char* entry);

struct TessEvalCaptureHeader {
    uint32_t count = 0, capacity = 0, patch_count = 0, instances = 0, first_patch = 0;
    VkDispatchIndirectCommand dispatch{0, 1, 1};
};
struct TessEvalCaptureSample {
    uint32_t patch = 0, instance = 0;
    float coordinate[3]{};
};
struct TessEvalStoreProgram {
    std::vector<uint32_t> capture, capture_fragment, compute, replay;
    std::vector<uint32_t> count_feedback;
    std::vector<uint32_t> compact_color, verify_color;
    uint32_t output_words = 0;
    std::vector<uint32_t> resource_sets;
    std::vector<VertexStoreInterfaceWord> output_interface;
    std::string error;
    bool transform_feedback = false;
    std::vector<std::pair<uint32_t, uint32_t>> feedback_primitive_bytes;
};

// Capture rasterizes one point per native tessellator vertex. Binding 1 contains
// the counter/header and those records. The compute shader reads patch
// inputs from binding 2, runs TES once per sample, and writes binding 0.
// The graphics replay matches the native patch, instance and coordinates.
bool lower_tess_evaluation_stores(const std::vector<uint32_t>& source, const char* entry,
                                   uint32_t private_set, uint32_t instance_location,
                                   const TessControlStoreProgram& control, TessEvalStoreProgram& result,
                                   uint32_t output_binding = 0, uint32_t patch_binding = 2,
                                   bool point_size = false,
                                   VertexStore16BitArithmetic arithmetic = {},
                                   uint32_t replay_instance_location = UINT32_MAX,
                                   bool transform_feedback = false, VkExtent2D color_atlas = {},
                                   uint32_t atlas_binding = UINT32_MAX, bool color_hash_table = false);

// Binding 0 holds these parameters. The first four words share the input format
// of the geometry kernel. The GPU fills the dispatches and replay draw from
// the application's raw argument words and the current scratch capacity.
// Binding 1 holds the ordinary vertex input header and raw vertex/index data.
struct VertexStoreIndirectParameters {
    uint32_t primitive_count = 0, first_primitive = 0, vertex_count = 0, instance_count = 0;
    VkDispatchIndirectCommand vertex_dispatch{}, stage_dispatch{};
    // The first four words are also a VkDrawIndirectCommand when replay is non-indexed.
    VkDrawIndexedIndirectCommand replay{};
    uint32_t overflow = 0;
    uint32_t draw[5]{};
    uint32_t draw_count = 0, draw_index = 0;
    uint32_t vertex_slots = 0, stage_slots = 0;
    uint32_t max_vertex_groups = 0, max_vertex_instances = 0, max_stage_instances = 0;
    uint32_t primitive_width = 0, primitive_step = 0, stage_invocations = 0, tess_control = 0;
    uint32_t replay_vertices_per_record = 1;
    uint32_t restart_words = 0, segment_count = 0;
    uint32_t input_topology = 0;
    uint32_t byte_count_offset = 0, byte_count_stride = 0;
    uint32_t max_vertex_instance_rows = 1;
};
struct VertexStoreSegment {
    uint32_t first_vertex, first_primitive, end_primitive;
};
bool build_tess_geometry_address_prepare(uint32_t set, uint32_t binding, std::vector<uint32_t>& code, std::string& error);
bool build_tess_point_geometry_capture(uint32_t set, const GeometryStoreProgram&, const TessEvalStoreProgram&,
    std::vector<uint32_t>& code, std::string& error);
bool build_feedback_counter_copy_shader(std::vector<uint32_t>& code, std::string& error);
bool build_feedback_query_advance_shader(std::vector<uint32_t>& code, std::string& error);
// Binding 0 contains pairs of 32-bit words for each query's running sample count.
// Binding 1 contains the completed segment's 64-bit result followed by its destination query index.
bool build_occlusion_query_sum_shader(std::vector<uint32_t>& code, std::string& error);
bool build_occlusion_query_copy_shader(std::vector<uint32_t>& code, std::string& error);
bool build_vertex_store_indirect_shader(std::vector<uint32_t>& code, std::string& error, bool address_counter = false);
bool build_vertex_store_assembly_shader(std::vector<uint32_t>& code, std::string& error);
} // namespace vkfix
