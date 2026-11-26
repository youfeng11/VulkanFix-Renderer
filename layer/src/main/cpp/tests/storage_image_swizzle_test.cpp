#include "shader/storage_image_swizzle.h"
#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>
#include <cstdio>
#include <sstream>

using namespace vkfix;
namespace {
unsigned failures = 0;
void check(bool ok, const char* text) { printf("%s: %s\n",ok ? "PASS" : "FAIL",text); failures += !ok; }
struct Fixture { bool array = false, helper = false, sparse = false, groups = false, modern = false, signed_index = false, query_only = false, noinline = false; };
std::vector<uint32_t> shader(Fixture f = {}) {
    std::ostringstream s;
    s << "OpCapability Shader\n";
    if (f.array) s << "OpCapability StorageImageArrayDynamicIndexing\n";
    if (f.sparse) s << "OpCapability SparseResidency\n";
    if (f.query_only) s << "OpCapability ImageQuery\n";
    s << "OpMemoryModel Logical GLSL450\nOpEntryPoint GLCompute %main \"main\"";
    if (f.modern) s << " %images" << (f.array ? " %indices" : "");
    s << "\nOpExecutionMode %main LocalSize 1 1 1\n";
    if (f.groups) s << "%group = OpDecorationGroup\nOpDecorate %group DescriptorSet 0\nOpDecorate %group Binding 0\nOpGroupDecorate %group %images\n";
    else s << "OpDecorate %images DescriptorSet 0\nOpDecorate %images Binding 0\n";
    if (f.array) s << "OpDecorate %block Block\nOpMemberDecorate %block 0 Offset 0\n";
    s << "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n%uint = OpTypeInt 32 0\n%int = OpTypeInt 32 1\n"
         "%float = OpTypeFloat 32\n%v4 = OpTypeVector %float 4\n%i2 = OpTypeVector %int 2\n%bool = OpTypeBool\n%b4 = OpTypeVector %bool 4\n"
         "%u0 = OpConstant %uint 0\n%i0 = OpConstant %int 0\n%length = OpConstant %uint 2\n%coord = OpConstantComposite %i2 %i0 %i0\n"
         "%image = OpTypeImage %float 2D 0 0 0 2 Rgba8\n%element = OpTypePointer UniformConstant %image\n";
    if (f.sparse) s << "%sparse = OpTypeStruct %uint %v4\n";
    if (f.helper) s << "%helper_type = OpTypeFunction %v4 %image\n";
    if (f.array) s << "%array = OpTypeArray %image %length\n%pointer = OpTypePointer UniformConstant %array\n"
        "%block = OpTypeStruct " << (f.signed_index ? "%int" : "%uint") << "\n%pc = OpTypePointer PushConstant %block\n"
        "%index_pointer = OpTypePointer PushConstant " << (f.signed_index ? "%int" : "%uint") << "\n"
        "%indices = OpVariable %pc PushConstant\n%images = OpVariable %pointer UniformConstant\n";
    else s << "%images = OpVariable %element UniformConstant\n";
    if (f.helper) s << "%helper = OpFunction %v4 " << (f.noinline ? "DontInline" : "None") << " %helper_type\n%argument = OpFunctionParameter %image\n%helper_entry = OpLabel\n"
        "%from_helper = OpImageRead %v4 %argument %coord\nOpReturnValue %from_helper\nOpFunctionEnd\n";
    s << "%main = OpFunction %void None %fn\n%entry = OpLabel\n";
    if (f.array) s << "%address = OpAccessChain %index_pointer %indices %u0\n%index = OpLoad " << (f.signed_index ? "%int" : "%uint") << " %address\n"
        "%selected = OpAccessChain %element %images %index\n%resource = OpLoad %image %selected\n";
    else s << "%resource = OpLoad %image %images\n";
    if (f.query_only) s << "%dimensions = OpImageQuerySize %i2 %resource\n";
    else {
        if (f.helper) s << "%texel = OpFunctionCall %v4 %helper %resource\n";
        else if (f.sparse) s << "%resident = OpImageSparseRead %sparse %resource %coord\n%texel = OpCompositeExtract %v4 %resident 1\n";
        else s << "%texel = OpImageRead %v4 %resource %coord\n";
        s << "OpImageWrite %resource %coord %texel\n";
    }
    s << "OpReturn\nOpFunctionEnd\n";
    spvtools::SpirvTools tools(f.modern ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_0);
    tools.SetMessageConsumer([](spv_message_level_t,const char*,const spv_position_t&,const char* text) { printf("SPIR-V: %s\n",text); });
    std::vector<uint32_t> result;
    if (!tools.Assemble(s.str(),&result) || !tools.Validate(result)) throw std::runtime_error("invalid swizzle fixture");
    return result;
}
unsigned count(const std::vector<uint32_t>& code, spv::Op op) {
    unsigned result = 0;
    for (size_t i = 5; i < code.size(); i += code[i] >> 16) result += (code[i] & 0xffffu) == op;
    return result;
}
bool valid(const std::vector<uint32_t>& code, bool modern) {
    spvtools::SpirvTools tools(modern ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_0); return tools.Validate(code);
}
}
int main() {
    try {
        std::string error;
        auto code = shader(); const auto original = code;
        check(swizzle_storage_images(code,{{0,0,{false}}},error) == StorageImageSwizzleResult::Unchanged && code == original,
            "ordinary bindings keep their original shader bytes");
        check(swizzle_storage_images(code,{{0,1,{true}}},error) == StorageImageSwizzleResult::Unchanged && code == original,
            "a different descriptor binding cannot alter image operations");
        check(swizzle_storage_images(code,{{0,0,{true}}},error) == StorageImageSwizzleResult::Changed && valid(code,false) &&
            count(code,spv::OpVectorShuffle) == 2 && count(code,spv::OpSelect) == 2 &&
            count(code,spv::OpImageRead) == 1 && count(code,spv::OpImageWrite) == 1,
            "reads and writes each swap RB without changing the number of image accesses");
        for (bool modern : {false,true}) for (bool signed_index : {false,true}) {
            Fixture options; options.array = true; options.modern = modern; options.signed_index = signed_index;
            code = shader(options);
            const auto before_decorations = count(code,spv::OpDecorate), before_push = count(code,spv::OpTypeStruct);
            const auto result = swizzle_storage_images(code,{{0,0,{false,true}}},error);
            if (result == StorageImageSwizzleResult::Invalid) printf("Rewrite: %s\n",error.c_str());
            check(result == StorageImageSwizzleResult::Changed && valid(code,modern) && count(code,spv::OpDecorate) == before_decorations &&
                count(code,spv::OpTypeStruct) == before_push && count(code,spv::OpImageRead) == 1 && count(code,spv::OpImageWrite) == 1,
                "dynamic mixed descriptor arrays preserve bindings/push constants and pass Vulkan1.0/1.2 validation");
        }
        for (unsigned mode = 0; mode < 4; ++mode) {
            Fixture options; options.helper = mode == 0 || mode == 3; options.sparse = mode == 1; options.groups = mode == 2; options.noinline = mode == 3;
            code = shader(options);
            const auto result = swizzle_storage_images(code,{{0,0,{true}}},error);
            if (result == StorageImageSwizzleResult::Invalid) printf("Rewrite: %s\n",error.c_str());
            check(result == StorageImageSwizzleResult::Changed && valid(code,false) && count(code,spv::OpVectorShuffle) == 2 &&
                (!options.sparse || count(code,spv::OpImageSparseRead) == 1),
                "helper calls, sparse residency and decoration groups preserve their semantics under channel mapping");
        }
        Fixture query; query.query_only = true; code = shader(query); const auto query_original = code;
        check(swizzle_storage_images(code,{{0,0,{true}}},error) == StorageImageSwizzleResult::Unchanged && code == query_original,
            "image dimensions do not require channel conversion");
        Fixture array; array.array = true; code = shader(array); const auto array_original = code;
        check(swizzle_storage_images(code,{{0,0,{true}}},error) == StorageImageSwizzleResult::Invalid && code == array_original && !error.empty(),
            "an incomplete descriptor snapshot fails transactionally");
        code = shader(); const auto duplicate_original = code;
        check(swizzle_storage_images(code,{{0,0,{true}},{0,0,{false}}},error) == StorageImageSwizzleResult::Invalid && code == duplicate_original,
            "conflicting binding snapshots cannot silently choose a mapping");
        code = {spv::MagicNumber,0x10000,0,1,0,0}; const auto malformed = code;
        check(swizzle_storage_images(code,{{0,0,{true}}},error) == StorageImageSwizzleResult::Invalid && code == malformed,
            "malformed instructions never publish a partial rewrite");
    } catch (const std::exception& error) { printf("FAIL: %s\n",error.what()); ++failures; }
    printf("Storage image swizzle failures: %u\n",failures); return failures ? 1 : 0;
}
