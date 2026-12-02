#include "shader/vertex_store_lowering.h"
#include "wide_stage_fixture.h"
#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace {
using Value = std::vector<uint32_t>;
using Instruction = std::vector<uint32_t>;
unsigned failures;
void check(bool ok, const char* message) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", message);
    failures += !ok;
}
// Minimal vertex fixture: uint input at location 0; constant position output.
// Assembled offline for Vulkan 1.0; runtime assembly is outside this test.
const uint32_t fixture[] = {
    0x07230203, 0x00010000, 0x00070000, 0x0000000e, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
    0x00000003, 0x00040047, 0x00000002, 0x0000001e, 0x00000000, 0x00040047, 0x00000003, 0x0000000b,
    0x00000000, 0x00020013, 0x00000004, 0x00030021, 0x00000005, 0x00000004, 0x00040015, 0x00000006,
    0x00000020, 0x00000000, 0x00030016, 0x00000007, 0x00000020, 0x00040017, 0x00000008, 0x00000007,
    0x00000004, 0x00040020, 0x00000009, 0x00000001, 0x00000006, 0x00040020, 0x0000000a, 0x00000003,
    0x00000008, 0x0004002b, 0x00000007, 0x0000000b, 0x00000000, 0x0007002c, 0x00000008, 0x0000000c,
    0x0000000b, 0x0000000b, 0x0000000b, 0x0000000b, 0x0004003b, 0x00000009, 0x00000002, 0x00000001,
    0x0004003b, 0x0000000a, 0x00000003, 0x00000003, 0x00050036, 0x00000004, 0x00000001, 0x00000000,
    0x00000005, 0x000200f8, 0x0000000d, 0x0003003e, 0x00000003, 0x0000000c, 0x000100fd, 0x00010038,
};

// Executes the generated compute entry up to its call into the original vertex
// shader. Unsupported instructions and aggregate-buffer OOB loads fail loudly.
// This checks the actual generated instructions, including branch/Phi behavior.
Value evaluate(const Value& program, const Value& memory, uint32_t input_id,
               uint32_t invocation = 0, uint32_t instance = 0) {
    std::vector<Instruction> code;
    std::map<uint32_t, size_t> labels, functions;
    std::map<uint32_t, Value> values;
    struct Pointer { uint32_t root, word; };
    std::map<uint32_t, Pointer> pointers;
    uint32_t entry = 0, gid = 0, workgroups = 0, input_buffer = 0;
    for (size_t p = 5; p < program.size();) {
        const auto size = program[p] >> 16;
        if (!size || p + size > program.size()) throw std::runtime_error("invalid instruction");
        Instruction w(program.begin() + p, program.begin() + p + size);
        const auto op = w[0] & 65535;
        if (op == spv::OpEntryPoint) entry = w[2];
        if (op == spv::OpDecorate && w[2] == spv::DecorationBuiltIn) {
            if (w[3] == spv::BuiltInGlobalInvocationId) gid = w[1];
            if (w[3] == spv::BuiltInNumWorkgroups) workgroups = w[1];
        }
        if (op == spv::OpDecorate && w[2] == spv::DecorationBinding && w[3] == 1)
            input_buffer = w[1];
        if (op == spv::OpConstant) values[w[2]] = {w[3]};
        if (op == spv::OpConstantComposite) {
            Value composite;
            for (size_t i = 3; i < w.size(); ++i) composite.push_back(values.at(w[i]).at(0));
            values[w[2]] = composite;
        }
        if (op == spv::OpVariable) pointers[w[2]] = {w[2], 0};
        if (op == spv::OpFunction) functions[w[2]] = code.size();
        if (op == spv::OpLabel) labels[w[1]] = code.size();
        code.push_back(std::move(w));
        p += size;
    }
    auto scalar = [&](uint32_t id) { return values.at(id).at(0); };
    uint32_t current_label = 0, predecessor = 0;
    size_t pc = functions.at(entry) + 1;
    for (unsigned steps = 0; steps < 10000; ++steps) {
        const auto& w = code.at(pc++);
        const auto op = w[0] & 65535;
        uint32_t result = 0;
        switch (op) {
            case spv::OpLabel: current_label = w[1]; continue;
            case spv::OpSelectionMerge: continue;
            case spv::OpBranch:
                predecessor = current_label; pc = labels.at(w[1]); continue;
            case spv::OpBranchConditional:
                predecessor = current_label; pc = labels.at(scalar(w[1]) ? w[2] : w[3]); continue;
            case spv::OpPhi:
                for (size_t i = 3; i + 1 < w.size(); i += 2)
                    if (w[i + 1] == predecessor) values[w[2]] = values.at(w[i]);
                continue;
            case spv::OpAccessChain:
                pointers[w[2]] = {pointers.at(w[3]).root, scalar(w.back())}; continue;
            case spv::OpLoad: {
                const auto pointer = pointers.at(w[3]);
                if (pointer.root == gid) values[w[2]] = {invocation, instance, 0};
                else if (pointer.root == workgroups) values[w[2]] = {invocation + 1, instance + 1, 1};
                else if (pointer.root == input_buffer) values[w[2]] = {memory.at(pointer.word)};
                else throw std::runtime_error("unexpected generated load");
                continue;
            }
            case spv::OpStore: values[w[1]] = values.at(w[2]); continue;
            case spv::OpCompositeExtract: result = values.at(w[3]).at(w[4]); break;
            case spv::OpCompositeConstruct: {
                Value words;
                for (size_t i = 3; i < w.size(); ++i) {
                    const auto& component = values.at(w[i]);
                    words.insert(words.end(), component.begin(), component.end());
                }
                values[w[2]] = std::move(words);
                continue;
            }
            case spv::OpUMulExtended: {
                const uint64_t product = uint64_t(scalar(w[3])) * scalar(w[4]);
                values[w[2]] = {uint32_t(product), uint32_t(product >> 32)}; continue;
            }
            case spv::OpIAdd: result = scalar(w[3]) + scalar(w[4]); break;
            case spv::OpISub: result = scalar(w[3]) - scalar(w[4]); break;
            case spv::OpIMul: result = scalar(w[3]) * scalar(w[4]); break;
            case spv::OpShiftRightLogical: result = scalar(w[3]) >> scalar(w[4]); break;
            case spv::OpBitwiseAnd: result = scalar(w[3]) & scalar(w[4]); break;
            case spv::OpBitFieldUExtract:
                result = (scalar(w[3]) >> scalar(w[4])) & (UINT32_MAX >> (32 - scalar(w[5])));
                break;
            case spv::OpIEqual: result = scalar(w[3]) == scalar(w[4]); break;
            case spv::OpINotEqual: result = scalar(w[3]) != scalar(w[4]); break;
            case spv::OpULessThan: result = scalar(w[3]) < scalar(w[4]); break;
            case spv::OpSLessThan: result = int32_t(scalar(w[3])) < int32_t(scalar(w[4])); break;
            case spv::OpULessThanEqual: result = scalar(w[3]) <= scalar(w[4]); break;
            case spv::OpUGreaterThanEqual: result = scalar(w[3]) >= scalar(w[4]); break;
            case spv::OpLogicalAnd: result = scalar(w[3]) && scalar(w[4]); break;
            case spv::OpSelect: values[w[2]] = values.at(scalar(w[3]) ? w[4] : w[5]); continue;
            case spv::OpBitcast: values[w[2]] = values.at(w[3]); continue;
            case spv::OpFunctionCall: return values.at(input_id);
            default: throw std::runtime_error("unhandled opcode " + std::to_string(op));
        }
        values[w[2]] = {result};
    }
    throw std::runtime_error("generated entry did not reach vertex function");
}

void check_wide_inputs(spvtools::SpirvTools& tools) {
    const auto assemble = [&](const std::string& capability, const std::string& numeric_type,
                              bool vector, uint32_t location, uint32_t component) {
        const std::string type = vector ? "%vec" : "%wide";
        const std::string output_type = vector ? "%pairs" : "%pair";
        const std::string copy_bits = vector ?
            "%v0 = OpCompositeExtract %wide %value 0\n%v1 = OpCompositeExtract %wide %value 1\n"
            "%v2 = OpCompositeExtract %wide %value 2\n"
            "%p0 = OpBitcast %pair %v0\n%p1 = OpBitcast %pair %v1\n%p2 = OpBitcast %pair %v2\n"
            "%bits = OpCompositeConstruct %pairs %p0 %p1 %p2\n" : "%bits = OpBitcast %pair %value\n";
        const std::string source = "OpCapability Shader\nOpCapability " + capability +
            "\nOpMemoryModel Logical GLSL450\nOpEntryPoint Vertex %main \"main\" %input %output\n"
            "OpDecorate %input Location " + std::to_string(location) + "\n" +
            (vector ? "" : "OpDecorate %input Component " + std::to_string(component) + "\n") +
            "OpDecorate %output Location 0\n"
            "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n%uint = OpTypeInt 32 0\n"
            "%three = OpConstant %uint 3\n%pair = OpTypeVector %uint 2\n%pairs = OpTypeArray %pair %three\n"
            "%wide = " + numeric_type + "\n%vec = OpTypeVector %wide 3\n%pin = OpTypePointer Input " + type +
            "\n%pout = OpTypePointer Output " + output_type + "\n"
            "%input = OpVariable %pin Input\n%output = OpVariable %pout Output\n"
            "%main = OpFunction %void None %fn\n%entry = OpLabel\n%value = OpLoad " + type + " %input\n" + copy_bits +
            "OpStore %output %bits\nOpReturn\nOpFunctionEnd\n";
        Value shader;
        if (!tools.Assemble(source, &shader) || !tools.Validate(shader))
            throw std::runtime_error("invalid wide vertex fixture");
        return shader;
    };
    const auto lower = [&](const Value& module, uint32_t location, VkFormat format) {
        vkfix::VertexStoreProgram program;
        if (!vkfix::lower_vertex_stores(module, "main", 0, {{location, 0, 0, format, VK_VERTEX_INPUT_RATE_VERTEX}}, program))
            throw std::runtime_error(program.error);
        if (!tools.Validate(program.compute) || !tools.Validate(program.replay))
            throw std::runtime_error("wide vertex programs fail SPIR-V validation");
        return program;
    };
    const auto input_id = [](const Value& data, uint32_t location) {
        for (size_t p = 5; p < data.size(); p += data[p] >> 16)
            if ((data[p] & 65535) == spv::OpDecorate && data[p + 2] == spv::DecorationLocation &&
                data[p + 3] == location)
                return data[p + 1];
        throw std::runtime_error("missing wide input");
    };
    Value memory(80);
    memory[0] = memory[1] = 1;
    memory[8] = 64 * 4;
    const auto uint_shader = assemble("Int64", "OpTypeInt 64 0", false, 5, 2);
    const auto integer = lower(uint_shader, 4, VK_FORMAT_R64G64B64A64_UINT);
    memory[70] = 0x12345678;
    memory[71] = 0x89abcdef;
    memory[vkfix::kVertexStoreBindingLengths] = 32;
    check(integer.input_locations == Value{4, 5} &&
          evaluate(integer.compute, memory, input_id(uint_shader, 5)) == Value{0x12345678, 0x89abcdef},
          "64-bit Component 2 at the next location uses the previous attribute's alpha bits");
    memory[vkfix::kVertexStoreBindingLengths] = 31;
    check(evaluate(integer.compute, memory, input_id(uint_shader, 5)) == Value{0, 0},
          "partially bound 64-bit component zeros both words");

    const auto float_shader = assemble("Float64", "OpTypeFloat 64", true, 3, 0);
    const auto doubles = lower(float_shader, 3, VK_FORMAT_R64G64B64_SFLOAT);
    const Value expected{0xcdef0123, 0x3ff00000, 0x89ab4567, 0xc0000000, 1, 0x00100000};
    std::copy(expected.begin(), expected.end(), memory.begin() + 64);
    memory[vkfix::kVertexStoreBindingLengths] = 24;
    check(doubles.input_locations == Value{3} &&
          evaluate(doubles.compute, memory, input_id(float_shader, 3)) == expected,
          "three Float64 components preserve word order across both locations");
}

void check_wide_stage_interfaces(spvtools::SpirvTools& tools, bool feedback = false) {
    const auto assemble = [&](std::string source, const char* output = nullptr) {
        if (feedback && output) {
            source.insert(source.find("OpMemoryModel"), "OpCapability TransformFeedback\n");
            source.insert(source.find('\n', source.find("OpEntryPoint")) + 1, "OpExecutionMode %main Xfb\n");
            const std::string target = std::string("OpDecorate ") + output;
            source.insert(source.find(target + " Location"), target + " XfbBuffer 0\n" +
                target + " XfbStride 64\n" + target + " Offset 16\n");
        }
        Value result;
        if (!tools.Assemble(source, &result) || !tools.Validate(result))
            throw std::runtime_error("invalid wide pre-raster fixture");
        return result;
    };
    const auto vertex_source = assemble(wide_stage_vertex, "%value");
    vkfix::VertexStoreProgram vertex;
    if (!vkfix::lower_vertex_stores(vertex_source, "main", 0, {}, vertex))
        throw std::runtime_error("wide vertex: " + vertex.error);
    const std::vector<vkfix::VertexStoreInterfaceWord> expected{
        {3, UINT32_MAX, 0, 4}, {3, UINT32_MAX, 1, 4}, {3, UINT32_MAX, 2, 4}, {3, UINT32_MAX, 3, 4},
        {4, UINT32_MAX, 0, 4}, {4, UINT32_MAX, 1, 4},
        {5, UINT32_MAX, 0, 5}, {5, UINT32_MAX, 1, 5}, {6, UINT32_MAX, 0, 2}};
    check(vertex.output_words == 9 && vertex.output_interface == expected && tools.Validate(vertex.replay),
          "wide vertex output reserves two words per scalar and crosses the Location boundary");

    const auto geometry_source = assemble(wide_stage_geometry, "%out");
    const vkfix::GeometryStoreVertexStream stream{vertex, VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
    vkfix::GeometryStoreProgram geometry;
    if (!vkfix::lower_geometry_stores(geometry_source, "main", 0, geometry, &stream))
        throw std::runtime_error("wide geometry: " + geometry.error);
    check(geometry.input_words == 5 && geometry.output_words == 5 && tools.Validate(geometry.replay_geometry),
          "geometry links wide words from the next Location and validates the native replay shader");
    auto mismatched = vertex;
    mismatched.output_interface[4].scalar_type = 1;
    const vkfix::GeometryStoreVertexStream wrong_width{mismatched, VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
    vkfix::GeometryStoreProgram rejected;
    check(!vkfix::lower_geometry_stores(geometry_source, "main", 0, rejected, &wrong_width),
          "32-bit and 64-bit varying words cannot be linked at the same Location");

    const auto control_source = assemble(wide_stage_tess_control);
    vkfix::TessControlStoreProgram control, tagged;
    if (!vkfix::lower_tess_control_stores(control_source, "main", 0, 1, vertex, control))
        throw std::runtime_error("wide tessellation control: " + control.error);
    if (!vkfix::lower_tess_control_stores(control_source, "main", 0, 1, vertex, tagged, 0, 0))
        throw std::runtime_error("tagged wide tessellation control: " + tagged.error);
    check(control.patch_words == 9 && control.patch_interface.size() == 3 && control.vertex_interface.size() == 6 &&
          control.patch_interface == tagged.patch_interface && control.vertex_interface == tagged.vertex_interface &&
          tools.Validate(control.replay_control) && tools.Validate(tagged.replay_control),
          "tessellation control packs wide per-patch and per-vertex values for both native replay paths");

    const auto evaluation_source = assemble(wide_stage_tess_evaluation, "%out");
    vkfix::TessEvalStoreProgram evaluation;
    if (!vkfix::lower_tess_evaluation_stores(evaluation_source, "main", 0, 0, tagged, evaluation))
        throw std::runtime_error("wide tessellation evaluation: " + evaluation.error);
    check(evaluation.output_words == 9 && evaluation.output_interface.size() == 9 &&
          evaluation.output_interface[0] == vkfix::VertexStoreInterfaceWord{0, UINT32_MAX, 0, 5} &&
          evaluation.output_interface[7] == vkfix::VertexStoreInterfaceWord{2, UINT32_MAX, 1, 4} &&
          tools.Validate(evaluation.capture) && tools.Validate(evaluation.replay),
          "tessellation evaluation links wide patch data and validates wide output replay");
    if (feedback) {
        const auto has_application_layout = [&](const Value& code) {
            std::string text;
            return tools.Disassemble(code, &text) && text.find(" Xfb\n") != std::string::npos &&
                text.find(" XfbBuffer 0\n") != std::string::npos && text.find(" XfbStride 64\n") != std::string::npos &&
                text.find(" Offset 16\n") != std::string::npos;
        };
        const auto no_application_capture = [&](const Value& code) {
            std::string text;
            return tools.Disassemble(code, &text) && text.find("XfbBuffer") == std::string::npos &&
                text.find(" Xfb\n") == std::string::npos;
        };
        check(has_application_layout(vertex.replay) && no_application_capture(vertex.compute),
            "vertex replay preserves the application transform feedback layout");
        check(has_application_layout(geometry.replay_geometry) && no_application_capture(geometry.compute),
            "geometry replay preserves the application transform feedback layout");
        check(has_application_layout(evaluation.replay) && no_application_capture(evaluation.compute) &&
            no_application_capture(evaluation.capture),
            "tessellation evaluation keeps application capture out of its coordinate capture and compute shaders");
    }
}

void check_geometry_stream_replay(spvtools::SpirvTools& tools) {
    std::string source = wide_stage_geometry;
    source.insert(source.find("OpCapability Float64"), "OpCapability GeometryStreams\n");
    source.insert(source.find("OpDecorate %outneighbor"), "OpDecorate %outneighbor Stream 2\n");
    source.insert(source.find("%ai = OpTypeArray"), "%stream2 = OpConstant %uint 2\n");
    source.replace(source.find("OutputVertices 1"), std::strlen("OutputVertices 1"), "OutputVertices 2");
    source.replace(source.find("OpEmitVertex\nOpEndPrimitive"), std::strlen("OpEmitVertex\nOpEndPrimitive"),
        "OpEmitStreamVertex %zero\nOpEndStreamPrimitive %zero\n"
        "OpStore %outneighbor %next\nOpEmitStreamVertex %stream2\nOpEndStreamPrimitive %stream2");
    Value words;
    vkfix::GeometryStoreProgram program;
    if (!tools.Assemble(source, &words) || !tools.Validate(words) ||
        !vkfix::lower_geometry_stores(words, "main", 0, program, nullptr, true))
        throw std::runtime_error("geometry stream fixture: " + program.error);
    std::string compute, replay;
    check(program.output_streams == std::vector<uint32_t>{0, 2} && program.replay_vertices_per_record == 1 &&
          tools.Disassemble(program.compute, &compute) && tools.Disassemble(program.replay_geometry, &replay) &&
          compute.find("GeometryStreams") == std::string::npos && compute.find("OpEmitStreamVertex") == std::string::npos &&
          replay.find("OpEmitStreamVertex") != std::string::npos && replay.find("OpEndStreamPrimitive") != std::string::npos &&
          replay.find(" Stream 2") != std::string::npos,
          "sparse geometry streams retain native emission and cuts only in the replay shader");
}

void check_narrow_stage_interfaces(spvtools::SpirvTools& tools, bool software = false) {
    const auto substitute = [](std::string& text, const char* from, const char* to) {
        const auto position = text.find(from);
        if (position == std::string::npos) throw std::runtime_error("narrow stage fixture substitution");
        text.replace(position, std::strlen(from), to);
    };
    const auto narrow = [&](const char* fixture) {
        std::string source(fixture);
        substitute(source, "OpCapability Float64\nOpCapability Int64",
            "OpCapability StorageInputOutput16\nOpExtension \"SPV_KHR_16bit_storage\"");
        substitute(source, "OpTypeInt 64 0", "OpTypeInt 16 0");
        substitute(source, "OpTypeFloat 64", "OpTypeFloat 16");
        return source;
    };
    const auto assemble = [&](const std::string& source) {
        Value result;
        if (!tools.Assemble(source, &result) || !tools.Validate(result))
            throw std::runtime_error("invalid storage-only 16-bit stage fixture");
        return result;
    };
    const auto has = [](const Value& code, spv::Capability cap) {
        for (size_t p = 5; p < code.size(); p += code[p] >> 16)
            if ((code[p] & 65535) == spv::OpCapability && code[p + 1] == uint32_t(cap))
                return true;
        return false;
    };
    const auto capabilities = [&](const Value& compute, const Value& replay) {
        return has(compute, spv::CapabilityFloat16) == !software && has(compute, spv::CapabilityInt16) == !software &&
               has(replay, spv::CapabilityFloat16) == !software && !has(replay, spv::CapabilityInt16) &&
               has(replay, spv::CapabilityStorageInputOutput16) && tools.Validate(compute) && tools.Validate(replay);
    };
    const vkfix::VertexStore16BitArithmetic arithmetic{!software, !software};
    auto vertex_source = narrow(wide_stage_vertex);
    substitute(vertex_source, "%wide = OpTypeVector %double 3\n", "%wide = OpTypeVector %double 3\n"
        "%float = OpTypeFloat 32\n%carrier = OpTypeVector %float 3\n"
        "%f0 = OpConstant %float 1.5\n%f1 = OpConstant %float -2.25\n%f2 = OpConstant %float 3.75\n"
        "%wide_source = OpConstantComposite %carrier %f0 %f1 %f2\n");
    substitute(vertex_source, "%d0 = OpBitcast %double %p0\n%d1 = OpBitcast %double %p1\n"
        "%d2 = OpBitcast %double %p2\n%vec = OpCompositeConstruct %wide %d0 %d1 %d2\n%id = OpBitcast %ulong %tag_bits",
        "%vec = OpFConvert %wide %wide_source\n%id = OpUConvert %ulong %lo_tag");
    vkfix::VertexStoreProgram vertex;
    if (!vkfix::lower_vertex_stores(assemble(vertex_source), "main", 0, {}, vertex, 0, {},
            vkfix::VertexStoreRestart::Disabled, vkfix::VertexStoreLowering::ComputeAndReplay, arithmetic))
        throw std::runtime_error("narrow vertex: " + vertex.error);
    check(vertex.output_words == 5 && capabilities(vertex.compute, vertex.replay),
        software ? "software 16-bit vertex stage runs without Float16 or Int16 capability" :
                   "16-bit vertex replay can transfer raw half bits without Int16 arithmetic");

    auto geometry_source = narrow(wide_stage_geometry);
    substitute(geometry_source, "OpDecorate %value Location 4", "OpDecorate %value Location 3\nOpDecorate %value Component 2");
    const vkfix::GeometryStoreVertexStream stream{vertex, VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
    vkfix::GeometryStoreProgram geometry;
    if (!vkfix::lower_geometry_stores(assemble(geometry_source), "main", 0, geometry, &stream, false, arithmetic))
        throw std::runtime_error("narrow geometry: " + geometry.error);
    check(geometry.output_words == 3 && capabilities(geometry.compute, geometry.replay_geometry),
        software ? "software 16-bit geometry uses the Component slot without native arithmetic" :
                   "16-bit geometry uses the Component slot and can replay raw half bits");

    vkfix::TessControlStoreProgram control;
    if (!vkfix::lower_tess_control_stores(assemble(narrow(wide_stage_tess_control)), "main", 0, 1, vertex,
            control, 0, UINT32_MAX, arithmetic))
        throw std::runtime_error("narrow tessellation control: " + control.error);
    check(control.patch_words == 5 && capabilities(control.compute, control.replay_control),
        software ? "software 16-bit tessellation control legalizes Workgroup data and storage-only replay" :
                   "16-bit tessellation control replay rebuilds whole vectors from raw half bits");

    vkfix::TessEvalStoreProgram evaluation;
    if (!vkfix::lower_tess_evaluation_stores(assemble(narrow(wide_stage_tess_evaluation)), "main", 0, 0, control,
            evaluation, 0, 2, false, arithmetic))
        throw std::runtime_error("narrow tessellation evaluation: " + evaluation.error);
    check(evaluation.output_words == 5 && capabilities(evaluation.compute, evaluation.replay),
        software ? "software 16-bit tessellation evaluation reads patch values without native arithmetic" :
                   "16-bit tessellation evaluation decodes patch data and can replay raw half bits");
}

void check_software_16bit_external_storage(spvtools::SpirvTools& tools) {
    constexpr char source[] = R"(
OpCapability Shader
OpCapability StorageInputOutput16
OpCapability UniformAndStorageBuffer16BitAccess
OpCapability StoragePushConstant16
OpExtension "SPV_KHR_16bit_storage"
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %out %outtag %outlen
OpDecorate %out Location 0
OpDecorate %outtag Location 1
OpDecorate %outlen Location 2
OpDecorate %Uniform Block
OpMemberDecorate %Uniform 0 Offset 0
OpMemberDecorate %Uniform 1 Offset 8
OpMemberDecorate %Uniform 2 Offset 12
OpDecorate %Entries ArrayStride 16
OpMemberDecorate %Entry 0 Offset 0
OpMemberDecorate %Entry 1 Offset 4
OpMemberDecorate %Entry 2 Offset 8
OpDecorate %Storage BufferBlock
OpMemberDecorate %Storage 0 Offset 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 4
OpDecorate %ubo DescriptorSet 0
OpDecorate %ubo Binding 2
OpDecorate %ssbo DescriptorSet 0
OpDecorate %ssbo Binding 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%short = OpTypeInt 16 1
%half = OpTypeFloat 16
%h2 = OpTypeVector %half 2
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%Uniform = OpTypeStruct %uint %h2 %short
%Entry = OpTypeStruct %h2 %short %uint
%Entries = OpTypeRuntimeArray %Entry
%Storage = OpTypeStruct %Entries
%Push = OpTypeStruct %uint %short
%pubo = OpTypePointer Uniform %Uniform
%pssbo = OpTypePointer Uniform %Storage
%ppc = OpTypePointer PushConstant %Push
%ph2 = OpTypePointer Uniform %h2
%pushort = OpTypePointer Uniform %short
%ppshort = OpTypePointer PushConstant %short
%pout = OpTypePointer Output %h2
%pouttag = OpTypePointer Output %int
%poutlen = OpTypePointer Output %uint
%ubo = OpVariable %pubo Uniform
%ssbo = OpVariable %pssbo Uniform
%pc = OpVariable %ppc PushConstant
%out = OpVariable %pout Output
%outtag = OpVariable %pouttag Output
%outlen = OpVariable %poutlen Output
%main = OpFunction %void None %fn
%entry = OpLabel
%colors = OpAccessChain %ph2 %ubo %one
%color = OpLoad %h2 %colors
%second_color = OpAccessChain %ph2 %ssbo %zero %one %zero
OpStore %second_color %color
%push_tag_p = OpAccessChain %ppshort %pc %one
%push_tag = OpLoad %short %push_tag_p
%second_tag = OpAccessChain %pushort %ssbo %zero %one %one
OpStore %second_tag %push_tag
%first_color = OpAccessChain %ph2 %ssbo %zero %zero %zero
%stage_color = OpLoad %h2 %first_color
OpStore %out %stage_color
%uniform_tag_p = OpAccessChain %pushort %ubo %two
%uniform_tag = OpLoad %short %uniform_tag_p
%left = OpSConvert %int %push_tag
%right = OpSConvert %int %uniform_tag
%tag = OpIAdd %int %left %right
OpStore %outtag %tag
%count = OpArrayLength %uint %ssbo 0
OpStore %outlen %count
OpReturn
OpFunctionEnd
)";
    Value shader;
    if (!tools.Assemble(source, &shader) || !tools.Validate(shader))
        throw std::runtime_error("invalid mixed 16-bit storage fixture");
    vkfix::VertexStoreProgram program;
    if (!vkfix::lower_vertex_stores(shader, "main", 0, {}, program))
        throw std::runtime_error("mixed 16-bit external storage: " + program.error);
    bool native_arithmetic = false, stride = false;
    for (size_t p = 5; p < program.compute.size(); p += program.compute[p] >> 16) {
        const auto op = program.compute[p] & 65535;
        if (op == spv::OpCapability)
            native_arithmetic |= program.compute[p + 1] == spv::CapabilityFloat16 ||
                                 program.compute[p + 1] == spv::CapabilityInt16;
        if (op == spv::OpDecorate && program.compute[p + 2] == spv::DecorationArrayStride)
            stride |= program.compute[p + 3] == 16;
    }
    check(!native_arithmetic && stride && program.output_words == 4 && tools.Validate(program.compute) &&
          tools.Validate(program.replay), "software 16-bit interfaces preserve UBO, SSBO and push constant storage layouts");
}

void check_software_16bit_external_matrices(spvtools::SpirvTools& tools) {
    constexpr char source[] = R"(
OpCapability Shader
OpCapability StorageInputOutput16
OpCapability UniformAndStorageBuffer16BitAccess
OpCapability StoragePushConstant16
OpExtension "SPV_KHR_16bit_storage"
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %out %outlane
OpDecorate %out Location 0
OpDecorate %outlane Location 1
OpDecorate %Uniform Block
OpMemberDecorate %Uniform 0 Offset 0
OpMemberDecorate %Uniform 0 ColMajor
OpMemberDecorate %Uniform 0 MatrixStride 16
OpMemberDecorate %Uniform 1 Offset 32
OpDecorate %Matrices ArrayStride 32
OpDecorate %Storage BufferBlock
OpMemberDecorate %Storage 0 Offset 0
OpMemberDecorate %Storage 0 RowMajor
OpMemberDecorate %Storage 0 MatrixStride 8
OpMemberDecorate %Storage 1 Offset 64
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 0 RowMajor
OpMemberDecorate %Push 0 MatrixStride 4
OpDecorate %ubo DescriptorSet 0
OpDecorate %ubo Binding 2
OpDecorate %ssbo DescriptorSet 0
OpDecorate %ssbo Binding 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%half = OpTypeFloat 16
%column = OpTypeVector %half 3
%Matrix = OpTypeMatrix %column 2
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%Matrices = OpTypeArray %Matrix %two
%Uniform = OpTypeStruct %Matrix %uint
%Storage = OpTypeStruct %Matrices %uint
%Push = OpTypeStruct %Matrix
%pubo = OpTypePointer Uniform %Uniform
%pssbo = OpTypePointer Uniform %Storage
%ppc = OpTypePointer PushConstant %Push
%pumat = OpTypePointer Uniform %Matrix
%pucol = OpTypePointer Uniform %column
%puhalf = OpTypePointer Uniform %half
%puuint = OpTypePointer Uniform %uint
%ppmat = OpTypePointer PushConstant %Matrix
%ppcol = OpTypePointer PushConstant %column
%pout = OpTypePointer Output %column
%polane = OpTypePointer Output %half
%ubo = OpVariable %pubo Uniform
%ssbo = OpVariable %pssbo Uniform
%pc = OpVariable %ppc PushConstant
%out = OpVariable %pout Output
%outlane = OpVariable %polane Output
%main = OpFunction %void None %fn
%entry = OpLabel
%original = OpAccessChain %pumat %ubo %zero
%matrix = OpLoad %Matrix %original
%destination = OpAccessChain %pumat %ssbo %zero %one
OpStore %destination %matrix
%indexptr = OpAccessChain %puuint %ubo %one
%index = OpLoad %uint %indexptr
%pushmat = OpAccessChain %ppmat %pc %zero
%pushcol = OpAccessChain %ppcol %pushmat %index
%column_data = OpLoad %column %pushcol
%firstmat = OpAccessChain %pumat %ssbo %zero %zero
%firstcol = OpAccessChain %pucol %firstmat %index
OpStore %firstcol %column_data
%source_lane = OpAccessChain %puhalf %firstcol %two
%lane = OpLoad %half %source_lane
%target_lane = OpAccessChain %puhalf %ssbo %zero %zero %zero %zero
OpStore %target_lane %lane
%read_back = OpAccessChain %pucol %destination %zero
%color = OpLoad %column %read_back
OpStore %out %color
OpStore %outlane %lane
OpReturn
OpFunctionEnd
)";
    Value shader;
    if (!tools.Assemble(source, &shader) || !tools.Validate(shader))
        throw std::runtime_error("invalid mixed-major 16-bit matrix fixture");
    vkfix::VertexStoreProgram program;
    if (!vkfix::lower_vertex_stores(shader, "main", 0, {}, program))
        throw std::runtime_error("software 16-bit external matrices: " + program.error);
    std::set<uint32_t> strides;
    bool native_arithmetic = false;
    for (size_t p = 5; p < program.compute.size(); p += program.compute[p] >> 16) {
        const auto op = program.compute[p] & 65535;
        if (op == spv::OpCapability)
            native_arithmetic |= program.compute[p + 1] == spv::CapabilityFloat16 ||
                                 program.compute[p + 1] == spv::CapabilityInt16;
        if (op == spv::OpDecorate && program.compute[p + 2] == spv::DecorationArrayStride)
            strides.insert(program.compute[p + 3]);
    }
    check(!native_arithmetic && strides == std::set<uint32_t>{4, 8, 16, 32} && program.output_words == 4 &&
          tools.Validate(program.compute) && tools.Validate(program.replay),
          "software 16-bit external matrices preserve major order and nested array strides");
}
}

int main() {
    try {
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_0);
        tools.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
            std::printf("SPIR-V: %s\n", message);
        });
        Value original(std::begin(fixture), std::end(fixture));
        uint32_t input = 0;
        for (size_t p = 5; p < original.size(); p += original[p] >> 16)
            if ((original[p] & 65535) == spv::OpDecorate && original[p + 2] == spv::DecorationLocation)
                input = original[p + 1];
        std::map<std::tuple<VkFormat, VkVertexInputRate, uint32_t>, Value> programs;
        auto run = [&](uint32_t first, uint32_t stride, uint32_t length, uint32_t attr_offset,
                       VkFormat format, VkVertexInputRate rate = VK_VERTEX_INPUT_RATE_VERTEX,
                       uint32_t index_bits = 0, uint32_t index_length = UINT32_MAX,
                       uint32_t first_index = 0, uint32_t invocation = 0) {
            const auto key = std::make_tuple(format, rate, attr_offset);
            auto found = programs.find(key);
            if (found == programs.end()) {
                vkfix::VertexStoreProgram lowered;
                if (!vkfix::lower_vertex_stores(original, "main", 0, {{0, 0, attr_offset, format, rate}}, lowered))
                    throw std::runtime_error(lowered.error);
                if (!tools.Validate(lowered.compute) || !tools.Validate(lowered.replay))
                    throw std::runtime_error("generated stages fail validation");
                found = programs.emplace(key, std::move(lowered.compute)).first;
            }
            Value memory(96, 0xa5a5a5a5);
            for (unsigned i = 0; i < 56; ++i) memory[i] = 0;
            memory[0] = invocation + 1; memory[1] = 1; memory[2] = first; memory[3] = first;
            memory[4] = index_bits; memory[5] = first_index; memory[6] = 80 * 4;
            memory[7] = index_length == UINT32_MAX ? index_bits / 8 : index_length;
            memory[8] = 64 * 4; memory[9] = stride; memory[vkfix::kVertexStoreBindingLengths] = length;
            memory[64] = 0x12345678;
            memory[80] = 1;
            return evaluate(found->second, memory, input, invocation).at(0);
        };
        check(run(0, 4, 4, 0, VK_FORMAT_R32_UINT) == 0x12345678, "in-range vertex load retains its value");
        check(run(1, 4, 4, 0, VK_FORMAT_R32_UINT) == 0, "out-of-range vertex cannot read a neighboring packed buffer");
        check(run(0x40000000, 4, 4, 0, VK_FORMAT_R32_UINT) == 0, "32-bit stride multiplication cannot wrap into valid data");
        check(run(1, 4, 4, 0xfffffffc, VK_FORMAT_R32_UINT) == 0, "attribute offset addition cannot wrap into valid data");
        check(run(0, 4, 3, 0, VK_FORMAT_R32_UINT) == 0, "partly out-of-range 32-bit component returns zero");
        check(run(0, 1, 1, 0, VK_FORMAT_R8_UINT) == 0x78, "last valid 8-bit component is preserved");
        check(run(0, 2, 2, 0, VK_FORMAT_R16_UINT) == 0x5678, "last valid 16-bit component is preserved");
        check(run(0, 4, 4, 0, VK_FORMAT_A2B10G10R10_UINT_PACK32) == 0x278,
              "packed unsigned vertex component is extracted at the correct bit offset");
        check(run(0, 4, 3, 0, VK_FORMAT_A2B10G10R10_UINT_PACK32) == 0,
              "packed vertex format cannot fetch a word that crosses the bound range");
        check(run(UINT32_MAX, 0, 4, 0, VK_FORMAT_R32_UINT) == 0x12345678, "zero-stride binding remains valid for any invocation");
        check(run(1, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_INSTANCE) == 0,
              "instance-rate fetch obeys its own binding range");
        check(run(0, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_VERTEX, 16) == 0,
              "16-bit index selecting an out-of-range vertex is bounded");
        check(run(0, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_VERTEX, 32) == 0,
              "32-bit index selecting an out-of-range vertex is bounded");
        check(run(0, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_VERTEX, 16, 1) == 0x12345678,
              "partly out-of-range 16-bit index is safely read as zero");
        check(run(0, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_VERTEX, 32, 0) == 0x12345678,
              "empty index binding cannot read neighboring data");
        check(run(0, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_VERTEX, 32, 4,
                  UINT32_MAX, 1) == 0x12345678, "first-index addition overflow cannot wrap to an index-buffer read");
        check(run(UINT32_MAX, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_VERTEX, 16) == 0x12345678,
              "valid negative base-vertex offset preserves the indexed vertex");
        check(run(UINT32_MAX - 1, 4, 4, 0, VK_FORMAT_R32_UINT, VK_VERTEX_INPUT_RATE_VERTEX, 16) == 0,
              "negative final vertex cannot fetch from another packed range");
        uint32_t seed = 0xcafe;
        auto random = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
        bool correct = true;
        for (unsigned i = 0; i < 2000; ++i) {
            const uint32_t first = i % 3 ? random() % 20 : random();
            const uint32_t stride = (random() % 9) * 4, length = random() % 64;
            const uint64_t relative = uint64_t(first) * stride;
            const uint32_t expected = relative + 4 > length ? 0 :
                                      relative == 0 ? 0x12345678 : 0xa5a5a5a5;
            correct &= run(first, stride, length, 0, VK_FORMAT_R32_UINT) == expected;
        }
        check(correct, "2000 generated-SPIR-V fetches match an independent 64-bit bounds reference");
        check_wide_inputs(tools);
        check_wide_stage_interfaces(tools);
        check_wide_stage_interfaces(tools, true);
        check_geometry_stream_replay(tools);
        check_narrow_stage_interfaces(tools);
        check_narrow_stage_interfaces(tools, true);
        check_software_16bit_external_storage(tools);
        check_software_16bit_external_matrices(tools);
    } catch (const std::exception& error) {
        printf("FAIL: %s\n", error.what()); ++failures;
    }
    printf("Vertex input bounds regressions: %u failure(s)\n", failures);
    return failures ? 1 : 0;
}
