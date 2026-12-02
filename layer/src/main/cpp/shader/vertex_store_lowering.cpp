#include "vertex_store_lowering.h"
#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace vkfix {
namespace {
using Words = std::vector<uint32_t>;
struct Inst {
    Words w;
    uint32_t result = 0, type = 0;
    Words references;
    Words id_offsets;
    uint32_t op() const {
        return w[0] & 65535;
    }
};
void put(Words &out, uint32_t op, const Words &args) {
    out.push_back((uint32_t(args.size() + 1) << 16) | op);
    out.insert(out.end(), args.begin(), args.end());
}
Words string_words(const char *text) {
    Words result((strlen(text) + 4) / 4, 0);
    memcpy(result.data(), text, strlen(text));
    return result;
}
bool debug_op(uint32_t op) {
    return op == spv::OpName || op == spv::OpMemberName || op == spv::OpString ||
           op == spv::OpSource || op == spv::OpSourceExtension || op == spv::OpSourceContinued ||
           op == spv::OpLine || op == spv::OpNoLine || op == spv::OpModuleProcessed;
}
enum class FormatKind : uint8_t { Float, UFloat, UInt, SInt, UNorm, SNorm, UScaled, SScaled, SRGB };
struct FormatChannel {
    uint8_t byte = 0, shift = 0, bits = 0;
    FormatKind kind = FormatKind::UInt;
};
struct Format {
    uint8_t packed_bytes;
    bool shared_exponent;
    std::array<FormatChannel, 4> channels;
};
Format format_info(VkFormat format) {
    switch (format) {
#include "vertex_input_formats.inc"
    default: throw std::runtime_error("unsupported vertex attribute format");
    }
}
struct Builder {
    uint32_t next;
    Words annotations, declarations, body;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> pointers;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> vectors;
    std::map<uint32_t, uint32_t> constants;
    uint32_t u32, i32, f32, boolean, void_type, fn_type, v3uint;
    uint32_t scratch, inputs, storage;
    uint32_t product_type = 0;
    uint32_t glsl_set = 0;
    bool import_glsl = false;
    bool uses_half_bits = false;
    bool software_half_replay = false;
    explicit Builder(uint32_t bound, uint32_t storage_class) : next(bound), storage(storage_class) {
        void_type = type(spv::OpTypeVoid, {});
        boolean = type(spv::OpTypeBool, {});
        u32 = type(spv::OpTypeInt, {32, 0});
        i32 = type(spv::OpTypeInt, {32, 1});
        f32 = type(spv::OpTypeFloat, {32});
        v3uint = vector_type(u32, 3);
        fn_type = type(spv::OpTypeFunction, {void_type});
    }
    uint32_t id() {
        return next++;
    }
    uint32_t u32_pair_type() {
        return vector_type(u32, 2);
    }
    uint32_t vector_type(uint32_t element, uint32_t count) {
        auto& vector = vectors[{element, count}];
        if (!vector) vector = type(spv::OpTypeVector, {element, count});
        return vector;
    }
    uint32_t type(uint32_t op, Words args) {
        auto n = id();
        args.insert(args.begin(), n);
        put(declarations, op, args);
        return n;
    }
    uint32_t pointer(uint32_t sc, uint32_t t) {
        auto key = std::make_pair(sc, t);
        auto it = pointers.find(key);
        if (it != pointers.end())
            return it->second;
        return pointers[key] = type(spv::OpTypePointer, {sc, t});
    }
    uint32_t constant(uint32_t v) {
        auto it = constants.find(v);
        if (it != constants.end())
            return it->second;
        const auto n = id();
        put(declarations, spv::OpConstant, {u32, n, v});
        return constants[v] = n;
    }
    uint32_t op(uint32_t code, uint32_t t, Words args) {
        const auto n = id();
        args.insert(args.begin(), {t, n});
        put(body, code, args);
        return n;
    }
    uint32_t unary(uint32_t code, uint32_t t, uint32_t a) {
        return op(code, t, {a});
    }
    uint32_t binary(uint32_t code, uint32_t t, uint32_t a, uint32_t b) {
        return op(code, t, {a, b});
    }
    uint32_t add(uint32_t a, uint32_t b) {
        return binary(spv::OpIAdd, u32, a, b);
    }
    uint32_t mul(uint32_t a, uint32_t b) {
        return binary(spv::OpIMul, u32, a, b);
    }
    uint32_t load(uint32_t t, uint32_t ptr) {
        return unary(spv::OpLoad, t, ptr);
    }
    void store(uint32_t ptr, uint32_t value) {
        put(body, spv::OpStore, {ptr, value});
    }
    uint32_t access(uint32_t sc, uint32_t t, uint32_t base, Words indices) {
        indices.insert(indices.begin(), base);
        return op(spv::OpAccessChain, pointer(sc, t), indices);
    }
    uint32_t word(uint32_t index) {
        return load(u32, access(storage, u32, inputs, {constant(0), index}));
    }
    uint32_t param(uint32_t index) {
        return word(constant(index));
    }
    uint32_t raw(uint32_t byte_offset, uint32_t bits, uint32_t buffer = 0) {
        const auto index = binary(spv::OpShiftRightLogical, u32, byte_offset, constant(2));
        auto value = buffer ? load(u32, access(storage, u32, buffer, {constant(0), index})) : word(index);
        const auto shift =
            mul(binary(spv::OpBitwiseAnd, u32, byte_offset, constant(3)), constant(8));
        value = binary(spv::OpShiftRightLogical, u32, value, shift);
        if (bits < 32)
            value = binary(spv::OpBitwiseAnd, u32, value, constant((1u << bits) - 1));
        return value;
    }
    uint32_t bounded_raw(uint32_t base, uint32_t length, uint32_t element, uint32_t stride,
                         uint32_t offset, uint32_t bits, uint32_t width = 0, uint32_t extra_valid = 0,
                         uint32_t buffer = 0) {
        if (!product_type) product_type = type(spv::OpTypeStruct, {u32, u32});
        const auto product = op(spv::OpUMulExtended, product_type, {element, stride});
        const auto low = op(spv::OpCompositeExtract, u32, {product, 0});
        const auto high = op(spv::OpCompositeExtract, u32, {product, 1});
        const auto relative = add(low, constant(offset));
        auto valid = binary(spv::OpIEqual, boolean, high, constant(0));
        auto require = [&](uint32_t condition) { valid = binary(spv::OpLogicalAnd, boolean, valid, condition); };
        require(binary(spv::OpUGreaterThanEqual, boolean, relative, low));
        if (!width) width = constant(bits / 8);
        require(binary(spv::OpULessThanEqual, boolean, width, length));
        require(binary(spv::OpULessThanEqual, boolean, relative,
                       binary(spv::OpISub, u32, length, width)));
        if (extra_valid) require(extra_valid);
        // Invalid accesses read a safe first word, then select zero. Selecting
        // only the result after an unchecked load would still access bad memory.
        const auto address = op(spv::OpSelect, u32, {valid, add(base, relative), constant(0)});
        return op(spv::OpSelect, u32, {valid, raw(address, bits, buffer), constant(0)});
    }
    uint32_t float_zero() {
        const auto n = id();
        put(declarations, spv::OpConstant, {f32, n, 0});
        return n;
    }
    uint32_t floating_constant(uint32_t target_type, float value) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        return unary(spv::OpBitcast, target_type, constant(bits));
    }
    uint32_t glsl(uint32_t type, GLSLstd450 instruction, Words args) {
        if (!glsl_set) {
            glsl_set = id();
            import_glsl = true;
        }
        args.insert(args.begin(), {glsl_set, uint32_t(instruction)});
        return op(spv::OpExtInst, type, std::move(args));
    }
    uint32_t buffer(uint32_t set, uint32_t binding, bool readonly) {
        const auto array = type(spv::OpTypeRuntimeArray, {u32});
        put(annotations, spv::OpDecorate, {array, spv::DecorationArrayStride, 4});
        const auto block = type(spv::OpTypeStruct, {array});
        put(annotations, spv::OpDecorate,
            {block, storage == spv::StorageClassUniform ? spv::DecorationBufferBlock
                                                        : spv::DecorationBlock});
        put(annotations, spv::OpMemberDecorate, {block, 0, spv::DecorationOffset, 0});
        const auto ptr = pointer(storage, block), var = id();
        put(declarations, spv::OpVariable, {ptr, var, storage});
        put(annotations, spv::OpDecorate, {var, spv::DecorationDescriptorSet, set});
        put(annotations, spv::OpDecorate, {var, spv::DecorationBinding, binding});
        if (readonly)
            put(annotations, spv::OpDecorate, {var, spv::DecorationNonWritable});
        return var;
    }
};
enum class ScalarKind { Float, UInt, SInt };
ScalarKind scalar_kind(const Inst& type) {
    if (type.op() == spv::OpTypeFloat) return ScalarKind::Float;
    return type.w[3] ? ScalarKind::SInt : ScalarKind::UInt;
}
spv::Op convert_width(ScalarKind kind) {
    return kind == ScalarKind::Float ? spv::OpFConvert : kind == ScalarKind::SInt ? spv::OpSConvert : spv::OpUConvert;
}
uint32_t carrier_type(const Builder& b, ScalarKind kind) {
    return kind == ScalarKind::Float ? b.f32 : kind == ScalarKind::SInt ? b.i32 : b.u32;
}
struct Leaf {
    uint32_t variable, type;
    Words path;
    uint32_t words = 1;
    uint32_t width = 32;
    ScalarKind kind = ScalarKind::UInt;
};

uint32_t packed_word_count(const std::vector<Leaf>& fields) {
    uint32_t count = 0;
    for (const auto& field : fields)
        count += field.words;
    return count;
}

uint32_t half_to_float(Builder& b, uint32_t value, uint32_t type);
uint32_t half_from_bits(Builder& b, uint32_t type, uint32_t bits) {
    if (b.software_half_replay)
        return b.unary(spv::OpFConvert, type, half_to_float(b, bits, b.f32));
    b.uses_half_bits = true;
    const auto pair = b.unary(spv::OpBitcast, b.vector_type(type, 2), bits);
    return b.op(spv::OpCompositeExtract, type, {pair, 0});
}

template<class Write> void pack_interface_value(Builder& b, const Leaf& field, uint32_t value, Write write) {
    if (field.width == 16) {
        if (field.kind == ScalarKind::Float) {
            b.uses_half_bits = true;
            // The first lane maps to the low 16 bits; no integer 16-bit type is needed.
            const auto pair = b.op(spv::OpCompositeConstruct, b.vector_type(field.type, 2), {value, value});
            const auto bits = b.unary(spv::OpBitcast, b.u32, pair);
            write(0, b.binary(spv::OpBitwiseAnd, b.u32, bits, b.constant(0xffff)));
            return;
        }
        const auto carrier = carrier_type(b, field.kind);
        const auto extended = b.unary(convert_width(field.kind), carrier, value);
        write(0, carrier == b.u32 ? extended : b.unary(spv::OpBitcast, b.u32, extended));
        return;
    }
    if (field.words == 1) {
        write(0, field.type == b.u32 ? value : b.unary(spv::OpBitcast, b.u32, value));
        return;
    }
    const auto pair = b.unary(spv::OpBitcast, b.u32_pair_type(), value);
    for (uint32_t word = 0; word < 2; ++word)
        write(word, b.op(spv::OpCompositeExtract, b.u32, {pair, word}));
}

template<class Read> uint32_t unpack_interface_value(Builder& b, const Leaf& field, Read read) {
    const auto low = read(0);
    if (field.width == 16) {
        if (field.kind == ScalarKind::Float) return half_from_bits(b, field.type, low);
        const auto carrier = carrier_type(b, field.kind);
        const auto extended = carrier == b.u32 ? low : b.unary(spv::OpBitcast, carrier, low);
        return b.unary(convert_width(field.kind), field.type, extended);
    }
    if (field.words == 1)
        return field.type == b.u32 ? low : b.unary(spv::OpBitcast, field.type, low);
    const auto pair = b.op(spv::OpCompositeConstruct, b.u32_pair_type(), {low, read(1)});
    return b.unary(spv::OpBitcast, field.type, pair);
}

template<class Read> uint32_t unpack_interface_group(Builder& b, const std::vector<Leaf>& fields, uint32_t first,
    uint32_t count, uint32_t type, uint32_t& offset, Read read) {
    Words values;
    const auto& first_field = fields[first];
    // Integer replay can use a width conversion directly into the output
    // vector without needing Int16 arithmetic in a storage-only shader.
    const bool convert_vector = count > 1 && first_field.width == 16 &&
        (first_field.kind != ScalarKind::Float || b.software_half_replay);
    const auto carrier = carrier_type(b, first_field.kind);
    for (uint32_t i = 0; i < count; ++i) {
        const auto& field = fields[first + i];
        if (convert_vector) {
            const auto bits = read(offset);
            if (first_field.kind == ScalarKind::Float)
                values.push_back(half_to_float(b, bits, carrier));
            else
                values.push_back(carrier == b.u32 ? bits : b.unary(spv::OpBitcast, carrier, bits));
        } else {
            values.push_back(unpack_interface_value(b, field, [&](uint32_t word) { return read(offset + word); }));
        }
        offset += field.words;
    }
    if (count == 1) return values[0];
    const auto vector = b.op(spv::OpCompositeConstruct, convert_vector ? b.vector_type(carrier, count) : type,
                             std::move(values));
    return convert_vector ? b.unary(convert_width(first_field.kind), type, vector) : vector;
}
struct InterfaceDecoration {
    uint32_t location = UINT32_MAX, builtin = UINT32_MAX, component = 0;
};
struct VertexInput {
    Leaf field;
    uint32_t location, component, scalar, components;
    bool wide;
};
struct Lowering {
    std::vector<Inst> ins;
    std::unordered_map<uint32_t, Inst> defs;
    std::map<uint32_t, uint32_t> builtin, location;
    std::set<uint32_t> interfaces, io_types, globals;
    std::vector<Leaf> leaves;
    std::map<uint32_t, InterfaceDecoration> interface_variables;
    std::map<std::pair<uint32_t, uint32_t>, InterfaceDecoration> interface_members;
    uint32_t entry_id = 0;
    void flatten(uint32_t var, uint32_t type, Words path, unsigned depth = 0) {
        if (depth > 16 || leaves.size() > 256)
            throw std::runtime_error("vertex output interface is too large");
        const auto &d = defs.at(type);
        const auto &w = d.w;
        if (d.op() == spv::OpTypeFloat || d.op() == spv::OpTypeInt) {
            if (w[2] != 16 && w[2] != 32 && w[2] != 64)
                throw std::runtime_error("stage interface scalar width must be 16, 32 or 64 bits");
            leaves.push_back({var, type, path, w[2] == 64 ? 2u : 1u, w[2], scalar_kind(d)});
            return;
        }
        uint32_t count = 0;
        if (d.op() == spv::OpTypeVector || d.op() == spv::OpTypeMatrix)
            count = w[3];
        else if (d.op() == spv::OpTypeArray) {
            const auto &c = defs.at(w[3]);
            if (c.op() != spv::OpConstant)
                throw std::runtime_error("specialization-sized output arrays are unsupported");
            count = c.w[3];
        } else if (d.op() == spv::OpTypeStruct)
            count = uint32_t(w.size() - 2);
        else
            throw std::runtime_error("unsupported vertex output type");
        if (count > 128)
            throw std::runtime_error("vertex output array is too large");
        for (uint32_t i = 0; i < count; ++i) {
            auto p = path;
            p.push_back(i);
            flatten(var, d.op() == spv::OpTypeStruct ? w[2 + i] : w[2], p, depth + 1);
        }
    }
    void mark_type(uint32_t t) {
        if (!io_types.insert(t).second)
            return;
        const auto &d = defs.at(t);
        if (d.op() == spv::OpTypeStruct)
            for (size_t i = 2; i < d.w.size(); ++i)
                mark_type(d.w[i]);
        else if (d.op() == spv::OpTypeArray || d.op() == spv::OpTypeVector ||
                 d.op() == spv::OpTypeMatrix)
            mark_type(d.w[2]);
    }
};
bool declares_capability(const Lowering& module, spv::Capability capability) {
    return std::any_of(module.ins.begin(), module.ins.end(), [&](const auto& inst) {
        return inst.op() == spv::OpCapability && inst.w[1] == uint32_t(capability);
    });
}
bool feedback_decoration(uint32_t decoration) {
    return decoration == spv::DecorationXfbBuffer || decoration == spv::DecorationXfbStride ||
           decoration == spv::DecorationOffset || decoration == spv::DecorationStream;
}
std::vector<std::pair<uint32_t, uint32_t>> feedback_primitive_bytes(const Lowering& module, uint32_t vertices) {
    struct Layout {
        uint32_t buffer = UINT32_MAX, stride = 0;
        bool offset = false;
    };
    std::map<uint32_t, Layout> variables;
    std::map<std::pair<uint32_t, uint32_t>, Layout> members;
    for (const auto& inst : module.ins) {
        const bool member = inst.op() == spv::OpMemberDecorate;
        if (!member && inst.op() != spv::OpDecorate) continue;
        const auto& w = inst.w;
        const auto at = member ? 3u : 2u;
        if (w.size() <= at + 1 || !feedback_decoration(w[at])) continue;
        auto& layout = member ? members[{w[1], w[2]}] : variables[w[1]];
        switch (w[at]) {
        case spv::DecorationXfbBuffer: layout.buffer = w[at + 1]; break;
        case spv::DecorationXfbStride: layout.stride = w[at + 1]; break;
        case spv::DecorationOffset: layout.offset = true; break;
        default: break;
        }
    }
    std::map<uint32_t, uint32_t> bytes;
    const auto add = [&](const Layout& layout) {
        if (layout.offset && layout.buffer != UINT32_MAX && layout.stride)
            bytes[layout.buffer] = layout.stride * vertices;
    };
    for (auto id : module.interfaces) {
        const auto& var = module.defs.at(id);
        if (var.w[3] != spv::StorageClassOutput) continue;
        const auto layout = variables[id];
        add(layout);
        const auto type = module.defs.at(var.type).w[3];
        for (auto it = members.lower_bound({type, 0}); it != members.end() && it->first.first == type; ++it) {
            auto effective = it->second;
            if (effective.buffer == UINT32_MAX) effective.buffer = layout.buffer;
            if (!effective.stride) effective.stride = layout.stride;
            add(effective);
        }
    }
    return {bytes.begin(), bytes.end()};
}
VertexStore16BitArithmetic software_16bit(const Lowering& module, VertexStore16BitArithmetic arithmetic) {
    VertexStore16BitArithmetic software;
    for (const auto id : module.io_types) {
        const auto& type = module.defs.at(id);
        if (type.op() == spv::OpTypeFloat && type.w[2] == 16 && !arithmetic.float16)
            software.float16 = !declares_capability(module, spv::CapabilityFloat16);
        if (type.op() == spv::OpTypeInt && type.w[2] == 16 && !arithmetic.int16)
            software.int16 = !declares_capability(module, spv::CapabilityInt16);
    }
    return software;
}
void add_16bit_capabilities(const Lowering& module, VertexStore16BitArithmetic arithmetic,
                           const Builder& b, bool compute, Words& prefix) {
    bool needs_float = b.uses_half_bits, needs_int = false;
    if (compute)
        for (const auto id : module.io_types) {
            const auto& type = module.defs.at(id);
            if (type.op() == spv::OpTypeFloat && type.w[2] == 16) needs_float = true;
            if (type.op() == spv::OpTypeInt && type.w[2] == 16) needs_int = true;
        }
    const auto add = [&](bool needed, bool available, spv::Capability capability, const char* error) {
        if (!needed || declares_capability(module, capability)) return;
        // Compute modules are legalized before validation when hardware lacks the capability.
        if (!available && !compute) throw std::runtime_error(error);
        put(prefix, spv::OpCapability, {capability});
    };
    add(needs_float, arithmetic.float16, spv::CapabilityFloat16, "16-bit float interface transport requires shaderFloat16");
    add(needs_int, arithmetic.int16, spv::CapabilityInt16, "16-bit interface compute storage requires shaderInt16");
}
void record_interface_decoration(Lowering& module, const Inst& inst) {
    const auto& w = inst.w;
    const bool member = inst.op() == spv::OpMemberDecorate;
    if ((!member && inst.op() != spv::OpDecorate) || w.size() < (member ? 5 : 4)) return;
    const auto kind = w[member ? 3 : 2];
    if (kind != spv::DecorationBuiltIn && kind != spv::DecorationLocation &&
        kind != spv::DecorationComponent)
        return;
    auto& decoration = member ? module.interface_members[{w[1], w[2]}]
                              : module.interface_variables[w[1]];
    const auto value = w[member ? 4 : 3];
    if (kind == spv::DecorationBuiltIn) decoration.builtin = value;
    if (kind == spv::DecorationLocation) decoration.location = value;
    if (kind == spv::DecorationComponent) decoration.component = value;
}

uint32_t collect_vertex_inputs(const Lowering& module, uint32_t variable, uint32_t type, Words& path,
                               uint32_t location, uint32_t component, std::vector<VertexInput>& inputs) {
    const auto& declaration = module.defs.at(type);
    const auto& w = declaration.w;
    if (path.size() > 16 || inputs.size() >= 256)
        throw std::runtime_error("vertex input interface is too large");
    if (declaration.op() == spv::OpTypeArray || declaration.op() == spv::OpTypeMatrix) {
        uint32_t count = w[3];
        if (declaration.op() == spv::OpTypeArray) {
            const auto& length = module.defs.at(count);
            if (length.op() != spv::OpConstant || length.w.size() != 4)
                throw std::runtime_error("vertex input arrays require a fixed 32-bit length");
            count = length.w[3];
        }
        if (!count || count > 256)
            throw std::runtime_error("vertex input array is too large");
        uint32_t extent = 0;
        path.push_back(0);
        for (uint32_t i = 0; i < count; ++i) {
            path.back() = i;
            if (extent > UINT32_MAX - location)
                throw std::runtime_error("vertex input location overflows");
            extent += collect_vertex_inputs(module, variable, w[2], path, location + extent, component, inputs);
        }
        path.pop_back();
        return extent;
    }
    const bool vector = declaration.op() == spv::OpTypeVector;
    const auto scalar = vector ? w[2] : type;
    const auto components = vector ? w[3] : 1u;
    const auto& scalar_type = module.defs.at(scalar);
    if ((scalar_type.op() != spv::OpTypeInt && scalar_type.op() != spv::OpTypeFloat) ||
        (scalar_type.w[2] != 16 && scalar_type.w[2] != 32 && scalar_type.w[2] != 64))
        throw std::runtime_error("vertex fetch requires 16-, 32- or 64-bit numeric inputs");
    const bool wide = scalar_type.w[2] == 64;
    if (component > 3 || (wide && (component & 1)) ||
        component / (wide ? 2u : 1u) + components > 4)
        throw std::runtime_error("vertex fetch components exceed the attribute locations");
    inputs.push_back({{variable, type, path}, location, component, scalar, components, wide});
    return (component + (wide ? 2u : 1u) * components + 3) / 4;
}

bool spills_into_next_vertex_location(VkFormat format) {
    return format >= VK_FORMAT_R64G64B64_UINT && format <= VK_FORMAT_R64G64B64A64_SFLOAT;
}
bool can_read_previous_vertex_location(const VertexInput& input) {
    return input.wide && input.location && input.component / 2 + input.components <= 2;
}
uint32_t interface_word_extent(const Lowering& module, uint32_t type, bool builtin) {
    const auto& declaration = module.defs.at(type);
    const auto& w = declaration.w;
    switch (declaration.op()) {
    case spv::OpTypeInt:
    case spv::OpTypeFloat:
        return builtin && w[2] == 64 ? 2u : 1u;
    case spv::OpTypeVector: {
        const auto words = w[3] * interface_word_extent(module, w[2], true);
        return builtin ? words : (words + 3) / 4;
    }
    case spv::OpTypeArray:
        return module.defs.at(w[3]).w[3] * interface_word_extent(module, w[2], builtin);
    case spv::OpTypeMatrix:
        return w[3] * interface_word_extent(module, w[2], builtin);
    case spv::OpTypeStruct: {
        uint32_t extent = 0;
        for (size_t i = 2; i < w.size(); ++i)
            extent += interface_word_extent(module, w[i], builtin);
        return extent;
    }
    default:
        return 0;
    }
}
VertexStoreInterfaceWord describe_interface_word(const Lowering& module, const Leaf& leaf,
                                                 size_t skip = 0, uint32_t word = 0) {
    uint32_t type = module.defs.at(module.defs.at(leaf.variable).type).w[3];
    InterfaceDecoration address;
    const auto variable = module.interface_variables.find(leaf.variable);
    if (variable != module.interface_variables.end()) address = variable->second;
    for (size_t i = 0; i < leaf.path.size(); ++i) {
        const auto& d = module.defs.at(type);
        const auto n = leaf.path[i];
        if (d.op() == spv::OpTypeStruct) {
            const auto member = module.interface_members.find({type, n});
            if (member != module.interface_members.end() &&
                (member->second.builtin != UINT32_MAX || member->second.location != UINT32_MAX)) {
                address = member->second;
            } else if (address.builtin != UINT32_MAX || address.location != UINT32_MAX) {
                const bool builtin = address.builtin != UINT32_MAX;
                uint32_t extent = 0;
                for (uint32_t previous = 0; previous < n; ++previous)
                    extent += interface_word_extent(module, d.w[2 + previous], builtin);
                (builtin ? address.component : address.location) += extent;
                if (!builtin) address.component = 0;
            }
            type = d.w[2 + n];
        } else {
            type = d.w[2];
            if (i < skip) continue;
            if (d.op() == spv::OpTypeVector) {
                address.component += n * interface_word_extent(module, type, true);
            } else if (address.builtin != UINT32_MAX) {
                address.component += n * interface_word_extent(module, type, true);
            } else if (address.location != UINT32_MAX) {
                address.location += n * interface_word_extent(module, type, false);
            }
        }
    }
    const auto& scalar = module.defs.at(leaf.type);
    const uint32_t kind = scalar.op() == spv::OpTypeFloat ? 1u : 2u + scalar.w[3];
    const uint32_t format = kind + (leaf.width == 64 ? 3u : leaf.width == 16 ? 6u : 0u);
    address.component += word;
    if (address.builtin == UINT32_MAX && address.location != UINT32_MAX) {
        address.location += address.component / 4;
        address.component %= 4;
    }
    return {address.location, address.builtin, address.component, format};
}
void describe_interface(const Lowering& module, const std::vector<Leaf>& fields,
                        std::vector<VertexStoreInterfaceWord>& result, size_t skip = 0) {
    result.reserve(packed_word_count(fields));
    for (const auto& field : fields)
        for (uint32_t word = 0; word < field.words; ++word)
            result.push_back(describe_interface_word(module, field, skip, word));
}
spv_result_t parse_inst(void *data, const spv_parsed_instruction_t *i) {
    auto &l = *static_cast<Lowering *>(data);
    Inst inst{{i->words, i->words + i->num_words}, i->result_id, i->type_id};
    for (uint32_t n = 0; n < i->num_operands; ++n) {
        const auto &operand = i->operands[n];
        if (operand.type == SPV_OPERAND_TYPE_ID)
            inst.references.push_back(i->words[operand.offset]);
        if (operand.type == SPV_OPERAND_TYPE_ID || operand.type == SPV_OPERAND_TYPE_TYPE_ID)
            inst.id_offsets.push_back(operand.offset);
    }
    l.ins.push_back(inst);
    if (i->result_id)
        l.defs.emplace(i->result_id, inst);
    return SPV_SUCCESS;
}
void reuse_module_types(Builder &b, const Lowering &l, bool compute,
                        uint32_t output_storage = spv::StorageClassPrivate) {
    // Reuse existing scalar types: SPIR-V forbids duplicate non-aggregate types.
    for (const auto &i : l.ins) {
        if (i.op() == spv::OpTypeVoid)
            b.void_type = i.result;
        if (i.op() == spv::OpTypeBool)
            b.boolean = i.result;
        if (i.op() == spv::OpTypeInt && i.w[2] == 32)
            (i.w[3] ? b.i32 : b.u32) = i.result;
        if (i.op() == spv::OpTypeFloat && i.w[2] == 32)
            b.f32 = i.result;
    }
    // Builder's initial scalar declarations are regenerated below after deduplication.
    b.declarations.clear();
    b.pointers.clear();
    b.vectors.clear();
    std::set<uint32_t> existing;
    for (const auto &i : l.ins)
        existing.insert(i.result);
    for (auto item :
         {std::make_pair(b.void_type, spv::OpTypeVoid),
          std::make_pair(b.boolean, spv::OpTypeBool), std::make_pair(b.u32, spv::OpTypeInt),
          std::make_pair(b.i32, spv::OpTypeInt), std::make_pair(b.f32, spv::OpTypeFloat)}) {
        if (existing.count(item.first))
            continue;
        Words args{item.first};
        if (item.second == spv::OpTypeInt)
            args.insert(args.end(), {32, item.first == b.i32 ? 1u : 0u});
        if (item.second == spv::OpTypeFloat)
            args.push_back(32);
        put(b.declarations, item.second, args);
    }
    b.v3uint = 0;
    b.fn_type = 0;
    for (const auto &i : l.ins) {
        if (i.op() == spv::OpTypeVector)
            b.vectors[{i.w[2], i.w[3]}] = i.result;
        if (i.op() == spv::OpTypeVector && i.w[2] == b.u32 && i.w[3] == 3)
            b.v3uint = i.result;
        if (i.op() == spv::OpTypeFunction && i.w.size() == 3 && i.w[2] == b.void_type)
            b.fn_type = i.result;
        if (i.op() == spv::OpTypePointer) {
            auto sc = i.w[2];
            if (compute && sc == spv::StorageClassOutput)
                sc = output_storage;
            if (compute && sc == spv::StorageClassInput)
                sc = spv::StorageClassPrivate;
            b.pointers[{sc, i.w[3]}] = i.result;
        }
    }
    if (!b.v3uint)
        b.v3uint = b.vector_type(b.u32, 3);
    if (!b.fn_type)
        b.fn_type = b.type(spv::OpTypeFunction, {b.void_type});
}
bool validate(const Words &code, std::string &error) {
    spv_target_env env = code[1] >= 0x10600   ? SPV_ENV_VULKAN_1_3
                         : code[1] >= 0x10500 ? SPV_ENV_VULKAN_1_2
                         : code[1] == 0x10400 ? SPV_ENV_VULKAN_1_1_SPIRV_1_4
                         : code[1] > 0x10000  ? SPV_ENV_VULKAN_1_1
                                              : SPV_ENV_VULKAN_1_0;
    spvtools::SpirvTools tools(env);
    tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &,
                                 const char *message) { error = message; });
    return tools.Validate(code);
}
uint32_t half_to_float(Builder& b, uint32_t value, uint32_t type) {
    const auto sign = b.binary(spv::OpShiftLeftLogical, b.u32,
        b.binary(spv::OpBitwiseAnd, b.u32, value, b.constant(0x8000)), b.constant(16));
    const auto fraction = b.binary(spv::OpBitwiseAnd, b.u32, value, b.constant(0x3ff));
    const auto exponent = b.binary(spv::OpBitwiseAnd, b.u32,
        b.binary(spv::OpShiftRightLogical, b.u32, value, b.constant(10)), b.constant(31));
    const auto special = b.binary(spv::OpIEqual, b.boolean, exponent, b.constant(31));
    const auto biased = b.op(spv::OpSelect, b.u32, {special, b.constant(255), b.add(exponent, b.constant(112))});
    const auto normal = b.binary(spv::OpBitwiseOr, b.u32,
        b.binary(spv::OpShiftLeftLogical, b.u32, biased, b.constant(23)),
        b.binary(spv::OpShiftLeftLogical, b.u32, fraction, b.constant(13)));
    // Binary16 subnormals are exact normal binary32 numbers after scaling.
    const auto subnormal = b.unary(spv::OpBitcast, b.u32,
        b.binary(spv::OpFMul, type, b.unary(spv::OpConvertUToF, type, fraction),
            b.floating_constant(type, 0x1p-24f)));
    const auto magnitude = b.op(spv::OpSelect, b.u32,
        {b.binary(spv::OpIEqual, b.boolean, exponent, b.constant(0)), subnormal, normal});
    return b.unary(spv::OpBitcast, type, b.binary(spv::OpBitwiseOr, b.u32, sign, magnitude));
}

// Integer implementation of IEEE binary32 to binary16. The value is supplied
// as bits so the implementation also works on drivers without FP16 arithmetic.
uint32_t float_bits_to_half(Builder& b, uint32_t bits, uint32_t rounding, bool flush) {
    const auto c = [&](uint32_t value) { return b.constant(value); };
    const auto u = [&](spv::Op op, uint32_t x, uint32_t y) { return b.binary(op, b.u32, x, y); };
    const auto test = [&](spv::Op op, uint32_t x, uint32_t y) { return b.binary(op, b.boolean, x, y); };
    const auto select = [&](uint32_t cond, uint32_t yes, uint32_t no) {
        return b.op(spv::OpSelect, b.u32, {cond, yes, no});
    };
    const auto nonzero = [&](uint32_t n) { return test(spv::OpINotEqual, n, c(0)); };
    const auto sign = u(spv::OpBitwiseAnd, u(spv::OpShiftRightLogical, bits, c(16)), c(0x8000));
    const auto magnitude = u(spv::OpBitwiseAnd, bits, c(0x7fffffff));
    const auto exp = u(spv::OpShiftRightLogical, magnitude, c(23));
    const auto frac = u(spv::OpBitwiseAnd, magnitude, c(0x7fffff));
    const auto directed = rounding == spv::FPRoundingModeRTP ? test(spv::OpIEqual, sign, c(0)) : nonzero(sign);
    const auto rounded_shift = [&](uint32_t value, uint32_t shift) {
        const auto quotient = u(spv::OpShiftRightLogical, value, shift);
        if (rounding == spv::FPRoundingModeRTZ) return quotient;
        const auto mask = u(spv::OpISub, u(spv::OpShiftLeftLogical, c(1), shift), c(1));
        const auto discarded = u(spv::OpBitwiseAnd, value, mask);
        uint32_t increment;
        if (rounding == spv::FPRoundingModeRTE) {
            const auto halfway = u(spv::OpShiftRightLogical, u(spv::OpIAdd, mask, c(1)), c(1));
            const auto above = test(spv::OpUGreaterThan, discarded, halfway);
            const auto odd = nonzero(u(spv::OpBitwiseAnd, quotient, c(1)));
            increment = test(spv::OpLogicalOr, above,
                test(spv::OpLogicalAnd, test(spv::OpIEqual, discarded, halfway), odd));
        } else {
            increment = test(spv::OpLogicalAnd, nonzero(discarded), directed);
        }
        return u(spv::OpIAdd, quotient, select(increment, c(1), c(0)));
    };
    const auto normal = rounded_shift(u(spv::OpISub, magnitude, c(0x38000000)), c(13));
    const auto small = test(spv::OpULessThan, exp, c(102));
    const auto sub_range = test(spv::OpULessThan, exp, c(113));
    // Clamp the shift even when the subnormal result is not selected.
    const auto shift = select(small, c(24), select(sub_range, u(spv::OpISub, c(126), exp), c(14)));
    const auto sub = rounded_shift(u(spv::OpBitwiseOr, frac, c(0x800000)), shift);
    const auto tiny = (rounding == spv::FPRoundingModeRTP || rounding == spv::FPRoundingModeRTN) ?
        select(test(spv::OpLogicalAnd, directed, nonzero(magnitude)), c(1), c(0)) : c(0);
    auto result = select(sub_range, select(small, tiny, sub), normal);
    if (flush) result = select(test(spv::OpULessThan, result, c(0x400)), c(0), result);
    const auto overflow = rounding == spv::FPRoundingModeRTE ? c(0x7c00) :
        rounding == spv::FPRoundingModeRTZ ? c(0x7bff) : select(directed, c(0x7c00), c(0x7bff));
    result = select(test(spv::OpUGreaterThanEqual, exp, c(143)), overflow, result);
    const auto nan_payload = u(spv::OpBitwiseOr, u(spv::OpShiftRightLogical, frac, c(13)), c(0x200));
    const auto special = u(spv::OpBitwiseOr, c(0x7c00), select(nonzero(frac), nan_payload, c(0)));
    result = select(test(spv::OpIEqual, exp, c(255)), special, result);
    return u(spv::OpBitwiseOr, sign, result);
}

uint32_t signed_short(Builder& b, uint32_t bits) {
    const auto value = b.unary(spv::OpBitcast, b.i32, bits);
    const auto shifted = b.binary(spv::OpShiftLeftLogical, b.i32, value, b.constant(16));
    return b.binary(spv::OpShiftRightArithmetic, b.i32, shifted, b.constant(16));
}

uint32_t double_bits_for_half(Builder& b, uint32_t value) {
    // Binary16 rounding needs the first 24 significand bits and a sticky bit.
    // Truncate the double to that encoding without a rounded Float64 -> Float32 step.
    const auto c = [&](uint32_t n) { return b.constant(n); };
    const auto u = [&](spv::Op op, uint32_t x, uint32_t y) { return b.binary(op, b.u32, x, y); };
    const auto test = [&](spv::Op op, uint32_t x, uint32_t y) { return b.binary(op, b.boolean, x, y); };
    const auto select = [&](uint32_t cond, uint32_t yes, uint32_t no) {
        return b.op(spv::OpSelect, b.u32, {cond, yes, no});
    };
    const auto pair = b.unary(spv::OpBitcast, b.u32_pair_type(), value);
    const auto low = b.op(spv::OpCompositeExtract, b.u32, {pair, 0});
    const auto high = b.op(spv::OpCompositeExtract, b.u32, {pair, 1});
    const auto sign = u(spv::OpBitwiseAnd, high, c(0x80000000));
    const auto exp = u(spv::OpBitwiseAnd, u(spv::OpShiftRightLogical, high, c(20)), c(0x7ff));
    const auto sticky = select(test(spv::OpINotEqual, u(spv::OpBitwiseAnd, low, c(0x1fffffff)), c(0)), c(1), c(0));
    const auto fraction = u(spv::OpBitwiseOr,
        u(spv::OpShiftLeftLogical, u(spv::OpBitwiseAnd, high, c(0xfffff)), c(3)),
        u(spv::OpBitwiseOr, u(spv::OpShiftRightLogical, low, c(29)), sticky));
    const auto normal = u(spv::OpBitwiseOr, u(spv::OpShiftLeftLogical, u(spv::OpISub, exp, c(896)), c(23)), fraction);
    const auto nonzero = test(spv::OpINotEqual, u(spv::OpBitwiseOr, u(spv::OpBitwiseAnd, high, c(0x7fffffff)), low), c(0));
    const auto bounded = select(test(spv::OpULessThan, exp, c(998)), select(nonzero, c(1), c(0)),
        select(test(spv::OpUGreaterThan, exp, c(1038)), c(0x47800000), normal));
    const auto special = u(spv::OpBitwiseOr, c(0x7f800000), fraction);
    return u(spv::OpBitwiseOr, sign, select(test(spv::OpIEqual, exp, c(2047)), special, bounded));
}

void remove_unused_buffer_types(Words& code) {
    Lowering module;
    const auto context = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
    const auto parsed = spvBinaryParse(context, &module, code.data(), code.size(), nullptr, parse_inst, nullptr);
    spvContextDestroy(context);
    if (parsed != SPV_SUCCESS) throw std::runtime_error("cannot inspect legalized buffer type uses");
    const auto is_type = [](const Inst& inst) {
        return inst.op() >= spv::OpTypeVoid && inst.op() <= spv::OpTypeForwardPointer;
    };
    const auto is_annotation = [](const Inst& inst) {
        return inst.op() == spv::OpDecorate || inst.op() == spv::OpDecorateId || inst.op() == spv::OpMemberDecorate;
    };
    std::set<uint32_t> live;
    Words pending;
    const auto add_types = [&](const Inst& inst) {
        for (const auto offset : inst.id_offsets) {
            const auto id = inst.w[offset];
            const auto found = module.defs.find(id);
            if (found != module.defs.end() && is_type(found->second) && live.insert(id).second)
                pending.push_back(id);
        }
    };
    for (const auto& inst : module.ins)
        if (!is_type(inst) && !is_annotation(inst)) add_types(inst);
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        add_types(module.defs.at(id));
    }
    code.resize(5);
    for (const auto& inst : module.ins) {
        if (is_type(inst) && !live.count(inst.result ? inst.result : inst.w[1])) continue;
        if (is_annotation(inst)) {
            const auto target = module.defs.find(inst.w[1]);
            if (target != module.defs.end() && is_type(target->second) && !live.count(inst.w[1])) continue;
        }
        code.insert(code.end(), inst.w.begin(), inst.w.end());
    }
}

void legalize_16bit_compute(Words& code, VertexStore16BitArithmetic software) {
    if (!software.float16 && !software.int16) return;
    Lowering module;
    const auto context = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
    const auto parsed = spvBinaryParse(context, &module, code.data(), code.size(), nullptr, parse_inst, nullptr);
    spvContextDestroy(context);
    if (parsed != SPV_SUCCESS) throw std::runtime_error("cannot parse compute shader for 16-bit legalization");
    Builder b(code[3], spv::StorageClassUniform);
    reuse_module_types(b, module, true);
    const auto narrow_scalar = [&](uint32_t type) {
        const auto& inst = module.defs.at(type);
        return (inst.op() == spv::OpTypeFloat || inst.op() == spv::OpTypeInt) && inst.w[2] == 16 &&
            (inst.op() == spv::OpTypeFloat ? software.float16 : software.int16);
    };
    const auto scalar_of = [&](uint32_t type) {
        const auto& inst = module.defs.at(type);
        return inst.op() == spv::OpTypeVector ? inst.w[2] : type;
    };
    const auto external_storage = [](uint32_t storage) {
        return storage == spv::StorageClassUniform || storage == spv::StorageClassStorageBuffer ||
            storage == spv::StorageClassPushConstant || storage == spv::StorageClassPhysicalStorageBuffer;
    };
    std::set<uint32_t> narrow_types;
    for (const auto& inst : module.ins) {
        switch (inst.op()) {
        case spv::OpTypeInt: case spv::OpTypeFloat:
            if (narrow_scalar(inst.result)) narrow_types.insert(inst.result);
            break;
        case spv::OpTypeVector: case spv::OpTypeMatrix: case spv::OpTypeArray: case spv::OpTypeRuntimeArray:
            if (narrow_types.count(inst.w[2])) narrow_types.insert(inst.result);
            break;
        case spv::OpTypeStruct:
            if (std::any_of(inst.w.begin() + 2, inst.w.end(), [&](uint32_t type) { return narrow_types.count(type); }))
                narrow_types.insert(inst.result);
            break;
        case spv::OpTypePointer:
            if (narrow_types.count(inst.w[3])) narrow_types.insert(inst.result);
            break;
        case spv::OpVariable:
            if (narrow_types.count(inst.type) && inst.w[3] != spv::StorageClassPrivate &&
                inst.w[3] != spv::StorageClassWorkgroup && inst.w[3] != spv::StorageClassFunction &&
                !external_storage(inst.w[3]))
                throw std::runtime_error("unsupported storage class for software 16-bit interfaces");
            break;
        default: break;
        }
    }

    // Shader-visible buffers keep their original layout. A separate type
    // tree uses storage-only UInt16 for affected fields, including half
    // fields, so copies to and from the 32-bit carriers preserve all bits.
    struct MatrixLayout { uint32_t stride = 0; bool row_major = false; };
    std::map<std::pair<uint32_t, uint32_t>, MatrixLayout> member_layouts;
    for (const auto& inst : module.ins) {
        if (inst.op() != spv::OpMemberDecorate) continue;
        const auto& w = inst.w;
        if (w[3] == spv::DecorationMatrixStride) member_layouts[{w[1], w[2]}].stride = w[4];
        if (w[3] == spv::DecorationRowMajor) member_layouts[{w[1], w[2]}].row_major = true;
    }
    const auto member_layout = [&](uint32_t structure, uint32_t index) {
        const auto found = member_layouts.find({structure, index});
        return found == member_layouts.end() ? MatrixLayout{} : found->second;
    };
    const auto matrix_array = [&](uint32_t id) {
        const Inst* type = &module.defs.at(id);
        while (type->op() == spv::OpTypeArray || type->op() == spv::OpTypeRuntimeArray)
            type = &module.defs.at(type->w[2]);
        return type->op() == spv::OpTypeMatrix && narrow_types.count(type->result);
    };
    std::set<uint32_t> matrix_types;
    for (const auto& inst : module.ins) {
        if (!narrow_types.count(inst.result)) continue;
        if (matrix_array(inst.result) || (inst.op() == spv::OpTypeStruct &&
            std::any_of(inst.w.begin() + 2, inst.w.end(), [&](uint32_t member) { return matrix_types.count(member); })))
            matrix_types.insert(inst.result);
        if ((inst.op() == spv::OpTypeArray || inst.op() == spv::OpTypeRuntimeArray) && matrix_types.count(inst.w[2]))
            matrix_types.insert(inst.result);
    }
    std::map<std::tuple<uint32_t, uint32_t, bool>, uint32_t> wire_types;
    std::map<uint32_t, uint32_t> wire_pointers;
    std::map<uint32_t, std::vector<Words>> wire_declarations;
    Words wire_annotations;
    uint32_t uint16 = 0;
    for (const auto& inst : module.ins)
        if (inst.op() == spv::OpTypeInt && inst.w[2] == 16 && !inst.w[3] && !narrow_types.count(inst.result)) {
            uint16 = inst.result;
            break;
        }
    std::function<uint32_t(uint32_t, MatrixLayout)> wire_type = [&](uint32_t id, MatrixLayout layout) -> uint32_t {
        if (!narrow_types.count(id)) return id;
        if (!matrix_array(id)) layout = {};
        const auto key = std::make_tuple(id, layout.stride, layout.row_major);
        if (const auto found = wire_types.find(key); found != wire_types.end()) return found->second;
        const auto& type = module.defs.at(id);
        const auto opcode = type.op();
        uint32_t clone;
        if (opcode == spv::OpTypeInt || opcode == spv::OpTypeFloat) {
            if (!uint16) uint16 = b.type(spv::OpTypeInt, {16, 0});
            clone = uint16;
        } else if (opcode == spv::OpTypeVector) {
            clone = b.vector_type(wire_type(type.w[2], {}), type.w[3]);
        } else if (opcode == spv::OpTypeMatrix) {
            if (!layout.stride) throw std::runtime_error("software 16-bit external matrix lacks MatrixStride");
            const auto& column = module.defs.at(type.w[2]);
            const auto vector = b.vector_type(wire_type(column.w[2], {}), layout.row_major ? type.w[3] : column.w[3]);
            const auto count = b.constant(layout.row_major ? column.w[3] : type.w[3]);
            clone = b.id();
            Words declaration;
            put(declaration, spv::OpTypeArray, {clone, vector, count});
            wire_declarations[id].push_back(std::move(declaration));
            put(wire_annotations, spv::OpDecorate, {clone, spv::DecorationArrayStride, layout.stride});
        } else if (opcode == spv::OpTypeArray || opcode == spv::OpTypeRuntimeArray || opcode == spv::OpTypeStruct) {
            auto declaration = type.w;
            clone = b.id();
            declaration[1] = clone;
            const size_t type_end = opcode == spv::OpTypeStruct ? declaration.size() : 3;
            for (size_t i = 2; i < type_end; ++i)
                declaration[i] = wire_type(declaration[i], opcode == spv::OpTypeStruct ?
                    member_layout(id, uint32_t(i - 2)) : layout);
            wire_declarations[id].push_back(std::move(declaration));
        } else {
            throw std::runtime_error("software 16-bit external nested pointers are unsupported");
        }
        wire_types.emplace(key, clone);
        return clone;
    };
    for (const auto& inst : module.ins)
        if (inst.op() == spv::OpTypePointer && external_storage(inst.w[2]) && narrow_types.count(inst.w[3]) &&
            !matrix_array(inst.w[3]))
            wire_pointers.emplace(inst.result, wire_type(inst.w[3], {}));

    std::map<uint32_t, uint32_t> aliases;
    const auto type_id = [&](uint32_t id) {
        const auto found = aliases.find(id);
        return found == aliases.end() ? id : found->second;
    };
    std::map<Words, uint32_t> signatures;
    for (const auto& inst : module.ins) {
        if (inst.op() == spv::OpTypeFloat || inst.op() == spv::OpTypeInt) {
            if (narrow_types.count(inst.result))
                aliases[inst.result] = inst.op() == spv::OpTypeInt && inst.w[3] ? b.i32 : b.u32;
        } else if (inst.op() == spv::OpTypeVector && narrow_types.count(inst.result)) {
            aliases[inst.result] = b.vector_type(type_id(inst.w[2]), inst.w[3]);
        } else if (inst.op() == spv::OpTypePointer || inst.op() == spv::OpTypeFunction) {
            Words signature{inst.op()};
            const auto wire = wire_pointers.find(inst.result);
            if (wire != wire_pointers.end()) {
                signature.insert(signature.end(), {inst.w[2], wire->second});
            } else {
                for (uint32_t i = 2; i < inst.w.size(); ++i)
                    signature.push_back(inst.op() == spv::OpTypePointer && i == 2 ? inst.w[i] : type_id(inst.w[i]));
            }
            const auto [existing, unique] = signatures.emplace(signature, inst.result);
            if (!unique) aliases[inst.result] = existing->second;
        }
    }

    struct ExternalAccess {
        uint32_t logical = 0, storage = 0, pointer = 0;
        MatrixLayout layout;
        // A row-major column is a view over several physical vectors.
        uint32_t matrix = 0, column = 0;
    };
    std::map<uint32_t, ExternalAccess> accesses;
    const auto get_access = [&](uint32_t id) -> ExternalAccess {
        if (const auto found = accesses.find(id); found != accesses.end()) return found->second;
        const auto value = module.defs.find(id);
        if (value == module.defs.end() || !value->second.type) return {};
        const auto& pointer = module.defs.at(value->second.type);
        if (pointer.op() != spv::OpTypePointer || !external_storage(pointer.w[2])) return {};
        return {pointer.w[3], pointer.w[2], id, {}, 0, 0};
    };
    Words access_types;
    const auto pointer_for = [&](uint32_t storage, uint32_t pointee) {
        const auto [entry, inserted] = signatures.emplace(Words{spv::OpTypePointer, storage, pointee}, 0);
        if (inserted) {
            entry->second = b.id();
            put(access_types, spv::OpTypePointer, {entry->second, storage, pointee});
        }
        return entry->second;
    };
    const auto access_chain = [&](const Inst& inst, ExternalAccess access, Words& body) {
        Words indices;
        for (size_t i = 4; i < inst.w.size(); ++i) {
            const auto index = inst.w[i];
            const auto& type = module.defs.at(access.logical);
            if (type.op() == spv::OpTypeMatrix && narrow_types.count(access.logical) && !access.layout.stride)
                throw std::runtime_error("software 16-bit matrix pointer has no explicit layout");
            if (access.matrix) {
                indices.insert(indices.end(), {index, access.column});
                access.logical = type.w[2];
                access.matrix = access.column = 0;
                access.layout = {};
            } else if (type.op() == spv::OpTypeStruct) {
                const auto& field = module.defs.at(index);
                if (field.op() != spv::OpConstant || field.w[3] >= type.w.size() - 2)
                    throw std::runtime_error("invalid matrix block member index");
                access.layout = member_layout(access.logical, field.w[3]);
                access.logical = type.w[2 + field.w[3]];
                indices.push_back(index);
            } else if (type.op() == spv::OpTypeMatrix && narrow_types.count(access.logical) && access.layout.row_major) {
                access.matrix = access.logical;
                access.column = index;
                access.logical = type.w[2];
            } else if (type.op() == spv::OpTypeArray || type.op() == spv::OpTypeRuntimeArray ||
                       type.op() == spv::OpTypeMatrix || type.op() == spv::OpTypeVector) {
                access.logical = type.w[2];
                indices.push_back(index);
                if (!matrix_array(access.logical)) access.layout = {};
            } else {
                throw std::runtime_error("unsupported matrix access chain");
            }
        }
        const auto pointee = wire_type(access.matrix ? access.matrix : access.logical, access.layout);
        const auto pointer = pointer_for(access.storage, pointee);
        Words operands{pointer, inst.result, access.pointer};
        operands.insert(operands.end(), indices.begin(), indices.end());
        put(body, indices.empty() ? spv::OpCopyObject : inst.op(), operands);
        access.pointer = inst.result;
        accesses.emplace(inst.result, access);
    };
    const auto matrix_transfer = [&](const Inst& inst, const ExternalAccess& access, Words& body) {
        if (!access.layout.stride) throw std::runtime_error("software 16-bit matrix pointer has no explicit layout");
        const bool load = inst.op() == spv::OpLoad;
        const auto matrix = access.matrix ? access.matrix : access.logical;
        const auto& declaration = module.defs.at(matrix);
        const auto column_type = declaration.w[2];
        const auto& column = module.defs.at(column_type);
        const auto scalar = wire_type(column.w[2], {});
        const auto pointer_type = pointer_for(access.storage, scalar);
        const auto carrier = type_id(column_type);
        const size_t first_access = load ? 4 : 3;
        Words memory(inst.w.begin() + first_access, inst.w.end());
        if (!memory.empty() && (memory[0] & spv::MemoryAccessAlignedMask)) memory[1] = std::min(memory[1], 2u);
        Words columns;
        b.body.clear();
        const auto count = access.matrix ? 1u : declaration.w[3];
        for (uint32_t col = 0; col < count; ++col) {
            const auto col_index = access.matrix ? access.column : b.constant(col);
            const auto source = load ? 0u : access.matrix ? inst.w[2] :
                b.op(spv::OpCompositeExtract, carrier, {inst.w[2], col});
            Words lanes;
            for (uint32_t row = 0; row < column.w[3]; ++row) {
                const auto row_index = b.constant(row);
                const auto pointer = b.op(spv::OpAccessChain, pointer_type, {access.pointer,
                    access.layout.row_major ? row_index : col_index, access.layout.row_major ? col_index : row_index});
                if (load) {
                    Words args{pointer};
                    args.insert(args.end(), memory.begin(), memory.end());
                    lanes.push_back(b.unary(spv::OpUConvert, b.u32, b.op(spv::OpLoad, scalar, std::move(args))));
                } else {
                    const auto bits = b.op(spv::OpCompositeExtract, b.u32, {source, row});
                    Words args{pointer, b.unary(spv::OpUConvert, scalar, bits)};
                    args.insert(args.end(), memory.begin(), memory.end());
                    put(b.body, spv::OpStore, args);
                }
            }
            if (load) columns.push_back(b.op(spv::OpCompositeConstruct, carrier, std::move(lanes)));
        }
        if (load) {
            if (access.matrix) put(b.body, spv::OpCopyObject, {carrier, inst.result, columns[0]});
            else {
                columns.insert(columns.begin(), {type_id(matrix), inst.result});
                put(b.body, spv::OpCompositeConstruct, columns);
            }
        }
        body.insert(body.end(), b.body.begin(), b.body.end());
    };

    bool flush = false;
    uint32_t rounding = spv::FPRoundingModeRTE;
    std::map<uint32_t, uint32_t> rounding_for;
    const auto narrow_convert = [&](const Inst& inst) {
        return inst.op() == spv::OpFConvert &&
            (narrow_types.count(inst.type) || narrow_types.count(module.defs.at(inst.w[3]).type));
    };
    for (const auto& inst : module.ins) {
        if (software.float16 && inst.op() == spv::OpExecutionMode && inst.w.size() == 4 && inst.w[3] == 16) {
            flush |= inst.w[2] == spv::ExecutionModeDenormFlushToZero;
            if (inst.w[2] == spv::ExecutionModeRoundingModeRTZ) rounding = spv::FPRoundingModeRTZ;
        }
        if (inst.op() == spv::OpDecorate && inst.w[2] == spv::DecorationFPRoundingMode &&
            narrow_convert(module.defs.at(inst.w[1]))) rounding_for[inst.w[1]] = inst.w[3];
    }

    Words prefix, hoisted, body;
    bool in_declarations = false;
    std::optional<size_t> functions_begin;
    const auto append_wire_declarations = [&](uint32_t id) {
        if (const auto found = wire_declarations.find(id); found != wire_declarations.end())
            for (const auto& declaration : found->second)
                body.insert(body.end(), declaration.begin(), declaration.end());
    };
    for (const auto& inst : module.ins) {
        const auto opcode = inst.op();
        const auto& w = inst.w;
        if (opcode == spv::OpFunction && !functions_begin) functions_begin = body.size();
        if (opcode >= spv::OpTypeVoid && opcode <= spv::OpTypeForwardPointer) in_declarations = true;
        if (opcode == spv::OpCapability && ((software.float16 && w[1] == spv::CapabilityFloat16) ||
            (software.int16 && w[1] == spv::CapabilityInt16))) continue;
        if (software.float16 && opcode == spv::OpExecutionMode && w.size() == 4 && w[3] == 16 &&
            (w[2] == spv::ExecutionModeDenormFlushToZero || w[2] == spv::ExecutionModeDenormPreserve ||
             w[2] == spv::ExecutionModeSignedZeroInfNanPreserve || w[2] == spv::ExecutionModeRoundingModeRTZ ||
             w[2] == spv::ExecutionModeRoundingModeRTE)) continue;
        if (aliases.count(inst.result)) continue;
        if ((opcode == spv::OpDecorate || opcode == spv::OpDecorateId) &&
            (aliases.count(w[1]) || (w[2] == spv::DecorationFPRoundingMode && rounding_for.count(w[1])))) continue;
        if ((opcode == spv::OpDecorate || opcode == spv::OpDecorateId || opcode == spv::OpMemberDecorate) &&
            wire_declarations.count(w[1])) {
            const bool replaced_matrix_decoration = opcode == spv::OpMemberDecorate &&
                (w[3] == spv::DecorationMatrixStride || w[3] == spv::DecorationRowMajor || w[3] == spv::DecorationColMajor) &&
                matrix_array(module.defs.at(w[1]).w[2 + w[2]]);
            if (!replaced_matrix_decoration)
                for (const auto& declaration : wire_declarations.at(w[1])) {
                    auto annotation = w;
                    annotation[1] = declaration[1];
                    prefix.insert(prefix.end(), annotation.begin(), annotation.end());
                }
            // Only the external clone carries the explicitly laid-out block.
            continue;
        }
        if (opcode == spv::OpTypeBool || opcode == spv::OpTypeInt || opcode == spv::OpTypeFloat || opcode == spv::OpTypeVector) {
            hoisted.insert(hoisted.end(), w.begin(), w.end());
            continue;
        }
        if (opcode == spv::OpTypeMatrix && narrow_types.count(inst.result)) {
            put(body, spv::OpTypeArray, {inst.result, type_id(w[2]), b.constant(w[3])});
            append_wire_declarations(inst.result);
            continue;
        }
        if (opcode == spv::OpAccessChain || opcode == spv::OpInBoundsAccessChain ||
            opcode == spv::OpPtrAccessChain || opcode == spv::OpInBoundsPtrAccessChain) {
            const auto access = get_access(w[3]);
            if (access.logical && (access.matrix || matrix_types.count(access.logical))) {
                if (opcode == spv::OpPtrAccessChain || opcode == spv::OpInBoundsPtrAccessChain)
                    throw std::runtime_error("pointer arithmetic for software 16-bit matrix layouts is unsupported");
                access_chain(inst, access, body);
                continue;
            }
        }
        if (opcode == spv::OpCopyObject) {
            if (const auto found = accesses.find(w[3]); found != accesses.end()) {
                auto access = found->second;
                const auto pointee = wire_type(access.matrix ? access.matrix : access.logical, access.layout);
                put(body, spv::OpCopyObject, {pointer_for(access.storage, pointee), inst.result, access.pointer});
                access.pointer = inst.result;
                accesses.emplace(inst.result, access);
                continue;
            }
        }
        if (opcode == spv::OpLoad || opcode == spv::OpStore) {
            const auto pointer = w[opcode == spv::OpLoad ? 3 : 1];
            const auto access = get_access(pointer);
            if (access.logical && (access.matrix || (narrow_types.count(access.logical) &&
                module.defs.at(access.logical).op() == spv::OpTypeMatrix))) {
                matrix_transfer(inst, access, body);
                continue;
            }
            const auto found = wire_pointers.find(module.defs.at(pointer).type);
            if (found != wire_pointers.end()) {
                const auto value_type = opcode == spv::OpLoad ? inst.type : module.defs.at(w[2]).type;
                const auto scalar = scalar_of(value_type);
                if (!narrow_scalar(scalar))
                    throw std::runtime_error("software 16-bit external loads and stores require a scalar or vector");
                const auto wire = found->second;
                auto access = w;
                b.body.clear();
                if (opcode == spv::OpStore) {
                    access[2] = b.unary(spv::OpUConvert, wire, w[2]);
                    body.insert(body.end(), b.body.begin(), b.body.end());
                    body.insert(body.end(), access.begin(), access.end());
                } else {
                    access[1] = wire;
                    access[2] = b.id();
                    body.insert(body.end(), access.begin(), access.end());
                    const auto destination = type_id(value_type);
                    if (type_id(scalar) == b.u32) {
                        put(b.body, spv::OpUConvert, {destination, inst.result, access[2]});
                    } else if (scalar == value_type) {
                        const auto bits = b.unary(spv::OpUConvert, b.u32, access[2]);
                        const auto value = signed_short(b, bits);
                        put(b.body, spv::OpCopyObject, {destination, inst.result, value});
                    } else {
                        const auto lanes = module.defs.at(value_type).w[3];
                        const auto bits = b.unary(spv::OpUConvert, b.vector_type(b.u32, lanes), access[2]);
                        Words values{destination, inst.result};
                        for (uint32_t i = 0; i < lanes; ++i) {
                            const auto lane = b.op(spv::OpCompositeExtract, b.u32, {bits, i});
                            values.push_back(signed_short(b, lane));
                        }
                        put(b.body, spv::OpCompositeConstruct, values);
                    }
                    body.insert(body.end(), b.body.begin(), b.body.end());
                }
                continue;
            }
        }
        if (opcode != spv::OpLoad && opcode != spv::OpStore)
            for (const auto offset : inst.id_offsets) {
                const auto access = accesses.find(w[offset]);
                if (access != accesses.end() && (access->second.matrix || matrix_array(access->second.logical)))
                    throw std::runtime_error("software 16-bit matrix pointers cannot escape their access chain");
            }
        if (opcode == spv::OpBitcast || opcode == spv::OpFConvert || opcode == spv::OpSConvert || opcode == spv::OpUConvert) {
            const auto source = module.defs.at(w[3]).type;
            const bool src_narrow = narrow_types.count(source) != 0;
            const bool dst_narrow = narrow_types.count(inst.type) != 0;
            if (src_narrow || dst_narrow) {
                b.body.clear();
                const auto destination = type_id(inst.type);
                auto save = [&](uint32_t value) { put(b.body, spv::OpCopyObject, {destination, inst.result, value}); };
                if (opcode == spv::OpBitcast) {
                    // The generated half pair bitcasts reinterpret two binary16 lanes as one word.
                    if (src_narrow && !dst_narrow && destination == b.u32) {
                        const auto low = b.op(spv::OpCompositeExtract, b.u32, {w[3], 0});
                        const auto high = b.op(spv::OpCompositeExtract, b.u32, {w[3], 1});
                        save(b.binary(spv::OpBitwiseOr, b.u32, low,
                            b.binary(spv::OpShiftLeftLogical, b.u32, high, b.constant(16))));
                    } else if (!src_narrow && dst_narrow && source == b.u32) {
                        const auto low = b.binary(spv::OpBitwiseAnd, b.u32, w[3], b.constant(0xffff));
                        const auto high = b.binary(spv::OpShiftRightLogical, b.u32, w[3], b.constant(16));
                        put(b.body, spv::OpCompositeConstruct, {destination, inst.result, low, high});
                    } else {
                        throw std::runtime_error("unsupported bitcast of a software 16-bit interface");
                    }
                } else {
                    const auto input_scalar = scalar_of(source);
                    const auto output_scalar = scalar_of(inst.type);
                    const auto type = type_id(output_scalar);
                    const auto lanes = module.defs.at(source).op() == spv::OpTypeVector ? module.defs.at(source).w[3] : 1u;
                    Words values;
                    for (uint32_t lane = 0; lane < lanes; ++lane) {
                        const auto value = lanes == 1 ? w[3] :
                            b.op(spv::OpCompositeExtract, type_id(input_scalar), {w[3], lane});
                        uint32_t converted;
                        if (opcode == spv::OpFConvert) {
                            if (dst_narrow) {
                                const auto mode = rounding_for.count(inst.result) ? rounding_for.at(inst.result) : rounding;
                                const auto bits = input_scalar == b.f32 ? b.unary(spv::OpBitcast, b.u32, value) :
                                    double_bits_for_half(b, value);
                                converted = float_bits_to_half(b, bits, mode, flush);
                            } else {
                                auto bits = value;
                                if (flush) {
                                    const auto abs = b.binary(spv::OpBitwiseAnd, b.u32, bits, b.constant(0x7fff));
                                    const auto subnormal = b.binary(spv::OpULessThan, b.boolean, abs, b.constant(0x400));
                                    const auto sign = b.binary(spv::OpBitwiseAnd, b.u32, bits, b.constant(0x8000));
                                    bits = b.op(spv::OpSelect, b.u32, {subnormal, sign, bits});
                                }
                                const auto floating = half_to_float(b, bits, b.f32);
                                converted = type == b.f32 ? floating : b.unary(spv::OpFConvert, type, floating);
                            }
                        } else if (dst_narrow) {
                            const auto width = module.defs.at(input_scalar).w[2];
                            const auto carrier = opcode == spv::OpSConvert ? b.i32 : b.u32;
                            const auto extended = width != 32 ? b.unary(opcode, carrier, value) : value;
                            const auto bits = (width == 32 ? input_scalar : carrier) == b.u32 ? extended :
                                b.unary(spv::OpBitcast, b.u32, extended);
                            converted = type == b.i32 ? signed_short(b, bits) :
                                b.binary(spv::OpBitwiseAnd, b.u32, bits, b.constant(0xffff));
                        } else {
                            const auto bits = type_id(input_scalar) == b.u32 ? value : b.unary(spv::OpBitcast, b.u32, value);
                            const bool is_signed = opcode == spv::OpSConvert;
                            const auto terminal = is_signed ? b.i32 : b.u32;
                            const auto extended = is_signed ? signed_short(b, bits) :
                                b.binary(spv::OpBitwiseAnd, b.u32, bits, b.constant(0xffff));
                            converted = module.defs.at(output_scalar).w[2] != 32 ? b.unary(opcode, type, extended) :
                                terminal == type ? extended : b.unary(spv::OpBitcast, type, extended);
                        }
                        values.push_back(converted);
                    }
                    if (lanes == 1) save(values[0]);
                    else {
                        values.insert(values.begin(), {destination, inst.result});
                        put(b.body, spv::OpCompositeConstruct, values);
                    }
                }
                body.insert(body.end(), b.body.begin(), b.body.end());
                continue;
            }
        }
        auto rewritten = w;
        for (uint32_t offset : inst.id_offsets) rewritten[offset] = type_id(w[offset]);
        if (opcode == spv::OpTypePointer)
            if (const auto wire = wire_pointers.find(inst.result); wire != wire_pointers.end())
                rewritten[3] = wire->second;
        auto& section = in_declarations ? body : prefix;
        section.insert(section.end(), rewritten.begin(), rewritten.end());
        append_wire_declarations(inst.result);
    }
    code.resize(5);
    code[3] = b.next;
    for (const auto* section : {&prefix, &wire_annotations, &hoisted, &b.declarations})
        code.insert(code.end(), section->begin(), section->end());
    const auto first_function = body.begin() + functions_begin.value_or(body.size());
    code.insert(code.end(), body.begin(), first_function);
    code.insert(code.end(), access_types.begin(), access_types.end());
    code.insert(code.end(), first_function, body.end());
    if (!wire_declarations.empty())
        remove_unused_buffer_types(code);
}
uint32_t component(Builder& b, uint32_t value, const FormatChannel& f, uint32_t target_type,
                   ScalarKind kind, uint32_t shared_exponent) {
    using Kind = FormatKind;
    const bool target_float = kind == ScalarKind::Float;
    if (f.kind == Kind::Float || f.kind == Kind::UFloat) {
        if (!target_float)
            throw std::runtime_error("floating vertex format bound to integer input");
        if (shared_exponent) {
            const auto scale_bits = b.binary(spv::OpShiftLeftLogical, b.u32,
                b.add(shared_exponent, b.constant(103)), b.constant(23)); // 127 - 24
            return b.binary(spv::OpFMul, target_type,
                b.unary(spv::OpConvertUToF, target_type, value),
                b.unary(spv::OpBitcast, target_type, scale_bits));
        }
        if (f.kind == Kind::UFloat)
            return half_to_float(b, b.binary(spv::OpShiftLeftLogical, b.u32, value,
                                             b.constant(15 - f.bits)), target_type);
        if (f.bits == 16)
            return half_to_float(b, value, target_type);
        return b.unary(spv::OpBitcast, target_type, value);
    }
    if (f.kind == Kind::UInt) {
        if (kind != ScalarKind::UInt)
            throw std::runtime_error("unsigned vertex format/input mismatch");
        return b.unary(spv::OpBitcast, target_type, value);
    }
    const bool signed_value = f.kind == Kind::SInt || f.kind == Kind::SNorm || f.kind == Kind::SScaled;
    uint32_t signed_id = 0;
    if (signed_value) {
        signed_id = b.unary(spv::OpBitcast, b.i32, value);
        if (f.bits < 32) {
            signed_id =
                b.binary(spv::OpShiftLeftLogical, b.i32, signed_id, b.constant(32 - f.bits));
            signed_id =
                b.binary(spv::OpShiftRightArithmetic, b.i32, signed_id, b.constant(32 - f.bits));
        }
    }
    if (f.kind == Kind::SInt) {
        if (kind != ScalarKind::SInt)
            throw std::runtime_error("signed vertex format/input mismatch");
        return b.unary(spv::OpBitcast, target_type, signed_id);
    }
    if (!target_float)
        throw std::runtime_error("normalized or scaled vertex format bound to integer input");
    const auto converted = b.unary(signed_value ? spv::OpConvertSToF : spv::OpConvertUToF,
                                   target_type, signed_value ? signed_id : value);
    if (f.kind == Kind::SScaled || f.kind == Kind::UScaled)
        return converted;
    const float scale = float(UINT32_MAX >> (32 - f.bits + uint32_t(signed_value)));
    const auto denominator = b.floating_constant(target_type, scale);
    auto normalized = b.binary(spv::OpFDiv, target_type, converted, denominator);
    if (signed_value) {
        const auto minus_one = b.unary(spv::OpBitcast, target_type, b.constant(0xbf800000));
        const auto less = b.binary(spv::OpFOrdLessThan, b.boolean, normalized, minus_one);
        normalized = b.op(spv::OpSelect, target_type, {less, minus_one, normalized});
    }
    if (f.kind == Kind::SRGB) {
        const auto c = [&](float x) { return b.floating_constant(target_type, x); };
        const auto low = b.binary(spv::OpFDiv, target_type, normalized, c(12.92f));
        const auto base = b.binary(spv::OpFDiv, target_type,
            b.binary(spv::OpFAdd, target_type, normalized, c(0.055f)), c(1.055f));
        const auto high = b.glsl(target_type, GLSLstd450Pow, {base, c(2.4f)});
        const auto linear = b.binary(spv::OpFOrdLessThanEqual, b.boolean, normalized, c(0.04045f));
        normalized = b.op(spv::OpSelect, target_type, {linear, low, high});
    }
    return normalized;
}
} // namespace

bool prepare_vertex_store_shader(const Words& source, VkShaderStageFlagBits stage, const char* entry,
                                 Words& prepared, std::string& error) {
    prepared.clear();
    uint32_t model;
    switch (stage) {
    case VK_SHADER_STAGE_VERTEX_BIT: model = spv::ExecutionModelVertex; break;
    case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: model = spv::ExecutionModelTessellationControl; break;
    case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: model = spv::ExecutionModelTessellationEvaluation; break;
    case VK_SHADER_STAGE_GEOMETRY_BIT: model = spv::ExecutionModelGeometry; break;
    case VK_SHADER_STAGE_FRAGMENT_BIT: model = spv::ExecutionModelFragment; break;
    default: error = "unsupported shader stage for vertex stores"; return false;
    }
    error = "invalid SPIR-V entry point declarations";
    if (!entry || source.size() < 5 || source[0] != spv::MagicNumber || source[3] > 1000000)
        return false;
    size_t match = 0;
    uint32_t entry_count = 0, function = 0;
    bool grouped = false;
    for (size_t i = 5; i < source.size();) {
        const auto size = source[i] >> 16;
        if (!size || size > source.size() - i) return false;
        const auto op = source[i] & 0xffffu;
        // All entry points and decoration groups precede types and functions.
        if (op == spv::OpFunction || (op >= spv::OpTypeVoid && op <= spv::OpTypeForwardPointer)) break;
        grouped |= op == spv::OpDecorationGroup;
        if (op == spv::OpEntryPoint) {
            if (size < 4) return false;
            ++entry_count;
            const auto* name = reinterpret_cast<const char*>(&source[i + 3]);
            if (!memchr(name, 0, sizeof(uint32_t) * (size - 3))) return false;
            if (source[i + 1] == model && !strcmp(name, entry)) {
                if (match) return false;
                match = i;
                function = source[i + 2];
            }
        }
        i += size;
    }
    if (!match || !function) {
        error = "selected SPIR-V entry point not found";
        return false;
    }
    if (entry_count == 1 && !grouped) {
        error.clear();
        return true;
    }

    spvtools::Optimizer optimizer(SPV_ENV_UNIVERSAL_1_6);
    if (grouped) optimizer.RegisterPass(spvtools::CreateFlattenDecorationPass());
    Words one_entry;
    const auto* module = &source;
    if (entry_count > 1) {
        one_entry.assign(source.begin(), source.begin() + 5);
        one_entry.reserve(source.size());
        for (size_t i = 5; i < source.size();) {
            const auto size = source[i] >> 16;
            if (!size || size > source.size() - i) return false;
            const auto op = source[i] & 0xffffu;
            if ((op == spv::OpExecutionMode || op == spv::OpExecutionModeId) && size < 3)
                return false;
            const bool inactive = (op == spv::OpEntryPoint && i != match) ||
                ((op == spv::OpExecutionMode || op == spv::OpExecutionModeId) && source[i + 1] != function);
            if (!inactive)
                one_entry.insert(one_entry.end(), source.begin() + i, source.begin() + i + size);
            i += size;
        }
        module = &one_entry;
        optimizer.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
        optimizer.RegisterPass(spvtools::CreateDeadVariableEliminationPass());
    }
    spvtools::OptimizerOptions options;
    options.set_run_validator(false);
    if (!optimizer.Run(module->data(), module->size(), &prepared, options)) {
        error = "could not prepare the selected SPIR-V entry point";
        return false;
    }
    error.clear();
    return true;
}

bool vertex_has_storage_effects(const Words &source) {
    if (source.size() < 5)
        return true;
    Lowering l;
    const auto ctx = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
    const auto parsed =
        spvBinaryParse(ctx, &l, source.data(), source.size(), nullptr, parse_inst, nullptr);
    spvContextDestroy(ctx);
    if (parsed != SPV_SUCCESS)
        return true;
    for (const auto &i : l.ins) {
        if (i.op() == spv::OpImageWrite || i.op() == spv::OpAtomicFlagTestAndSet ||
            i.op() == spv::OpAtomicFlagClear || i.op() == spv::OpAtomicFAddEXT ||
            i.op() == spv::OpAtomicFMinEXT || i.op() == spv::OpAtomicFMaxEXT ||
            (i.op() >= spv::OpAtomicLoad && i.op() <= spv::OpAtomicXor))
            return true;
        if (i.op() != spv::OpStore && i.op() != spv::OpCopyMemory &&
            i.op() != spv::OpCopyMemorySized)
            continue;
        const auto ptr = l.defs.find(i.w[1]);
        if (ptr == l.defs.end())
            return true;
        const auto type = l.defs.find(ptr->second.type);
        if (type == l.defs.end() || type->second.op() != spv::OpTypePointer)
            return true;
        const auto sc = type->second.w[2];
        if (sc == spv::StorageClassUniform || sc == spv::StorageClassStorageBuffer ||
            sc == spv::StorageClassImage || sc == spv::StorageClassPhysicalStorageBuffer)
            return true;
    }
    return false;
}

static std::vector<const Inst*> entry_instructions(const Lowering& module) {
    std::map<uint32_t, std::vector<const Inst*>> functions;
    uint32_t function_id = 0;
    for (const auto& inst : module.ins) {
        if (inst.op() == spv::OpFunction)
            function_id = inst.result;
        if (function_id)
            functions[function_id].push_back(&inst);
        if (inst.op() == spv::OpFunctionEnd)
            function_id = 0;
    }
    std::vector<const Inst*> instructions;
    std::set<uint32_t> visited;
    std::vector<uint32_t> pending{module.entry_id};
    while (!pending.empty()) {
        const auto function = pending.back();
        pending.pop_back();
        if (!visited.insert(function).second)
            continue;
        for (const auto* inst : functions.at(function)) {
            if (inst->op() == spv::OpFunctionCall)
                pending.push_back(inst->w[3]);
            instructions.push_back(inst);
        }
    }
    return instructions;
}
static std::vector<uint32_t> entry_resource_sets(const Lowering& module,
                                                 const std::vector<const Inst*>& instructions) {
    std::map<uint32_t, uint32_t> descriptor_sets;
    for (const auto& inst : module.ins)
        if (inst.op() == spv::OpDecorate && inst.w[2] == spv::DecorationDescriptorSet)
            descriptor_sets.emplace(inst.w[1], inst.w[3]);
    std::set<uint32_t> sets;
    for (const auto* inst : instructions)
        for (auto id : inst->references) {
            auto set = descriptor_sets.find(id);
            if (set != descriptor_sets.end())
                sets.insert(set->second);
        }
    return {sets.begin(), sets.end()};
}

bool lower_vertex_stores(const Words &source, const char *entry, uint32_t set,
                         const std::vector<VertexStoreAttribute> &attributes,
                         VertexStoreProgram &result, uint32_t first_input_binding,
                         const std::vector<uint32_t>& input_bindings, VertexStoreRestart restart,
                         VertexStoreLowering parts, VertexStore16BitArithmetic arithmetic) {
    result = {};
    result.segmented = restart == VertexStoreRestart::ComputeAssembly;
    const bool primitive_restart = restart != VertexStoreRestart::Disabled;
    try {
        if (source.size() < 5 || source[0] != spv::MagicNumber || source[3] > 1000000)
            throw std::runtime_error("invalid SPIR-V header");
        Lowering l;
        const auto ctx = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
        const auto parsed =
            spvBinaryParse(ctx, &l, source.data(), source.size(), nullptr, parse_inst, nullptr);
        spvContextDestroy(ctx);
        if (parsed != SPV_SUCCESS)
            throw std::runtime_error("invalid SPIR-V instruction stream");
        for (const auto &i : l.ins) {
            const auto &w = i.w;
            record_interface_decoration(l, i);
            if (i.op() == spv::OpEntryPoint) {
                if (l.entry_id || w[1] != spv::ExecutionModelVertex ||
                    strcmp(reinterpret_cast<const char *>(w.data() + 3), entry))
                    throw std::runtime_error("only a single vertex entry point is supported");
                l.entry_id = w[2];
            }
            if (i.op() == spv::OpDecorate && w.size() >= 4) {
                if (w[2] == spv::DecorationBuiltIn)
                    l.builtin[w[1]] = w[3];
                if (w[2] == spv::DecorationLocation)
                    l.location[w[1]] = w[3];
            }
            if (i.op() == spv::OpDecorationGroup || i.op() == spv::OpGroupDecorate ||
                i.op() == spv::OpGroupMemberDecorate)
                throw std::runtime_error("grouped interface decorations are unsupported");
        }
        if (!l.entry_id)
            throw std::runtime_error("vertex entry point not found");
        std::vector<VertexInput> vertex_inputs;
        for (const auto &i : l.ins) {
            if (i.op() == spv::OpFunction)
                break;
            if (i.op() != spv::OpVariable)
                continue;
            l.globals.insert(i.result);
            if (i.w[3] != spv::StorageClassInput && i.w[3] != spv::StorageClassOutput)
                continue;
            l.interfaces.insert(i.result);
            const auto type = l.defs.at(i.type).w[3];
            l.mark_type(type);
            if (i.w[3] == spv::StorageClassOutput)
                l.flatten(i.result, type, {});
            else if (!l.builtin.count(i.result)) {
                const auto decoration = l.interface_variables.find(i.result);
                if (decoration == l.interface_variables.end() || decoration->second.location == UINT32_MAX)
                    throw std::runtime_error("input blocks and undecorated inputs are unsupported");
                Words path;
                collect_vertex_inputs(l, i.result, type, path, decoration->second.location,
                                      decoration->second.component, vertex_inputs);
            }
        }
        for (const auto& input : vertex_inputs) {
            result.input_locations.push_back(input.location);
            // A 64-bit attribute can supply inputs at the second occupied location.
            if (can_read_previous_vertex_location(input))
                result.input_locations.push_back(input.location - 1);
        }
        std::sort(result.input_locations.begin(), result.input_locations.end());
        result.input_locations.erase(std::unique(result.input_locations.begin(), result.input_locations.end()),
                                     result.input_locations.end());
        const auto instructions = entry_instructions(l);
        result.resource_sets = entry_resource_sets(l, instructions);
        // GLSL's gl_PerVertex often declares ClipDistance/CullDistance without
        // writing them. Replaying those members would make them statically
        // written and could enable clipping with undefined values.
        struct OutputTarget {
            uint32_t variable;
            Words path;
            bool dynamic = false;
        };
        std::function<OutputTarget(uint32_t, unsigned)> output_target;
        output_target = [&](uint32_t pointer, unsigned depth) -> OutputTarget {
            if (depth > 64)
                throw std::runtime_error("cyclic output pointer");
            const auto &definition = l.defs.at(pointer);
            if (l.globals.count(pointer))
                return {pointer, {}};
            if (definition.op() == spv::OpCopyObject)
                return output_target(definition.w[3], depth + 1);
            if (definition.op() != spv::OpAccessChain &&
                definition.op() != spv::OpInBoundsAccessChain)
                throw std::runtime_error("aliased output pointers are unsupported");
            auto target = output_target(definition.w[3], depth + 1);
            for (size_t n = 4; n < definition.w.size() && !target.dynamic; ++n) {
                const auto &index = l.defs.at(definition.w[n]);
                if (index.op() != spv::OpConstant) {
                    target.dynamic = true;
                    break;
                }
                target.path.push_back(index.w[3]);
            }
            return target;
        };
        std::map<uint32_t, std::vector<Words>> written_outputs;
        for (const auto* i : instructions) {
            if (i->op() != spv::OpStore && i->op() != spv::OpCopyMemory &&
                i->op() != spv::OpCopyMemorySized)
                continue;
            const auto &pointer = l.defs.at(i->w[1]);
            if (l.defs.at(pointer.type).w[2] != spv::StorageClassOutput)
                continue;
            auto target = output_target(i->w[1], 0);
            written_outputs[target.variable].push_back(std::move(target.path));
        }
        l.leaves.erase(std::remove_if(l.leaves.begin(), l.leaves.end(), [&](const Leaf &leaf) {
                           for (const auto &path : written_outputs[leaf.variable])
                               if (path.size() <= leaf.path.size() &&
                                   std::equal(path.begin(), path.end(), leaf.path.begin()))
                                   return false;
                           return true;
                       }),
                       l.leaves.end());
        if (l.leaves.empty())
            throw std::runtime_error("vertex output interface is empty");
        result.output_words = packed_word_count(l.leaves);
        describe_interface(l, l.leaves, result.output_interface);
        result.transform_feedback = std::any_of(l.ins.begin(), l.ins.end(), [&](const auto& i) {
            return i.op() == spv::OpExecutionMode && i.w[1] == l.entry_id && i.w[2] == spv::ExecutionModeXfb;
        });
        for (bool compute : {true, false}) {
            if ((compute && parts == VertexStoreLowering::ReplayOnly) ||
                (!compute && parts == VertexStoreLowering::DynamicCompute))
                continue;
            const uint32_t storage =
                source[1] >= 0x10300 ? spv::StorageClassStorageBuffer : spv::StorageClassUniform;
            Builder b(source[3], storage);
            reuse_module_types(b, l, compute);
            b.software_half_replay = !compute && software_16bit(l, arithmetic).float16;
            if (compute)
                for (const auto& inst : l.ins)
                    if (inst.op() == spv::OpExtInstImport &&
                        strcmp(reinterpret_cast<const char*>(inst.w.data() + 2), "GLSL.std.450") == 0)
                        b.glsl_set = inst.result;
            b.scratch = b.buffer(set, 0, !compute);
            b.inputs = b.buffer(set, 1, true);
            std::array<uint32_t, kVertexStoreBindings + 1> input_buffers{};
            if (compute) {
                for (uint32_t i = 0; i < input_bindings.size(); ++i) {
                    if (input_bindings[i] >= input_buffers.size())
                        throw std::runtime_error("vertex input descriptor exceeds the binding table");
                    input_buffers[input_bindings[i]] = b.buffer(set, first_input_binding + i, true);
                }
            }
            uint32_t gid = 0, workgroups = 0, vertex_id = 0, instance_id = 0;
            Words entry_interfaces;
            if (compute) {
                const auto ptr = b.pointer(spv::StorageClassInput, b.v3uint);
                gid = b.id();
                workgroups = b.id();
                put(b.declarations, spv::OpVariable, {ptr, gid, spv::StorageClassInput});
                put(b.declarations, spv::OpVariable, {ptr, workgroups, spv::StorageClassInput});
                put(b.annotations, spv::OpDecorate,
                    {gid, spv::DecorationBuiltIn, spv::BuiltInGlobalInvocationId});
                put(b.annotations, spv::OpDecorate,
                    {workgroups, spv::DecorationBuiltIn, spv::BuiltInNumWorkgroups});
                entry_interfaces = {gid, workgroups};
            } else {
                const auto ptr = b.pointer(spv::StorageClassInput, b.u32);
                vertex_id = b.id();
                instance_id = b.id();
                put(b.declarations, spv::OpVariable, {ptr, vertex_id, spv::StorageClassInput});
                put(b.declarations, spv::OpVariable, {ptr, instance_id, spv::StorageClassInput});
                put(b.annotations, spv::OpDecorate,
                    {vertex_id, spv::DecorationBuiltIn, spv::BuiltInVertexIndex});
                put(b.annotations, spv::OpDecorate,
                    {instance_id, spv::DecorationBuiltIn, spv::BuiltInInstanceIndex});
                entry_interfaces = {vertex_id, instance_id};
                for (auto var : l.interfaces)
                    if (l.defs.at(var).w[3] == spv::StorageClassOutput)
                        entry_interfaces.push_back(var);
            }
            const auto zero_lod = b.float_zero();
            const auto wrapper = b.id();
            put(b.body, spv::OpFunction,
                {b.void_type, wrapper, spv::FunctionControlMaskNone, b.fn_type});
            put(b.body, spv::OpLabel, {b.id()});
            uint32_t x, y;
            if (compute) {
                const auto value = b.load(b.v3uint, gid);
                x = b.op(spv::OpCompositeExtract, b.u32, {value, 0});
                const auto row = b.op(spv::OpCompositeExtract, b.u32, {value, 1});
                const auto page = b.op(spv::OpCompositeExtract, b.u32, {value, 2});
                const auto rows = b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, workgroups), 1});
                y = b.add(row, b.mul(page, rows));
            } else {
                x = b.load(b.u32, vertex_id);
                y = b.load(b.u32, instance_id);
            }
            const auto count = b.param(0);
            const auto replay_prefix = primitive_restart ? b.param(kVertexStoreReplayPrefixWords) : 0;
            uint32_t merge = 0;
            uint32_t finish_vertex = 0;
            if (compute) {
                const auto valid = b.binary(spv::OpLogicalAnd, b.boolean,
                    b.binary(spv::OpULessThan, b.boolean, x, count),
                    b.binary(spv::OpULessThan, b.boolean, y, b.param(1)));
                const auto then_block = b.id();
                merge = b.id();
                put(b.body, spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
                put(b.body, spv::OpBranchConditional, {valid, then_block, merge});
                put(b.body, spv::OpLabel, {then_block});
                const auto indexed = b.param(4), first = b.param(2);
                // Avoid reading an index buffer for non-indexed draws.
                const auto idx = b.id(), direct = b.id(), join = b.id();
                const auto is_indexed =
                    b.binary(spv::OpINotEqual, b.boolean, indexed, b.constant(0));
                put(b.body, spv::OpSelectionMerge, {join, spv::SelectionControlMaskNone});
                put(b.body, spv::OpBranchConditional, {is_indexed, idx, direct});
                put(b.body, spv::OpLabel, {idx});
                const auto index_element = b.add(x, b.param(5));
                const auto index_width = b.binary(spv::OpShiftRightLogical, b.u32, indexed, b.constant(3));
                auto index = b.bounded_raw(b.param(6), b.param(7), index_element, index_width, 0, 32,
                    index_width, b.binary(spv::OpUGreaterThanEqual, b.boolean, index_element, x),
                    input_buffers[kVertexStoreBindings]);
                // Only the indexed branch reaches this point, with 8, 16 or
                // 32 bits supplied by the command recorder.
                const auto unused_bits = b.binary(spv::OpISub, b.u32, b.constant(32), indexed);
                const auto index_mask = b.binary(spv::OpShiftRightLogical, b.u32,
                    b.constant(0xffffffffu), unused_bits);
                index = b.binary(spv::OpBitwiseAnd, b.u32, index, index_mask);
                const auto restart_enabled = primitive_restart ?
                    b.binary(spv::OpINotEqual, b.boolean, replay_prefix, b.constant(0)) : 0;
                const auto restart_index = primitive_restart ?
                    b.binary(spv::OpLogicalAnd, b.boolean, restart_enabled,
                        b.binary(spv::OpIEqual, b.boolean, index, b.param(kVertexStoreRestartIndex))) : 0;
                const auto indexed_vertex = b.add(index, first);
                const auto negative_base = b.binary(spv::OpSLessThan, b.boolean,
                                                    b.unary(spv::OpBitcast, b.i32, first),
                                                    b.unary(spv::OpBitcast, b.i32, b.constant(0)));
                const auto indexed_valid = b.op(spv::OpSelect, b.boolean,
                    {negative_base, b.binary(spv::OpULessThanEqual, b.boolean, indexed_vertex, index),
                     b.binary(spv::OpUGreaterThanEqual, b.boolean, indexed_vertex, index)});
                put(b.body, spv::OpBranch, {join});
                put(b.body, spv::OpLabel, {direct});
                const auto direct_vertex = b.add(x, first);
                const auto direct_valid = b.binary(spv::OpUGreaterThanEqual, b.boolean, direct_vertex, x);
                put(b.body, spv::OpBranch, {join});
                put(b.body, spv::OpLabel, {join});
                const auto vertex =
                    b.op(spv::OpPhi, b.u32, {indexed_vertex, idx, direct_vertex, direct});
                const auto vertex_valid = b.op(spv::OpPhi, b.boolean, {indexed_valid, idx, direct_valid, direct});
                if (primitive_restart) {
                    const auto no_restart = b.id();
                    put(b.declarations, spv::OpConstantFalse, {b.boolean, no_restart});
                    const auto restart_marker = b.op(spv::OpPhi, b.boolean,
                        {restart_index, idx, no_restart, direct});
                    // The application index stream is shared by all instances.
                    const auto record_index = result.segmented ? restart_marker :
                        b.binary(spv::OpLogicalAnd, b.boolean, is_indexed,
                            b.binary(spv::OpINotEqual, b.boolean, replay_prefix, b.constant(0)));
                    const auto write_index = b.binary(spv::OpLogicalAnd, b.boolean,
                        record_index,
                        b.binary(spv::OpIEqual, b.boolean, y, b.constant(0)));
                    const auto write_block = b.id(), after_write = b.id();
                    put(b.body, spv::OpSelectionMerge, {after_write, spv::SelectionControlMaskNone});
                    put(b.body, spv::OpBranchConditional, {write_index, write_block, after_write});
                    put(b.body, spv::OpLabel, {write_block});
                    if (result.segmented) {
                        const auto word = b.binary(spv::OpShiftRightLogical, b.u32, x, b.constant(5));
                        const auto bit = b.binary(spv::OpShiftLeftLogical, b.u32, b.constant(1),
                            b.binary(spv::OpBitwiseAnd, b.u32, x, b.constant(31)));
                        const auto cell = b.access(storage, b.u32, b.scratch, {b.constant(0), word});
                        b.op(spv::OpAtomicOr, b.u32,
                            {cell, b.constant(spv::ScopeDevice), b.constant(0), bit});
                    } else {
                        const auto cell = b.access(storage, b.u32, b.scratch, {b.constant(0), x});
                        b.store(cell, b.op(spv::OpSelect, b.u32,
                            {restart_marker, b.constant(UINT32_MAX), x}));
                    }
                    put(b.body, spv::OpBranch, {after_write});
                    put(b.body, spv::OpLabel, {after_write});
                    const auto run_vertex = b.id();
                    finish_vertex = b.id();
                    put(b.body, spv::OpSelectionMerge, {finish_vertex, spv::SelectionControlMaskNone});
                    put(b.body, spv::OpBranchConditional, {restart_marker, finish_vertex, run_vertex});
                    put(b.body, spv::OpLabel, {run_vertex});
                }
                const auto first_instance = b.param(3);
                const auto instance = b.add(y, first_instance);
                const auto instance_valid = b.binary(spv::OpUGreaterThanEqual, b.boolean, instance, y);
                for (auto var : l.interfaces) {
                    const auto &d = l.defs.at(var);
                    const auto builtin = l.builtin.find(var);
                    if (d.w[3] != spv::StorageClassInput || builtin == l.builtin.end())
                        continue;
                    const auto t = l.defs.at(d.type).w[3];
                    uint32_t value = 0;
                    switch (builtin->second) {
                    case spv::BuiltInVertexIndex: case spv::BuiltInVertexId: value = vertex; break;
                    case spv::BuiltInInstanceIndex: case spv::BuiltInInstanceId: value = instance; break;
                    case spv::BuiltInBaseVertex: value = first; break;
                    case spv::BuiltInBaseInstance: value = first_instance; break;
                    case spv::BuiltInDrawIndex: value = b.param(kVertexStoreDrawIndex); break;
                    default: throw std::runtime_error("unsupported vertex input builtin");
                    }
                    b.store(var, b.unary(spv::OpBitcast, t, value));
                }
                for (const auto& input : vertex_inputs) {
                    const uint32_t t = input.field.type, scalar = input.scalar, components = input.components;
                    const auto& scalar_type = l.defs.at(scalar);
                    const auto kind = scalar_kind(scalar_type);
                    const bool narrow = scalar_type.w[2] == 16;
                    const auto fetch_type = narrow ? carrier_type(b, kind) : scalar;
                    const auto convert_input = [&](uint32_t value) {
                        return narrow ? b.unary(convert_width(kind), scalar, value) : value;
                    };
                    uint32_t first_component = input.wide ? input.component / 2 : input.component;
                    auto it = std::find_if(attributes.begin(), attributes.end(),
                        [&](const auto& a) { return a.location == input.location; });
                    if (it == attributes.end() && can_read_previous_vertex_location(input)) {
                        it = std::find_if(attributes.begin(), attributes.end(), [&](const auto& a) {
                            return a.location == input.location - 1 && spills_into_next_vertex_location(a.format);
                        });
                        if (it != attributes.end()) first_component += 2;
                    }
                    if (first_component + components > 4)
                        throw std::runtime_error("vertex fetch components exceed the attribute location");
                    Words indices;
                    for (uint32_t index : input.field.path)
                        indices.push_back(b.constant(index));
                    const auto pointer = indices.empty() ? input.field.variable :
                        b.access(spv::StorageClassPrivate, t, input.field.variable, std::move(indices));
                    const auto store = [&](const Words& values) {
                        b.store(pointer, t == scalar ? values[0] : b.op(spv::OpCompositeConstruct, t, values));
                    };
                    const auto default_component = [&](uint32_t component) {
                        const auto bits = component == 3 ?
                            (scalar_type.op() == spv::OpTypeFloat ? 0x3f800000u : 1u) : 0u;
                        const auto word = b.constant(bits);
                        return convert_input(fetch_type == b.u32 ? word : b.unary(spv::OpBitcast, fetch_type, word));
                    };
                    if (it == attributes.end() && !input.wide && parts == VertexStoreLowering::DynamicCompute) {
                        Words values;
                        for (uint32_t n = 0; n < components; ++n)
                            values.push_back(default_component(first_component + n));
                        store(values);
                        continue;
                    }
                    if (it == attributes.end() || it->binding >= kVertexStoreBindings)
                        throw std::runtime_error("vertex input has no supported binding");
                    const auto fmt = format_info(it->format);
                    const bool per_instance = it->rate == VK_VERTEX_INPUT_RATE_INSTANCE;
                    auto element = per_instance ? instance : vertex;
                    auto element_valid = per_instance ? instance_valid : vertex_valid;
                    if (per_instance && it->divisor != 1) {
                        // Divide the draw-local instance; firstInstance remains the binding base.
                        element = first_instance;
                        if (it->divisor != 0)
                            element = b.add(first_instance,
                                b.binary(spv::OpUDiv, b.u32, y, b.constant(it->divisor)));
                        element_valid = b.binary(spv::OpUGreaterThanEqual, b.boolean,
                                                 element, first_instance);
                    }
                    const auto base = b.param(8 + 2 * it->binding);
                    const auto stride = b.param(9 + 2 * it->binding);
                    const auto length = b.param(kVertexStoreBindingLengths + it->binding);
                    std::array<uint32_t, 4> packed_words{};
                    uint32_t shared_exponent = 0;
                    Words values;
                    for (uint32_t c = 0; c < components; ++c) {
                        const uint32_t channel_index = first_component + c;
                        const auto& channel = fmt.channels[channel_index];
                        if (!channel.bits) {
                            if (input.wide)
                                throw std::runtime_error("64-bit vertex attribute lacks a required component");
                            values.push_back(default_component(channel_index));
                            continue;
                        }
                        if (it->offset > UINT32_MAX - uint32_t(channel.byte))
                            throw std::runtime_error("vertex attribute component offset overflows");
                        const auto offset = it->offset + channel.byte;
                        if (input.wide != (channel.bits == 64))
                            throw std::runtime_error("vertex attribute and shader input widths do not match");
                        if (input.wide) {
                            const auto kind = scalar_type.op() == spv::OpTypeFloat ? FormatKind::Float :
                                scalar_type.w[3] ? FormatKind::SInt : FormatKind::UInt;
                            if (channel.kind != kind)
                                throw std::runtime_error("64-bit vertex attribute and shader types do not match");
                            if (offset > UINT32_MAX - sizeof(uint32_t))
                                throw std::runtime_error("64-bit vertex attribute offset overflows");
                            const auto buffer = input_buffers[it->binding];
                            const auto low = b.bounded_raw(base, length, element, stride, offset, 32,
                                b.constant(8), element_valid, buffer);
                            const auto high = b.bounded_raw(base, length, element, stride, offset + 4, 32,
                                0, element_valid, buffer);
                            const auto words = b.op(spv::OpCompositeConstruct, b.u32_pair_type(), {low, high});
                            values.push_back(b.unary(spv::OpBitcast, scalar, words));
                            continue;
                        }
                        const auto fetch = [&](uint32_t bits) {
                            return b.bounded_raw(base, length, element, stride, offset,
                                bits, 0, element_valid, input_buffers[it->binding]);
                        };
                        uint32_t raw;
                        if (fmt.packed_bytes) {
                            auto& packed = packed_words[channel.byte / fmt.packed_bytes];
                            if (!packed)
                                packed = fetch(8 * fmt.packed_bytes);
                            raw = b.op(spv::OpBitFieldUExtract, b.u32,
                                {packed, b.constant(channel.shift), b.constant(channel.bits)});
                            if (fmt.shared_exponent && !shared_exponent)
                                shared_exponent = b.binary(spv::OpShiftRightLogical, b.u32, packed, b.constant(27));
                        } else {
                            raw = fetch(channel.bits);
                        }
                        if (narrow && kind == ScalarKind::Float && channel.kind == FormatKind::Float && channel.bits == 16)
                            values.push_back(half_from_bits(b, scalar, raw));
                        else
                            values.push_back(convert_input(component(b, raw, channel, fetch_type, kind, shared_exponent)));
                    }
                    store(values);
                }
                b.op(spv::OpFunctionCall, b.void_type, {l.entry_id});
            }
            auto output_base =
                b.mul(b.add(b.mul(y, count), x), b.constant(result.output_words));
            if (primitive_restart)
                output_base = b.add(output_base, replay_prefix);
            uint32_t offset = 0;
            for (const auto& leaf : l.leaves) {
                Words indices;
                for (auto i : leaf.path)
                    indices.push_back(b.constant(i));
                const auto ptr = indices.empty() ? leaf.variable
                                                 : b.access(compute ? spv::StorageClassPrivate
                                                                    : spv::StorageClassOutput,
                                                            leaf.type, leaf.variable, indices);
                const auto cell = [&](uint32_t word) {
                    return b.access(storage, b.u32, b.scratch,
                        {b.constant(0), b.add(output_base, b.constant(offset + word))});
                };
                if (compute) {
                    pack_interface_value(b, leaf, b.load(leaf.type, ptr),
                        [&](uint32_t word, uint32_t value) { b.store(cell(word), value); });
                } else {
                    b.store(ptr, unpack_interface_value(b, leaf, [&](uint32_t word) {
                        return b.load(b.u32, cell(word));
                    }));
                }
                offset += leaf.words;
            }
            if (compute) {
                if (finish_vertex) {
                    put(b.body, spv::OpBranch, {finish_vertex});
                    put(b.body, spv::OpLabel, {finish_vertex});
                }
                put(b.body, spv::OpBranch, {merge});
                put(b.body, spv::OpLabel, {merge});
            }
            put(b.body, spv::OpReturn, {});
            put(b.body, spv::OpFunctionEnd, {});
            Words prefix, annotations, declarations, functions;
            add_16bit_capabilities(l, arithmetic, b, compute, prefix);
            bool in_function = false;
            std::set<uint32_t> global_results;
            for (const auto &i : l.ins) {
                if (i.op() == spv::OpFunction)
                    break;
                if (i.result)
                    global_results.insert(i.result);
            }
            for (const auto &original : l.ins) {
                auto w = original.w;
                const auto op = original.op();
                if (op == spv::OpFunction)
                    in_function = true;
                if (debug_op(op) || op == spv::OpEntryPoint || op == spv::OpExecutionMode ||
                    op == spv::OpExecutionModeId)
                    continue;
                if (in_function) {
                    if (compute) {
                        uint32_t explicit_op = 0, mask_index = 5;
                        if (op == spv::OpImageSampleImplicitLod)
                            explicit_op = spv::OpImageSampleExplicitLod;
                        if (op == spv::OpImageSampleDrefImplicitLod) {
                            explicit_op = spv::OpImageSampleDrefExplicitLod;
                            mask_index = 6;
                        }
                        if (explicit_op) {
                            const auto mask = w.size() > mask_index ? w[mask_index] : 0;
                            if (mask & spv::ImageOperandsBiasMask)
                                throw std::runtime_error(
                                    "biased implicit texture LOD is unsupported");
                            if (w.size() == mask_index)
                                w.push_back(spv::ImageOperandsLodMask);
                            else
                                w[mask_index] |= spv::ImageOperandsLodMask;
                            w.insert(w.begin() + mask_index + 1, zero_lod);
                            w[0] = (uint32_t(w.size()) << 16) | explicit_op;
                        }
                        functions.insert(functions.end(), w.begin(), w.end());
                    }
                    continue;
                }
                if (op == spv::OpDecorate || op == spv::OpMemberDecorate) {
                    if (!global_results.count(w[1]))
                        continue;
                    const auto deco = w[op == spv::OpDecorate ? 2 : 3];
                    if (compute && (l.interfaces.count(w[1]) || l.io_types.count(w[1])) &&
                        (deco == spv::DecorationBuiltIn || deco == spv::DecorationLocation ||
                         deco == spv::DecorationComponent || deco == spv::DecorationBlock ||
                         deco == spv::DecorationFlat || deco == spv::DecorationNoPerspective ||
                         deco == spv::DecorationCentroid || deco == spv::DecorationSample ||
                         deco == spv::DecorationInvariant ||
                         (result.transform_feedback && feedback_decoration(deco))))
                        continue;
                    annotations.insert(annotations.end(), w.begin(), w.end());
                    continue;
                }
                if (op == spv::OpCapability || op == spv::OpExtension ||
                    op == spv::OpExtInstImport || op == spv::OpMemoryModel) {
                    if (compute && op == spv::OpCapability && w[1] == spv::CapabilityTransformFeedback)
                        continue;
                    if (op == spv::OpMemoryModel && b.import_glsl) {
                        Words glsl{b.glsl_set};
                        const auto name = string_words("GLSL.std.450");
                        glsl.insert(glsl.end(), name.begin(), name.end());
                        put(prefix, spv::OpExtInstImport, glsl);
                    }
                    prefix.insert(prefix.end(), w.begin(), w.end());
                    continue;
                }
                if (compute && op == spv::OpTypePointer &&
                    (w[2] == spv::StorageClassInput || w[2] == spv::StorageClassOutput))
                    w[2] = spv::StorageClassPrivate;
                if (compute && op == spv::OpVariable && l.interfaces.count(original.result))
                    w[3] = spv::StorageClassPrivate;
                declarations.insert(declarations.end(), w.begin(), w.end());
            }
            if (source[1] >= 0x10400) {
                for (auto global : l.globals) {
                    // Replay has fresh index builtins and never reads the old
                    // vertex inputs. Listing both creates duplicate builtins.
                    if (!compute && l.defs.at(global).w[3] == spv::StorageClassInput)
                        continue;
                    if (std::find(entry_interfaces.begin(), entry_interfaces.end(), global) ==
                        entry_interfaces.end())
                        entry_interfaces.push_back(global);
                }
                entry_interfaces.push_back(b.scratch);
                entry_interfaces.push_back(b.inputs);
                for (auto id : input_buffers)
                    if (id)
                        entry_interfaces.push_back(id);
            }
            Words entry_args{compute ? spv::ExecutionModelGLCompute : spv::ExecutionModelVertex,
                             wrapper};
            const auto name = string_words("main");
            entry_args.insert(entry_args.end(), name.begin(), name.end());
            entry_args.insert(entry_args.end(), entry_interfaces.begin(), entry_interfaces.end());
            put(prefix, spv::OpEntryPoint, entry_args);
            if (compute)
                put(prefix, spv::OpExecutionMode,
                    {wrapper, spv::ExecutionModeLocalSize, kVertexStoreWorkGroupSize, 1, 1});
            for (const auto &i : l.ins)
                if (i.op() == spv::OpExecutionMode || i.op() == spv::OpExecutionModeId) {
                    if (i.w[1] != l.entry_id)
                        continue;
                    if (i.w[2] == spv::ExecutionModeXfb) {
                        if (!compute) put(prefix, spv::OpExecutionMode, {wrapper, spv::ExecutionModeXfb});
                        continue;
                    }
                    if (i.w[2] != spv::ExecutionModeDenormPreserve &&
                        i.w[2] != spv::ExecutionModeDenormFlushToZero &&
                        i.w[2] != spv::ExecutionModeSignedZeroInfNanPreserve &&
                        i.w[2] != spv::ExecutionModeRoundingModeRTE &&
                        i.w[2] != spv::ExecutionModeRoundingModeRTZ)
                        throw std::runtime_error("unsupported vertex execution mode");
                    auto mode = i.w;
                    mode[1] = wrapper;
                    prefix.insert(prefix.end(), mode.begin(), mode.end());
                }
            Words code(source.begin(), source.begin() + 5);
            code[3] = b.next;
            for (const auto *section : {&prefix, &annotations, &b.annotations, &declarations,
                                        &b.declarations, &functions, &b.body})
                code.insert(code.end(), section->begin(), section->end());
            std::string error;
            if (compute) legalize_16bit_compute(code, software_16bit(l, arithmetic));
            if (!validate(code, error))
                throw std::runtime_error(std::string(compute ? "compute: " : "replay: ") + error);
            (compute ? result.compute : result.replay) = std::move(code);
        }
        return true;
    } catch (const std::exception &e) {
        result.error = e.what();
        result.compute.clear();
        result.replay.clear();
        return false;
    }
}

namespace {
void keep_accessed_interface_fields(const Lowering& module,
                                    const std::vector<const Inst*>& instructions,
                                    std::vector<Leaf>& fields, uint32_t storage) {
    std::map<uint32_t, std::vector<Words>> accessed;
    for (const auto* inst : instructions) {
        const bool copy = inst->op() == spv::OpCopyMemory || inst->op() == spv::OpCopyMemorySized;
        const bool input = storage == spv::StorageClassInput;
        if (!copy && inst->op() != (input ? spv::OpLoad : spv::OpStore))
            continue;
        auto target = inst->w[input ? (copy ? 2 : 3) : 1];
        const auto& pointer = module.defs.at(module.defs.at(target).type);
        if (pointer.op() != spv::OpTypePointer || pointer.w[2] != storage)
            continue;
        Words indices;
        unsigned depth = 0;
        while (!module.globals.count(target)) {
            if (++depth > 20)
                throw std::runtime_error("shader interface pointer chain is too deep");
            const auto& d = module.defs.at(target);
            if (d.op() == spv::OpAccessChain || d.op() == spv::OpInBoundsAccessChain)
                indices.insert(indices.end(), d.w.rbegin(), d.w.rend() - 4);
            else if (d.op() != spv::OpCopyObject) {
                if (input) return; // Keep every input when its use cannot be resolved.
                throw std::runtime_error("aliased shader output pointers are unsupported");
            }
            target = d.w[3];
        }
        Words path;
        for (auto index = indices.rbegin(); index != indices.rend(); ++index) {
            const auto& d = module.defs.at(*index);
            // A variable vertex index in gl_in[i].gl_Position doesn't make
            // the other gl_PerVertex members live.
            path.push_back(d.op() == spv::OpConstant ? d.w[3] : UINT32_MAX);
        }
        accessed[target].push_back(std::move(path));
    }
    fields.erase(std::remove_if(fields.begin(), fields.end(), [&](const Leaf& leaf) {
        const auto it = accessed.find(leaf.variable);
        return it == accessed.end() || std::none_of(it->second.begin(), it->second.end(),
            [&](const Words& path) {
                return path.size() <= leaf.path.size() &&
                    std::equal(path.begin(), path.end(), leaf.path.begin(),
                        [](uint32_t index, uint32_t field) { return index == UINT32_MAX || index == field; });
            });
    }), fields.end());
}
Words make_preraster_replay_vertex(bool pass_instance = false) {
    Builder b(1, spv::StorageClassUniform);
    const auto vector = b.type(spv::OpTypeVector, {b.f32, 4});
    const auto pointer = b.pointer(spv::StorageClassOutput, vector);
    const auto position = b.id(), main = b.id();
    put(b.declarations, spv::OpVariable, {pointer, position, spv::StorageClassOutput});
    put(b.annotations, spv::OpDecorate, {position, spv::DecorationBuiltIn, spv::BuiltInPosition});
    uint32_t instance = 0, instance_out = 0;
    if (pass_instance) {
        instance = b.id();
        instance_out = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassInput, b.i32), instance, spv::StorageClassInput});
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassOutput, b.u32), instance_out, spv::StorageClassOutput});
        put(b.annotations, spv::OpDecorate, {instance, spv::DecorationBuiltIn, spv::BuiltInInstanceIndex});
        put(b.annotations, spv::OpDecorate, {instance_out, spv::DecorationLocation, 0});
    }
    const auto zero = b.float_zero(), one = b.id(), clip = b.id();
    put(b.declarations, spv::OpConstant, {b.f32, one, 0x3f800000});
    put(b.declarations, spv::OpConstantComposite, {vector, clip, zero, zero, zero, one});
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    b.store(position, clip);
    if (pass_instance)
        b.store(instance_out, b.unary(spv::OpBitcast, b.u32, b.load(b.i32, instance)));
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words code{spv::MagicNumber, 0x10000, 0, b.next, 0};
    put(code, spv::OpCapability, {spv::CapabilityShader});
    put(code, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    Words entry{spv::ExecutionModelVertex, main};
    const auto name = string_words("main");
    entry.insert(entry.end(), name.begin(), name.end());
    entry.push_back(position);
    if (pass_instance)
        entry.insert(entry.end(), {instance, instance_out});
    put(code, spv::OpEntryPoint, entry);
    for (const auto* section : {&b.annotations, &b.declarations, &b.body})
        code.insert(code.end(), section->begin(), section->end());
    return code;
}
Words make_geometry_replay(const Words& source, const Lowering& module,
    const std::vector<Leaf>& outputs, uint32_t set, const GeometryStoreProgram& program,
    uint32_t record_words, const Words& float_modes, VertexStore16BitArithmetic arithmetic,
    uint32_t output_binding, uint32_t direct_vertices = 0, const Leaf* declared_point_size = nullptr) {
    const bool vertex_replay = direct_vertices != 0;
    const uint32_t storage =
        source[1] >= 0x10300 ? spv::StorageClassStorageBuffer : spv::StorageClassUniform;
    const bool stream_instructions = program.output_streams.size() > 1 || program.output_streams.front() != 0;
    Builder b(source[3], storage);
    reuse_module_types(b, module, false);
    b.software_half_replay = software_16bit(module, arithmetic).float16;
    b.scratch = b.buffer(set, output_binding, true);
    const auto primitive = b.id();
    put(b.declarations, spv::OpVariable,
        {b.pointer(spv::StorageClassInput, b.u32), primitive, spv::StorageClassInput});
    put(b.annotations, spv::OpDecorate, {primitive, spv::DecorationBuiltIn,
        vertex_replay ? spv::BuiltInVertexIndex : spv::BuiltInPrimitiveId});
    uint32_t point_output = 0;
    const bool default_point_size = direct_vertices == 1 && std::none_of(outputs.begin(), outputs.end(), [&](const Leaf& field) {
        return describe_interface_word(module, field).builtin == spv::BuiltInPointSize;
    });
    if (default_point_size && !declared_point_size) {
        point_output = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassOutput, b.f32), point_output, spv::StorageClassOutput});
        put(b.annotations, spv::OpDecorate, {point_output, spv::DecorationBuiltIn, spv::BuiltInPointSize});
    }
    const auto word = [&](uint32_t offset) {
        return b.load(b.u32, b.access(storage, b.u32, b.scratch, {b.constant(0), offset}));
    };

    const auto store_vertex = [&](uint32_t slot, bool clipped) {
        uint32_t offset = 1;
        for (const auto& field : outputs) {
            Words indices;
            for (const auto n : field.path) indices.push_back(b.constant(n));
            const auto target = indices.empty() ? field.variable :
                b.access(spv::StorageClassOutput, field.type, field.variable, std::move(indices));
            b.store(target, unpack_interface_value(b, field, [&](uint32_t component) {
                if (!clipped) return word(b.add(slot, b.constant(offset + component)));
                const auto location = describe_interface_word(module, field, 0, component);
                // Every vertex of an empty record lies past the same clip plane.
                if (location.builtin == spv::BuiltInPointSize) return b.constant(0x3f800000u);
                return b.constant(location.builtin == spv::BuiltInPosition ?
                    (location.component == 3 ? 0x3f800000u : 0x40000000u) : 0u);
            }));
            offset += field.words;
        }
        if (default_point_size) {
            auto target = point_output;
            if (declared_point_size) {
                Words indices;
                for (const auto n : declared_point_size->path) indices.push_back(b.constant(n));
                target = indices.empty() ? declared_point_size->variable : b.access(spv::StorageClassOutput,
                    declared_point_size->type, declared_point_size->variable, std::move(indices));
            }
            b.store(target, b.floating_constant(b.f32, 1.0f));
        }
    };
    const auto main = b.id(), begin = b.id(), done = b.id();
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {begin});
    const auto id = b.load(b.u32, primitive);
    const auto record = vertex_replay ? b.binary(spv::OpUDiv, b.u32, id, b.constant(direct_vertices)) : id;
    const auto base = b.mul(record, b.constant(record_words));
    const auto count = word(base);
    const auto slot = [&](uint32_t index) {
        return b.add(b.add(base, b.constant(1)), b.mul(index, b.constant(program.output_words + 1)));
    };
    if (vertex_replay) {
        const auto full = b.binary(spv::OpIEqual, b.boolean, count, b.constant(direct_vertices));
        auto valid = full;
        for (uint32_t index = 1; index < direct_vertices; ++index) {
            const auto address = b.op(spv::OpSelect, b.u32, {full, slot(b.constant(index)), base});
            const auto unbroken = b.binary(spv::OpIEqual, b.boolean, word(address), b.constant(0));
            valid = b.binary(spv::OpLogicalAnd, b.boolean, valid, unbroken);
        }
        const auto emit = b.id(), clip = b.id();
        put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {valid, emit, clip});
        put(b.body, spv::OpLabel, {emit});
        store_vertex(slot(b.binary(spv::OpUMod, b.u32, id, b.constant(direct_vertices))), false);
        put(b.body, spv::OpBranch, {done});
        put(b.body, spv::OpLabel, {clip});
        store_vertex(0, true);
        put(b.body, spv::OpBranch, {done});
        put(b.body, spv::OpLabel, {done});
    } else {
        const auto loop = b.id(), fetch = b.id(), step = b.id(), index = b.id(), next = b.id();
        put(b.body, spv::OpBranch, {loop});
        put(b.body, spv::OpLabel, {loop});
        put(b.body, spv::OpPhi, {b.u32, index, b.constant(0), begin, next, step});
        const auto present = b.binary(spv::OpULessThan, b.boolean, index, count);
        const auto in_record = b.binary(spv::OpULessThan, b.boolean, index,
            b.constant(program.max_output_vertices));
        const auto valid = b.binary(spv::OpLogicalAnd, b.boolean, present, in_record);
        put(b.body, spv::OpLoopMerge, {done, step, spv::LoopControlMaskNone});
        put(b.body, spv::OpBranchConditional, {valid, fetch, done});
        put(b.body, spv::OpLabel, {fetch});
        const auto vertex_slot = slot(index);
        const auto tag = word(vertex_slot);
        const auto starts = b.binary(spv::OpINotEqual, b.boolean,
            b.binary(spv::OpBitwiseAnd, b.u32, tag, b.constant(1)), b.constant(0));
        const auto emit_vertex = [&](uint32_t stream, uint32_t ends_previous, uint32_t continuation) {
            const auto cut = b.id(), emit = b.id();
            const auto args = stream_instructions ? Words{b.constant(stream)} : Words{};
            put(b.body, spv::OpSelectionMerge, {emit, spv::SelectionControlMaskNone});
            put(b.body, spv::OpBranchConditional, {ends_previous, cut, emit});
            put(b.body, spv::OpLabel, {cut});
            put(b.body, stream_instructions ? spv::OpEndStreamPrimitive : spv::OpEndPrimitive, args);
            put(b.body, spv::OpBranch, {emit});
            put(b.body, spv::OpLabel, {emit});
            store_vertex(vertex_slot, false);
            put(b.body, stream_instructions ? spv::OpEmitStreamVertex : spv::OpEmitVertex, args);
            put(b.body, spv::OpBranch, {continuation});
        };
        if (stream_instructions) {
            const auto complete = b.id();
            const auto stream_index = b.binary(spv::OpShiftRightLogical, b.u32, tag, b.constant(1));
            Words cases{stream_index, complete};
            for (uint32_t i = 0; i < program.output_streams.size(); ++i)
                cases.insert(cases.end(), {i, b.id()});
            put(b.body, spv::OpSelectionMerge, {complete, spv::SelectionControlMaskNone});
            put(b.body, spv::OpSwitch, cases);
            for (size_t i = 0; i < program.output_streams.size(); ++i) {
                put(b.body, spv::OpLabel, {cases[3 + 2 * i]});
                emit_vertex(program.output_streams[i], starts, complete);
            }
            put(b.body, spv::OpLabel, {complete});
            put(b.body, spv::OpBranch, {step});
        } else {
            const auto not_first = b.binary(spv::OpINotEqual, b.boolean, index, b.constant(0));
            emit_vertex(0, b.binary(spv::OpLogicalAnd, b.boolean, starts, not_first), step);
        }
        put(b.body, spv::OpLabel, {step});
        put(b.body, spv::OpIAdd, {b.u32, next, index, b.constant(1)});
        put(b.body, spv::OpBranch, {loop});
        put(b.body, spv::OpLabel, {done});
        if (stream_instructions) {
            for (auto stream : program.output_streams)
                put(b.body, spv::OpEndStreamPrimitive, {b.constant(stream)});
        } else {
            put(b.body, spv::OpEndPrimitive, {});
        }
    }
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});

    Words prefix, annotations, declarations, interfaces;
    add_16bit_capabilities(module, arithmetic, b, false, prefix);
    if (vertex_replay)
        put(prefix, spv::OpCapability, {spv::CapabilityShader});
    std::set<uint32_t> retained;
    for (const auto& inst : module.ins) {
        if (inst.op() == spv::OpFunction) break;
        if (!inst.result) continue;
        if (inst.op() == spv::OpVariable) {
            if (inst.w[3] != spv::StorageClassOutput) continue;
            interfaces.push_back(inst.result);
        }
        retained.insert(inst.result);
    }
    for (const auto& inst : module.ins) {
        if (inst.op() == spv::OpFunction) break;
        const auto& w = inst.w;
        const auto op = inst.op();
        if (op == spv::OpCapability || op == spv::OpExtension || op == spv::OpExtInstImport ||
            op == spv::OpMemoryModel) {
            if (!stream_instructions && op == spv::OpCapability && w[1] == spv::CapabilityGeometryStreams)
                continue;
            if (vertex_replay && op == spv::OpCapability &&
                (w[1] == spv::CapabilityShader || w[1] == spv::CapabilityGeometry ||
                 w[1] == spv::CapabilityGeometryPointSize || w[1] == spv::CapabilityGeometryStreams))
                continue;
            prefix.insert(prefix.end(), w.begin(), w.end());
        } else if (op == spv::OpDecorate || op == spv::OpMemberDecorate) {
            if (!stream_instructions && w[op == spv::OpDecorate ? 2 : 3] == spv::DecorationStream)
                continue;
            if (retained.count(w[1])) annotations.insert(annotations.end(), w.begin(), w.end());
        } else if (inst.result && retained.count(inst.result) && !debug_op(op)) {
            declarations.insert(declarations.end(), w.begin(), w.end());
        }
    }
    Words entry{vertex_replay ? spv::ExecutionModelVertex : spv::ExecutionModelGeometry, main};
    const auto name = string_words("main");
    entry.insert(entry.end(), name.begin(), name.end());
    entry.push_back(primitive);
    if (point_output) entry.push_back(point_output);
    entry.insert(entry.end(), interfaces.begin(), interfaces.end());
    if (source[1] >= 0x10400) entry.push_back(b.scratch);
    put(prefix, spv::OpEntryPoint, entry);
    if (!vertex_replay) {
        put(prefix, spv::OpExecutionMode, {main, spv::ExecutionModeInputPoints});
        put(prefix, spv::OpExecutionMode, {main, spv::ExecutionModeInvocations, 1});
        const auto mode = program.output_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ?
            spv::ExecutionModeOutputPoints : program.output_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ?
            spv::ExecutionModeOutputLineStrip : spv::ExecutionModeOutputTriangleStrip;
        put(prefix, spv::OpExecutionMode, {main, mode});
        put(prefix, spv::OpExecutionMode, {main, spv::ExecutionModeOutputVertices, program.max_output_vertices});
    }
    if (program.transform_feedback)
        put(prefix, spv::OpExecutionMode, {main, spv::ExecutionModeXfb});
    for (size_t i = 0; i < float_modes.size(); i += float_modes[i] >> 16) {
        const auto size = float_modes[i] >> 16;
        auto mode = Words(float_modes.begin() + i, float_modes.begin() + i + size);
        mode[1] = main;
        prefix.insert(prefix.end(), mode.begin(), mode.end());
    }

    Words code(source.begin(), source.begin() + 5);
    code[3] = b.next;
    for (const auto* section : {&prefix, &annotations, &b.annotations, &declarations, &b.declarations, &b.body})
        code.insert(code.end(), section->begin(), section->end());
    return code;
}
Words finish_control_module(const Words& source, uint32_t model, uint32_t entry,
                            const Words& interfaces, const Words& modes, const Builder& builder,
                            Words prefix, const Words& annotations, const Words& declarations,
                            const Words& functions);

constexpr auto geometry_capture_header_words = sizeof(GeometryStoreCaptureHeader) / sizeof(uint32_t);
constexpr uint32_t geometry_capture_record_words = sizeof(GeometryStoreCaptureRecord) / sizeof(uint32_t);
constexpr auto geometry_capture_bucket_word = offsetof(GeometryStoreCaptureHeader, bucket_count) / sizeof(uint32_t);
Words make_tess_capture_fragment(uint32_t set, uint32_t binding, bool color);

uint32_t geometry_capture_bucket(Builder& b, uint32_t patch, uint32_t instance, bool tagged) {
    if (!tagged) return patch;
    const auto patches = b.param(offsetof(GeometryStoreCaptureHeader, patch_count) / sizeof(uint32_t));
    const auto first_instance = b.param(offsetof(GeometryStoreCaptureHeader, first_instance) / sizeof(uint32_t));
    return b.add(b.mul(b.binary(spv::OpISub, b.u32, instance, first_instance), patches), patch);
}

uint32_t geometry_capture_record_offset(Builder& b, uint32_t slot, uint32_t stride) {
    return b.add(b.add(b.constant(geometry_capture_header_words), b.param(geometry_capture_bucket_word)),
        b.mul(slot, b.constant(stride)));
}

uint32_t geometry_color_groups(Builder& b, uint32_t rows) {
    const auto count = b.param(geometry_capture_bucket_word);
    const auto limited = b.op(spv::OpSelect, b.u32,
        {b.binary(spv::OpULessThan, b.boolean, count, rows), count, rows});
    return b.op(spv::OpSelect, b.u32,
        {b.binary(spv::OpIEqual, b.boolean, limited, b.constant(0)), b.constant(1), limited});
}

uint32_t geometry_color_group_rows(Builder& b, uint32_t rows, uint32_t groups, uint32_t group) {
    const auto last = b.binary(spv::OpISub, b.u32, rows, b.constant(1));
    return b.add(b.constant(1), b.binary(spv::OpUDiv, b.u32,
        b.binary(spv::OpISub, b.u32, last, group), groups));
}

uint32_t capture_key_hash(Builder& b, uint32_t bucket, const Words& key) {
    auto hash = b.binary(spv::OpBitwiseXor, b.u32, bucket, b.constant(2166136261u));
    for (const auto word : key)
        hash = b.mul(b.binary(spv::OpBitwiseXor, b.u32, hash, word), b.constant(16777619u));
    hash = b.binary(spv::OpBitwiseXor, b.u32, hash,
        b.binary(spv::OpShiftRightLogical, b.u32, hash, b.constant(16)));
    hash = b.mul(hash, b.constant(0x85ebca6bu));
    return b.binary(spv::OpBitwiseXor, b.u32, hash,
        b.binary(spv::OpShiftRightLogical, b.u32, hash, b.constant(13)));
}

uint32_t geometry_color_hash_base(Builder& b, uint32_t capacity, uint32_t stride) {
    const auto bucket_limit = b.param(offsetof(GeometryStoreCaptureHeader, bucket_limit) / sizeof(uint32_t));
    return b.add(b.add(b.constant(geometry_capture_header_words), bucket_limit), b.mul(capacity, b.constant(stride)));
}

uint32_t geometry_capture_has_key(Builder& b, uint32_t entry, uint32_t bucket, const Words& key, uint32_t key_offset,
                                  uint32_t stride, bool hash_table) {
    const auto count = b.param(0), zero = b.constant(0);
    const auto capacity = b.param(offsetof(GeometryStoreCaptureHeader, capacity) / sizeof(uint32_t));
    const auto fits = b.binary(spv::OpULessThanEqual, b.boolean, count, capacity);
    const auto table_size = hash_table ? b.mul(capacity, b.constant(capture_hash_slots_per_record)) : zero;
    const auto table_base = hash_table ? geometry_color_hash_base(b, capacity, stride) : zero;
    const auto hash = hash_table ? b.binary(spv::OpUMod, b.u32, capture_key_hash(b, bucket, key), table_size) : zero;
    const auto limit = b.op(spv::OpSelect, b.u32, {fits, hash_table ? table_size : count, zero});
    const auto loop = b.id(), read = b.id(), step = b.id(), done = b.id();
    const auto probe = b.id(), next = b.id(), found = b.id(), matched = b.id(), no = b.id();
    put(b.declarations, spv::OpConstantFalse, {b.boolean, no});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {loop});
    put(b.body, spv::OpPhi, {b.u32, probe, zero, entry, next, step});
    put(b.body, spv::OpPhi, {b.boolean, found, no, entry, matched, step});
    const auto remains = b.binary(spv::OpULessThan, b.boolean, probe, limit);
    auto search = b.binary(spv::OpLogicalAnd, b.boolean, remains, b.unary(spv::OpLogicalNot, b.boolean, found));
    auto slot = probe;
    if (hash_table) {
        // Keep the address within the table even for the terminating loop iteration.
        const auto offset = b.binary(spv::OpUMod, b.u32, b.add(hash, probe), table_size);
        const auto value = b.word(b.add(table_base, offset));
        const auto occupied = b.binary(spv::OpINotEqual, b.boolean, value, zero);
        const auto valid = b.binary(spv::OpULessThanEqual, b.boolean, value, count);
        search = b.binary(spv::OpLogicalAnd, b.boolean, search,
            b.binary(spv::OpLogicalAnd, b.boolean, occupied, valid));
        slot = b.binary(spv::OpISub, b.u32, value, b.constant(1));
    }
    put(b.body, spv::OpLoopMerge, {done, step, spv::LoopControlMaskNone});
    put(b.body, spv::OpBranchConditional, {search, read, done});
    put(b.body, spv::OpLabel, {read});
    const auto record = geometry_capture_record_offset(b, slot, stride);
    auto same = b.binary(spv::OpIEqual, b.boolean, bucket, b.word(b.add(record, b.constant(1))));
    for (uint32_t i = 0; i < key.size(); ++i) {
        const auto value = b.word(b.add(record, b.constant(key_offset + i)));
        same = b.binary(spv::OpLogicalAnd, b.boolean, same, b.binary(spv::OpIEqual, b.boolean, value, key[i]));
    }
    put(b.body, spv::OpBranch, {step});
    put(b.body, spv::OpLabel, {step});
    put(b.body, spv::OpIAdd, {b.u32, next, probe, b.constant(1)});
    put(b.body, spv::OpCopyObject, {b.boolean, matched, same});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {done});
    return found;
}

Words make_geometry_capture(const Words& source, const Lowering& module,
                            const std::vector<Leaf>& inputs, uint32_t primitive_id, uint32_t input_mode,
                            uint32_t vertices, uint32_t instance_location, bool point_size,
                            VertexStore16BitArithmetic arithmetic, bool filter_incomplete_tessellation,
                            uint32_t set, GeometryStoreBufferBindings bindings) {
    Builder b(source[3], source[1] >= 0x10300 ? spv::StorageClassStorageBuffer : spv::StorageClassUniform);
    reuse_module_types(b, module, false);
    const auto packet_type = b.vector_type(b.u32, 4);
    const auto color_tiles = bindings.color_tiles;
    const bool transform_feedback = bindings.transform_feedback;
    const bool color = color_tiles.width != 0;
    const bool collect = color && bindings.color_coordinate_location != UINT32_MAX;
    const auto main = b.id();
    const auto position_type = b.vector_type(b.f32, 4);
    const auto position = b.id(), center = b.id(), one = b.id();
    const auto zero = b.float_zero();
    put(b.declarations, spv::OpConstant, {b.f32, one, 0x3f800000});
    put(b.declarations, spv::OpConstantComposite, {position_type, center, zero, zero, zero, one});
    put(b.declarations, spv::OpVariable,
        {b.pointer(spv::StorageClassOutput, position_type), position, spv::StorageClassOutput});
    put(b.annotations, spv::OpDecorate, {position, spv::DecorationBuiltIn, spv::BuiltInPosition});
    uint32_t point = 0;
    if (point_size) {
        point = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassOutput, b.f32), point, spv::StorageClassOutput});
        put(b.annotations, spv::OpDecorate, {point, spv::DecorationBuiltIn, spv::BuiltInPointSize});
    }
    const bool generated_id = !primitive_id;
    if (generated_id) {
        primitive_id = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassInput, b.i32), primitive_id, spv::StorageClassInput});
        put(b.annotations, spv::OpDecorate, {primitive_id, spv::DecorationBuiltIn, spv::BuiltInPrimitiveId});
    }
    uint32_t instance = 0;
    if (instance_location != UINT32_MAX) {
        const auto array = b.type(spv::OpTypeArray, {b.u32, b.constant(vertices)});
        instance = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassInput, array), instance, spv::StorageClassInput});
        put(b.annotations, spv::OpDecorate, {instance, spv::DecorationLocation, instance_location});
    }
    uint32_t coordinates = 0;
    if (collect) {
        const auto array = b.type(spv::OpTypeArray, {b.vector_type(b.u32, 3), b.constant(vertices)});
        coordinates = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassInput, array), coordinates, spv::StorageClassInput});
        put(b.annotations, spv::OpDecorate, {coordinates, spv::DecorationLocation, bindings.color_coordinate_location});
        b.inputs = b.buffer(set, bindings.input, true);
    }
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    const auto entry_label = b.id();
    put(b.body, spv::OpLabel, {entry_label});
    const auto id_type = generated_id ? b.i32 : module.defs.at(module.defs.at(primitive_id).type).w[3];
    const auto id_value = b.load(id_type, primitive_id);
    Words lanes, packets;
    auto pack = [&](uint32_t value) {
        lanes.push_back(value);
        if (lanes.size() == 4) {
            const auto payload = b.op(spv::OpCompositeConstruct, packet_type, lanes);
            if (color) {
                packets.push_back(payload);
                lanes.clear();
                return;
            }
            const auto packet = b.id();
            put(b.declarations, spv::OpVariable,
                {b.pointer(spv::StorageClassOutput, packet_type), packet, spv::StorageClassOutput});
            put(b.annotations, spv::OpDecorate, {packet, spv::DecorationLocation, uint32_t(packets.size())});
            put(b.annotations, spv::OpDecorate, {packet, spv::DecorationFlat});
            packets.push_back(packet);
            b.store(packet, payload);
            lanes.clear();
        }
    };
    const auto patch_id = id_type == b.u32 ? id_value : b.unary(spv::OpBitcast, b.u32, id_value);
    auto packed_patch = color ? b.add(patch_id, b.constant(1)) : patch_id;
    Words key;
    if (collect) {
        const auto invalid = b.constant(UINT32_MAX);
        for (uint32_t vertex = 0; vertex < vertices; ++vertex) {
            for (uint32_t lane = 0; lane < 3; ++lane) {
                const auto word = b.load(b.u32, b.access(spv::StorageClassInput, b.u32, coordinates,
                    {b.constant(vertex), b.constant(lane)}));
                key.push_back(word);
            }
            const auto ambiguous = b.binary(spv::OpIEqual, b.boolean, key[vertex * 3], invalid);
            packed_patch = b.op(spv::OpSelect, b.u32, {ambiguous, invalid, packed_patch});
        }
    }
    pack(packed_patch);
    auto tag = b.constant(0);
    if (instance) {
        const auto read_instance = [&](uint32_t vertex) {
            return b.load(b.u32, b.access(spv::StorageClassInput, b.u32, instance, {b.constant(vertex)}));
        };
        tag = read_instance(0);
        if (filter_incomplete_tessellation) {
            // Evaluation replay writes this tag when it cannot reconstruct a vertex.
            const auto missing = b.constant(UINT32_MAX);
            for (uint32_t vertex = 1; vertex < vertices; ++vertex) {
                const auto absent = b.binary(spv::OpIEqual, b.boolean, read_instance(vertex), missing);
                tag = b.op(spv::OpSelect, b.u32, {absent, missing, tag});
            }
        }
    }
    pack(tag);
    pack(b.constant(0));
    std::set<uint32_t> used_inputs;
    if (!generated_id) used_inputs.insert(primitive_id);
    for (const auto& field : inputs) {
        used_inputs.insert(field.variable);
        Words indices;
        for (const auto index : field.path) indices.push_back(b.constant(index));
        const auto address = indices.empty() ? field.variable :
            b.access(spv::StorageClassInput, field.type, field.variable, std::move(indices));
        pack_interface_value(b, field, b.load(field.type, address),
            [&](uint32_t, uint32_t value) { pack(value); });
    }
    const auto key_offset = uint32_t(packets.size() * 4 + lanes.size());
    for (auto word : key) pack(word);
    if (!lanes.empty()) {
        const auto padding = 4 - lanes.size();
        for (size_t i = 0; i < padding; ++i) pack(b.constant(0));
    }
    uint32_t finish = 0;
    if (transform_feedback) {
        const auto stride = uint32_t(packets.size() * 4 * sizeof(uint32_t));
        for (uint32_t i = 0; i < packets.size(); ++i) {
            put(b.annotations, spv::OpDecorate, {packets[i], spv::DecorationXfbBuffer, 0});
            put(b.annotations, spv::OpDecorate, {packets[i], spv::DecorationXfbStride, stride});
            put(b.annotations, spv::OpDecorate, {packets[i], spv::DecorationOffset, uint32_t(i * 4 * sizeof(uint32_t))});
        }
    }
    uint32_t valid_primitive = 0, color_bucket = 0;
    if (collect) {
        color_bucket = geometry_capture_bucket(b, patch_id, tag, instance != 0);
        const auto seen = geometry_capture_has_key(b, entry_label, color_bucket, key, key_offset,
            uint32_t(packets.size() * 4), bindings.color_hash_table);
        valid_primitive = b.binary(spv::OpLogicalAnd, b.boolean, b.unary(spv::OpLogicalNot, b.boolean, seen),
            b.binary(spv::OpULessThan, b.boolean, color_bucket, b.param(geometry_capture_bucket_word)));
    }
    if ((transform_feedback || color) && filter_incomplete_tessellation) {
        const auto complete = b.binary(spv::OpINotEqual, b.boolean, tag, b.constant(UINT32_MAX));
        valid_primitive = valid_primitive ?
            b.binary(spv::OpLogicalAnd, b.boolean, valid_primitive, complete) : complete;
    }
    if (valid_primitive) {
        const auto emit = b.id();
        finish = b.id();
        put(b.body, spv::OpSelectionMerge, {finish, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {valid_primitive, emit, finish});
        put(b.body, spv::OpLabel, {emit});
    }
    uint32_t color_output = 0;
    if (color) {
        color_output = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassOutput, packet_type), color_output, spv::StorageClassOutput});
        put(b.annotations, spv::OpDecorate, {color_output, spv::DecorationLocation, 0});
        put(b.annotations, spv::OpDecorate, {color_output, spv::DecorationFlat});
        const auto packet_count = uint32_t(packets.size());
        const auto bucket = collect ? color_bucket : b.add(patch_id, b.mul(tag, b.constant(31)));
        uint32_t tile_x, tile_y;
        if (collect) {
            const auto rows = b.constant(color_tiles.height), columns = b.constant(color_tiles.width);
            const auto groups = geometry_color_groups(b, rows);
            const auto group = b.binary(spv::OpUMod, b.u32, bucket, groups);
            tile_x = b.constant(0);
            tile_y = group;
            if (color_tiles.width > 1 || color_tiles.height > 1) {
                // Give sparse draws more tiles without treating user varyings as identity.
                // A pass that captured anything changes the seed for the remaining keys.
                // Exact key comparisons still prevent a primitive from being collected twice.
                auto hash = b.binary(spv::OpBitwiseXor, b.u32, b.constant(2166136261u),
                    b.mul(b.param(0), b.constant(0x9e3779b9u)));
                for (const auto word : key)
                    hash = b.mul(b.binary(spv::OpBitwiseXor, b.u32, hash, word), b.constant(16777619u));
                // TessCoord float bits often share their low bits at integer levels.
                const auto fold = [&](uint32_t shift) {
                    hash = b.binary(spv::OpBitwiseXor, b.u32, hash,
                        b.binary(spv::OpShiftRightLogical, b.u32, hash, b.constant(shift)));
                };
                fold(16);
                hash = b.mul(hash, b.constant(0x85ebca6bu));
                fold(13);
                const auto owned_rows = geometry_color_group_rows(b, rows, groups, group);
                const auto tile = b.binary(spv::OpUMod, b.u32, hash, b.mul(owned_rows, columns));
                tile_x = b.binary(spv::OpUMod, b.u32, tile, columns);
                tile_y = b.add(group, b.mul(b.binary(spv::OpUDiv, b.u32, tile, columns), groups));
            }
        } else {
            const auto tile = b.binary(spv::OpUMod, b.u32, bucket, b.constant(color_tiles.width * color_tiles.height));
            tile_x = b.binary(spv::OpUMod, b.u32, tile, b.constant(color_tiles.width));
            tile_y = b.binary(spv::OpUDiv, b.u32, tile, b.constant(color_tiles.width));
        }
        const auto to_clip = [&](uint32_t pixel, uint32_t extent) {
            const auto center = b.binary(spv::OpFAdd, b.f32, b.unary(spv::OpConvertUToF, b.f32, pixel),
                b.floating_constant(b.f32, 0.5f));
            return b.binary(spv::OpFSub, b.f32,
                b.binary(spv::OpFMul, b.f32, center, b.floating_constant(b.f32, 2.0f / float(extent))), one);
        };
        const auto y = to_clip(tile_y, color_tiles.height);
        const auto first_x = b.mul(tile_x, b.constant(packet_count));
        for (uint32_t i = 0; i < packet_count; ++i) {
            const auto x = to_clip(b.add(first_x, b.constant(i)), color_tiles.width * packet_count);
            b.store(position, b.op(spv::OpCompositeConstruct, position_type, {x, y, zero, one}));
            // Geometry outputs become undefined after each emitted point.
            if (point) b.store(point, one);
            b.store(color_output, packets[i]);
            put(b.body, spv::OpEmitVertex, {});
            put(b.body, spv::OpEndPrimitive, {});
        }
    } else {
        b.store(position, center);
        if (point) b.store(point, one);
        put(b.body, spv::OpEmitVertex, {});
        put(b.body, spv::OpEndPrimitive, {});
    }
    if (finish) {
        put(b.body, spv::OpBranch, {finish});
        put(b.body, spv::OpLabel, {finish});
    }
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});

    Words prefix, annotations, declarations;
    add_16bit_capabilities(module, arithmetic, b, false, prefix);
    if (transform_feedback && !declares_capability(module, spv::CapabilityTransformFeedback))
        put(prefix, spv::OpCapability, {spv::CapabilityTransformFeedback});
    if (point && !declares_capability(module, spv::CapabilityGeometryPointSize))
        put(prefix, spv::OpCapability, {spv::CapabilityGeometryPointSize});
    std::set<uint32_t> retained;
    for (const auto& inst : module.ins) {
        if (inst.op() == spv::OpFunction) break;
        if (inst.result && (inst.op() != spv::OpVariable || used_inputs.count(inst.result)))
            retained.insert(inst.result);
    }
    for (const auto& inst : module.ins) {
        if (inst.op() == spv::OpFunction) break;
        const auto& w = inst.w;
        const auto op = inst.op();
        if (op == spv::OpCapability || op == spv::OpExtension || op == spv::OpExtInstImport || op == spv::OpMemoryModel) {
            prefix.insert(prefix.end(), w.begin(), w.end());
        } else if (op == spv::OpDecorate || op == spv::OpMemberDecorate) {
            if (retained.count(w[1])) annotations.insert(annotations.end(), w.begin(), w.end());
        } else if (inst.result && retained.count(inst.result) && !debug_op(op)) {
            declarations.insert(declarations.end(), w.begin(), w.end());
        }
    }
    Words entry(used_inputs.begin(), used_inputs.end()), modes;
    if (generated_id) entry.push_back(primitive_id);
    if (instance) entry.push_back(instance);
    if (coordinates) {
        entry.push_back(coordinates);
        if (source[1] >= 0x10400) entry.push_back(b.inputs);
    }
    if (color) entry.push_back(color_output);
    else entry.insert(entry.end(), packets.begin(), packets.end());
    entry.push_back(position);
    if (point) entry.push_back(point);
    put(modes, spv::OpExecutionMode, {main, input_mode});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeInvocations, 1});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeOutputPoints});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeOutputVertices, color ? uint32_t(packets.size()) : 1u});
    if (transform_feedback) put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeXfb});
    return finish_control_module(source, spv::ExecutionModelGeometry, main, entry, modes, b,
                                 std::move(prefix), annotations, declarations, {});
}

Words make_geometry_capture_fragment(uint32_t set, uint32_t binding, uint32_t packets, bool tagged_instances) {
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(set, binding, false);
    const auto packet_type = b.vector_type(b.u32, 4);
    Words entry;
    for (uint32_t i = 0; i < packets; ++i) {
        const auto input = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassInput, packet_type), input, spv::StorageClassInput});
        put(b.annotations, spv::OpDecorate, {input, spv::DecorationLocation, i});
        put(b.annotations, spv::OpDecorate, {input, spv::DecorationFlat});
        entry.push_back(input);
    }
    const auto main = b.id(), reserve = b.id(), emit = b.id(), reserved = b.id(), done = b.id();
    const auto zero = b.constant(0);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto first = b.load(packet_type, entry.front());
    const auto patch = b.op(spv::OpCompositeExtract, b.u32, {first, 0});
    const auto buckets = b.param(geometry_capture_bucket_word);
    const auto patches = b.param(offsetof(GeometryStoreCaptureHeader, patch_count) / sizeof(uint32_t));
    auto bucket = patch;
    auto valid_bucket = b.binary(spv::OpULessThan, b.boolean, patch, patches);
    if (tagged_instances) {
        const auto instance = b.op(spv::OpCompositeExtract, b.u32, {first, 1});
        const auto base_instance = b.param(offsetof(GeometryStoreCaptureHeader, first_instance) / sizeof(uint32_t));
        const auto local_instance = b.binary(spv::OpISub, b.u32, instance, base_instance);
        bucket = b.add(b.mul(local_instance, patches), patch);
        const auto valid_instance = b.binary(spv::OpULessThan, b.boolean, local_instance,
            b.binary(spv::OpUDiv, b.u32, buckets, patches));
        valid_bucket = b.binary(spv::OpLogicalAnd, b.boolean, valid_bucket, valid_instance);
    }
    put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {valid_bucket, reserve, done});
    put(b.body, spv::OpLabel, {reserve});
    const auto count = b.access(b.storage, b.u32, b.inputs, {zero, zero});
    const auto slot = b.op(spv::OpAtomicIAdd, b.u32, {count, b.constant(spv::ScopeDevice), zero, b.constant(1)});
    constexpr auto capacity_word = offsetof(GeometryStoreCaptureHeader, capacity) / sizeof(uint32_t);
    const auto inside = b.binary(spv::OpULessThan, b.boolean, slot, b.param(capacity_word));
    put(b.body, spv::OpSelectionMerge, {reserved, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {inside, emit, reserved});
    put(b.body, spv::OpLabel, {emit});
    const auto counts = b.constant(geometry_capture_header_words);
    const auto counter = b.access(b.storage, b.u32, b.inputs, {zero, b.add(counts, bucket)});
    const auto ordinal = b.op(spv::OpAtomicIAdd, b.u32, {counter, b.constant(spv::ScopeDevice), zero, b.constant(1)});
    const auto base = b.add(b.add(counts, buckets), b.mul(slot, b.constant(4 * packets)));
    const auto save = [&](uint32_t offset, uint32_t word) {
        b.store(b.access(b.storage, b.u32, b.inputs, {zero, b.add(base, b.constant(offset))}), word);
    };
    save(0, patch);
    save(1, bucket);
    save(2, ordinal);
    for (uint32_t i = 0; i < packets; ++i) {
        const auto value = i ? b.load(packet_type, entry[i]) : first;
        for (uint32_t lane = i ? 0 : geometry_capture_record_words; lane < 4; ++lane)
            save(i * 4 + lane, b.op(spv::OpCompositeExtract, b.u32, {value, lane}));
    }
    put(b.body, spv::OpBranch, {reserved});
    put(b.body, spv::OpLabel, {reserved});
    put(b.body, spv::OpBranch, {done});
    put(b.body, spv::OpLabel, {done});
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    put(prefix, spv::OpCapability, {spv::CapabilityShader});
    put(prefix, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeOriginUpperLeft});
    return finish_control_module({spv::MagicNumber, 0x10000, 0, 0, 0}, spv::ExecutionModelFragment,
                                 main, entry, modes, b, std::move(prefix), {}, {}, {});
}

uint32_t count_feedback_records(Builder& b, uint32_t entry, uint32_t capacity, uint32_t first_word,
                                uint32_t stride_words) {
    const auto loop = b.id(), advance = b.id(), done = b.id();
    const auto low = b.id(), high = b.id(), next_low = b.id(), next_high = b.id();
    const auto zero = b.constant(0), one = b.constant(1);
    // One additional slot distinguishes a full capture from overflow. XFB
    // appends complete points and unwritten records keep the sentinel patch ID.
    const auto end = b.add(capacity, one);
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {loop});
    put(b.body, spv::OpPhi, {b.u32, low, zero, entry, next_low, advance});
    put(b.body, spv::OpPhi, {b.u32, high, end, entry, next_high, advance});
    const auto search = b.binary(spv::OpULessThan, b.boolean, low, high);
    put(b.body, spv::OpLoopMerge, {done, advance, spv::LoopControlMaskNone});
    put(b.body, spv::OpBranchConditional, {search, advance, done});
    put(b.body, spv::OpLabel, {advance});
    const auto mid = b.binary(spv::OpShiftRightLogical, b.u32, b.add(low, high), one);
    const auto patch = b.word(b.add(b.constant(first_word), b.mul(mid, b.constant(stride_words))));
    const auto unwritten = b.binary(spv::OpIEqual, b.boolean, patch, b.constant(UINT32_MAX));
    put(b.body, spv::OpSelect, {b.u32, next_low, unwritten, low, b.add(mid, one)});
    put(b.body, spv::OpSelect, {b.u32, next_high, unwritten, mid, high});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {done});
    return low;
}

uint32_t geometry_bucket_offsets(Builder& b, uint32_t entry) {
    const auto loop = b.id(), advance = b.id(), done = b.id();
    const auto bucket = b.id(), offset = b.id(), next_bucket = b.id(), next_offset = b.id();
    const auto zero = b.constant(0);
    const auto buckets = b.param(geometry_capture_bucket_word);
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {loop});
    put(b.body, spv::OpPhi, {b.u32, bucket, zero, entry, next_bucket, advance});
    put(b.body, spv::OpPhi, {b.u32, offset, zero, entry, next_offset, advance});
    const auto more = b.binary(spv::OpULessThan, b.boolean, bucket, buckets);
    put(b.body, spv::OpLoopMerge, {done, advance, spv::LoopControlMaskNone});
    put(b.body, spv::OpBranchConditional, {more, advance, done});
    put(b.body, spv::OpLabel, {advance});
    const auto cell = b.access(b.storage, b.u32, b.inputs,
        {zero, b.add(b.constant(geometry_capture_header_words), bucket)});
    const auto count = b.load(b.u32, cell);
    b.store(cell, offset);
    put(b.body, spv::OpIAdd, {b.u32, next_bucket, bucket, b.constant(1)});
    put(b.body, spv::OpIAdd, {b.u32, next_offset, offset, count});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {done});
    return offset;
}

uint32_t insert_capture_key(Builder& b, uint32_t entry, uint32_t hash, uint32_t slot,
                            uint32_t base, uint32_t size) {
    const auto zero = b.constant(0), one = b.constant(1);
    const auto start = b.binary(spv::OpUMod, b.u32, hash, size);
    const auto loop = b.id(), attempt = b.id(), step = b.id(), done = b.id();
    const auto probe = b.id(), next = b.id(), inserted = b.id(), claimed = b.id(), no = b.id();
    put(b.declarations, spv::OpConstantFalse, {b.boolean, no});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {loop});
    put(b.body, spv::OpPhi, {b.u32, probe, zero, entry, next, step});
    put(b.body, spv::OpPhi, {b.boolean, inserted, no, entry, claimed, step});
    const auto remains = b.binary(spv::OpULessThan, b.boolean, probe, size);
    const auto search = b.binary(spv::OpLogicalAnd, b.boolean, remains, b.unary(spv::OpLogicalNot, b.boolean, inserted));
    put(b.body, spv::OpLoopMerge, {done, step, spv::LoopControlMaskNone});
    put(b.body, spv::OpBranchConditional, {search, attempt, done});
    put(b.body, spv::OpLabel, {attempt});
    const auto offset = b.binary(spv::OpUMod, b.u32, b.add(start, probe), size);
    const auto address = b.access(b.storage, b.u32, b.inputs, {zero, b.add(base, offset)});
    const auto previous = b.op(spv::OpAtomicCompareExchange, b.u32,
        {address, b.constant(spv::ScopeDevice), zero, zero, b.add(slot, one), zero});
    put(b.body, spv::OpBranch, {step});
    put(b.body, spv::OpLabel, {step});
    put(b.body, spv::OpIAdd, {b.u32, next, probe, one});
    put(b.body, spv::OpIEqual, {b.boolean, claimed, previous, zero});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {done});
    return inserted;
}

Words make_geometry_color_compact(uint32_t set, GeometryStoreBufferBindings bindings, uint32_t stride,
                                  uint32_t key_offset, uint32_t key_words, bool tagged, bool verify = false) {
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(set, bindings.input, false);
    const auto texels = b.buffer(set, bindings.color_texel_binding, true);
    const auto gid = b.id();
    put(b.declarations, spv::OpVariable, {b.pointer(spv::StorageClassInput, b.v3uint), gid, spv::StorageClassInput});
    put(b.annotations, spv::OpDecorate, {gid, spv::DecorationBuiltIn, spv::BuiltInGlobalInvocationId});
    const auto main = b.id(), entry = b.id(), first = b.id(), loop = b.id(), inspect = b.id(), occupied = b.id(),
        next_tile = b.id(), row_done = b.id(), done = b.id();
    const auto zero = b.constant(0), one = b.constant(1);
    const auto columns = b.constant(bindings.color_tiles.width), rows = b.constant(bindings.color_tiles.height);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {entry});
    const auto group = b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, gid), 0});
    const auto groups = geometry_color_groups(b, rows);
    auto valid_group = b.binary(spv::OpULessThan, b.boolean, group, groups);
    if (bindings.color_hash_table && bindings.color_tiles.height <= kVertexStoreWorkGroupSize) {
        constexpr auto draw_count = offsetof(GeometryStoreCaptureHeader, native_draw) / sizeof(uint32_t);
        valid_group = b.binary(spv::OpLogicalAnd, b.boolean, valid_group,
            b.binary(spv::OpINotEqual, b.boolean, b.param(draw_count), zero));
    }
    put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {valid_group, first, done});
    put(b.body, spv::OpLabel, {first});
    const auto tile_count = b.mul(geometry_color_group_rows(b, rows, groups, group), columns);
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {loop});
    const auto tile = b.id(), next = b.id();
    put(b.body, spv::OpPhi, {b.u32, tile, zero, first, next, next_tile});
    const auto more = b.binary(spv::OpULessThan, b.boolean, tile, tile_count);
    put(b.body, spv::OpLoopMerge, {row_done, next_tile, spv::LoopControlMaskNone});
    put(b.body, spv::OpBranchConditional, {more, inspect, row_done});
    put(b.body, spv::OpLabel, {inspect});
    const auto row = b.add(group, b.mul(b.binary(spv::OpUDiv, b.u32, tile, columns), groups));
    const auto column = b.binary(spv::OpUMod, b.u32, tile, columns);
    const auto pixel = b.mul(b.add(b.mul(row, columns), column), b.constant(stride));
    const auto load = [&](uint32_t lane) {
        return b.load(b.u32, b.access(b.storage, b.u32, texels, {zero, b.add(pixel, b.constant(lane))}));
    };
    const auto tag = load(0);
    const auto present = b.binary(spv::OpINotEqual, b.boolean, tag, zero);
    const auto tile_done = b.id();
    put(b.body, spv::OpSelectionMerge, {tile_done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {present, occupied, tile_done});
    put(b.body, spv::OpLabel, {occupied});
    const auto cell = [&](uint32_t word) { return b.access(b.storage, b.u32, b.inputs, {zero, word}); };
    const auto overflow = [&](uint32_t value) {
        constexpr auto word = offsetof(GeometryStoreCaptureHeader, overflow) / sizeof(uint32_t);
        b.op(spv::OpAtomicOr, b.u32, {cell(b.constant(word)), b.constant(spv::ScopeDevice), zero, value});
    };
    if (verify) {
        overflow(one);
    } else {
        const auto patch = b.binary(spv::OpISub, b.u32, tag, one);
        const auto bucket = geometry_capture_bucket(b, patch, load(1), tagged);
        auto valid = b.binary(spv::OpULessThan, b.boolean, bucket, b.param(geometry_capture_bucket_word));
        valid = b.binary(spv::OpLogicalAnd, b.boolean, valid,
            b.binary(spv::OpULessThan, b.boolean, patch, b.param(offsetof(GeometryStoreCaptureHeader, patch_count) / sizeof(uint32_t))));
        valid = b.binary(spv::OpLogicalAnd, b.boolean, valid,
            b.binary(spv::OpIEqual, b.boolean, group, b.binary(spv::OpUMod, b.u32, bucket, groups)));
        const auto append = b.id(), invalid = b.id(), appended = b.id();
        put(b.body, spv::OpSelectionMerge, {appended, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {valid, append, invalid});
        put(b.body, spv::OpLabel, {invalid});
        overflow(one);
        put(b.body, spv::OpBranch, {appended});
        put(b.body, spv::OpLabel, {append});
        const auto slot = b.op(spv::OpAtomicIAdd, b.u32, {cell(zero), b.constant(spv::ScopeDevice), zero, one});
        const auto fits = b.binary(spv::OpULessThan, b.boolean, slot,
            b.param(offsetof(GeometryStoreCaptureHeader, capacity) / sizeof(uint32_t)));
        const auto save = b.id(), full = b.id(), saved = b.id();
        put(b.body, spv::OpSelectionMerge, {saved, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {fits, save, full});
        put(b.body, spv::OpLabel, {full});
        overflow(one);
        put(b.body, spv::OpBranch, {saved});
        put(b.body, spv::OpLabel, {save});
        const auto bucket_cell = cell(b.add(b.constant(geometry_capture_header_words), bucket));
        // One invocation owns all rows for its group and advances their bucket counts in order.
        const auto ordinal = b.load(b.u32, bucket_cell);
        b.store(bucket_cell, b.add(ordinal, one));
        const auto record = geometry_capture_record_offset(b, slot, stride);
        b.store(cell(record), patch);
        b.store(cell(b.add(record, one)), bucket);
        b.store(cell(b.add(record, b.constant(2))), ordinal);
        for (uint32_t lane = geometry_capture_record_words; lane < stride; ++lane)
            b.store(cell(b.add(record, b.constant(lane))), load(lane));
        if (bindings.color_hash_table) {
            Words key;
            for (uint32_t i = 0; i < key_words; ++i) key.push_back(load(key_offset + i));
            const auto capacity = b.param(offsetof(GeometryStoreCaptureHeader, capacity) / sizeof(uint32_t));
            const auto size = b.mul(capacity, b.constant(capture_hash_slots_per_record));
            const auto base = geometry_color_hash_base(b, capacity, stride);
            const auto indexed = insert_capture_key(b, save, capture_key_hash(b, bucket, key), slot, base, size);
            overflow(b.op(spv::OpSelect, b.u32, {indexed, zero, one}));
        }
        put(b.body, spv::OpBranch, {saved});
        put(b.body, spv::OpLabel, {saved});
        put(b.body, spv::OpBranch, {appended});
        put(b.body, spv::OpLabel, {appended});
    }
    put(b.body, spv::OpBranch, {tile_done});
    put(b.body, spv::OpLabel, {tile_done});
    put(b.body, spv::OpBranch, {next_tile});
    put(b.body, spv::OpLabel, {next_tile});
    put(b.body, spv::OpIAdd, {b.u32, next, tile, one});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {row_done});
    put(b.body, spv::OpBranch, {done});
    put(b.body, spv::OpLabel, {done});
    if (!verify && bindings.color_hash_table && bindings.color_tiles.height <= kVertexStoreWorkGroupSize) {
        // Every color tile belongs to this workgroup. The leader publishes the
        // next draw only after all of its invocations have finished collecting.
        const auto scope = b.constant(spv::ScopeWorkgroup);
        put(b.body, spv::OpControlBarrier, {scope, scope,
            b.constant(spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsUniformMemoryMask)});
        const auto update = b.id(), complete = b.id();
        const auto leader = b.binary(spv::OpIEqual, b.boolean, group, zero);
        put(b.body, spv::OpSelectionMerge, {complete, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {leader, update, complete});
        put(b.body, spv::OpLabel, {update});
        constexpr auto previous = offsetof(GeometryStoreCaptureHeader, color_previous_count) / sizeof(uint32_t);
        constexpr auto next_draw = offsetof(GeometryStoreCaptureHeader, native_draw) / sizeof(uint32_t);
        const auto current = b.op(spv::OpAtomicLoad, b.u32, {cell(zero), scope, zero});
        const auto exhausted = b.binary(spv::OpIEqual, b.boolean, current, b.param(previous));
        b.store(cell(b.constant(next_draw)), b.op(spv::OpSelect, b.u32, {exhausted, zero, b.param(next_draw)}));
        b.store(cell(b.constant(previous)), current);
        put(b.body, spv::OpBranch, {complete});
        put(b.body, spv::OpLabel, {complete});
    }
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    put(prefix, spv::OpCapability, {spv::CapabilityShader});
    put(prefix, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, kVertexStoreWorkGroupSize, 1, 1});
    return finish_control_module({spv::MagicNumber, 0x10000, 0, 0, 0}, spv::ExecutionModelGLCompute,
        main, {gid}, modes, b, std::move(prefix), {}, {}, {});
}

Words make_geometry_capture_order(uint32_t set, uint32_t binding, uint32_t invocations, uint32_t vertices_per_record,
                                  uint32_t feedback_stride_words, bool color = false) {
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(set, binding, false);
    const auto main = b.id(), entry = b.id();
    const auto zero = b.constant(0);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {entry});
    constexpr auto capacity_word = offsetof(GeometryStoreCaptureHeader, capacity) / sizeof(uint32_t);
    constexpr auto dispatch_word = offsetof(GeometryStoreCaptureHeader, dispatch) / sizeof(uint32_t);
    constexpr auto draw_word = offsetof(GeometryStoreCaptureHeader, draw) / sizeof(uint32_t);
    const auto capacity = b.param(capacity_word);
    const auto offset = feedback_stride_words ? count_feedback_records(b, entry, capacity, geometry_capture_header_words, feedback_stride_words)
                                              : geometry_bucket_offsets(b, entry);
    const auto in_buffer = b.binary(spv::OpULessThanEqual, b.boolean, offset, capacity);
    const auto vertices_per_primitive = invocations * vertices_per_record;
    const auto count_fits = b.binary(spv::OpULessThanEqual, b.boolean, offset, b.constant(UINT32_MAX / vertices_per_primitive));
    auto valid = b.binary(spv::OpLogicalAnd, b.boolean, in_buffer, count_fits);
    if (!feedback_stride_words)
        valid = b.binary(spv::OpLogicalAnd, b.boolean, valid, b.binary(spv::OpIEqual, b.boolean, offset, b.param(0)));
    constexpr auto overflow_word = offsetof(GeometryStoreCaptureHeader, overflow) / sizeof(uint32_t);
    if (color)
        valid = b.binary(spv::OpLogicalAnd, b.boolean, valid,
            b.binary(spv::OpIEqual, b.boolean, b.param(overflow_word), zero));
    const auto count_for_draw = b.op(spv::OpSelect, b.u32, {valid, offset, zero});
    const auto one = b.constant(1);
    const auto has_work = b.binary(spv::OpINotEqual, b.boolean, count_for_draw, zero);
    const auto groups = b.add(b.binary(spv::OpUDiv, b.u32,
        b.binary(spv::OpISub, b.u32, count_for_draw, one), b.constant(kVertexStoreWorkGroupSize)), one);
    const auto save = [&](uint32_t field, uint32_t value) {
        b.store(b.access(b.storage, b.u32, b.inputs, {zero, b.constant(field)}), value);
    };
    if (feedback_stride_words) save(0, offset);
    save(overflow_word, b.op(spv::OpSelect, b.u32, {valid, b.param(overflow_word), one}));
    save(dispatch_word, b.op(spv::OpSelect, b.u32, {has_work, groups, zero}));
    save(dispatch_word + 1, b.constant(invocations));
    save(dispatch_word + 2, one);
    save(draw_word, b.mul(count_for_draw, b.constant(vertices_per_primitive)));
    save(draw_word + 1, one);
    save(draw_word + 2, zero);
    save(draw_word + 3, zero);
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    put(prefix, spv::OpCapability, {spv::CapabilityShader});
    put(prefix, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    return finish_control_module({spv::MagicNumber, 0x10000, 0, 0, 0}, spv::ExecutionModelGLCompute,
                                 main, {}, modes, b, std::move(prefix), {}, {}, {});
}

uint32_t indirect_vertex_count(Builder& b, uint32_t raw_count, uint32_t byte_count_offset, uint32_t byte_count_stride) {
    const auto zero = b.constant(0), one = b.constant(1);
    const auto enough_bytes = b.binary(spv::OpUGreaterThanEqual, b.boolean, raw_count, byte_count_offset);
    const auto bytes = b.op(spv::OpSelect, b.u32, {enough_bytes,
        b.binary(spv::OpISub, b.u32, raw_count, byte_count_offset), zero});
    const auto is_byte_count = b.binary(spv::OpINotEqual, b.boolean, byte_count_stride, zero);
    const auto stride = b.op(spv::OpSelect, b.u32, {is_byte_count, byte_count_stride, one});
    return b.binary(spv::OpUDiv, b.u32, bytes, stride);
}

uint32_t address_counter_pointer(Builder& b, uint32_t low, uint32_t high) {
    const auto address = b.op(spv::OpCompositeConstruct, b.u32_pair_type(), {low, high});
    return b.unary(spv::OpBitcast, b.pointer(spv::StorageClassPhysicalStorageBuffer, b.u32), address);
}
uint32_t read_address_counter(Builder& b, uint32_t low, uint32_t high) {
    const auto pointer = address_counter_pointer(b, low, high);
    return b.op(spv::OpLoad, b.u32, {pointer, spv::MemoryAccessAlignedMask, sizeof(uint32_t)});
}

void parameter_shader_prefix(Words& prefix, bool address_counter) {
    put(prefix, spv::OpCapability, {spv::CapabilityShader});
    if (address_counter) {
        put(prefix, spv::OpCapability, {spv::CapabilityPhysicalStorageBufferAddresses});
        put(prefix, spv::OpExtension, string_words("SPV_KHR_physical_storage_buffer"));
    }
    put(prefix, spv::OpMemoryModel, {address_counter ? spv::AddressingModelPhysicalStorageBuffer64 :
        spv::AddressingModelLogical, spv::MemoryModelGLSL450});
}

Words make_geometry_capture_prepare(uint32_t set, uint32_t binding, bool address_counter = false) {
    using Header = GeometryStoreCaptureHeader;
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(set, binding, false);
    const auto main = b.id(), zero = b.constant(0), one = b.constant(1);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto param = [&](size_t byte) { return b.param(byte / sizeof(uint32_t)); };
    const auto flag = [&](uint32_t mask) {
        const auto bits = b.binary(spv::OpBitwiseAnd, b.u32, param(offsetof(Header, flags)), b.constant(mask));
        return b.binary(spv::OpINotEqual, b.boolean, bits, zero);
    };
    const auto select = [&](uint32_t condition, uint32_t a, uint32_t c) {
        return b.op(spv::OpSelect, b.u32, {condition, a, c});
    };
    const auto and_bool = [&](uint32_t a, uint32_t c) { return b.binary(spv::OpLogicalAnd, b.boolean, a, c); };
    constexpr auto args = offsetof(Header, native_draw);
    const auto index = param(offsetof(Header, draw_index));
    const auto counted = flag(GeometryCaptureCounted);
    const auto before_count = b.binary(spv::OpULessThan, b.boolean, index, param(offsetof(Header, native_count)));
    const auto enabled = and_bool(b.binary(spv::OpULessThan, b.boolean, index, param(offsetof(Header, max_draws))),
        b.binary(spv::OpLogicalOr, b.boolean, b.unary(spv::OpLogicalNot, b.boolean, counted), before_count));
    const auto raw_count = address_counter ? read_address_counter(b, param(args),
        param(args + offsetof(VkDrawIndexedIndirectCommand, firstInstance))) : param(args);
    const auto vertices = indirect_vertex_count(b, raw_count, param(offsetof(Header, byte_count_offset)),
                                                param(offsetof(Header, byte_count_stride)));
    const auto patches = b.binary(spv::OpUDiv, b.u32, vertices, param(offsetof(Header, patch_vertices)));
    const auto instances = param(args + offsetof(VkDrawIndexedIndirectCommand, instanceCount));
    const auto has_patches = b.binary(spv::OpINotEqual, b.boolean, patches, zero);
    const auto has_instances = b.binary(spv::OpINotEqual, b.boolean, instances, zero);
    const auto active = and_bool(enabled, and_bool(has_patches, has_instances));
    const auto max_instances = b.binary(spv::OpUDiv, b.u32, param(offsetof(Header, bucket_limit)),
        select(has_patches, patches, one));
    const auto fits = b.binary(spv::OpULessThanEqual, b.boolean, instances, max_instances);
    const auto tagged = b.binary(spv::OpLogicalOr, b.boolean, flag(GeometryCaptureInstances),
        b.binary(spv::OpIEqual, b.boolean, instances, one));
    const auto valid = and_bool(fits, tagged);
    const auto issued = and_bool(active, valid);
    const auto instance_base = select(flag(GeometryCaptureIndexed),
        param(args + offsetof(VkDrawIndexedIndirectCommand, firstInstance)),
        param(args + offsetof(VkDrawIndirectCommand, firstInstance)));
    const auto save = [&](size_t byte, uint32_t value) {
        b.store(b.access(b.storage, b.u32, b.inputs, {zero, b.constant(byte / sizeof(uint32_t))}), value);
    };
    save(offsetof(Header, patch_count), select(issued, patches, one));
    save(offsetof(Header, bucket_count), select(issued, b.mul(patches, instances), zero));
    save(offsetof(Header, first_instance), instance_base);
    save(args, vertices);
    save(args + offsetof(VkDrawIndexedIndirectCommand, instanceCount), select(issued, instances, zero));
    const auto overflow = and_bool(active, b.unary(spv::OpLogicalNot, b.boolean, valid));
    save(offsetof(Header, overflow), select(overflow, one, param(offsetof(Header, overflow))));
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    parameter_shader_prefix(prefix, address_counter);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    return finish_control_module({spv::MagicNumber, address_counter ? 0x10300u : 0x10000u, 0, 0, 0}, spv::ExecutionModelGLCompute,
                                 main, {}, modes, b, std::move(prefix), {}, {}, {});
}

uint32_t topology_vertices(VkPrimitiveTopology topology) {
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return 1;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return 2;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return 3;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return 4;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: return 6;
    default: return 0;
    }
}
uint32_t primitive_vertex(Builder& b, VkPrimitiveTopology topology, uint32_t primitive,
                          uint32_t primitive_count, uint32_t vertex, uint32_t width) {
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
        return b.add(primitive, b.constant(vertex));
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: {
        if (!vertex) return primitive;
        const auto odd = b.binary(spv::OpBitwiseAnd, b.u32, primitive, b.constant(1));
        const auto slot = vertex == 1 ? b.add(b.constant(1), odd)
            : b.binary(spv::OpISub, b.u32, b.constant(2), odd);
        return b.add(primitive, slot);
    }
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
        return vertex == 2 ? b.constant(0) : b.add(primitive, b.constant(vertex + 1));
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: {
        const auto zero = b.constant(0);
        const auto base = b.mul(primitive, b.constant(2));
        if (!vertex) return base;
        const auto odd = b.binary(spv::OpINotEqual, b.boolean,
            b.binary(spv::OpBitwiseAnd, b.u32, primitive, b.constant(1)), zero);
        const auto choose = [&](uint32_t condition, uint32_t on_true, uint32_t on_false) {
            return b.op(spv::OpSelect, b.u32, {condition, on_true, on_false});
        };
        const auto next = [&](uint32_t offset) { return b.add(base, b.constant(offset)); };
        const auto preceding = [&] { return b.binary(spv::OpISub, b.u32, base, b.constant(2)); };
        switch (vertex) {
        case 1: {
            const auto first = b.binary(spv::OpIEqual, b.boolean, primitive, zero);
            return choose(odd, next(3), choose(first, next(1), preceding()));
        }
        case 2: return choose(odd, next(4), next(2));
        case 3: {
            const auto last = b.binary(spv::OpIEqual, b.boolean,
                b.add(primitive, b.constant(1)), primitive_count);
            return choose(last, next(5), next(6));
        }
        case 4: return choose(odd, next(2), next(4));
        default: return choose(odd, preceding(), next(3));
        }
    }
    default:
        return b.add(b.mul(primitive, b.constant(width)), b.constant(vertex));
    }
}

uint32_t primitive_vertex(Builder& b, const GeometryStoreVertexStream& stream, uint32_t primitive,
                          uint32_t primitive_count, uint32_t vertex, uint32_t width,
                          uint32_t dynamic_topology) {
    if (!stream.dynamic_topology)
        return primitive_vertex(b, stream.topology, primitive, primitive_count, vertex, width);
    // The geometry execution mode fixes the width. Only strips and fans of
    // that width differ from the ordinary list mapping.
    constexpr VkPrimitiveTopology non_list[]{VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY};
    auto index = b.add(b.mul(primitive, b.constant(width)), b.constant(vertex));
    for (const auto topology : non_list) {
        if (topology_vertices(topology) != width)
            continue;
        const auto selected = b.binary(spv::OpIEqual, b.boolean, dynamic_topology, b.constant(topology));
        const auto mapped = primitive_vertex(b, topology, primitive, primitive_count, vertex, width);
        index = b.op(spv::OpSelect, b.u32, {selected, mapped, index});
    }
    return index;
}

struct PrimitiveSegment {
    uint32_t first_vertex, local_primitive, primitive_count;
};
PrimitiveSegment find_primitive_segment(Builder& b, uint32_t primitive, uint32_t primitive_count) {
    constexpr auto segment_base = sizeof(VertexStoreIndirectParameters) / sizeof(uint32_t);
    constexpr auto segment_words = sizeof(VertexStoreSegment) / sizeof(uint32_t);
    const auto zero = b.constant(0), one = b.constant(1);
    const auto segments = b.param(offsetof(VertexStoreIndirectParameters, segment_count) / sizeof(uint32_t));
    const auto segmented = b.binary(spv::OpINotEqual, b.boolean, segments, zero);
    const auto plain = b.id(), begin = b.id(), finish = b.id();
    put(b.body, spv::OpSelectionMerge, {finish, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {segmented, begin, plain});
    put(b.body, spv::OpLabel, {plain});
    put(b.body, spv::OpBranch, {finish});
    put(b.body, spv::OpLabel, {begin});
    const auto base = [&](uint32_t segment) {
        return b.add(b.constant(segment_base), b.mul(segment, b.constant(segment_words)));
    };
    const auto loop = b.id(), step = b.id(), found = b.id();
    const auto low = b.id(), high = b.id(), next_low = b.id(), next_high = b.id();
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {loop});
    put(b.body, spv::OpPhi, {b.u32, low, zero, begin, next_low, step});
    put(b.body, spv::OpPhi, {b.u32, high, segments, begin, next_high, step});
    const auto searching = b.binary(spv::OpULessThan, b.boolean, low, high);
    put(b.body, spv::OpLoopMerge, {found, step, spv::LoopControlMaskNone});
    put(b.body, spv::OpBranchConditional, {searching, step, found});
    put(b.body, spv::OpLabel, {step});
    const auto mid = b.binary(spv::OpShiftRightLogical, b.u32, b.add(low, high), one);
    const auto end = b.word(b.add(base(mid), b.constant(2)));
    const auto before = b.binary(spv::OpULessThan, b.boolean, primitive, end);
    put(b.body, spv::OpSelect, {b.u32, next_low, before, low, b.add(mid, one)});
    put(b.body, spv::OpSelect, {b.u32, next_high, before, mid, high});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {found});
    const auto offset = base(low);
    const auto first_vertex = b.word(offset);
    const auto first_primitive = b.word(b.add(offset, one));
    const auto last_primitive = b.word(b.add(offset, b.constant(2)));
    const auto local = b.binary(spv::OpISub, b.u32, primitive, first_primitive);
    const auto size = b.binary(spv::OpISub, b.u32, last_primitive, first_primitive);
    put(b.body, spv::OpBranch, {finish});
    put(b.body, spv::OpLabel, {finish});
    return {b.op(spv::OpPhi, b.u32, {zero, plain, first_vertex, found}),
            b.op(spv::OpPhi, b.u32, {primitive, plain, local, found}),
            b.op(spv::OpPhi, b.u32, {primitive_count, plain, size, found})};
}
}
GeometryStorePrimitiveLayout geometry_store_primitive_layout(VkPrimitiveTopology topology) {
    const auto width = topology_vertices(topology);
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
        return {width, 1};
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
        return {width, 2};
    default:
        return {width, width};
    }
}

bool geometry_declares_streams(const Words& source) {
    for (size_t pos = 5; pos < source.size();) {
        const auto length = source[pos] >> 16;
        if (!length || length > source.size() - pos) break;
        if ((source[pos] & 0xffff) == spv::OpCapability && length == 2 &&
            source[pos + 1] == spv::CapabilityGeometryStreams)
            return true;
        pos += length;
    }
    return false;
}

bool lower_geometry_stores(const Words& source, const char* entry, uint32_t set,
                           GeometryStoreProgram& result, const GeometryStoreVertexStream* vertices,
                           bool allow_vertex_replay, VertexStore16BitArithmetic arithmetic,
                           GeometryStoreInput input_kind, bool capture_point_size, uint32_t capture_instance_location,
                           GeometryStoreBufferBindings bindings, bool filter_incomplete_tessellation, bool allow_point_replay) {
    result = {};
    try {
        if (!entry || source.size() < 5 || source[0] != spv::MagicNumber || source[3] > 1000000)
            throw std::runtime_error("invalid geometry SPIR-V header or entry");
        Lowering module;
        const auto context = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
        const auto parsed = spvBinaryParse(context, &module, source.data(), source.size(),
                                           nullptr, parse_inst, nullptr);
        spvContextDestroy(context);
        if (parsed != SPV_SUCCESS)
            throw std::runtime_error("invalid geometry SPIR-V instructions");

        const bool capture = input_kind == GeometryStoreInput::TessellatedPrimitives;
        if (capture && vertices)
            throw std::runtime_error("tessellated geometry input cannot use vertex assembly");
        Words float_modes;
        uint32_t input_mode = 0;
        for (const auto& inst : module.ins) {
            const auto& w = inst.w;
            record_interface_decoration(module, inst);
            if (inst.op() == spv::OpEntryPoint) {
                if (module.entry_id || w[1] != spv::ExecutionModelGeometry ||
                    strcmp(reinterpret_cast<const char*>(w.data() + 3), entry))
                    throw std::runtime_error("expected one geometry entry point");
                module.entry_id = w[2];
            } else if (inst.op() == spv::OpDecorate && w.size() >= 4 &&
                       w[2] == spv::DecorationBuiltIn) {
                module.builtin[w[1]] = w[3];
            } else if (inst.op() == spv::OpDecorationGroup ||
                       inst.op() == spv::OpGroupDecorate ||
                       inst.op() == spv::OpGroupMemberDecorate) {
                throw std::runtime_error("grouped geometry interface decorations are unsupported");
            }
        }
        const auto stream_number = [&](const Inst& inst) -> uint32_t {
            if (inst.op() != spv::OpEmitStreamVertex && inst.op() != spv::OpEndStreamPrimitive) return 0;
            const auto& operand = module.defs.at(inst.w[1]);
            if (operand.op() == spv::OpConstantNull) return 0;
            if (operand.op() != spv::OpConstant || operand.w.size() < 4 ||
                (operand.w.size() > 4 && operand.w[4] != 0))
                throw std::runtime_error("geometry output stream must be a finalized nonnegative integer constant");
            return operand.w[3];
        };
        std::set<uint32_t> streams;
        for (const auto& inst : module.ins)
            if (inst.op() == spv::OpEmitVertex || inst.op() == spv::OpEndPrimitive ||
                inst.op() == spv::OpEmitStreamVertex || inst.op() == spv::OpEndStreamPrimitive)
                streams.insert(stream_number(inst));
        if (streams.empty()) streams.insert(0);
        result.output_streams.assign(streams.begin(), streams.end());
        const auto stream_index = [&](const Inst& inst) {
            const auto stream = stream_number(inst);
            return uint32_t(std::lower_bound(result.output_streams.begin(), result.output_streams.end(), stream) -
                           result.output_streams.begin());
        };
        for (const auto& inst : module.ins) {
            if (inst.op() != spv::OpExecutionMode && inst.op() != spv::OpExecutionModeId) continue;
            const auto& w = inst.w;
            if (w[1] != module.entry_id) continue;
            switch (w[2]) {
            case spv::ExecutionModeInputPoints: input_mode = w[2]; result.input_vertices = 1; break;
            case spv::ExecutionModeInputLines: input_mode = w[2]; result.input_vertices = 2; break;
            case spv::ExecutionModeInputLinesAdjacency: result.input_vertices = 4; break;
            case spv::ExecutionModeTriangles: input_mode = w[2]; result.input_vertices = 3; break;
            case spv::ExecutionModeInputTrianglesAdjacency: result.input_vertices = 6; break;
            case spv::ExecutionModeOutputPoints: result.output_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
            case spv::ExecutionModeOutputLineStrip: result.output_topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
            case spv::ExecutionModeOutputTriangleStrip: result.output_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
            case spv::ExecutionModeInvocations: result.invocation_count = w.at(3); break;
            case spv::ExecutionModeOutputVertices: result.max_output_vertices = w.at(3); break;
            case spv::ExecutionModeXfb: result.transform_feedback = true; break;
            case spv::ExecutionModeDenormPreserve:
            case spv::ExecutionModeDenormFlushToZero:
            case spv::ExecutionModeSignedZeroInfNanPreserve:
            case spv::ExecutionModeRoundingModeRTE:
            case spv::ExecutionModeRoundingModeRTZ:
                float_modes.insert(float_modes.end(), w.begin(), w.end());
                break;
            default: throw std::runtime_error("unsupported geometry execution mode");
            }
        }
        if (!module.entry_id || !result.input_vertices || !result.invocation_count ||
            !result.max_output_vertices || result.output_topology == VK_PRIMITIVE_TOPOLOGY_MAX_ENUM)
            throw std::runtime_error("geometry entry is missing primitive or emission modes");

        std::vector<Leaf> inputs, outputs;
        uint32_t primitive_id = 0, invocation_id = 0;
        for (const auto& inst : module.ins) {
            if (inst.op() == spv::OpFunction) break;
            if (inst.op() != spv::OpVariable) continue;
            module.globals.insert(inst.result);
            const auto storage = inst.w[3];
            if (storage != spv::StorageClassInput && storage != spv::StorageClassOutput) continue;
            module.interfaces.insert(inst.result);
            const auto type = module.defs.at(inst.type).w[3];
            module.mark_type(type);
            const auto builtin = module.builtin.find(inst.result);
            if (storage == spv::StorageClassInput && builtin != module.builtin.end()) {
                if (builtin->second == spv::BuiltInPrimitiveId) {
                    primitive_id = inst.result;
                    continue;
                }
                if (builtin->second == spv::BuiltInInvocationId) {
                    invocation_id = inst.result;
                    continue;
                }
            }
            module.leaves.clear();
            module.flatten(inst.result, type, {});
            auto& fields = storage == spv::StorageClassInput ? inputs : outputs;
            fields.insert(fields.end(), module.leaves.begin(), module.leaves.end());
        }
        const auto instructions = entry_instructions(module);
        std::optional<Leaf> declared_point_size;
        if (result.output_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) {
            const auto point = std::find_if(outputs.begin(), outputs.end(), [&](const Leaf& field) {
                return describe_interface_word(module, field).builtin == spv::BuiltInPointSize;
            });
            if (point != outputs.end()) declared_point_size = *point;
        }
        keep_accessed_interface_fields(module, instructions, outputs, spv::StorageClassOutput);
        if (vertices || capture)
            keep_accessed_interface_fields(module, instructions, inputs, spv::StorageClassInput);
        result.input_words = packed_word_count(inputs);
        result.output_words = packed_word_count(outputs);
        if (capture && result.input_vertices == 1)
            describe_interface(module, inputs, result.input_interface, 1);
        const bool color_collection = bindings.color_tiles.width && bindings.color_coordinate_location != UINT32_MAX;
        if (capture) {
            if (!input_mode)
                throw std::runtime_error("tessellation does not produce adjacency primitives");
            const auto keys = color_collection ? result.input_vertices * 3 : 0u;
            const auto packets = (result.input_words + geometry_capture_record_words + keys + 3) / 4;
            const bool color = bindings.color_tiles.width || bindings.color_tiles.height;
            if (color && bindings.color_row_pixels)
                bindings.color_tiles.width = std::min(bindings.color_tiles.width, bindings.color_row_pixels / packets);
            if (color && (!bindings.color_tiles.width || !bindings.color_tiles.height || bindings.transform_feedback ||
                uint64_t(bindings.color_tiles.width) * packets > 32768 || bindings.color_tiles.height > 32768))
                throw std::runtime_error("invalid geometry color capture extent or conflicting capture mode");
            if (color_collection && (bindings.color_texel_binding == UINT32_MAX ||
                bindings.color_texel_binding == bindings.output || bindings.color_texel_binding == bindings.input ||
                uint64_t(bindings.color_tiles.width) * bindings.color_tiles.height * packets * 4 > UINT32_MAX))
                throw std::runtime_error("invalid geometry color collection buffer layout");
            result.captured_stride = packets * 4 * sizeof(uint32_t);
            if (color)
                result.color_extent = {bindings.color_tiles.width * packets, bindings.color_tiles.height};
            result.capture_geometry = make_geometry_capture(source, module, inputs, primitive_id, input_mode,
                result.input_vertices, capture_instance_location, capture_point_size, arithmetic,
                filter_incomplete_tessellation, set, bindings);
            if (color)
                result.capture_fragment = make_tess_capture_fragment(set, bindings.input, true);
            else if (!bindings.transform_feedback)
                result.capture_fragment = make_geometry_capture_fragment(set, bindings.input, packets,
                                                                         capture_instance_location != UINT32_MAX);
            if (!validate(result.capture_geometry, result.error) ||
                (!bindings.transform_feedback && !validate(result.capture_fragment, result.error)))
                return false;
            if (color_collection) {
                const bool tagged = capture_instance_location != UINT32_MAX;
                const auto key_offset = geometry_capture_record_words + result.input_words;
                result.compact_color = make_geometry_color_compact(set, bindings, packets * 4, key_offset, keys, tagged);
                result.verify_color = make_geometry_color_compact(set, bindings, packets * 4, key_offset, keys, tagged, true);
                if (!validate(result.compact_color, result.error) || !validate(result.verify_color, result.error))
                    return false;
            }
        }
        std::vector<uint32_t> input_offsets;
        if (vertices) {
            if (!vertices->dynamic_topology && topology_vertices(vertices->topology) != result.input_vertices)
                throw std::runtime_error("geometry input topology is unsupported or incompatible");
            const auto& outputs = vertices->vertex.output_interface;
            if (!vertices->vertex.output_words || outputs.size() != vertices->vertex.output_words)
                throw std::runtime_error("vertex output stream has no interface layout");
            input_offsets.reserve(result.input_words);
            for (const auto& field : inputs) {
                const auto type = module.defs.at(module.defs.at(field.variable).type).w[3];
                if (module.defs.at(type).op() != spv::OpTypeArray || field.path.empty() ||
                    field.path.front() >= result.input_vertices)
                    throw std::runtime_error("geometry input must be a per-vertex interface array");
                for (uint32_t n = 0; n < field.words; ++n) {
                    const auto word = describe_interface_word(module, field, 1, n);
                    if (word.location == UINT32_MAX && word.builtin == UINT32_MAX)
                        throw std::runtime_error("geometry input has no location or built-in");
                    const auto source_word = std::find(outputs.begin(), outputs.end(), word);
                    if (source_word == outputs.end() ||
                        std::find(std::next(source_word), outputs.end(), word) != outputs.end()) {
                        const auto attribute = word.builtin == UINT32_MAX
                            ? "location " + std::to_string(word.location)
                            : "built-in " + std::to_string(word.builtin);
                        throw std::runtime_error("geometry input " + attribute + " component " +
                            std::to_string(word.component) + " has no unique matching vertex output");
                    }
                    input_offsets.push_back(uint32_t(source_word - outputs.begin()));
                }
            }
        }
        const uint32_t slot_words = result.output_words + 1;
        result.resource_sets = entry_resource_sets(module, instructions);
        const uint64_t record_words = uint64_t(result.max_output_vertices) * slot_words + 1;
        if (record_words > UINT32_MAX)
            throw std::runtime_error("geometry output record exceeds the addressable range");

        const uint32_t storage =
            source[1] >= 0x10300 ? spv::StorageClassStorageBuffer : spv::StorageClassUniform;
        Builder b(source[3], storage);
        reuse_module_types(b, module, true);
        b.scratch = b.buffer(set, bindings.output, false);
        b.inputs = b.buffer(set, bindings.input, true);
        const auto vertex_stream = vertices ? b.buffer(set, 2, true) : 0;
        const auto gid = b.id();
        const auto gid_ptr = b.pointer(spv::StorageClassInput, b.v3uint);
        put(b.declarations, spv::OpVariable, {gid_ptr, gid, spv::StorageClassInput});
        put(b.annotations, spv::OpDecorate, {gid, spv::DecorationBuiltIn, spv::BuiltInGlobalInvocationId});
        const auto private_uint = b.pointer(spv::StorageClassPrivate, b.u32);
        const auto record = b.id(), emitted = b.id(), starts_primitive = b.id();
        for (const auto var : {record, emitted})
            put(b.declarations, spv::OpVariable, {private_uint, var, spv::StorageClassPrivate});
        const auto starts_type = b.type(spv::OpTypeArray, {b.u32, b.constant(uint32_t(streams.size()))});
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassPrivate, starts_type), starts_primitive, spv::StorageClassPrivate});
        const auto start_for_stream = [&](uint32_t index) {
            return b.access(spv::StorageClassPrivate, b.u32, starts_primitive, {index});
        };
        const auto field_pointer = [&](const Leaf& field) {
            Words indices;
            for (const auto i : field.path) indices.push_back(b.constant(i));
            return indices.empty() ? field.variable :
                b.access(spv::StorageClassPrivate, field.type, field.variable, std::move(indices));
        };
        const auto output_word = [&](uint32_t offset) {
            return b.access(storage, b.u32, b.scratch, {b.constant(0), offset});
        };
        const auto wrapper = b.id(), emit = b.id();
        const auto begin_function = [&](uint32_t id) {
            put(b.body, spv::OpFunction, {b.void_type, id, spv::FunctionControlMaskNone, b.fn_type});
            put(b.body, spv::OpLabel, {b.id()});
        };
        const auto end_function = [&] {
            put(b.body, spv::OpReturn, {});
            put(b.body, spv::OpFunctionEnd, {});
        };
        const auto emit_type = b.type(spv::OpTypeFunction, {b.void_type, b.u32});
        const auto emitting_stream = b.id();
        put(b.body, spv::OpFunction, {b.void_type, emit, spv::FunctionControlMaskNone, emit_type});
        put(b.body, spv::OpFunctionParameter, {b.u32, emitting_stream});
        put(b.body, spv::OpLabel, {b.id()});
        const auto count = b.load(b.u32, emitted);
        const auto have_space = b.binary(spv::OpULessThan, b.boolean, count,
                                        b.constant(result.max_output_vertices));
        const auto write = b.id(), emit_end = b.id();
        put(b.body, spv::OpSelectionMerge, {emit_end, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {have_space, write, emit_end});
        put(b.body, spv::OpLabel, {write});
        const auto base = b.load(b.u32, record);
        const auto slot = b.add(b.add(base, b.constant(1)), b.mul(count, b.constant(slot_words)));
        const auto start = start_for_stream(emitting_stream);
        const auto tag = b.binary(spv::OpBitwiseOr, b.u32,
            b.binary(spv::OpShiftLeftLogical, b.u32, emitting_stream, b.constant(1)), b.load(b.u32, start));
        b.store(output_word(slot), tag);
        uint32_t output_offset = 1;
        for (const auto& field : outputs) {
            pack_interface_value(b, field, b.load(field.type, field_pointer(field)),
                [&](uint32_t word, uint32_t value) {
                    b.store(output_word(b.add(slot, b.constant(output_offset + word))), value);
                });
            output_offset += field.words;
        }
        b.store(emitted, b.add(count, b.constant(1)));
        b.store(start, b.constant(0));
        put(b.body, spv::OpBranch, {emit_end});
        put(b.body, spv::OpLabel, {emit_end});
        end_function();

        begin_function(wrapper);
        const auto invocation = b.load(b.v3uint, gid);
        const auto primitive = b.op(spv::OpCompositeExtract, b.u32, {invocation, 0});
        const auto lane = b.op(spv::OpCompositeExtract, b.u32, {invocation, 1});
        const auto primitive_count = b.param(0);
        const auto valid_primitive = b.binary(spv::OpULessThan, b.boolean, primitive, primitive_count);
        const auto valid_lane = b.binary(spv::OpULessThan, b.boolean, lane, b.constant(result.invocation_count));
        auto valid = b.binary(spv::OpLogicalAnd, b.boolean, valid_primitive, valid_lane);
        if (capture) {
            constexpr auto capacity_word = offsetof(GeometryStoreCaptureHeader, capacity) / sizeof(uint32_t);
            const auto fits = b.binary(spv::OpULessThanEqual, b.boolean, primitive_count, b.param(capacity_word));
            valid = b.binary(spv::OpLogicalAnd, b.boolean, valid, fits);
        }
        uint32_t instance = 0;
        const auto dynamic_topology = vertices && vertices->dynamic_topology ?
            b.param(offsetof(VertexStoreIndirectParameters, input_topology) / sizeof(uint32_t)) : 0;
        std::array<uint32_t, 6> vertex_records{};
        if (vertices) {
            instance = b.op(spv::OpCompositeExtract, b.u32, {invocation, 2});
            const auto valid_instance = b.binary(spv::OpULessThan, b.boolean, instance, b.param(3));
            valid = b.binary(spv::OpLogicalAnd, b.boolean, valid, valid_instance);
            const auto vertex_count = b.param(2);
            const auto first_vertex = b.mul(instance, vertex_count);
            for (uint32_t i = 0; !vertices->vertex.segmented && i < result.input_vertices; ++i) {
                const auto index = primitive_vertex(b, *vertices, primitive, primitive_count,
                                                    i, result.input_vertices, dynamic_topology);
                const auto valid_index = b.binary(spv::OpULessThan, b.boolean, index, vertex_count);
                valid = b.binary(spv::OpLogicalAnd, b.boolean, valid, valid_index);
                vertex_records[i] = b.mul(b.add(first_vertex, index),
                    b.constant(vertices->vertex.output_words));
            }
        }
        const auto execute = b.id(), wrapper_end = b.id();
        put(b.body, spv::OpSelectionMerge, {wrapper_end, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {valid, execute, wrapper_end});
        put(b.body, spv::OpLabel, {execute});
        auto primitive_record = primitive;
        auto input_primitive = primitive;
        if (vertices) {
            primitive_record = b.add(b.mul(instance, primitive_count), primitive);
            if (vertices->vertex.segmented) {
                const auto segment = find_primitive_segment(b, primitive, primitive_count);
                const auto first = b.add(b.mul(instance, b.param(2)), segment.first_vertex);
                const auto prefix = b.param(offsetof(VertexStoreIndirectParameters, restart_words) / sizeof(uint32_t));
                for (uint32_t i = 0; i < result.input_vertices; ++i) {
                    const auto index = primitive_vertex(b, *vertices, segment.local_primitive,
                        segment.primitive_count, i, result.input_vertices, dynamic_topology);
                    vertex_records[i] = b.add(prefix, b.mul(b.add(first, index),
                        b.constant(vertices->vertex.output_words)));
                }
            }
            uint32_t input_offset = 0;
            for (const auto& field : inputs) {
                b.store(field_pointer(field), unpack_interface_value(b, field, [&](uint32_t word) {
                    const auto offset = b.add(vertex_records[field.path.front()], b.constant(input_offsets[input_offset + word]));
                    return b.load(b.u32, b.access(storage, b.u32, vertex_stream, {b.constant(0), offset}));
                }));
                input_offset += field.words;
            }
        } else {
            const auto stride = capture ? result.captured_stride / sizeof(uint32_t) : result.input_words;
            const auto header_words = b.constant(capture ? geometry_capture_header_words : 2);
            const auto header = capture && !bindings.transform_feedback ?
                b.add(header_words, b.param(geometry_capture_bucket_word)) : header_words;
            const auto input = b.add(header, b.mul(primitive, b.constant(stride)));
            uint32_t input_offset = 0;
            if (capture) {
                input_primitive = b.word(input);
                if (!bindings.transform_feedback) {
                    const auto bucket = b.word(b.add(input, b.constant(1)));
                    const auto local = b.word(b.add(input, b.constant(2)));
                    if (color_collection) {
                        const auto one = b.constant(1);
                        const auto next = b.add(bucket, one);
                        const auto more = b.binary(spv::OpULessThan, b.boolean, next, b.param(geometry_capture_bucket_word));
                        const auto end_word = b.op(spv::OpSelect, b.u32, {more,
                            b.add(b.constant(geometry_capture_header_words), next), b.constant(0)});
                        primitive_record = b.binary(spv::OpISub, b.u32, b.word(end_word), b.add(local, one));
                    } else {
                        const auto first = b.word(b.add(b.constant(geometry_capture_header_words), bucket));
                        primitive_record = b.add(first, local);
                    }
                }
                input_offset = geometry_capture_record_words;
            }
            for (const auto& field : inputs) {
                b.store(field_pointer(field), unpack_interface_value(b, field, [&](uint32_t word) {
                    return b.word(b.add(input, b.constant(input_offset + word)));
                }));
                input_offset += field.words;
            }
        }
        const auto store_builtin = [&](uint32_t variable, uint32_t value) {
            const auto type = module.defs.at(module.defs.at(variable).type).w[3];
            b.store(variable, b.unary(spv::OpBitcast, type, value));
        };
        if (primitive_id)
            store_builtin(primitive_id, b.add(input_primitive, b.param(1)));
        if (invocation_id) store_builtin(invocation_id, lane);
        const auto ordinal = b.add(b.mul(primitive_record, b.constant(result.invocation_count)), lane);
        const auto record_offset = b.mul(ordinal, b.constant(uint32_t(record_words)));
        b.store(record, record_offset);
        b.store(emitted, b.constant(0));
        for (uint32_t i = 0; i < streams.size(); ++i)
            b.store(start_for_stream(b.constant(i)), b.constant(1));
        b.op(spv::OpFunctionCall, b.void_type, {module.entry_id});
        b.store(output_word(record_offset), b.load(b.u32, emitted));
        put(b.body, spv::OpBranch, {wrapper_end});
        put(b.body, spv::OpLabel, {wrapper_end});
        end_function();

        Words prefix, annotations, declarations, functions;
        put(prefix, spv::OpCapability, {spv::CapabilityShader});
        add_16bit_capabilities(module, arithmetic, b, true, prefix);
        bool in_function = false;
        for (const auto& original : module.ins) {
            auto w = original.w;
            const auto op = original.op();
            if (debug_op(op) || op == spv::OpEntryPoint || op == spv::OpExecutionMode ||
                op == spv::OpExecutionModeId)
                continue;
            if (op == spv::OpFunction) in_function = true;
            if (in_function) {
                if (op == spv::OpEmitVertex || op == spv::OpEmitStreamVertex) {
                    put(functions, spv::OpFunctionCall, {b.void_type, b.id(), emit, b.constant(stream_index(original))});
                } else if (op == spv::OpEndPrimitive || op == spv::OpEndStreamPrimitive) {
                    const auto first = b.body.size();
                    b.store(start_for_stream(b.constant(stream_index(original))), b.constant(1));
                    functions.insert(functions.end(), b.body.begin() + first, b.body.end());
                    b.body.resize(first);
                } else {
                    functions.insert(functions.end(), w.begin(), w.end());
                }
            } else if (op == spv::OpCapability || op == spv::OpExtension ||
                       op == spv::OpExtInstImport || op == spv::OpMemoryModel) {
                if (op == spv::OpCapability && (w[1] == spv::CapabilityGeometry ||
                    w[1] == spv::CapabilityGeometryPointSize || w[1] == spv::CapabilityShader ||
                    w[1] == spv::CapabilityGeometryStreams ||
                    (result.transform_feedback && w[1] == spv::CapabilityTransformFeedback)))
                    continue;
                prefix.insert(prefix.end(), w.begin(), w.end());
            } else if (op == spv::OpDecorate || op == spv::OpMemberDecorate) {
                const auto decoration = w[op == spv::OpDecorate ? 2 : 3];
                if ((module.interfaces.count(w[1]) || module.io_types.count(w[1])) &&
                    (decoration == spv::DecorationBuiltIn || decoration == spv::DecorationLocation ||
                     decoration == spv::DecorationComponent || decoration == spv::DecorationBlock ||
                     decoration == spv::DecorationFlat || decoration == spv::DecorationNoPerspective ||
                     decoration == spv::DecorationCentroid || decoration == spv::DecorationSample ||
                     decoration == spv::DecorationInvariant ||
                     decoration == spv::DecorationStream ||
                     (result.transform_feedback && feedback_decoration(decoration))))
                    continue;
                annotations.insert(annotations.end(), w.begin(), w.end());
            } else {
                if (op == spv::OpTypePointer &&
                    (w[2] == spv::StorageClassInput || w[2] == spv::StorageClassOutput))
                    w[2] = spv::StorageClassPrivate;
                if (op == spv::OpVariable && module.interfaces.count(original.result))
                    w[3] = spv::StorageClassPrivate;
                declarations.insert(declarations.end(), w.begin(), w.end());
            }
        }
        Words entry_args{spv::ExecutionModelGLCompute, wrapper};
        const auto name = string_words("main");
        entry_args.insert(entry_args.end(), name.begin(), name.end());
        entry_args.push_back(gid);
        if (source[1] >= 0x10400) {
            entry_args.insert(entry_args.end(), module.globals.begin(), module.globals.end());
            entry_args.insert(entry_args.end(), {b.inputs, b.scratch, record, emitted, starts_primitive});
            if (vertices) entry_args.push_back(vertex_stream);
        }
        put(prefix, spv::OpEntryPoint, entry_args);
        put(prefix, spv::OpExecutionMode,
            {wrapper, spv::ExecutionModeLocalSize, kVertexStoreWorkGroupSize, 1, 1});
        for (size_t i = 0; i < float_modes.size(); i += float_modes[i] >> 16) {
            const auto size = float_modes[i] >> 16;
            auto mode = Words(float_modes.begin() + i, float_modes.begin() + i + size);
            mode[1] = wrapper;
            prefix.insert(prefix.end(), mode.begin(), mode.end());
        }

        Words code(source.begin(), source.begin() + 5);
        code[3] = b.next;
        for (const auto* section : {&prefix, &annotations, &b.annotations, &declarations,
                                    &b.declarations, &functions, &b.body})
            code.insert(code.end(), section->begin(), section->end());
        legalize_16bit_compute(code, software_16bit(module, arithmetic));
        if (!validate(code, result.error))
            return false;
        const auto finish_capture = [&] {
            if (!capture) return true;
            if (result.invocation_count > UINT32_MAX / result.replay_vertices_per_record)
                throw std::runtime_error("geometry invocation count exceeds capture draw limits");
            const auto feedback_stride = bindings.transform_feedback ? result.captured_stride / sizeof(uint32_t) : 0;
            result.capture_order = make_geometry_capture_order(set, bindings.input, result.invocation_count,
                result.replay_vertices_per_record, feedback_stride, color_collection);
            result.capture_prepare = make_geometry_capture_prepare(set, bindings.input);
            return validate(result.capture_order, result.error) && validate(result.capture_prepare, result.error);
        };
        if (result.transform_feedback)
            result.feedback_primitive_bytes = feedback_primitive_bytes(module, topology_vertices(result.output_topology));
        // A clipped placeholder primitive would still be captured by Xfb.
        const auto direct_vertices = topology_vertices(result.output_topology);
        if (allow_vertex_replay && !result.transform_feedback && streams.size() == 1 && *streams.begin() == 0 &&
            result.max_output_vertices == direct_vertices && (direct_vertices != 1 || allow_point_replay)) {
            uint32_t position = 0;
            bool vertex_outputs = true;
            for (const auto& field : outputs) {
                const auto value = describe_interface_word(module, field);
                switch (value.builtin) {
                case spv::BuiltInPosition:
                    if (value.component < 4) position |= 1u << value.component;
                    break;
                case UINT32_MAX:
                case spv::BuiltInClipDistance:
                case spv::BuiltInCullDistance:
                case spv::BuiltInPointSize:
                    break;
                default:
                    vertex_outputs = false;
                    break;
                }
            }
            if (vertex_outputs && position == 15) {
                auto replay = make_geometry_replay(source, module, outputs, set, result,
                    uint32_t(record_words), float_modes, arithmetic, bindings.output, direct_vertices,
                    declared_point_size ? &*declared_point_size : nullptr);
                std::string error;
                if (validate(replay, error)) {
                    result.compute = std::move(code);
                    result.replay_vertex = std::move(replay);
                    result.replay_vertices_per_record = direct_vertices;
                    result.replay_topology = direct_vertices == 1 ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST :
                        direct_vertices == 2 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                    return finish_capture();
                }
            }
        }
        auto replay_vertex = make_preraster_replay_vertex();
        auto replay_geometry = make_geometry_replay(source, module, outputs, set, result,
            uint32_t(record_words), float_modes, arithmetic, bindings.output);
        if (!validate(replay_vertex, result.error) || !validate(replay_geometry, result.error))
            return false;
        result.compute = std::move(code);
        result.replay_vertex = std::move(replay_vertex);
        result.replay_geometry = std::move(replay_geometry);
        return finish_capture();
    } catch (const std::exception& error) {
        result.error = error.what();
        return false;
    }
}

namespace {
Words finish_control_module(const Words& source, uint32_t model, uint32_t entry,
                            const Words& interfaces, const Words& modes, const Builder& builder,
                            Words prefix, const Words& annotations, const Words& declarations,
                            const Words& functions) {
    Words args{model, entry};
    const auto name = string_words("main");
    args.insert(args.end(), name.begin(), name.end());
    args.insert(args.end(), interfaces.begin(), interfaces.end());
    put(prefix, spv::OpEntryPoint, args);
    prefix.insert(prefix.end(), modes.begin(), modes.end());
    Words code(source.begin(), source.begin() + 5);
    code[3] = builder.next;
    const Words* sections[]{&prefix, &annotations, &builder.annotations, &declarations,
                            &builder.declarations, &functions, &builder.body};
    for (const auto* section : sections)
        code.insert(code.end(), section->begin(), section->end());
    return code;
}

uint32_t add_builtin_input(Builder& b, uint32_t type, uint32_t builtin) {
    const auto id = b.id();
    put(b.declarations, spv::OpVariable,
        {b.pointer(spv::StorageClassInput, type), id, spv::StorageClassInput});
    put(b.annotations, spv::OpDecorate, {id, spv::DecorationBuiltIn, builtin});
    return id;
}

uint32_t control_field_address(Builder& b, const Leaf& field, uint32_t storage,
                               uint32_t vertex_index = 0) {
    if (field.path.empty())
        return field.variable;
    Words indices;
    for (const auto component : field.path)
        indices.push_back(b.constant(component));
    if (vertex_index)
        indices.front() = vertex_index;
    return b.access(storage, field.type, field.variable, std::move(indices));
}

uint32_t control_replay_store_shape(const Lowering& module, const std::vector<Leaf>& fields,
                                   size_t start, Leaf& target, bool per_vertex) {
    // Rebuild intact vectors before storing them to the native tessellation
    // interface. The scratch format remains a sequence of 32-bit words.
    if (target.path.size() <= size_t(per_vertex) || target.path.back() != 0)
        return 1;
    auto prefix = target.path;
    prefix.pop_back();
    uint32_t type = module.defs.at(module.defs.at(target.variable).type).w[3];
    for (auto component : prefix) {
        const auto& container = module.defs.at(type);
        type = container.op() == spv::OpTypeStruct ? container.w[2 + component] : container.w[2];
    }
    const auto& vector = module.defs.at(type);
    if (vector.op() != spv::OpTypeVector || vector.w[3] > fields.size() - start)
        return 1;
    for (uint32_t n = 1; n < vector.w[3]; ++n) {
        const auto& lane = fields[start + n];
        if (lane.variable != target.variable || lane.path.size() != target.path.size() ||
            lane.path.back() != n || !std::equal(prefix.begin(), prefix.end(), lane.path.begin()))
            return 1;
    }
    target.path = std::move(prefix);
    target.type = type;
    return vector.w[3];
}

struct CaptureEntry {
    Lowering module;
    uint32_t model;
    Words variables;
    std::set<uint32_t> patch_variables;

    CaptureEntry(const TessGeometryCaptureStage& stage, uint32_t stage_model) : model(stage_model) {
        const auto& source = stage.code;
        if (!stage.entry || source.size() < 5 || source[0] != spv::MagicNumber || source[3] > 1000000)
            throw std::runtime_error("invalid tessellated geometry capture source");
        const auto context = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
        const auto parsed = spvBinaryParse(context, &module, source.data(), source.size(), nullptr, parse_inst, nullptr);
        spvContextDestroy(context);
        if (parsed != SPV_SUCCESS)
            throw std::runtime_error("invalid tessellated geometry capture SPIR-V");
        const auto name_size = string_words(stage.entry).size();
        for (const auto& inst : module.ins) {
            const auto& w = inst.w;
            record_interface_decoration(module, inst);
            if (inst.op() == spv::OpDecorate && w[2] == spv::DecorationPatch)
                patch_variables.insert(w[1]);
            if (inst.op() == spv::OpDecorationGroup || inst.op() == spv::OpGroupDecorate ||
                inst.op() == spv::OpGroupMemberDecorate)
                throw std::runtime_error("grouped capture interface decorations are unsupported");
            if (inst.op() == spv::OpEntryPoint && w[1] == model &&
                !strcmp(reinterpret_cast<const char*>(w.data() + 3), stage.entry)) {
                module.entry_id = w[2];
                variables.assign(w.begin() + 3 + name_size, w.end());
            }
        }
        if (!module.entry_id)
            throw std::runtime_error("missing tessellated geometry capture entry point");
    }

    const std::vector<Leaf>& fields(uint32_t variable, uint32_t storage, size_t& skip) {
        module.leaves.clear();
        skip = 0;
        const auto& declaration = module.defs.at(variable);
        if (declaration.op() != spv::OpVariable || declaration.w[3] != storage)
            return module.leaves;
        auto type = module.defs.at(declaration.type).w[3];
        if (!patch_variables.count(variable) && module.defs.at(type).op() == spv::OpTypeArray &&
            ((storage == spv::StorageClassOutput && model == spv::ExecutionModelTessellationControl) ||
             (storage == spv::StorageClassInput && (model == spv::ExecutionModelTessellationControl ||
                model == spv::ExecutionModelTessellationEvaluation || model == spv::ExecutionModelGeometry)))) {
            type = module.defs.at(type).w[2];
            skip = 1;
        }
        module.flatten(variable, type, skip ? Words{0} : Words{});
        return module.leaves;
    }

    void occupy(std::vector<bool>& locations, uint32_t storage) {
        for (const auto variable : variables) {
            if (model == spv::ExecutionModelFragment && storage == spv::StorageClassInput) {
                const auto& declaration = module.defs.at(variable);
                if (declaration.op() != spv::OpVariable || declaration.w[3] != storage) continue;
                const auto decoration = module.interface_variables.find(variable);
                if (decoration != module.interface_variables.end() && decoration->second.builtin != UINT32_MAX) continue;
                const auto type = module.defs.at(declaration.type).w[3];
                const auto member = module.interface_members.lower_bound({type, 0});
                if (member != module.interface_members.end() && member->first.first == type &&
                    member->second.builtin != UINT32_MAX) continue;
            }
            size_t skip = 0;
            for (const auto& field : fields(variable, storage, skip))
                for (uint32_t word = 0; word < field.words; ++word) {
                    const auto location = describe_interface_word(module, field, skip, word).location;
                    if (location < locations.size()) locations[location] = true;
                }
        }
    }
};

uint32_t capture_instance_location(CaptureEntry& producer, CaptureEntry& consumer, uint32_t components) {
    std::vector<bool> occupied(components / 4);
    producer.occupy(occupied, spv::StorageClassOutput);
    consumer.occupy(occupied, spv::StorageClassInput);
    const auto available = std::find(occupied.begin(), occupied.end(), false);
    if (available == occupied.end())
        throw std::runtime_error("no native stage interface location for the tessellation instance tag");
    return uint32_t(available - occupied.begin());
}

template <typename Level>
uint32_t fractional_odd_coordinate_ambiguity(Builder& b, uint32_t outer_count, Level level) {
    const auto one = b.floating_constant(b.f32, 1.0f);
    auto low_inner = b.binary(spv::OpFOrdLessThanEqual, b.boolean, level(true, 0), one);
    auto subdivides = b.binary(spv::OpFOrdGreaterThan, b.boolean, level(true, 0), one);
    if (outer_count == 4) {
        const auto second = level(true, 1);
        low_inner = b.binary(spv::OpLogicalOr, b.boolean, low_inner,
            b.binary(spv::OpFOrdLessThanEqual, b.boolean, second, one));
        subdivides = b.binary(spv::OpLogicalOr, b.boolean, subdivides,
            b.binary(spv::OpFOrdGreaterThan, b.boolean, second, one));
    }
    for (uint32_t i = 0; i < outer_count; ++i)
        subdivides = b.binary(spv::OpLogicalOr, b.boolean, subdivides,
            b.binary(spv::OpFOrdGreaterThan, b.boolean, level(false, i), one));
    return b.binary(spv::OpLogicalAnd, b.boolean, low_inner, subdivides);
}

Words add_capture_instance_tag(const Words& source, CaptureEntry& entry,
                               uint32_t input_location, uint32_t output_location, uint32_t patch_vertices,
                               uint32_t private_set, uint32_t coordinate_components = 0,
                               uint32_t fractional_odd_outer_levels = 0) {
    auto& module = entry.module;
    const bool control = entry.model == spv::ExecutionModelTessellationControl;
    const bool vertex = entry.model == spv::ExecutionModelVertex;
    Builder b(source[3], source[1] >= 0x10300 ? spv::StorageClassStorageBuffer : spv::StorageClassUniform);
    reuse_module_types(b, module, false);
    Words extra_variables;
    const bool coordinate_key = coordinate_components != 0;
    std::unordered_map<uint32_t, Words> draw_index_loads;
    if (vertex) {
        uint32_t draw_index = 0;
        for (const auto variable : entry.variables) {
            size_t skip = 0;
            for (const auto& field : entry.fields(variable, spv::StorageClassInput, skip)) {
                if (describe_interface_word(module, field, skip).builtin != spv::BuiltInDrawIndex) continue;
                if (!field.path.empty())
                    throw std::runtime_error("capture cannot remap an indirect DrawIndex interface");
                draw_index = variable;
            }
        }
        if (draw_index) {
            b.inputs = b.buffer(private_set, 1, true);
            if (source[1] >= 0x10400) extra_variables.push_back(b.inputs);
            bool in_functions = false;
            for (const auto& inst : module.ins) {
                in_functions |= inst.op() == spv::OpFunction;
                if (!in_functions || std::find(inst.references.begin(), inst.references.end(), draw_index) == inst.references.end())
                    continue;
                if (inst.op() != spv::OpLoad || inst.w[3] != draw_index)
                    throw std::runtime_error("capture cannot remap an aliased DrawIndex load");
                const auto value = b.param(offsetof(GeometryStoreCaptureHeader, draw_index) / sizeof(uint32_t));
                put(b.body, inst.type == b.u32 ? spv::OpCopyObject : spv::OpBitcast, {inst.type, inst.result, value});
                draw_index_loads.emplace(inst.result, std::move(b.body));
                b.body.clear();
            }
        }
    }
    const auto location = [&](uint32_t storage, uint32_t type, uint32_t index, bool patch) {
        const auto variable = b.id();
        put(b.declarations, spv::OpVariable, {b.pointer(storage, type), variable, storage});
        put(b.annotations, spv::OpDecorate, {variable, spv::DecorationLocation, index});
        if (patch) put(b.annotations, spv::OpDecorate, {variable, spv::DecorationPatch});
        extra_variables.push_back(variable);
        return variable;
    };
    const auto builtin = [&](uint32_t value) {
        for (const auto variable : entry.variables) {
            size_t skip = 0;
            for (const auto& field : entry.fields(variable, spv::StorageClassInput, skip))
                if (describe_interface_word(module, field, skip).builtin == value) return field;
        }
        const auto variable = add_builtin_input(b, b.i32, value);
        extra_variables.push_back(variable);
        return Leaf{variable, b.i32, {}};
    };
    const auto load_builtin = [&](const Leaf& field) {
        const auto value = b.load(field.type, control_field_address(b, field, spv::StorageClassInput));
        return field.type == b.u32 ? value : b.unary(spv::OpBitcast, b.u32, value);
    };
    const auto input = vertex || coordinate_key ? 0 : location(spv::StorageClassInput,
        control ? b.type(spv::OpTypeArray, {b.u32, b.constant(patch_vertices)}) : b.u32, input_location, !control);
    const auto value_type = coordinate_key ? b.vector_type(b.u32, 3) : b.u32;
    const auto output = location(spv::StorageClassOutput, value_type, output_location, control);
    const auto main = b.id();
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    b.op(spv::OpFunctionCall, b.void_type, {module.entry_id});
    if (coordinate_key) {
        std::array<Leaf, 3> fields{};
        std::array<Leaf, 4> outer_levels{};
        std::array<Leaf, 2> inner_levels{};
        for (const auto variable : entry.variables) {
            size_t skip = 0;
            for (const auto& field : entry.fields(variable, spv::StorageClassInput, skip)) {
                const auto word = describe_interface_word(module, field, skip);
                if (word.builtin == spv::BuiltInTessCoord && word.component < fields.size())
                    fields[word.component] = field;
                if (word.builtin == spv::BuiltInTessLevelOuter && word.component < outer_levels.size())
                    outer_levels[word.component] = field;
                if (word.builtin == spv::BuiltInTessLevelInner && word.component < inner_levels.size())
                    inner_levels[word.component] = field;
            }
        }
        if (!fields[0].variable) {
            const auto coords = add_builtin_input(b, b.vector_type(b.f32, 3), spv::BuiltInTessCoord);
            extra_variables.push_back(coords);
            for (uint32_t i = 0; i < fields.size(); ++i) fields[i] = {coords, b.f32, {i}};
        }
        Words key;
        for (uint32_t i = 0; i < fields.size(); ++i) {
            if (i >= coordinate_components) {
                key.push_back(b.constant(0));
                continue;
            }
            const auto& field = fields[i];
            if (!field.variable) throw std::runtime_error("incomplete native tessellation coordinate input");
            const auto component = b.load(field.type, control_field_address(b, field, spv::StorageClassInput));
            const auto bits = b.unary(spv::OpBitcast, b.u32, component);
            const auto is_zero = b.binary(spv::OpFOrdEqual, b.boolean, component, b.floating_constant(field.type, 0.0f));
            key.push_back(b.op(spv::OpSelect, b.u32, {is_zero, b.constant(0), bits}));
        }
        if (fractional_odd_outer_levels) {
            const auto add_levels = [&](auto& fields, spv::BuiltIn builtin) {
                if (fields[0].variable) return;
                const auto type = b.type(spv::OpTypeArray, {b.f32, b.constant(uint32_t(fields.size()))});
                const auto var = add_builtin_input(b, type, builtin);
                put(b.annotations, spv::OpDecorate, {var, spv::DecorationPatch});
                extra_variables.push_back(var);
                for (uint32_t i = 0; i < fields.size(); ++i) fields[i] = {var, b.f32, {i}};
            };
            add_levels(outer_levels, spv::BuiltInTessLevelOuter);
            add_levels(inner_levels, spv::BuiltInTessLevelInner);
            const auto ambiguous = fractional_odd_coordinate_ambiguity(b, fractional_odd_outer_levels,
                [&](bool inner, uint32_t index) {
                    const auto& field = inner ? inner_levels[index] : outer_levels[index];
                    return b.load(field.type, control_field_address(b, field, spv::StorageClassInput));
                });
            key[0] = b.op(spv::OpSelect, b.u32, {ambiguous, b.constant(UINT32_MAX), key[0]});
        }
        b.store(output, b.op(spv::OpCompositeConstruct, value_type, std::move(key)));
    } else if (control) {
        const auto lane = load_builtin(builtin(spv::BuiltInInvocationId));
        const auto first = b.binary(spv::OpIEqual, b.boolean, lane, b.constant(0));
        const auto write = b.id(), done = b.id();
        put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {first, write, done});
        put(b.body, spv::OpLabel, {write});
        b.store(output, b.load(b.u32, b.access(spv::StorageClassInput, b.u32, input, {b.constant(0)})));
        put(b.body, spv::OpBranch, {done});
        put(b.body, spv::OpLabel, {done});
    } else {
        b.store(output, vertex ? load_builtin(builtin(spv::BuiltInInstanceIndex)) : b.load(b.u32, input));
    }
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});

    Words code(source.begin(), source.begin() + 5);
    code[3] = b.next;
    bool annotated = false, declared = false;
    for (const auto& inst : module.ins) {
        const auto op = inst.op();
        if (!annotated && ((inst.result && !debug_op(op) && op != spv::OpExtInstImport) ||
                           op == spv::OpTypeForwardPointer)) {
            code.insert(code.end(), b.annotations.begin(), b.annotations.end());
            annotated = true;
        }
        if (!declared && op == spv::OpFunction) {
            code.insert(code.end(), b.declarations.begin(), b.declarations.end());
            declared = true;
        }
        if (op == spv::OpEntryPoint && inst.w[2] == module.entry_id) {
            auto args = Words(inst.w.begin() + 1, inst.w.end());
            args[1] = main;
            args.insert(args.end(), extra_variables.begin(), extra_variables.end());
            put(code, op, args);
        } else if ((op == spv::OpExecutionMode || op == spv::OpExecutionModeId) && inst.w[1] == module.entry_id) {
            auto args = Words(inst.w.begin() + 1, inst.w.end());
            args[0] = main;
            put(code, op, args);
        } else if (const auto load = draw_index_loads.find(inst.result); load != draw_index_loads.end()) {
            code.insert(code.end(), load->second.begin(), load->second.end());
        } else {
            code.insert(code.end(), inst.w.begin(), inst.w.end());
        }
    }
    code.insert(code.end(), b.body.begin(), b.body.end());
    return code;
}
} // namespace

bool build_tess_geometry_capture_inputs(const TessGeometryCaptureStage& vertex,
                                        const TessGeometryCaptureStage& control,
                                        const TessGeometryCaptureStage& evaluation,
                                        const TessGeometryCaptureStage& geometry,
                                        uint32_t patch_vertices, uint32_t private_set, const VkPhysicalDeviceLimits& limits,
                                        TessGeometryCaptureInputs& result) {
    result = {};
    try {
        CaptureEntry vs(vertex, spv::ExecutionModelVertex), tcs(control, spv::ExecutionModelTessellationControl),
            tes(evaluation, spv::ExecutionModelTessellationEvaluation), gs(geometry, spv::ExecutionModelGeometry);
        const auto vertex_slot = capture_instance_location(vs, tcs,
            std::min(limits.maxVertexOutputComponents, limits.maxTessellationControlPerVertexInputComponents));
        const auto patch_slot = capture_instance_location(tcs, tes,
            std::min(limits.maxTessellationControlPerPatchOutputComponents, limits.maxTessellationEvaluationInputComponents));
        const auto geometry_slot = capture_instance_location(tes, gs,
            std::min(limits.maxTessellationEvaluationOutputComponents, limits.maxGeometryInputComponents));
        result.vertex = add_capture_instance_tag(vertex.code, vs, UINT32_MAX, vertex_slot, patch_vertices, private_set);
        result.control = add_capture_instance_tag(control.code, tcs, vertex_slot, patch_slot, patch_vertices, private_set);
        result.evaluation = add_capture_instance_tag(evaluation.code, tes, patch_slot, geometry_slot, patch_vertices, private_set);
        result.geometry_instance_location = geometry_slot;
        return validate(result.vertex, result.error) && validate(result.control, result.error) &&
            validate(result.evaluation, result.error);
    } catch (const std::exception& error) {
        result.error = error.what();
        return false;
    }
}

bool find_tess_geometry_capture_location(const TessGeometryCaptureStage& evaluation,
                                         const TessGeometryCaptureStage& geometry, const VkPhysicalDeviceLimits& limits,
                                         uint32_t& location, std::string& error) {
    try {
        CaptureEntry tes(evaluation, spv::ExecutionModelTessellationEvaluation), gs(geometry, spv::ExecutionModelGeometry);
        location = capture_instance_location(tes, gs,
            std::min(limits.maxTessellationEvaluationOutputComponents, limits.maxGeometryInputComponents));
        return true;
    } catch (const std::exception& failure) {
        error = failure.what();
        return false;
    }
}

bool build_tess_geometry_color_coordinates(const TessGeometryCaptureStage& control, const TessGeometryCaptureStage& evaluation,
    const TessGeometryCaptureStage& geometry, const VkPhysicalDeviceLimits& limits,
    Words& code, uint32_t& location, std::string& error) {
    try {
        CaptureEntry tcs(control, spv::ExecutionModelTessellationControl),
            tes(evaluation, spv::ExecutionModelTessellationEvaluation), gs(geometry, spv::ExecutionModelGeometry);
        location = capture_instance_location(tes, gs,
            std::min(limits.maxTessellationEvaluationOutputComponents, limits.maxGeometryInputComponents));
        bool odd = false;
        uint32_t outer_count = 0;
        for (const auto* stage : {&tcs, &tes})
            for (const auto& inst : stage->module.ins) {
                if (inst.op() != spv::OpExecutionMode || inst.w[1] != stage->module.entry_id) continue;
                odd |= inst.w[2] == spv::ExecutionModeSpacingFractionalOdd;
                if (inst.w[2] == spv::ExecutionModeTriangles) outer_count = 3;
                if (inst.w[2] == spv::ExecutionModeQuads) outer_count = 4;
            }
        code = add_capture_instance_tag(evaluation.code, tes, UINT32_MAX, location, 0, 0,
                                        outer_count == 3 ? 3 : 2, odd ? outer_count : 0);
        return validate(code, error);
    } catch (const std::exception& failure) {
        error = failure.what();
        return false;
    }
}

static bool redirect_fragment_primitive_member(const CaptureEntry& fs, const Words& source,
    uint32_t structure, uint32_t member, uint32_t location, Words& result) {
    const auto& module = fs.module;
    const auto& type = module.defs.at(structure);
    if (type.op() != spv::OpTypeStruct || member >= type.w.size() - 2) return false;
    uint32_t block = 0;
    for (const auto id : fs.variables) {
        const auto& var = module.defs.at(id);
        if (var.op() != spv::OpVariable || var.w[3] != spv::StorageClassInput ||
            module.defs.at(var.type).w[3] != structure) continue;
        if (block) return false;
        block = id;
    }
    if (!block) return false;

    Builder b(source[3], spv::StorageClassUniform);
    reuse_module_types(b, module, false);
    const auto scalar = type.w[2 + member];
    const auto flat = b.id();
    const auto input_pointer = [&](uint32_t value_type) { return b.pointer(spv::StorageClassInput, value_type); };
    put(b.declarations, spv::OpVariable, {input_pointer(scalar), flat, spv::StorageClassInput});
    Words prefix(source.begin(), source.begin() + 5), functions;
    bool inside = false;
    for (const auto& inst : module.ins) {
        const auto op = inst.op();
        const auto& w = inst.w;
        inside |= op == spv::OpFunction;
        if (!inside) {
            if (op == spv::OpEntryPoint && w[2] == module.entry_id) {
                Words args(w.begin() + 1, w.end());
                args.push_back(flat);
                put(prefix, op, args);
            } else {
                prefix.insert(prefix.end(), w.begin(), w.end());
                if (op == spv::OpMemberDecorate && w[1] == structure && w[2] == member &&
                    w[3] == spv::DecorationBuiltIn) {
                    put(prefix, spv::OpDecorate, {flat, spv::DecorationLocation, location});
                    put(prefix, spv::OpDecorate, {flat, spv::DecorationFlat});
                }
            }
            continue;
        }
        if (std::find(inst.references.begin(), inst.references.end(), block) == inst.references.end()) {
            functions.insert(functions.end(), w.begin(), w.end());
        } else if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain) && w.size() >= 5 && w[3] == block) {
            const auto& index = module.defs.at(w[4]);
            if (index.op() != spv::OpConstant) return false;
            if (index.w[3] == member) {
                if (w.size() != 5) return false;
                put(functions, spv::OpCopyObject, {inst.type, inst.result, flat});
            } else {
                functions.insert(functions.end(), w.begin(), w.end());
            }
        } else if (op == spv::OpLoad && w.size() == 4 && w[3] == block && inst.type == structure) {
            // Reconstruct aggregate loads so the old built-in remains unread.
            Words components{structure, inst.result};
            for (uint32_t i = 0; i < type.w.size() - 2; ++i) {
                const auto member_type = type.w[2 + i];
                auto address = flat;
                if (i != member) {
                    address = b.id();
                    put(functions, spv::OpAccessChain, {input_pointer(member_type), address, block, b.constant(i)});
                }
                const auto component = b.id();
                put(functions, spv::OpLoad, {member_type, component, address});
                components.push_back(component);
            }
            put(functions, spv::OpCompositeConstruct, components);
        } else {
            return false;
        }
    }
    prefix[3] = b.next;
    prefix.insert(prefix.end(), b.declarations.begin(), b.declarations.end());
    prefix.insert(prefix.end(), functions.begin(), functions.end());
    result = std::move(prefix);
    return true;
}

bool build_tessellation_passthrough_geometry(const TessGeometryCaptureStage& control,
    const TessGeometryCaptureStage& evaluation, const TessGeometryCaptureStage* fragment,
    const VkPhysicalDeviceLimits& limits, Words& code, Words& fragment_replay, bool& point_mode, std::string& error) {
    fragment_replay.clear();
    try {
        CaptureEntry tcs(control, spv::ExecutionModelTessellationControl),
            tes(evaluation, spv::ExecutionModelTessellationEvaluation);
        bool points = false, lines = false;
        for (const auto* stage : {&tcs, &tes})
            for (const auto& inst : stage->module.ins) {
                if (inst.op() != spv::OpExecutionMode || inst.w[1] != stage->module.entry_id) continue;
                points |= inst.w[2] == spv::ExecutionModePointMode;
                lines |= inst.w[2] == spv::ExecutionModeIsolines;
                if (inst.w[2] == spv::ExecutionModeXfb)
                    throw std::runtime_error("tessellation passthrough cannot inherit transform feedback");
            }
        const uint32_t vertices = points ? 1 : lines ? 2 : 3;
        Builder b(evaluation.code[3], spv::StorageClassUniform);
        reuse_module_types(b, tes.module, false);
        for (const auto& inst : tes.module.ins) {
            if (inst.op() == spv::OpFunction) break;
            if (inst.op() == spv::OpVariable) tes.module.globals.insert(inst.result);
        }
        std::vector<Leaf> outputs;
        for (const auto variable : tes.variables) {
            size_t skip = 0;
            const auto& fields = tes.fields(variable, spv::StorageClassOutput, skip);
            outputs.insert(outputs.end(), fields.begin(), fields.end());
        }
        keep_accessed_interface_fields(tes.module, entry_instructions(tes.module), outputs, spv::StorageClassOutput);
        std::map<uint32_t, uint32_t> inputs;
        std::map<uint32_t, uint32_t> arrays;
        std::set<uint32_t> per_vertex;
        Words interfaces;
        for (const auto& field : outputs) {
            const auto output = field.variable;
            if (inputs.count(output)) continue;
            const auto& variable = tes.module.defs.at(output);
            auto type = tes.module.defs.at(variable.type).w[3];
            const auto decoration = tes.module.interface_variables.find(output);
            if (decoration != tes.module.interface_variables.end()) {
                const auto builtin = decoration->second.builtin;
                if (builtin == spv::BuiltInPosition || builtin == spv::BuiltInPointSize ||
                    builtin == spv::BuiltInClipDistance || builtin == spv::BuiltInCullDistance) {
                    type = b.type(spv::OpTypeStruct, {type});
                    put(b.annotations, spv::OpDecorate, {type, spv::DecorationBlock});
                    put(b.annotations, spv::OpMemberDecorate, {type, 0, spv::DecorationBuiltIn, builtin});
                    per_vertex.insert(output);
                }
            }
            auto& array = arrays[type];
            if (!array) array = b.type(spv::OpTypeArray, {type, b.constant(vertices)});
            const auto input = b.id();
            inputs.emplace(output, input);
            put(b.declarations, spv::OpVariable, {b.pointer(spv::StorageClassInput, array), input, spv::StorageClassInput});
            interfaces.insert(interfaces.end(), {input, output});
        }
        bool forward_primitive_id = !fragment;
        uint32_t primitive_location = UINT32_MAX;
        bool primitive_unsigned = false;
        if (fragment) {
            const auto& words = fragment->code;
            size_t primitive_decoration = 0;
            uint32_t primitive_member = UINT32_MAX;
            bool can_redirect = true;
            for (size_t i = 5; i < words.size();) {
                const auto* inst = words.data() + i;
                const auto op = inst[0] & 0xffff, length = inst[0] >> 16;
                if (!length || length > words.size() - i) {
                    forward_primitive_id = true;
                    can_redirect = false;
                    break;
                }
                if (op == spv::OpFunction) break;
                if (op == spv::OpDecorate && length == 4 && inst[2] == spv::DecorationBuiltIn &&
                    inst[3] == spv::BuiltInPrimitiveId) {
                    forward_primitive_id = true;
                    can_redirect &= primitive_decoration == 0;
                    primitive_decoration = i;
                    primitive_member = UINT32_MAX;
                } else if (op == spv::OpMemberDecorate && length == 5 && inst[3] == spv::DecorationBuiltIn &&
                           inst[4] == spv::BuiltInPrimitiveId) {
                    forward_primitive_id = true;
                    can_redirect &= primitive_decoration == 0;
                    primitive_decoration = i;
                    primitive_member = inst[2];
                }
                i += length;
            }
            if (can_redirect && primitive_decoration) {
                try {
                    CaptureEntry fs(*fragment, spv::ExecutionModelFragment);
                    const auto variable = words[primitive_decoration + 1];
                    const auto& declaration = fs.module.defs.at(variable);
                    const bool member = primitive_member != UINT32_MAX;
                    const auto type = member ? declaration.w.at(2 + primitive_member) :
                        fs.module.defs.at(declaration.type).w[3];
                    const auto& scalar = fs.module.defs.at(type);
                    if ((member ? declaration.op() == spv::OpTypeStruct :
                        declaration.op() == spv::OpVariable && declaration.w[3] == spv::StorageClassInput) &&
                        scalar.op() == spv::OpTypeInt && scalar.w[2] == 32) {
                        const auto location = capture_instance_location(tes, fs,
                            std::min({limits.maxVertexOutputComponents, limits.maxGeometryOutputComponents,
                                      limits.maxFragmentInputComponents}));
                        Words rewritten;
                        if (member) {
                            redirect_fragment_primitive_member(fs, words, variable, primitive_member, location, rewritten);
                        } else {
                            const bool flat = std::any_of(fs.module.ins.begin(), fs.module.ins.end(), [&](const Inst& inst) {
                                return inst.op() == spv::OpDecorate && inst.w[1] == variable && inst.w[2] == spv::DecorationFlat;
                            });
                            rewritten = words;
                            rewritten[primitive_decoration + 2] = spv::DecorationLocation;
                            rewritten[primitive_decoration + 3] = location;
                            if (!flat) {
                                Words decoration;
                                put(decoration, spv::OpDecorate, {variable, spv::DecorationFlat});
                                rewritten.insert(rewritten.begin() + primitive_decoration + 4, decoration.begin(), decoration.end());
                            }
                        }
                        std::string validation_error;
                        if (!rewritten.empty() && validate(rewritten, validation_error)) {
                            primitive_location = location;
                            primitive_unsigned = scalar.w[3] == 0;
                            fragment_replay = std::move(rewritten);
                        }
                    }
                } catch (const std::exception&) {
                    // Keep the native built-in when the two interfaces have no usable location.
                }
            }
        }
        uint32_t primitive = 0, primitive_out = 0;
        if (forward_primitive_id) {
            primitive = add_builtin_input(b, b.i32, spv::BuiltInPrimitiveId);
            primitive_out = b.id();
            put(b.declarations, spv::OpVariable, {b.pointer(spv::StorageClassOutput, primitive_unsigned ? b.u32 : b.i32),
                primitive_out, spv::StorageClassOutput});
            if (primitive_location == UINT32_MAX) {
                put(b.annotations, spv::OpDecorate, {primitive_out, spv::DecorationBuiltIn, spv::BuiltInPrimitiveId});
            } else {
                put(b.annotations, spv::OpDecorate, {primitive_out, spv::DecorationLocation, primitive_location});
                put(b.annotations, spv::OpDecorate, {primitive_out, spv::DecorationFlat});
            }
            interfaces.insert(interfaces.end(), {primitive, primitive_out});
        }

        const auto main = b.id();
        put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
        put(b.body, spv::OpLabel, {b.id()});
        auto primitive_id = primitive ? b.load(b.i32, primitive) : 0;
        if (primitive_unsigned) primitive_id = b.unary(spv::OpBitcast, b.u32, primitive_id);
        for (uint32_t vertex = 0; vertex < vertices; ++vertex) {
            for (const auto& output : outputs) {
                Words path{b.constant(vertex)};
                if (per_vertex.count(output.variable)) path.push_back(b.constant(0));
                for (const auto component : output.path) path.push_back(b.constant(component));
                const auto address = b.access(spv::StorageClassInput, output.type, inputs.at(output.variable), std::move(path));
                b.store(control_field_address(b, output, spv::StorageClassOutput), b.load(output.type, address));
            }
            if (primitive_out) b.store(primitive_out, primitive_id);
            put(b.body, spv::OpEmitVertex, {});
        }
        put(b.body, spv::OpEndPrimitive, {});
        put(b.body, spv::OpReturn, {});
        put(b.body, spv::OpFunctionEnd, {});

        Words prefix, annotations, declarations, modes;
        if (!declares_capability(tes.module, spv::CapabilityGeometry))
            put(prefix, spv::OpCapability, {spv::CapabilityGeometry});
        if (declares_capability(tes.module, spv::CapabilityTessellationPointSize) &&
            !declares_capability(tes.module, spv::CapabilityGeometryPointSize))
            put(prefix, spv::OpCapability, {spv::CapabilityGeometryPointSize});
        for (const auto& inst : tes.module.ins) {
            if (inst.op() == spv::OpFunction) break;
            const auto op = inst.op();
            if (op == spv::OpCapability || op == spv::OpExtension || op == spv::OpExtInstImport || op == spv::OpMemoryModel) {
                prefix.insert(prefix.end(), inst.w.begin(), inst.w.end());
            } else if (op == spv::OpDecorate || op == spv::OpMemberDecorate) {
                const auto target = inst.w[1];
                if (tes.module.defs.at(target).op() == spv::OpVariable && !inputs.count(target)) continue;
                annotations.insert(annotations.end(), inst.w.begin(), inst.w.end());
                const auto input = inputs.find(target);
                if (op == spv::OpDecorate && input != inputs.end() && (inst.w[2] == spv::DecorationLocation ||
                    inst.w[2] == spv::DecorationComponent ||
                    (inst.w[2] == spv::DecorationBuiltIn && !per_vertex.count(target)))) {
                    auto decoration = inst.w;
                    decoration[1] = input->second;
                    annotations.insert(annotations.end(), decoration.begin(), decoration.end());
                }
            } else if (inst.result && !debug_op(op) && (op != spv::OpVariable || inputs.count(inst.result))) {
                declarations.insert(declarations.end(), inst.w.begin(), inst.w.end());
            }
        }
        put(modes, spv::OpExecutionMode, {main, points ? spv::ExecutionModeInputPoints :
            lines ? spv::ExecutionModeInputLines : spv::ExecutionModeTriangles});
        put(modes, spv::OpExecutionMode, {main, points ? spv::ExecutionModeOutputPoints :
            lines ? spv::ExecutionModeOutputLineStrip : spv::ExecutionModeOutputTriangleStrip});
        put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeOutputVertices, vertices});
        put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeInvocations, 1});
        const auto source = finish_control_module(evaluation.code, spv::ExecutionModelGeometry, main, interfaces, modes, b,
            std::move(prefix), annotations, declarations, {});
        // The evaluation module can have input-only interface types which the
        // generated geometry stage never uses. Remove them before compute lowering.
        spvtools::Optimizer optimizer(SPV_ENV_UNIVERSAL_1_6);
        optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass(true));
        spvtools::OptimizerOptions options;
        options.set_run_validator(false);
        if (!optimizer.Run(source.data(), source.size(), &code, options))
            throw std::runtime_error("could not remove unused tessellation passthrough declarations");
        point_mode = points;
        return validate(code, error);
    } catch (const std::exception& failure) {
        error = failure.what();
        return false;
    }
}

uint32_t tessellation_output_vertices(const Words& source, const char* entry) {
    if (!entry || source.size() < 5 || source.front() != spv::MagicNumber)
        return 0;
    uint32_t entry_id = 0;
    for (size_t offset = 5; offset < source.size();) {
        const auto* w = source.data() + offset;
        const auto length = w[0] >> 16;
        if (!length || length > source.size() - offset)
            return 0;
        const auto op = w[0] & 0xffff;
        if (op == spv::OpEntryPoint && length >= 4 &&
            w[1] == spv::ExecutionModelTessellationEvaluation) {
            const auto* name = reinterpret_cast<const char*>(w + 3);
            const auto* end = static_cast<const char*>(memchr(name, 0, (length - 3) * sizeof(uint32_t)));
            if (end && size_t(end - name) == strlen(entry) && !memcmp(name, entry, end - name))
                entry_id = w[2];
        }
        if (op == spv::OpExecutionMode && length == 4 && entry_id && w[1] == entry_id &&
            w[2] == spv::ExecutionModeOutputVertices)
            return w[3];
        offset += length;
    }
    return 0;
}

bool lower_tess_control_stores(const Words& source, const char* entry, uint32_t set,
                               uint32_t input_vertices, const VertexStoreProgram& vertices,
                               TessControlStoreProgram& result, uint32_t evaluation_output_vertices,
                               uint32_t instance_location, VertexStore16BitArithmetic arithmetic) {
    result = {};
    try {
        if (!entry || source.size() < 5 || source[0] != spv::MagicNumber || source[3] > 1000000 ||
            !input_vertices || input_vertices > 128 || !vertices.output_words ||
            vertices.output_interface.size() != vertices.output_words)
            throw std::runtime_error("invalid tessellation control shader or vertex stream");
        Lowering module;
        const auto context = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
        const auto parsed = spvBinaryParse(context, &module, source.data(), source.size(),
                                           nullptr, parse_inst, nullptr);
        spvContextDestroy(context);
        if (parsed != SPV_SUCCESS)
            throw std::runtime_error("invalid tessellation control SPIR-V");

        std::set<uint32_t> patch_variables;
        for (const auto& inst : module.ins) {
            const auto& w = inst.w;
            record_interface_decoration(module, inst);
            if (inst.op() == spv::OpEntryPoint) {
                if (module.entry_id || w[1] != spv::ExecutionModelTessellationControl ||
                    strcmp(reinterpret_cast<const char*>(w.data() + 3), entry))
                    throw std::runtime_error("expected one tessellation control entry point");
                module.entry_id = w[2];
            } else if (inst.op() == spv::OpDecorate) {
                if (w[2] == spv::DecorationPatch)
                    patch_variables.insert(w[1]);
                if (w[2] == spv::DecorationBuiltIn)
                    module.builtin[w[1]] = w[3];
            } else if (inst.op() == spv::OpDecorationGroup || inst.op() == spv::OpGroupDecorate ||
                       inst.op() == spv::OpGroupMemberDecorate) {
                throw std::runtime_error("grouped tessellation interface decorations are unsupported");
            }
        }
        if (!module.entry_id)
            throw std::runtime_error("tessellation control entry point not found");
        Words float_modes, tess_modes;
        for (const auto& inst : module.ins) {
            if (inst.op() != spv::OpExecutionMode && inst.op() != spv::OpExecutionModeId)
                continue;
            switch (inst.w[2]) {
            case spv::ExecutionModeOutputVertices:
                result.output_vertices = inst.w.at(3);
                break;
            case spv::ExecutionModeTriangles:
            case spv::ExecutionModeQuads:
            case spv::ExecutionModeIsolines:
            case spv::ExecutionModeSpacingEqual:
            case spv::ExecutionModeSpacingFractionalEven:
            case spv::ExecutionModeSpacingFractionalOdd:
            case spv::ExecutionModeVertexOrderCw:
            case spv::ExecutionModeVertexOrderCcw:
            case spv::ExecutionModePointMode:
                tess_modes.insert(tess_modes.end(), inst.w.begin(), inst.w.end());
                break;
            case spv::ExecutionModeDenormPreserve:
            case spv::ExecutionModeDenormFlushToZero:
            case spv::ExecutionModeSignedZeroInfNanPreserve:
            case spv::ExecutionModeRoundingModeRTE:
            case spv::ExecutionModeRoundingModeRTZ:
                float_modes.insert(float_modes.end(), inst.w.begin(), inst.w.end());
                break;
            default:
                throw std::runtime_error("unsupported tessellation control execution mode");
            }
        }
        if (!result.output_vertices)
            result.output_vertices = evaluation_output_vertices;
        if (!result.output_vertices || result.output_vertices > 128 ||
            (evaluation_output_vertices && evaluation_output_vertices != result.output_vertices))
            throw std::runtime_error("invalid tessellation control output patch size");

        std::vector<Leaf> inputs, outputs;
        for (const auto& inst : module.ins) {
            if (inst.op() == spv::OpFunction) break;
            if (inst.op() != spv::OpVariable) continue;
            module.globals.insert(inst.result);
            const auto storage = inst.w[3];
            if (storage != spv::StorageClassInput && storage != spv::StorageClassOutput) continue;
            module.interfaces.insert(inst.result);
            const auto type = module.defs.at(inst.type).w[3];
            module.mark_type(type);
            const auto builtin = module.builtin.find(inst.result);
            if (builtin != module.builtin.end()) {
                if (storage == spv::StorageClassInput) continue;
                if (builtin->second == spv::BuiltInTessLevelOuter || builtin->second == spv::BuiltInTessLevelInner)
                    patch_variables.insert(inst.result);
            }
            auto& fields = storage == spv::StorageClassInput ? inputs : outputs;
            const auto& declaration = module.defs.at(type);
            if (patch_variables.count(inst.result)) {
                module.leaves.clear();
                module.flatten(inst.result, type, {});
                fields.insert(fields.end(), module.leaves.begin(), module.leaves.end());
            } else {
                const auto width = storage == spv::StorageClassInput ? input_vertices : result.output_vertices;
                if (declaration.op() != spv::OpTypeArray ||
                    module.defs.at(declaration.w[3]).op() != spv::OpConstant ||
                    module.defs.at(declaration.w[3]).w[3] < width)
                    throw std::runtime_error("tessellation control needs a complete per-vertex array");
                for (uint32_t vertex = 0; vertex < width; ++vertex) {
                    module.leaves.clear();
                    module.flatten(inst.result, declaration.w[2], {vertex});
                    fields.insert(fields.end(), module.leaves.begin(), module.leaves.end());
                }
            }
        }
        const auto instructions = entry_instructions(module);
        keep_accessed_interface_fields(module, instructions, inputs, spv::StorageClassInput);
        keep_accessed_interface_fields(module, instructions, outputs, spv::StorageClassOutput);
        if (outputs.empty())
            throw std::runtime_error("tessellation control has no written output fields");
        result.resource_sets = entry_resource_sets(module, instructions);
        std::vector<uint32_t> input_offsets;
        for (const auto& field : inputs) {
            if (patch_variables.count(field.variable))
                throw std::runtime_error("unsupported tessellation control patch input");
            for (uint32_t word = 0; word < field.words; ++word) {
                const auto address = describe_interface_word(module, field, 1, word);
                const auto it = std::find(vertices.output_interface.begin(), vertices.output_interface.end(), address);
                if (it == vertices.output_interface.end() ||
                    std::find(std::next(it), vertices.output_interface.end(), address) != vertices.output_interface.end())
                    throw std::runtime_error("tessellation control input has no unique matching vertex output");
                input_offsets.push_back(uint32_t(it - vertices.output_interface.begin()));
            }
        }
        std::vector<Leaf> vertex_fields, patch_fields;
        std::set<std::pair<uint32_t, Words>> vertex_keys;
        for (auto field : outputs) {
            if (patch_variables.count(field.variable)) {
                patch_fields.push_back(std::move(field));
            } else {
                field.path.front() = 0;
                if (vertex_keys.emplace(field.variable, field.path).second)
                    vertex_fields.push_back(std::move(field));
            }
        }
        const auto patch_words = packed_word_count(patch_fields);
        const auto vertex_words = packed_word_count(vertex_fields);
        result.patch_words = patch_words + vertex_words * result.output_vertices;
        describe_interface(module, patch_fields, result.patch_interface);
        describe_interface(module, vertex_fields, result.vertex_interface, 1);

        const uint32_t storage =
            source[1] >= 0x10300 ? spv::StorageClassStorageBuffer : spv::StorageClassUniform;
        for (const bool compute : {true, false}) {
            Builder b(source[3], storage);
            reuse_module_types(b, module, compute, spv::StorageClassWorkgroup);
            b.software_half_replay = !compute && software_16bit(module, arithmetic).float16;
            b.scratch = b.buffer(set, 0, !compute);
            b.inputs = b.buffer(set, 1, true);
            const auto main = b.id();
            Words interfaces, modes;
            uint32_t patch_id = 0, instance_id = 0, invocation_id = 0;
            uint32_t workgroup_id = 0, vertex_stream = 0, instance_out = 0;
            if (compute) {
                workgroup_id = add_builtin_input(b, b.v3uint, spv::BuiltInWorkgroupId);
                invocation_id = add_builtin_input(b, b.u32, spv::BuiltInLocalInvocationIndex);
                vertex_stream = b.buffer(set, 2, true);
                interfaces = {workgroup_id, invocation_id};
                if (source[1] >= 0x10400) {
                    interfaces.insert(interfaces.end(), module.globals.begin(), module.globals.end());
                    interfaces.insert(interfaces.end(), {b.scratch, b.inputs, vertex_stream});
                }
                put(modes, spv::OpExecutionMode,
                    {main, spv::ExecutionModeLocalSize, result.output_vertices, 1, 1});
            } else {
                patch_id = add_builtin_input(b, b.i32, spv::BuiltInPrimitiveId);
                invocation_id = add_builtin_input(b, b.u32, spv::BuiltInInvocationId);
                const auto type = b.type(spv::OpTypeArray, {b.u32, b.constant(input_vertices)});
                instance_id = b.id();
                put(b.declarations, spv::OpVariable,
                    {b.pointer(spv::StorageClassInput, type), instance_id, spv::StorageClassInput});
                put(b.annotations, spv::OpDecorate, {instance_id, spv::DecorationLocation, 0});
                interfaces = {patch_id, invocation_id, instance_id};
                if (instance_location != UINT32_MAX) {
                    instance_out = b.id();
                    put(b.declarations, spv::OpVariable,
                        {b.pointer(spv::StorageClassOutput, b.u32), instance_out, spv::StorageClassOutput});
                    put(b.annotations, spv::OpDecorate, {instance_out, spv::DecorationPatch});
                    put(b.annotations, spv::OpDecorate, {instance_out, spv::DecorationLocation, instance_location});
                    interfaces.push_back(instance_out);
                }
                if (source[1] >= 0x10400)
                    interfaces.insert(interfaces.end(), {b.scratch, b.inputs});
                put(modes, spv::OpExecutionMode,
                    {main, spv::ExecutionModeOutputVertices, result.output_vertices});
            }
            const auto keep_modes = [&](const Words& original) {
                for (size_t i = 0; i < original.size(); i += original[i] >> 16) {
                    const auto offset = modes.size();
                    modes.insert(modes.end(), original.begin() + i,
                                 original.begin() + i + (original[i] >> 16));
                    modes[offset + 1] = main;
                }
            };
            keep_modes(float_modes);
            if (!compute)
                keep_modes(tess_modes);
            const auto workgroup = b.constant(spv::ScopeWorkgroup);
            const auto shared_semantics = b.constant(spv::MemorySemanticsWorkgroupMemoryMask |
                                                     spv::MemorySemanticsAcquireReleaseMask);
            put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
            put(b.body, spv::OpLabel, {b.id()});
            uint32_t patch = 0, instance = 0, done = 0;
            const auto lane = b.load(b.u32, invocation_id);
            if (compute) {
                const auto group = b.load(b.v3uint, workgroup_id);
                patch = b.op(spv::OpCompositeExtract, b.u32, {group, 0});
                instance = b.op(spv::OpCompositeExtract, b.u32, {group, 1});
                const auto valid_patch = b.binary(spv::OpULessThan, b.boolean, patch, b.param(0));
                const auto valid_instance = b.binary(spv::OpULessThan, b.boolean, instance, b.param(3));
                const auto valid = b.binary(spv::OpLogicalAnd, b.boolean, valid_patch, valid_instance);
                const auto run = b.id();
                done = b.id();
                put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
                put(b.body, spv::OpBranchConditional, {valid, run, done});
                put(b.body, spv::OpLabel, {run});
                PrimitiveSegment segment{b.constant(0), patch, b.param(0)};
                uint32_t prefix = b.constant(0);
                if (vertices.segmented) {
                    segment = find_primitive_segment(b, patch, segment.primitive_count);
                    prefix = b.param(offsetof(VertexStoreIndirectParameters, restart_words) / sizeof(uint32_t));
                }
                const auto patch_begin = b.add(b.mul(instance, b.param(2)),
                    b.add(segment.first_vertex, b.mul(segment.local_primitive, b.constant(input_vertices))));
                uint32_t input_offset = 0;
                for (const auto& field : inputs) {
                    const auto vertex = b.add(patch_begin, b.constant(field.path.front()));
                    const auto start = b.add(prefix, b.mul(vertex, b.constant(vertices.output_words)));
                    b.store(control_field_address(b, field, spv::StorageClassPrivate),
                        unpack_interface_value(b, field, [&](uint32_t word) {
                            const auto offset = b.add(start, b.constant(input_offsets[input_offset + word]));
                            return b.load(b.u32, b.access(storage, b.u32, vertex_stream, {b.constant(0), offset}));
                        }));
                    input_offset += field.words;
                }
                for (const auto& [id, builtin] : module.builtin) {
                    const auto& variable = module.defs.at(id);
                    if (variable.op() != spv::OpVariable || variable.w[3] != spv::StorageClassInput)
                        continue;
                    uint32_t value = 0;
                    switch (builtin) {
                    case spv::BuiltInPrimitiveId: value = b.add(patch, b.param(1)); break;
                    case spv::BuiltInInvocationId: value = lane; break;
                    case spv::BuiltInPatchVertices: value = b.constant(input_vertices); break;
                    default: throw std::runtime_error("unsupported tessellation control built-in");
                    }
                    b.store(id, b.unary(spv::OpBitcast, module.defs.at(variable.type).w[3], value));
                }
                b.op(spv::OpFunctionCall, b.void_type, {module.entry_id});
                put(b.body, spv::OpControlBarrier, {workgroup, workgroup, shared_semantics});
            } else {
                patch = b.unary(spv::OpBitcast, b.u32, b.load(b.i32, patch_id));
                instance = b.load(b.u32, b.access(spv::StorageClassInput, b.u32, instance_id, {b.constant(0)}));
            }
            const auto record = b.mul(b.add(b.mul(instance, b.param(0)), patch), b.constant(result.patch_words));
            const bool tagged_replay = !compute && instance_out;
            const auto tess_level = [&](uint32_t id) {
                const auto builtin = module.builtin.find(id);
                return builtin != module.builtin.end() &&
                    (builtin->second == spv::BuiltInTessLevelOuter || builtin->second == spv::BuiltInTessLevelInner);
            };
            const auto emit_fields = [&](uint32_t base, uint32_t index, const std::vector<Leaf>& fields) {
                const auto cell = [&](uint32_t word) {
                    return b.access(storage, b.u32, b.scratch,
                                    {b.constant(0), b.add(base, b.constant(word))});
                };
                uint32_t offset = 0;
                for (uint32_t i = 0; i < fields.size();) {
                    auto field = fields[i];
                    // Both native evaluation passes read user patch data from
                    // the packed stream, so only native tessellation levels
                    // and the instance tag need to cross the stage interface.
                    if (tagged_replay && !tess_level(field.variable)) {
                        offset += field.words;
                        ++i;
                        continue;
                    }
                    const auto count = compute ? 1u : control_replay_store_shape(module, fields, i, field, index != 0);
                    const auto address = control_field_address(b, field,
                        compute ? spv::StorageClassWorkgroup : spv::StorageClassOutput, index);
                    if (compute) {
                        pack_interface_value(b, field, b.load(field.type, address),
                            [&](uint32_t word, uint32_t value) { b.store(cell(offset + word), value); });
                        offset += field.words;
                    } else {
                        b.store(address, unpack_interface_group(b, fields, i, count, field.type, offset,
                            [&](uint32_t word) { return b.load(b.u32, cell(word)); }));
                    }
                    i += count;
                }
            };
            if (!tagged_replay && !vertex_fields.empty()) {
                const auto start = b.add(record, b.constant(patch_words));
                const auto vertex = b.add(start, b.mul(lane, b.constant(vertex_words)));
                emit_fields(vertex, lane, vertex_fields);
            }
            if (!patch_fields.empty() || instance_out) {
                const auto write_patch = b.id(), skip = b.id();
                const auto first = b.binary(spv::OpIEqual, b.boolean, lane, b.constant(0));
                put(b.body, spv::OpSelectionMerge, {skip, spv::SelectionControlMaskNone});
                put(b.body, spv::OpBranchConditional, {first, write_patch, skip});
                put(b.body, spv::OpLabel, {write_patch});
                emit_fields(record, 0, patch_fields);
                if (instance_out)
                    b.store(instance_out, instance);
                put(b.body, spv::OpBranch, {skip});
                put(b.body, spv::OpLabel, {skip});
            }
            if (compute) {
                put(b.body, spv::OpBranch, {done});
                put(b.body, spv::OpLabel, {done});
            }
            put(b.body, spv::OpReturn, {});
            put(b.body, spv::OpFunctionEnd, {});

            Words prefix, annotations, declarations, functions;
            if (compute)
                put(prefix, spv::OpCapability, {spv::CapabilityShader});
            add_16bit_capabilities(module, arithmetic, b, compute, prefix);
            std::set<uint32_t> removed;
            if (!compute)
                for (const auto id : module.globals) {
                    if (module.defs.at(id).w[3] != spv::StorageClassOutput ||
                        (tagged_replay && !tess_level(id)))
                        removed.insert(id);
                    else
                        interfaces.push_back(id);
                }
            bool in_function = false;
            for (const auto& inst : module.ins) {
                auto w = inst.w;
                const auto op = inst.op();
                if (debug_op(op) || op == spv::OpEntryPoint || op == spv::OpExecutionMode ||
                    op == spv::OpExecutionModeId)
                    continue;
                if (op == spv::OpFunction) in_function = true;
                if (in_function) {
                    if (!compute) break;
                    if (op == spv::OpControlBarrier || op == spv::OpMemoryBarrier) {
                        const auto& sem = module.defs.at(w.back());
                        if (sem.op() != spv::OpConstant)
                            throw std::runtime_error("tessellation barrier semantics must be constant");
                        uint32_t semantics = sem.w[3];
                        const bool output_sync = semantics & spv::MemorySemanticsOutputMemoryMask;
                        if (output_sync || op == spv::OpControlBarrier) {
                            semantics &= ~spv::MemorySemanticsOutputMemoryMask;
                            semantics |= spv::MemorySemanticsWorkgroupMemoryMask;
                            if (op == spv::OpControlBarrier) {
                                semantics &= ~(spv::MemorySemanticsAcquireMask | spv::MemorySemanticsReleaseMask);
                                semantics |= spv::MemorySemanticsAcquireReleaseMask;
                                const auto& scope = module.defs.at(w[2]);
                                if (scope.op() != spv::OpConstant)
                                    throw std::runtime_error("tessellation barrier scope must be constant");
                                if (scope.w[3] == spv::ScopeInvocation ||
                                    (scope.w[3] == spv::ScopeSubgroup &&
                                     module.defs.at(w[1]).w[3] == spv::ScopeWorkgroup))
                                    w[2] = workgroup;
                            }
                            w.back() = b.constant(semantics);
                        }
                    }
                    functions.insert(functions.end(), w.begin(), w.end());
                } else if (op == spv::OpCapability || op == spv::OpExtension ||
                           op == spv::OpExtInstImport || op == spv::OpMemoryModel) {
                    if (compute && op == spv::OpCapability &&
                        (w[1] == spv::CapabilityTessellation || w[1] == spv::CapabilityTessellationPointSize ||
                         w[1] == spv::CapabilityShader))
                        continue;
                    prefix.insert(prefix.end(), w.begin(), w.end());
                } else if (op == spv::OpDecorate || op == spv::OpMemberDecorate) {
                    if (removed.count(w[1])) continue;
                    const auto deco = w[op == spv::OpDecorate ? 2 : 3];
                    if (compute && (module.interfaces.count(w[1]) || module.io_types.count(w[1])) &&
                        (deco == spv::DecorationBuiltIn || deco == spv::DecorationBlock ||
                         deco == spv::DecorationPatch || deco == spv::DecorationLocation ||
                         deco == spv::DecorationComponent || deco == spv::DecorationInvariant ||
                         deco == spv::DecorationFlat || deco == spv::DecorationNoPerspective ||
                         deco == spv::DecorationCentroid || deco == spv::DecorationSample))
                        continue;
                    annotations.insert(annotations.end(), w.begin(), w.end());
                } else if (!removed.count(inst.result)) {
                    if (compute && (op == spv::OpTypePointer || op == spv::OpVariable)) {
                        auto& cls = w[op == spv::OpTypePointer ? 2 : 3];
                        if (cls == spv::StorageClassInput)
                            cls = spv::StorageClassPrivate;
                        if (cls == spv::StorageClassOutput)
                            cls = spv::StorageClassWorkgroup;
                    }
                    declarations.insert(declarations.end(), w.begin(), w.end());
                }
            }
            auto code = finish_control_module(source, compute ? spv::ExecutionModelGLCompute
                : spv::ExecutionModelTessellationControl, main, interfaces, modes, b,
                std::move(prefix), annotations, declarations, functions);
            if (compute) legalize_16bit_compute(code, software_16bit(module, arithmetic));
            if (!validate(code, result.error))
                return false;
            (compute ? result.compute : result.replay_control) = std::move(code);
        }
        result.replay_vertex = make_preraster_replay_vertex(true);
        return validate(result.replay_vertex, result.error);
    } catch (const std::exception& error) {
        result.error = error.what();
        return false;
    }
}

namespace {
constexpr uint32_t tess_capture_header_words = sizeof(TessEvalCaptureHeader) / sizeof(uint32_t);
constexpr uint32_t tess_capture_sample_words = sizeof(TessEvalCaptureSample) / sizeof(uint32_t);
static_assert(tess_capture_header_words == 8 && tess_capture_sample_words == 5);

uint32_t add_tess_instance_input(Builder& b, uint32_t location) {
    if (location == UINT32_MAX)
        return 0;
    const auto instance = b.id();
    put(b.declarations, spv::OpVariable,
        {b.pointer(spv::StorageClassInput, b.u32), instance, spv::StorageClassInput});
    put(b.annotations, spv::OpDecorate, {instance, spv::DecorationPatch});
    put(b.annotations, spv::OpDecorate, {instance, spv::DecorationLocation, location});
    return instance;
}

void append_stage_modes(Words& out, const Words& source, uint32_t entry, bool skip_point = false) {
    for (size_t i = 0; i < source.size(); i += source[i] >> 16) {
        if (skip_point && source[i + 2] == spv::ExecutionModePointMode)
            continue;
        const auto start = out.size();
        out.insert(out.end(), source.begin() + i, source.begin() + i + (source[i] >> 16));
        out[start + 1] = entry;
    }
}

uint32_t capture_sample_count(Builder& b);
uint32_t find_tess_capture_sample(Builder& b, uint32_t count, uint32_t patch, uint32_t instance,
                                 uint32_t coordinates, uint32_t begin, bool hash_table);

uint32_t tess_sample_key_hash(Builder& b, uint32_t patch, uint32_t instance,
                             const std::array<uint32_t, 3>& coordinates) {
    Words key{instance};
    const auto zero = b.constant(0);
    for (const auto bits : coordinates) {
        const auto magnitude = b.binary(spv::OpBitwiseAnd, b.u32, bits, b.constant(0x7fffffffu));
        const auto is_zero = b.binary(spv::OpIEqual, b.boolean, magnitude, zero);
        key.push_back(b.op(spv::OpSelect, b.u32, {is_zero, zero, bits}));
    }
    return capture_key_hash(b, patch, key);
}

uint32_t tess_sample_hash_base(Builder& b, uint32_t capacity) {
    return b.add(b.constant(tess_capture_header_words), b.mul(capacity, b.constant(tess_capture_sample_words)));
}

Words make_tess_capture_shader(const Words& native_modes, uint32_t instance_location, bool point_size,
                              bool transform_feedback, uint32_t set, uint32_t samples_binding,
                              VkExtent2D color_atlas, uint32_t fractional_odd_outer_levels, bool hash_table) {
    Builder b(1, spv::StorageClassUniform);
    const auto coordinates_type = b.type(spv::OpTypeVector, {b.f32, 3});
    const auto position_type = b.type(spv::OpTypeVector, {b.f32, 4});
    const auto coordinates = add_builtin_input(b, coordinates_type, spv::BuiltInTessCoord);
    const auto primitive = add_builtin_input(b, b.i32, spv::BuiltInPrimitiveId);
    const auto instance = add_tess_instance_input(b, instance_location);
    uint32_t outer_levels = 0, inner_levels = 0;
    if (fractional_odd_outer_levels) {
        const auto add_levels = [&](spv::BuiltIn builtin, uint32_t count) {
            const auto array = b.type(spv::OpTypeArray, {b.f32, b.constant(count)});
            const auto var = add_builtin_input(b, array, builtin);
            put(b.annotations, spv::OpDecorate, {var, spv::DecorationPatch});
            return var;
        };
        outer_levels = add_levels(spv::BuiltInTessLevelOuter, 4);
        inner_levels = add_levels(spv::BuiltInTessLevelInner, 2);
    }
    const auto position = b.id(), main = b.id();
    put(b.declarations, spv::OpVariable,
        {b.pointer(spv::StorageClassOutput, position_type), position, spv::StorageClassOutput});
    put(b.annotations, spv::OpDecorate, {position, spv::DecorationBuiltIn, spv::BuiltInPosition});
    const auto zero = b.float_zero(), one = b.id(), clip = b.id();
    put(b.declarations, spv::OpConstant, {b.f32, one, 0x3f800000});
    put(b.declarations, spv::OpConstantComposite, {position_type, clip, zero, zero, zero, one});
    uint32_t point = 0;
    if (point_size) {
        point = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassOutput, b.f32), point, spv::StorageClassOutput});
        put(b.annotations, spv::OpDecorate, {point, spv::DecorationBuiltIn, spv::BuiltInPointSize});
    }

    const auto output = [&](uint32_t type, uint32_t location) {
        const auto id = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassOutput, type), id, spv::StorageClassOutput});
        put(b.annotations, spv::OpDecorate, {id, spv::DecorationLocation, location});
        put(b.annotations, spv::OpDecorate, {id, spv::DecorationFlat});
        return id;
    };
    const bool color = color_atlas.width != 0;
    const auto record_type = color ? b.vector_type(b.u32, 4) : 0;
    const auto patch_out = output(color ? record_type : b.u32, 0);
    const auto instance_out = color ? 0 : output(b.u32, 1);
    const auto coord_out = color ? 0 : output(coordinates_type, 2);
    if (color) b.inputs = b.buffer(set, samples_binding, true);
    if (transform_feedback) {
        const auto capture = [&](uint32_t variable, uint32_t offset) {
            put(b.annotations, spv::OpDecorate, {variable, spv::DecorationXfbBuffer, 0});
            put(b.annotations, spv::OpDecorate, {variable, spv::DecorationXfbStride, sizeof(TessEvalCaptureSample)});
            put(b.annotations, spv::OpDecorate, {variable, spv::DecorationOffset, offset});
        };
        capture(patch_out, offsetof(TessEvalCaptureSample, patch));
        capture(instance_out, offsetof(TessEvalCaptureSample, instance));
        capture(coord_out, offsetof(TessEvalCaptureSample, coordinate));
    }
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    const auto begin = b.id();
    put(b.body, spv::OpLabel, {begin});
    if (point)
        b.store(point, one);
    const auto patch = b.unary(spv::OpBitcast, b.u32, b.load(b.i32, primitive));
    const auto view_instance = instance ? b.load(b.u32, instance) : b.constant(0);
    const auto coordinate = b.load(coordinates_type, coordinates);
    if (color) {
        const auto count = capture_sample_count(b);
        const auto found = find_tess_capture_sample(b, count, patch, view_instance, coordinate, begin, hash_table);
        auto fresh = b.binary(spv::OpIEqual, b.boolean, found, count);
        uint32_t ambiguous = 0;
        if (fractional_odd_outer_levels) {
            const auto level = [&](uint32_t var, uint32_t index) {
                return b.load(b.f32, b.access(spv::StorageClassInput, b.f32, var, {b.constant(index)}));
            };
            const auto low_inner = [&](uint32_t index) {
                return b.binary(spv::OpFOrdLessThanEqual, b.boolean, level(inner_levels, index), one);
            };
            const auto high = [&](uint32_t var, uint32_t index) {
                return b.binary(spv::OpFOrdGreaterThan, b.boolean, level(var, index), one);
            };
            auto inner_at_edge = low_inner(0);
            auto subdivides = high(inner_levels, 0);
            if (fractional_odd_outer_levels == 4) {
                inner_at_edge = b.binary(spv::OpLogicalOr, b.boolean, inner_at_edge, low_inner(1));
                subdivides = b.binary(spv::OpLogicalOr, b.boolean, subdivides, high(inner_levels, 1));
            }
            for (uint32_t i = 0; i < fractional_odd_outer_levels; ++i)
                subdivides = b.binary(spv::OpLogicalOr, b.boolean, subdivides, high(outer_levels, i));
            // Distinct interior and perimeter vertices can have the same
            // coordinates in this fractional-odd point-mode configuration.
            ambiguous = b.binary(spv::OpLogicalAnd, b.boolean, inner_at_edge, subdivides);
            fresh = b.binary(spv::OpLogicalOr, b.boolean, fresh, ambiguous);
        }
        const auto in_range = [&](uint32_t value, uint32_t bound) {
            fresh = b.binary(spv::OpLogicalAnd, b.boolean, fresh,
                b.binary(spv::OpULessThan, b.boolean, value, bound));
        };
        in_range(patch, b.param(2));
        in_range(view_instance, b.param(3));
        fresh = b.binary(spv::OpLogicalAnd, b.boolean, fresh,
            b.binary(spv::OpULessThanEqual, b.boolean, b.param(0), b.param(1)));
        // Zero denotes a cleared texel. UINT32_MAX marks ambiguous coordinates.
        // Patch and instance pairs use the remaining tag values.
        const auto packed = b.add(b.add(b.mul(patch, b.param(3)), view_instance), b.constant(1));
        Words payload{ambiguous ? b.op(spv::OpSelect, b.u32, {ambiguous, b.constant(UINT32_MAX), packed}) : packed};
        auto hash = hash_table ? b.binary(spv::OpBitwiseXor, b.u32, packed,
            b.mul(count, b.constant(0x9e3779b9u))) : packed;
        for (uint32_t lane = 0; lane < 3; ++lane) {
            const auto coord = b.op(spv::OpCompositeExtract, b.f32, {coordinate, lane});
            const auto bits = b.unary(spv::OpBitcast, b.u32, coord);
            payload.push_back(bits);
            const auto is_zero = b.binary(spv::OpFOrdEqual, b.boolean, coord, zero);
            const auto key = b.op(spv::OpSelect, b.u32, {is_zero, b.constant(0), bits});
            hash = b.mul(b.binary(spv::OpBitwiseXor, b.u32, hash, key), b.constant(16777619u));
            hash = b.binary(spv::OpBitwiseXor, b.u32, hash,
                b.binary(spv::OpShiftRightLogical, b.u32, hash, b.constant(16)));
        }
        const auto cell = b.binary(spv::OpUMod, b.u32, hash, b.constant(color_atlas.width * color_atlas.height));
        const auto pixel_x = b.binary(spv::OpUMod, b.u32, cell, b.constant(color_atlas.width));
        const auto pixel_y = b.binary(spv::OpUDiv, b.u32, cell, b.constant(color_atlas.width));
        const auto clip_coordinate = [&](uint32_t pixel, uint32_t extent) {
            const auto center = b.binary(spv::OpFAdd, b.f32, b.unary(spv::OpConvertUToF, b.f32, pixel),
                b.floating_constant(b.f32, 0.5f));
            return b.binary(spv::OpFSub, b.f32,
                b.binary(spv::OpFMul, b.f32, center, b.floating_constant(b.f32, 2.0f / float(extent))), one);
        };
        const auto x = clip_coordinate(pixel_x, color_atlas.width);
        const auto y = clip_coordinate(pixel_y, color_atlas.height);
        const auto clipped = b.op(spv::OpSelect, b.f32, {fresh, x, b.floating_constant(b.f32, 2.0f)});
        b.store(position, b.op(spv::OpCompositeConstruct, position_type, {clipped, y, zero, one}));
        b.store(patch_out, b.op(spv::OpCompositeConstruct, record_type, std::move(payload)));
    } else {
        b.store(position, clip);
        b.store(patch_out, patch);
        b.store(instance_out, view_instance);
        b.store(coord_out, coordinate);
    }
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});

    Words prefix, modes;
    put(prefix, spv::OpCapability, {spv::CapabilityTessellation});
    if (transform_feedback) put(prefix, spv::OpCapability, {spv::CapabilityTransformFeedback});
    if (point)
        put(prefix, spv::OpCapability, {spv::CapabilityTessellationPointSize});
    put(prefix, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    append_stage_modes(modes, native_modes, main, true);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModePointMode});
    if (transform_feedback) put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeXfb});
    Words interfaces{coordinates, primitive, position, patch_out};
    if (!color) interfaces.insert(interfaces.end(), {instance_out, coord_out});
    if (outer_levels) interfaces.insert(interfaces.end(), {outer_levels, inner_levels});
    if (instance)
        interfaces.push_back(instance);
    if (point)
        interfaces.push_back(point);
    return finish_control_module({spv::MagicNumber, 0x10000, 0, 0, 0},
        spv::ExecutionModelTessellationEvaluation, main, interfaces, modes, b, std::move(prefix), {}, {}, {});
}

void append_tess_capture_sample(Builder& b, uint32_t patch, uint32_t instance,
                                  const std::array<uint32_t, 3>& coordinates, bool hash_table = false) {
    const auto zero = b.constant(0);
    const auto counter = b.access(b.storage, b.u32, b.inputs, {zero, zero});
    const auto slot = b.op(spv::OpAtomicIAdd, b.u32,
        {counter, b.constant(spv::ScopeDevice), zero, b.constant(1)});
    const auto valid = b.binary(spv::OpULessThan, b.boolean, slot, b.param(1));
    const auto emit = b.id(), done = b.id();
    put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {valid, emit, done});
    put(b.body, spv::OpLabel, {emit});
    const auto base = b.add(b.mul(slot, b.constant(tess_capture_sample_words)), b.constant(tess_capture_header_words));
    const auto save = [&](uint32_t n, uint32_t value) {
        b.store(b.access(b.storage, b.u32, b.inputs, {zero, b.add(base, b.constant(n))}), value);
    };
    save(0, patch);
    save(1, instance);
    for (uint32_t n = 0; n < 3; ++n)
        save(n + 2, coordinates[n]);
    if (hash_table) {
        const auto capacity = b.param(1);
        const auto size = b.mul(capacity, b.constant(capture_hash_slots_per_record));
        const auto indexed = insert_capture_key(b, emit, tess_sample_key_hash(b, patch, instance, coordinates),
            slot, tess_sample_hash_base(b, capacity), size);
        const auto invalid = b.op(spv::OpSelect, b.u32, {indexed, zero, b.add(capacity, b.constant(1))});
        const auto counter = b.access(b.storage, b.u32, b.inputs, {zero, zero});
        b.op(spv::OpAtomicUMax, b.u32, {counter, b.constant(spv::ScopeDevice), zero, invalid});
    }
    // The first slot of each compute workgroup publishes its dispatch count.
    // Atomic max makes this independent of fragment execution order.
    const auto group = b.binary(spv::OpUDiv, b.u32, slot, b.constant(kVertexStoreWorkGroupSize));
    const auto first = b.binary(spv::OpIEqual, b.boolean, slot,
                                b.mul(group, b.constant(kVertexStoreWorkGroupSize)));
    const auto publish = b.id(), emitted = b.id();
    put(b.body, spv::OpSelectionMerge, {emitted, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {first, publish, emitted});
    put(b.body, spv::OpLabel, {publish});
    constexpr auto dispatch_word = offsetof(TessEvalCaptureHeader, dispatch) / sizeof(uint32_t);
    const auto dispatch = b.access(b.storage, b.u32, b.inputs, {zero, b.constant(dispatch_word)});
    b.op(spv::OpAtomicUMax, b.u32,
        {dispatch, b.constant(spv::ScopeDevice), zero, b.add(group, b.constant(1))});
    put(b.body, spv::OpBranch, {emitted});
    put(b.body, spv::OpLabel, {emitted});
    put(b.body, spv::OpBranch, {done});
    put(b.body, spv::OpLabel, {done});
}

Words make_tess_capture_fragment(uint32_t set, uint32_t binding, bool color = false) {
    Builder b(1, spv::StorageClassUniform);
    const auto coordinates_type = b.vector_type(b.f32, 3);
    const auto record_type = color ? b.vector_type(b.u32, 4) : 0;
    if (!color) b.inputs = b.buffer(set, binding, false);
    const auto input = [&](uint32_t type, uint32_t location) {
        const auto id = b.id();
        put(b.declarations, spv::OpVariable,
            {b.pointer(spv::StorageClassInput, type), id, spv::StorageClassInput});
        put(b.annotations, spv::OpDecorate, {id, spv::DecorationLocation, location});
        put(b.annotations, spv::OpDecorate, {id, spv::DecorationFlat});
        return id;
    };
    const auto first = input(color ? record_type : b.u32, 0);
    const auto main = b.id();
    Words interfaces{first};
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    if (color) {
        const auto target = b.id();
        put(b.declarations, spv::OpVariable, {b.pointer(spv::StorageClassOutput, record_type), target, spv::StorageClassOutput});
        put(b.annotations, spv::OpDecorate, {target, spv::DecorationLocation, 0});
        interfaces.push_back(target);
        b.store(target, b.load(record_type, first));
    } else {
        const auto instance = input(b.u32, 1), coord = input(coordinates_type, 2);
        interfaces.insert(interfaces.end(), {instance, coord});
        const auto value = b.load(coordinates_type, coord);
        std::array<uint32_t, 3> coordinates{};
        for (uint32_t n = 0; n < 3; ++n)
            coordinates[n] = b.unary(spv::OpBitcast, b.u32, b.op(spv::OpCompositeExtract, b.f32, {value, n}));
        append_tess_capture_sample(b, b.load(b.u32, first), b.load(b.u32, instance), coordinates);
    }
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    put(prefix, spv::OpCapability, {spv::CapabilityShader});
    put(prefix, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeOriginUpperLeft});
    return finish_control_module({spv::MagicNumber, 0x10000, 0, 0, 0}, spv::ExecutionModelFragment,
        main, interfaces, modes, b, std::move(prefix), {}, {}, {});
}

Words make_tess_color_compact(uint32_t set, uint32_t samples_binding, uint32_t atlas_binding, uint32_t pixels,
                             bool hash_table, bool verify = false) {
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(set, samples_binding, false);
    const auto atlas = b.buffer(set, atlas_binding, true);
    const auto gid = add_builtin_input(b, b.v3uint, spv::BuiltInGlobalInvocationId);
    const auto main = b.id(), scan = b.id(), append = b.id(), pixel_done = b.id(), done = b.id(), zero = b.constant(0);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto pixel = b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, gid), 0});
    const auto in_range = b.binary(spv::OpULessThan, b.boolean, pixel, b.constant(pixels));
    put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {in_range, scan, done});
    put(b.body, spv::OpLabel, {scan});
    const auto base = b.mul(pixel, b.constant(4));
    const auto texel = [&](uint32_t lane) {
        return b.load(b.u32, b.access(b.storage, b.u32, atlas, {zero, b.add(base, b.constant(lane))}));
    };
    const auto tag = texel(0), instances = b.param(3);
    const auto occupied = b.binary(spv::OpLogicalAnd, b.boolean,
        b.binary(spv::OpINotEqual, b.boolean, tag, zero), b.binary(spv::OpINotEqual, b.boolean, instances, zero));
    put(b.body, spv::OpSelectionMerge, {pixel_done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {occupied, append, pixel_done});
    put(b.body, spv::OpLabel, {append});
    const auto reject_capture = [&] {
        // A live texel after the collection budget means the stream is not
        // complete. Publish the normal capture-overflow state and skip TES.
        const auto reject = [&](uint32_t word, uint32_t value) {
            const auto cell = b.access(b.storage, b.u32, b.inputs, {zero, b.constant(word)});
            b.op(spv::OpAtomicExchange, b.u32, {cell, b.constant(spv::ScopeDevice), zero, value});
        };
        reject(0, b.add(b.param(1), b.constant(1)));
        reject(offsetof(TessEvalCaptureHeader, dispatch) / sizeof(uint32_t), zero);
    };
    if (verify) {
        reject_capture();
    } else {
        const auto rejected = b.id(), sample = b.id(), sample_done = b.id();
        const auto ambiguous = b.binary(spv::OpIEqual, b.boolean, tag, b.constant(UINT32_MAX));
        put(b.body, spv::OpSelectionMerge, {sample_done, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {ambiguous, rejected, sample});
        put(b.body, spv::OpLabel, {rejected});
        reject_capture();
        put(b.body, spv::OpBranch, {sample_done});
        put(b.body, spv::OpLabel, {sample});
        const auto index = b.binary(spv::OpISub, b.u32, tag, b.constant(1));
        append_tess_capture_sample(b, b.binary(spv::OpUDiv, b.u32, index, instances),
            b.binary(spv::OpUMod, b.u32, index, instances), {texel(1), texel(2), texel(3)}, hash_table);
        put(b.body, spv::OpBranch, {sample_done});
        put(b.body, spv::OpLabel, {sample_done});
    }
    put(b.body, spv::OpBranch, {pixel_done});
    put(b.body, spv::OpLabel, {pixel_done});
    put(b.body, spv::OpBranch, {done});
    put(b.body, spv::OpLabel, {done});
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    parameter_shader_prefix(prefix, false);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, kVertexStoreWorkGroupSize, 1, 1});
    return finish_control_module({spv::MagicNumber, 0x10000, 0, 0, 0}, spv::ExecutionModelGLCompute,
        main, {gid}, modes, b, std::move(prefix), {}, {}, {});
}

uint32_t capture_sample_count(Builder& b) {
    const auto captured = b.param(0);
    const auto capacity = b.param(1);
    const auto fits = b.binary(spv::OpULessThanEqual, b.boolean, captured, capacity);
    return b.op(spv::OpSelect, b.u32, {fits, captured, b.constant(0)});
}

uint32_t capture_sample(Builder& b, uint32_t slot, uint32_t word) {
    return b.word(b.add(b.mul(slot, b.constant(tess_capture_sample_words)),
                        b.constant(tess_capture_header_words + word)));
}

Words make_tess_feedback_count_shader(uint32_t set, uint32_t binding) {
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(set, binding, false);
    const auto main = b.id(), entry = b.id();
    const auto zero = b.constant(0);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {entry});
    const auto capacity = b.param(1);
    const auto count = count_feedback_records(b, entry, capacity, tess_capture_header_words, tess_capture_sample_words);
    const auto bounded = b.binary(spv::OpULessThanEqual, b.boolean, count, capacity);
    const auto groups = b.binary(spv::OpUDiv, b.u32,
        b.add(count, b.constant(kVertexStoreWorkGroupSize - 1)), b.constant(kVertexStoreWorkGroupSize));
    constexpr auto dispatch_word = offsetof(TessEvalCaptureHeader, dispatch) / sizeof(uint32_t);
    b.store(b.access(b.storage, b.u32, b.inputs, {zero, zero}), count);
    b.store(b.access(b.storage, b.u32, b.inputs, {zero, b.constant(dispatch_word)}),
        b.op(spv::OpSelect, b.u32, {bounded, groups, zero}));
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    put(prefix, spv::OpCapability, {spv::CapabilityShader});
    put(prefix, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    return finish_control_module({spv::MagicNumber, 0x10000, 0, 0, 0}, spv::ExecutionModelGLCompute,
        main, {}, modes, b, std::move(prefix), {}, {}, {});
}

uint32_t find_tess_capture_sample(Builder& b, uint32_t count, uint32_t patch, uint32_t instance,
                                 uint32_t coordinates, uint32_t begin, bool hash_table) {
    const auto loop = b.id(), compare = b.id(), step = b.id(), done = b.id();
    const auto probe = b.id(), next = b.id(), found = b.id(), matched = b.id();
    const auto zero = b.constant(0), one = b.constant(1);
    uint32_t limit = count, start = zero, base = zero;
    if (hash_table) {
        const auto capacity = b.param(1);
        limit = b.mul(capacity, b.constant(capture_hash_slots_per_record));
        base = tess_sample_hash_base(b, capacity);
        std::array<uint32_t, 3> bits{};
        for (uint32_t i = 0; i < bits.size(); ++i)
            bits[i] = b.unary(spv::OpBitcast, b.u32, b.op(spv::OpCompositeExtract, b.f32, {coordinates, i}));
        start = b.binary(spv::OpUMod, b.u32, tess_sample_key_hash(b, patch, instance, bits), limit);
    }
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {loop});
    put(b.body, spv::OpPhi, {b.u32, probe, zero, begin, next, step});
    put(b.body, spv::OpPhi, {b.u32, found, count, begin, matched, step});
    auto search = b.binary(spv::OpLogicalAnd, b.boolean, b.binary(spv::OpULessThan, b.boolean, probe, limit),
        b.binary(spv::OpIEqual, b.boolean, found, count));
    auto slot = probe;
    if (hash_table) {
        const auto offset = b.binary(spv::OpUMod, b.u32, b.add(start, probe), limit);
        const auto entry = b.word(b.add(base, offset));
        const auto occupied = b.binary(spv::OpINotEqual, b.boolean, entry, zero);
        const auto valid = b.binary(spv::OpULessThanEqual, b.boolean, entry, count);
        search = b.binary(spv::OpLogicalAnd, b.boolean, search,
            b.binary(spv::OpLogicalAnd, b.boolean, occupied, valid));
        slot = b.binary(spv::OpISub, b.u32, entry, one);
    }
    put(b.body, spv::OpLoopMerge, {done, step, spv::LoopControlMaskNone});
    put(b.body, spv::OpBranchConditional, {search, compare, done});
    put(b.body, spv::OpLabel, {compare});
    auto same = b.binary(spv::OpLogicalAnd, b.boolean,
        b.binary(spv::OpIEqual, b.boolean, patch, capture_sample(b, slot, 0)),
        b.binary(spv::OpIEqual, b.boolean, instance, capture_sample(b, slot, 1)));
    for (uint32_t n = 0; n < 3; ++n) {
        const auto actual = b.op(spv::OpCompositeExtract, b.f32, {coordinates, n});
        const auto saved = b.unary(spv::OpBitcast, b.f32, capture_sample(b, slot, n + 2));
        same = b.binary(spv::OpLogicalAnd, b.boolean, same,
            b.binary(spv::OpFOrdEqual, b.boolean, actual, saved));
    }
    put(b.body, spv::OpBranch, {step});
    put(b.body, spv::OpLabel, {step});
    put(b.body, spv::OpSelect, {b.u32, matched, same, slot, count});
    put(b.body, spv::OpIAdd, {b.u32, next, probe, one});
    put(b.body, spv::OpBranch, {loop});
    put(b.body, spv::OpLabel, {done});
    return found;
}
} // namespace

bool lower_tess_evaluation_stores(const Words& source, const char* entry, uint32_t set,
                                   uint32_t instance_location, const TessControlStoreProgram& control,
                                   TessEvalStoreProgram& result, uint32_t output_binding,
                                   uint32_t patch_binding, bool point_size, VertexStore16BitArithmetic arithmetic,
                                   uint32_t replay_instance_location, bool transform_feedback, VkExtent2D color_atlas,
                                   uint32_t atlas_binding, bool color_hash_table) {
    result = {};
    try {
        const auto pixels = uint64_t(color_atlas.width) * color_atlas.height;
        if ((color_atlas.width || color_atlas.height) &&
            (!pixels || pixels > UINT32_MAX / 4 || color_atlas.width > 32768 ||
             color_atlas.height > 32768 || transform_feedback))
            throw std::runtime_error("invalid tessellation color capture extent or conflicting capture mode");
        if (!entry || source.size() < 5 || source[0] != spv::MagicNumber || source[3] > 1000000 ||
            !control.output_vertices || !control.patch_words)
            throw std::runtime_error("invalid tessellation evaluation shader or patch layout");
        Lowering module;
        const auto context = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
        const auto parsed = spvBinaryParse(context, &module, source.data(), source.size(),
                                           nullptr, parse_inst, nullptr);
        spvContextDestroy(context);
        if (parsed != SPV_SUCCESS)
            throw std::runtime_error("invalid tessellation evaluation SPIR-V");

        std::set<uint32_t> patch_variables;
        for (const auto& inst : module.ins) {
            const auto& w = inst.w;
            record_interface_decoration(module, inst);
            if (inst.op() == spv::OpEntryPoint) {
                if (module.entry_id || w[1] != spv::ExecutionModelTessellationEvaluation ||
                    strcmp(reinterpret_cast<const char*>(w.data() + 3), entry))
                    throw std::runtime_error("expected one tessellation evaluation entry point");
                module.entry_id = w[2];
            } else if (inst.op() == spv::OpDecorate) {
                if (w[2] == spv::DecorationPatch)
                    patch_variables.insert(w[1]);
                if (w[2] == spv::DecorationBuiltIn)
                    module.builtin[w[1]] = w[3];
            } else if (inst.op() == spv::OpDecorationGroup || inst.op() == spv::OpGroupDecorate ||
                       inst.op() == spv::OpGroupMemberDecorate) {
                throw std::runtime_error("grouped tessellation interface decorations are unsupported");
            }
        }
        if (!module.entry_id)
            throw std::runtime_error("tessellation evaluation entry point not found");
        Words float_modes, native_modes;
        bool application_feedback = false;
        for (const auto& inst : module.ins) {
            if ((inst.op() != spv::OpExecutionMode && inst.op() != spv::OpExecutionModeId) ||
                inst.w[1] != module.entry_id)
                continue;
            switch (inst.w[2]) {
            case spv::ExecutionModeDenormPreserve:
            case spv::ExecutionModeDenormFlushToZero:
            case spv::ExecutionModeSignedZeroInfNanPreserve:
            case spv::ExecutionModeRoundingModeRTE:
            case spv::ExecutionModeRoundingModeRTZ:
                float_modes.insert(float_modes.end(), inst.w.begin(), inst.w.end());
                break;
            case spv::ExecutionModeOutputVertices:
            case spv::ExecutionModeTriangles:
            case spv::ExecutionModeQuads:
            case spv::ExecutionModeIsolines:
            case spv::ExecutionModeSpacingEqual:
            case spv::ExecutionModeSpacingFractionalEven:
            case spv::ExecutionModeSpacingFractionalOdd:
            case spv::ExecutionModeVertexOrderCw:
            case spv::ExecutionModeVertexOrderCcw:
            case spv::ExecutionModePointMode:
                native_modes.insert(native_modes.end(), inst.w.begin(), inst.w.end());
                break;
            case spv::ExecutionModeXfb:
                application_feedback = true;
                break;
            default:
                throw std::runtime_error("unsupported tessellation evaluation execution mode");
            }
        }
        std::vector<Leaf> inputs, outputs;
        for (const auto& inst : module.ins) {
            if (inst.op() == spv::OpFunction) break;
            if (inst.op() != spv::OpVariable) continue;
            module.globals.insert(inst.result);
            const auto storage = inst.w[3];
            if (storage != spv::StorageClassInput && storage != spv::StorageClassOutput)
                continue;
            module.interfaces.insert(inst.result);
            const auto type = module.defs.at(inst.type).w[3];
            module.mark_type(type);
            const auto builtin = module.builtin.find(inst.result);
            if (storage == spv::StorageClassInput && builtin != module.builtin.end()) {
                if (builtin->second != spv::BuiltInTessLevelOuter && builtin->second != spv::BuiltInTessLevelInner)
                    continue;
                patch_variables.insert(inst.result);
            }
            auto& fields = storage == spv::StorageClassInput ? inputs : outputs;
            const auto& declaration = module.defs.at(type);
            if (storage == spv::StorageClassOutput || patch_variables.count(inst.result)) {
                module.leaves.clear();
                module.flatten(inst.result, type, {});
                fields.insert(fields.end(), module.leaves.begin(), module.leaves.end());
            } else {
                if (declaration.op() != spv::OpTypeArray ||
                    module.defs.at(declaration.w[3]).op() != spv::OpConstant ||
                    module.defs.at(declaration.w[3]).w[3] < control.output_vertices)
                    throw std::runtime_error("tessellation evaluation needs a complete per-vertex array");
                for (uint32_t n = 0; n < control.output_vertices; ++n) {
                    module.leaves.clear();
                    module.flatten(inst.result, declaration.w[2], {n});
                    fields.insert(fields.end(), module.leaves.begin(), module.leaves.end());
                }
            }
        }
        const auto instructions = entry_instructions(module);
        keep_accessed_interface_fields(module, instructions, inputs, spv::StorageClassInput);
        keep_accessed_interface_fields(module, instructions, outputs, spv::StorageClassOutput);
        if (outputs.empty())
            throw std::runtime_error("tessellation evaluation has no written output fields");
        result.output_words = packed_word_count(outputs);
        describe_interface(module, outputs, result.output_interface);
        result.resource_sets = entry_resource_sets(module, instructions);
        std::vector<uint32_t> input_offsets;
        for (const auto& field : inputs) {
            const bool patch = patch_variables.count(field.variable) != 0;
            const auto& map = patch ? control.patch_interface : control.vertex_interface;
            const auto first = patch ? 0 : control.patch_interface.size() + field.path.front() * map.size();
            for (uint32_t word = 0; word < field.words; ++word) {
                const auto location = describe_interface_word(module, field, patch ? 0 : 1, word);
                const auto from = std::find(map.begin(), map.end(), location);
                if (from == map.end() || std::find(std::next(from), map.end(), location) != map.end())
                    throw std::runtime_error("tessellation evaluation input has no unique matching control output");
                input_offsets.push_back(uint32_t(first + (from - map.begin())));
            }
        }

        const uint32_t storage =
            source[1] >= 0x10300 ? spv::StorageClassStorageBuffer : spv::StorageClassUniform;
        for (const bool compute : {true, false}) {
            Builder b(source[3], storage);
            reuse_module_types(b, module, compute);
            b.software_half_replay = !compute && software_16bit(module, arithmetic).float16;
            b.scratch = b.buffer(set, output_binding, !compute);
            b.inputs = b.buffer(set, output_binding + 1, true);
            const auto patch_stream = compute ? b.buffer(set, patch_binding, true) : 0;
            const auto main = b.id();
            Words interfaces, modes;
            uint32_t gid = 0, coord = 0, primitive = 0, instance_in = 0, coord_type = 0, instance_out = 0;
            if (compute) {
                gid = add_builtin_input(b, b.v3uint, spv::BuiltInGlobalInvocationId);
                interfaces.push_back(gid);
                put(modes, spv::OpExecutionMode,
                    {main, spv::ExecutionModeLocalSize, kVertexStoreWorkGroupSize, 1, 1});
                if (source[1] >= 0x10400) {
                    interfaces.insert(interfaces.end(), module.globals.begin(), module.globals.end());
                    interfaces.insert(interfaces.end(), {b.scratch, b.inputs, patch_stream});
                }
            } else {
                coord_type = b.vector_type(b.f32, 3);
                coord = add_builtin_input(b, coord_type, spv::BuiltInTessCoord);
                primitive = add_builtin_input(b, b.i32, spv::BuiltInPrimitiveId);
                instance_in = add_tess_instance_input(b, instance_location);
                interfaces = {coord, primitive};
                if (instance_in)
                    interfaces.push_back(instance_in);
                if (replay_instance_location != UINT32_MAX) {
                    instance_out = b.id();
                    put(b.declarations, spv::OpVariable,
                        {b.pointer(spv::StorageClassOutput, b.u32), instance_out, spv::StorageClassOutput});
                    put(b.annotations, spv::OpDecorate, {instance_out, spv::DecorationLocation, replay_instance_location});
                    interfaces.push_back(instance_out);
                }
                if (source[1] >= 0x10400)
                    interfaces.insert(interfaces.end(), {b.scratch, b.inputs});
                append_stage_modes(modes, native_modes, main);
                if (application_feedback) put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeXfb});
            }
            append_stage_modes(modes, float_modes, main);
            put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
            const auto begin = b.id();
            put(b.body, spv::OpLabel, {begin});
            const auto count = capture_sample_count(b);
            const auto slot = compute ? b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, gid), 0})
                : find_tess_capture_sample(b, count,
                    b.unary(spv::OpBitcast, b.u32, b.load(b.i32, primitive)),
                    instance_in ? b.load(b.u32, instance_in) : b.constant(0),
                    b.load(coord_type, coord), begin, color_hash_table);
            const auto valid = b.binary(spv::OpULessThan, b.boolean, slot, count);
            const auto run = b.id(), done = b.id();
            const auto missing = compute ? done : b.id();
            put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
            put(b.body, spv::OpBranchConditional, {valid, run, missing});
            put(b.body, spv::OpLabel, {run});
            const auto base = b.mul(slot, b.constant(result.output_words));
            const auto cell = [&](uint32_t word) {
                return b.access(storage, b.u32, b.scratch, {b.constant(0), b.add(base, b.constant(word))});
            };
            if (compute) {
                const auto patch = capture_sample(b, slot, 0);
                const auto instance = capture_sample(b, slot, 1);
                const auto patch_count = b.param(2);
                const auto within_patch = b.binary(spv::OpULessThan, b.boolean, patch, patch_count);
                const auto within_instance = b.binary(spv::OpULessThan, b.boolean, instance, b.param(3));
                const auto safe = b.binary(spv::OpLogicalAnd, b.boolean, within_patch, within_instance);
                const auto use = b.id(), skip = b.id();
                put(b.body, spv::OpSelectionMerge, {skip, spv::SelectionControlMaskNone});
                put(b.body, spv::OpBranchConditional, {safe, use, skip});
                put(b.body, spv::OpLabel, {use});
                const auto patch_base = b.mul(b.add(b.mul(patch_count, instance), patch),
                                              b.constant(control.patch_words));
                uint32_t input_offset = 0;
                for (const auto& field : inputs) {
                    b.store(control_field_address(b, field, spv::StorageClassPrivate),
                        unpack_interface_value(b, field, [&](uint32_t word) {
                            const auto index = b.add(patch_base, b.constant(input_offsets[input_offset + word]));
                            return b.load(b.u32, b.access(storage, b.u32, patch_stream, {b.constant(0), index}));
                        }));
                    input_offset += field.words;
                }
                for (const auto& [id, builtin] : module.builtin) {
                    const auto& variable = module.defs.at(id);
                    if (variable.op() != spv::OpVariable || variable.w[3] != spv::StorageClassInput ||
                        patch_variables.count(id))
                        continue;
                    const auto type = module.defs.at(variable.type).w[3];
                    uint32_t value = 0;
                    switch (builtin) {
                    case spv::BuiltInPrimitiveId:
                        value = b.unary(spv::OpBitcast, type, b.add(patch, b.param(4)));
                        break;
                    case spv::BuiltInPatchVertices:
                        value = b.unary(spv::OpBitcast, type, b.constant(control.output_vertices));
                        break;
                    case spv::BuiltInTessCoord: {
                        Words components;
                        for (uint32_t n = 0; n < 3; ++n)
                            components.push_back(b.unary(spv::OpBitcast, b.f32, capture_sample(b, slot, n + 2)));
                        value = b.op(spv::OpCompositeConstruct, type, std::move(components));
                        break;
                    }
                    default: throw std::runtime_error("unsupported tessellation evaluation input built-in");
                    }
                    b.store(id, value);
                }
                b.op(spv::OpFunctionCall, b.void_type, {module.entry_id});
                uint32_t output_offset = 0;
                for (const auto& field : outputs) {
                    const auto pointer = control_field_address(b, field, spv::StorageClassPrivate);
                    pack_interface_value(b, field, b.load(field.type, pointer),
                        [&](uint32_t word, uint32_t value) { b.store(cell(output_offset + word), value); });
                    output_offset += field.words;
                }
                put(b.body, spv::OpBranch, {skip});
                put(b.body, spv::OpLabel, {skip});
            } else {
                if (instance_out)
                    b.store(instance_out, instance_in ? b.load(b.u32, instance_in) : b.constant(0));
                uint32_t offset = 0;
                for (uint32_t i = 0; i < outputs.size();) {
                    auto field = outputs[i];
                    const auto n = control_replay_store_shape(module, outputs, i, field, false);
                    const auto target = control_field_address(b, field, spv::StorageClassOutput);
                    b.store(target, unpack_interface_group(b, outputs, i, n, field.type, offset,
                        [&](uint32_t word) { return b.load(b.u32, cell(word)); }));
                    i += n;
                }
            }
            put(b.body, spv::OpBranch, {done});
            if (!compute) {
                put(b.body, spv::OpLabel, {missing});
                if (instance_out) b.store(instance_out, b.constant(UINT32_MAX));
                for (const auto& field : outputs) {
                    b.store(control_field_address(b, field, spv::StorageClassOutput),
                        unpack_interface_value(b, field, [&](uint32_t word) {
                            const auto location = describe_interface_word(module, field, 0, word);
                            return b.constant(location.builtin == spv::BuiltInPosition
                                ? (location.component == 3 ? 0x3f800000u : 0x40000000u) : 0u);
                        }));
                }
                put(b.body, spv::OpBranch, {done});
            }
            put(b.body, spv::OpLabel, {done});
            put(b.body, spv::OpReturn, {});
            put(b.body, spv::OpFunctionEnd, {});

            Words prefix, annotations, declarations, functions;
            if (compute)
                put(prefix, spv::OpCapability, {spv::CapabilityShader});
            add_16bit_capabilities(module, arithmetic, b, compute, prefix);
            std::set<uint32_t> removed;
            if (!compute)
                for (auto id : module.globals) {
                    if (module.defs.at(id).w[3] == spv::StorageClassOutput)
                        interfaces.push_back(id);
                    else
                        removed.insert(id);
                }
            bool in_function = false;
            for (const auto& inst : module.ins) {
                auto w = inst.w;
                const auto op = inst.op();
                if (debug_op(op) || op == spv::OpEntryPoint || op == spv::OpExecutionMode ||
                    op == spv::OpExecutionModeId)
                    continue;
                if (op == spv::OpFunction) in_function = true;
                if (in_function) {
                    if (!compute) break;
                    functions.insert(functions.end(), w.begin(), w.end());
                } else if (op == spv::OpCapability || op == spv::OpExtension ||
                           op == spv::OpExtInstImport || op == spv::OpMemoryModel) {
                    if (compute && op == spv::OpCapability &&
                        (w[1] == spv::CapabilityTessellation || w[1] == spv::CapabilityTessellationPointSize ||
                         w[1] == spv::CapabilityShader || w[1] == spv::CapabilityTransformFeedback))
                        continue;
                    prefix.insert(prefix.end(), w.begin(), w.end());
                } else if (op == spv::OpDecorate || op == spv::OpMemberDecorate) {
                    if (removed.count(w[1])) continue;
                    const auto decoration = w[op == spv::OpDecorate ? 2 : 3];
                    if (compute && (module.interfaces.count(w[1]) || module.io_types.count(w[1])) &&
                        (decoration == spv::DecorationBuiltIn || decoration == spv::DecorationBlock ||
                         decoration == spv::DecorationPatch || decoration == spv::DecorationLocation ||
                         decoration == spv::DecorationComponent || decoration == spv::DecorationInvariant ||
                         decoration == spv::DecorationFlat || decoration == spv::DecorationNoPerspective ||
                         decoration == spv::DecorationCentroid || decoration == spv::DecorationSample ||
                         (application_feedback && feedback_decoration(decoration))))
                        continue;
                    annotations.insert(annotations.end(), w.begin(), w.end());
                } else if (!removed.count(inst.result)) {
                    if (compute && (op == spv::OpTypePointer || op == spv::OpVariable)) {
                        auto& cls = w[op == spv::OpTypePointer ? 2 : 3];
                        if (cls == spv::StorageClassInput || cls == spv::StorageClassOutput)
                            cls = spv::StorageClassPrivate;
                    }
                    declarations.insert(declarations.end(), w.begin(), w.end());
                }
            }
            auto code = finish_control_module(source, compute ? spv::ExecutionModelGLCompute
                : spv::ExecutionModelTessellationEvaluation, main, interfaces, modes, b,
                std::move(prefix), annotations, declarations, functions);
            if (compute) legalize_16bit_compute(code, software_16bit(module, arithmetic));
            if (!validate(code, result.error))
                return false;
            (compute ? result.compute : result.replay) = std::move(code);
        }
        result.transform_feedback = application_feedback;
        uint32_t fractional_odd_outer_levels = 0;
        if (pixels || application_feedback) {
            bool odd = false, point_mode = false;
            uint32_t domain = UINT32_MAX;
            // Either tessellation stage can specify the pipeline's primitive mode.
            const auto reflect = [&](const Words& code, size_t start) {
                for (size_t i = start; i < code.size();) {
                    const auto size = code[i] >> 16;
                    if (!size || size > code.size() - i) break;
                    if ((code[i] & 0xffffu) == spv::OpExecutionMode && size >= 3) {
                        const auto mode = code[i + 2];
                        odd |= mode == spv::ExecutionModeSpacingFractionalOdd;
                        point_mode |= mode == spv::ExecutionModePointMode;
                        if (mode == spv::ExecutionModeTriangles || mode == spv::ExecutionModeQuads ||
                            mode == spv::ExecutionModeIsolines)
                            domain = mode;
                    }
                    i += size;
                }
            };
            reflect(control.replay_control, 5);
            reflect(native_modes, 0);
            if (odd) {
                if (domain == spv::ExecutionModeTriangles) fractional_odd_outer_levels = 3;
                if (domain == spv::ExecutionModeQuads) fractional_odd_outer_levels = 4;
            }
            if (application_feedback) {
                const uint32_t vertices = point_mode ? 1 : domain == spv::ExecutionModeIsolines ? 2 : 3;
                result.feedback_primitive_bytes = feedback_primitive_bytes(module, vertices);
            }
        }
        result.capture = make_tess_capture_shader(native_modes, instance_location, point_size, transform_feedback,
                                                   set, output_binding + 1, color_atlas, fractional_odd_outer_levels, color_hash_table);
        if (pixels) {
            if (atlas_binding == UINT32_MAX) atlas_binding = output_binding + 3;
            if (atlas_binding == output_binding || atlas_binding == output_binding + 1 || atlas_binding == patch_binding)
                throw std::runtime_error("tessellation color texels overlap a capture binding");
            result.capture_fragment = make_tess_capture_fragment(set, output_binding + 1, true);
            result.compact_color = make_tess_color_compact(set, output_binding + 1, atlas_binding, uint32_t(pixels), color_hash_table);
            result.verify_color = make_tess_color_compact(set, output_binding + 1, atlas_binding, uint32_t(pixels), color_hash_table, true);
            return validate(result.capture, result.error) && validate(result.capture_fragment, result.error) &&
                validate(result.compact_color, result.error) && validate(result.verify_color, result.error);
        }
        if (transform_feedback) {
            result.count_feedback = make_tess_feedback_count_shader(set, output_binding + 1);
            return validate(result.capture, result.error) && validate(result.count_feedback, result.error);
        }
        result.capture_fragment = make_tess_capture_fragment(set, output_binding + 1);
        return validate(result.capture, result.error) && validate(result.capture_fragment, result.error);
    } catch (const std::exception& error) {
        result.error = error.what();
        return false;
    }
}

bool build_tess_point_geometry_capture(uint32_t set, const GeometryStoreProgram& geometry,
    const TessEvalStoreProgram& evaluation, Words& code, std::string& error) {
    if (geometry.input_vertices != 1 || geometry.input_words != geometry.input_interface.size()) {
        error = "point capture requires a complete geometry input interface";
        return false;
    }
    std::vector<uint32_t> offsets;
    for (const auto& input : geometry.input_interface) {
        const auto field = std::find(evaluation.output_interface.begin(), evaluation.output_interface.end(), input);
        if (field == evaluation.output_interface.end()) {
            error = "point capture input is missing from the tessellation output";
            return false;
        }
        offsets.push_back(uint32_t(field - evaluation.output_interface.begin()));
    }
    Builder b(1, spv::StorageClassUniform);
    const auto output = b.buffer(set, 3, true);
    const auto samples = b.buffer(set, 4, true);
    b.inputs = b.buffer(set, 6, false);
    const auto gid = add_builtin_input(b, b.v3uint, spv::BuiltInGlobalInvocationId);
    const auto main = b.id(), active = b.id(), write = b.id(), finish = b.id(), done = b.id();
    const auto zero = b.constant(0), one = b.constant(1);
    const auto read = [&](uint32_t buffer, uint32_t index) {
        return b.load(b.u32, b.access(b.storage, b.u32, buffer, {zero, index}));
    };
    const auto cell = [&](uint32_t index) { return b.access(b.storage, b.u32, b.inputs, {zero, index}); };
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto index = b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, gid), 0});
    const auto count = read(samples, zero);
    const auto in_range = b.binary(spv::OpLogicalAnd, b.boolean,
        b.binary(spv::OpULessThanEqual, b.boolean, count, read(samples, one)),
        b.binary(spv::OpULessThan, b.boolean, index, count));
    put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {in_range, active, done});
    put(b.body, spv::OpLabel, {active});
    const auto sample = b.add(b.constant(tess_capture_header_words), b.mul(index, b.constant(tess_capture_sample_words)));
    const auto patch = read(samples, sample);
    const auto instance = read(samples, b.add(sample, one));
    const auto patches = b.param(offsetof(GeometryStoreCaptureHeader, patch_count) / sizeof(uint32_t));
    const auto buckets = b.param(geometry_capture_bucket_word);
    const auto bucket = b.add(b.mul(instance, patches), patch);
    const auto atomic_add = [&](uint32_t slot) {
        return b.op(spv::OpAtomicIAdd, b.u32, {cell(slot), b.constant(spv::ScopeDevice), zero, one});
    };
    const auto slot = atomic_add(zero);
    auto valid = b.binary(spv::OpLogicalAnd, b.boolean,
        b.binary(spv::OpULessThan, b.boolean, patch, patches),
        b.binary(spv::OpULessThan, b.boolean, bucket, buckets));
    valid = b.binary(spv::OpLogicalAnd, b.boolean, valid, b.binary(spv::OpULessThan, b.boolean, slot,
        b.param(offsetof(GeometryStoreCaptureHeader, capacity) / sizeof(uint32_t))));
    put(b.body, spv::OpSelectionMerge, {finish, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {valid, write, finish});
    put(b.body, spv::OpLabel, {write});
    const auto ordinal = atomic_add(b.add(b.constant(geometry_capture_header_words), bucket));
    const auto target = geometry_capture_record_offset(b, slot, geometry.captured_stride / sizeof(uint32_t));
    b.store(cell(target), patch);
    b.store(cell(b.add(target, one)), bucket);
    b.store(cell(b.add(target, b.constant(2))), ordinal);
    const auto source = b.mul(index, b.constant(evaluation.output_words));
    for (uint32_t i = 0; i < offsets.size(); ++i)
        b.store(cell(b.add(target, b.constant(geometry_capture_record_words + i))),
                read(output, b.add(source, b.constant(offsets[i]))));
    put(b.body, spv::OpBranch, {finish});
    put(b.body, spv::OpLabel, {finish});
    put(b.body, spv::OpBranch, {done});
    put(b.body, spv::OpLabel, {done});
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    parameter_shader_prefix(prefix, false);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, kVertexStoreWorkGroupSize, 1, 1});
    code = finish_control_module({spv::MagicNumber, 0x10000u, 0, 0, 0}, spv::ExecutionModelGLCompute,
        main, {gid}, modes, b, std::move(prefix), {}, {}, {});
    return validate(code, error);
}

bool build_tess_geometry_address_prepare(uint32_t set, uint32_t binding, Words& code, std::string& error) {
    code = make_geometry_capture_prepare(set, binding, true);
    return validate(code, error);
}

bool build_feedback_counter_copy_shader(Words& code, std::string& error) {
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(0, 0, true);
    const auto invocation = add_builtin_input(b, b.v3uint, spv::BuiltInGlobalInvocationId);
    const auto main = b.id(), entry = b.id(), read = b.id(), store = b.id(), zero = b.constant(0);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {entry});
    const auto row = b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, invocation), 0});
    const auto base = b.mul(row, b.constant(4));
    const auto word = [&](uint32_t i) { return b.word(b.add(base, b.constant(i))); };
    const auto low = word(0), high = word(1);
    const auto source = b.binary(spv::OpBitwiseOr, b.u32, low, high);
    const auto present = b.binary(spv::OpINotEqual, b.boolean, source, zero);
    put(b.body, spv::OpSelectionMerge, {store, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {present, read, store});
    put(b.body, spv::OpLabel, {read});
    const auto value = read_address_counter(b, low, high);
    put(b.body, spv::OpBranch, {store});
    put(b.body, spv::OpLabel, {store});
    const auto counter = b.id();
    put(b.body, spv::OpPhi, {b.u32, counter, zero, entry, value, read});
    const auto destination = address_counter_pointer(b, word(2), word(3));
    put(b.body, spv::OpStore, {destination, counter, spv::MemoryAccessAlignedMask, sizeof(uint32_t)});
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    parameter_shader_prefix(prefix, true);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    code = finish_control_module({spv::MagicNumber, 0x10300u, 0, 0, 0}, spv::ExecutionModelGLCompute,
                                 main, {invocation}, modes, b, std::move(prefix), {}, {}, {});
    return validate(code, error);
}

bool build_feedback_query_advance_shader(Words& code, std::string& error) {
    Builder b(1, spv::StorageClassUniform);
    b.inputs = b.buffer(0, 0, false);
    const auto invocation = add_builtin_input(b, b.v3uint, spv::BuiltInGlobalInvocationId);
    const auto main = b.id();
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto slot = b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, invocation), 0});
    const auto next = b.add(b.param(2), slot);
    const auto bytes = b.word(b.add(b.constant(5), slot));
    const auto zero = b.constant(0);
    const auto drawn = b.binary(spv::OpLogicalAnd, b.boolean,
        b.binary(spv::OpINotEqual, b.boolean, b.param(3), zero),
        b.binary(spv::OpINotEqual, b.boolean, b.param(4), zero));
    // An empty native draw can leave the previous query payload in place.
    const auto written = b.op(spv::OpSelect, b.u32, {drawn, b.param(0), zero});
    const auto offset = b.add(b.word(next), b.mul(written, bytes));
    b.store(b.access(b.storage, b.u32, b.inputs, {b.constant(0), next}), offset);
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    parameter_shader_prefix(prefix, false);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    code = finish_control_module({spv::MagicNumber, 0x10000u, 0, 0, 0}, spv::ExecutionModelGLCompute,
                                 main, {invocation}, modes, b, std::move(prefix), {}, {}, {});
    return validate(code, error);
}

bool build_occlusion_query_sum_shader(Words& code, std::string& error) {
    Builder b(1, spv::StorageClassUniform);
    const auto totals = b.buffer(0, 0, false);
    b.inputs = b.buffer(0, 1, true);
    const auto main = b.id(), zero = b.constant(0), one = b.constant(1);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto index = b.mul(b.param(2), b.constant(2));
    const auto low = b.access(b.storage, b.u32, totals, {zero, index});
    const auto high = b.access(b.storage, b.u32, totals, {zero, b.add(index, one)});
    // Keep Core 1.0 compatibility on devices without shaderInt64.
    const auto pair = b.type(spv::OpTypeStruct, {b.u32, b.u32});
    const auto sum = b.binary(spv::OpIAddCarry, pair, b.load(b.u32, low), b.param(0));
    const auto carry = b.op(spv::OpCompositeExtract, b.u32, {sum, 1});
    b.store(low, b.op(spv::OpCompositeExtract, b.u32, {sum, 0}));
    b.store(high, b.add(b.add(b.load(b.u32, high), b.param(1)), carry));
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    parameter_shader_prefix(prefix, false);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    code = finish_control_module({spv::MagicNumber, 0x10000u, 0, 0, 0}, spv::ExecutionModelGLCompute,
                                 main, {}, modes, b, std::move(prefix), {}, {}, {});
    return validate(code, error);
}

bool build_occlusion_query_copy_shader(Words& code, std::string& error) {
    Builder b(1, spv::StorageClassUniform);
    const auto totals = b.buffer(0, 0, true);
    b.inputs = b.buffer(0, 1, false);
    const auto invocation = add_builtin_input(b, b.v3uint, spv::BuiltInGlobalInvocationId);
    const auto push_type = b.type(spv::OpTypeStruct, {b.u32, b.u32, b.u32});
    put(b.annotations, spv::OpDecorate, {push_type, spv::DecorationBlock});
    for (uint32_t i = 0; i < 3; ++i)
        put(b.annotations, spv::OpMemberDecorate, {push_type, i, spv::DecorationOffset, i * 4});
    const auto parameters = b.id();
    put(b.declarations, spv::OpVariable,
        {b.pointer(spv::StorageClassPushConstant, push_type), parameters, spv::StorageClassPushConstant});
    const auto parameter = [&](uint32_t index) {
        return b.load(b.u32, b.access(spv::StorageClassPushConstant, b.u32, parameters, {b.constant(index)}));
    };
    const auto main = b.id(), copy = b.id(), done = b.id(), zero = b.constant(0), one = b.constant(1);
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto index = b.op(spv::OpCompositeExtract, b.u32, {b.load(b.v3uint, invocation), 0});
    const auto valid = b.binary(spv::OpULessThan, b.boolean, index, parameter(1));
    put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
    put(b.body, spv::OpBranchConditional, {valid, copy, done});
    put(b.body, spv::OpLabel, {copy});
    const auto base = b.mul(index, b.constant(4));
    const auto total = b.mul(b.add(parameter(0), index), b.constant(2));
    const auto result = [&](uint32_t word) { return b.add(base, b.constant(word)); };
    const auto total_word = [&](uint32_t word) {
        return b.load(b.u32, b.access(b.storage, b.u32, totals, {zero, b.add(total, b.constant(word))}));
    };
    const auto store = [&](uint32_t word, uint32_t value) {
        b.store(b.access(b.storage, b.u32, b.inputs, {zero, result(word)}), value);
    };
    const auto marker = b.binary(spv::OpBitwiseOr, b.u32, b.word(result(2)), b.word(result(3)));
    const auto available = b.binary(spv::OpINotEqual, b.boolean, marker, zero);
    const auto availability = b.op(spv::OpSelect, b.u32, {available, one, zero});
    const auto pair = b.type(spv::OpTypeStruct, {b.u32, b.u32});
    const auto sum = b.binary(spv::OpIAddCarry, pair, b.word(result(0)), total_word(0));
    const auto low = b.op(spv::OpCompositeExtract, b.u32, {sum, 0});
    const auto carry = b.op(spv::OpCompositeExtract, b.u32, {sum, 1});
    const auto high = b.add(b.add(b.word(result(1)), total_word(1)), carry);
    const auto wide = b.binary(spv::OpINotEqual, b.boolean, parameter(2), zero);
    store(0, b.op(spv::OpSelect, b.u32, {available, low, zero}));
    store(1, b.op(spv::OpSelect, b.u32, {wide, b.op(spv::OpSelect, b.u32, {available, high, zero}), availability}));
    store(2, availability);
    store(3, zero);
    put(b.body, spv::OpBranch, {done});
    put(b.body, spv::OpLabel, {done});
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});
    Words prefix, modes;
    parameter_shader_prefix(prefix, false);
    put(modes, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, kVertexStoreWorkGroupSize, 1, 1});
    code = finish_control_module({spv::MagicNumber, 0x10000u, 0, 0, 0}, spv::ExecutionModelGLCompute,
                                 main, {invocation}, modes, b, std::move(prefix), {}, {}, {});
    return validate(code, error);
}

bool build_vertex_store_indirect_shader(Words& code, std::string& error, bool address_counter) {
    using Parameters = VertexStoreIndirectParameters;
    static_assert(sizeof(Parameters) == 39 * sizeof(uint32_t));
    Builder b(1, spv::StorageClassUniform);
    const auto control = b.buffer(0, 0, false);
    const auto vertex = b.buffer(0, 1, false);
    const auto main = b.id();
    const auto zero = b.constant(0), one = b.constant(1);
    const auto cell = [&](uint32_t buffer, size_t byte_offset) {
        return b.access(b.storage, b.u32, buffer,
                        {zero, b.constant(uint32_t(byte_offset / sizeof(uint32_t)))});
    };
    const auto read = [&](size_t byte_offset) { return b.load(b.u32, cell(control, byte_offset)); };
    const auto save = [&](size_t byte_offset, uint32_t value) {
        b.store(cell(control, byte_offset), value);
    };
    const auto u32 = [&](spv::Op op, uint32_t lhs, uint32_t rhs) {
        return b.binary(op, b.u32, lhs, rhs);
    };
    const auto compare = [&](spv::Op op, uint32_t lhs, uint32_t rhs) {
        return b.binary(op, b.boolean, lhs, rhs);
    };
    const auto select = [&](uint32_t test, uint32_t pass, uint32_t fail) {
        return b.op(spv::OpSelect, b.u32, {test, pass, fail});
    };
    const auto positive = [&](uint32_t n) { return compare(spv::OpINotEqual, n, zero); };
    const auto divisor = [&](uint32_t n) { return select(positive(n), n, one); };
    const auto groups = [&](uint32_t n) {
        const auto local_size = b.constant(kVertexStoreWorkGroupSize);
        return b.add(u32(spv::OpUDiv, n, local_size),
                     select(positive(u32(spv::OpUMod, n, local_size)), one, zero));
    };

    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    constexpr auto draw_offset = offsetof(Parameters, draw);
    const auto raw_count = address_counter ?
        read_address_counter(b, read(draw_offset), read(draw_offset + 4 * sizeof(uint32_t))) : read(draw_offset);
    const auto count = indirect_vertex_count(b, raw_count, read(offsetof(Parameters, byte_count_offset)),
                                            read(offsetof(Parameters, byte_count_stride)));
    const auto instances = read(draw_offset + sizeof(uint32_t));
    const auto first = read(draw_offset + 2 * sizeof(uint32_t));
    const auto offset_or_instance = read(draw_offset + 3 * sizeof(uint32_t));
    const auto first_instance = read(draw_offset + 4 * sizeof(uint32_t));
    const auto draw_index = read(offsetof(Parameters, draw_index));
    const auto draw_count = read(offsetof(Parameters, draw_count));
    const auto vertex_groups = groups(count);
    const auto max_rows = read(offsetof(Parameters, max_vertex_instances));
    const auto instance_rows = select(compare(spv::OpULessThan, instances, max_rows), instances, max_rows);
    const auto row_width = divisor(instance_rows);
    const auto instance_pages = b.add(u32(spv::OpUDiv, instances, row_width),
        select(positive(u32(spv::OpUMod, instances, row_width)), one, zero));
    const auto invocations = read(offsetof(Parameters, stage_invocations));
    const auto has_stage = positive(invocations);
    const auto tess_control = positive(read(offsetof(Parameters, tess_control)));
    const auto width = read(offsetof(Parameters, primitive_width));
    const auto step = read(offsetof(Parameters, primitive_step));
    const auto has_primitives = compare(spv::OpLogicalAnd, has_stage,
        compare(spv::OpUGreaterThanEqual, count, width));
    const auto primitives = select(has_primitives,
        b.add(u32(spv::OpUDiv, u32(spv::OpISub, count, width), divisor(step)), one), zero);

    // Divide the capacities before comparing so even a maximal raw argument
    // can't wrap the product and write outside the replay storage.
    const auto vertex_limit = u32(spv::OpUDiv, read(offsetof(Parameters, vertex_slots)),
                                 divisor(instances));
    const auto geometry_limit = u32(spv::OpUDiv,
        u32(spv::OpUDiv, read(offsetof(Parameters, stage_slots)), divisor(invocations)),
        divisor(instances));
    auto fits = compare(spv::OpULessThanEqual, count, vertex_limit);
    const auto require = [&](uint32_t constraint) {
        fits = compare(spv::OpLogicalAnd, fits, constraint);
    };
    require(compare(spv::OpULessThanEqual, vertex_groups, read(offsetof(Parameters, max_vertex_groups))));
    require(compare(spv::OpULessThanEqual, instance_pages, read(offsetof(Parameters, max_vertex_instance_rows))));
    require(compare(spv::OpULessThanEqual, primitives, geometry_limit));
    const auto stage_groups = select(tess_control, primitives, groups(primitives));
    require(compare(spv::OpULessThanEqual, stage_groups, read(offsetof(Parameters, max_vertex_groups))));
    require(compare(spv::OpLogicalOr, b.unary(spv::OpLogicalNot, b.boolean, has_primitives),
        compare(spv::OpULessThanEqual, instances, read(offsetof(Parameters, max_stage_instances)))));
    const auto active = compare(spv::OpLogicalAnd, compare(spv::OpULessThan, draw_index, draw_count),
                                compare(spv::OpLogicalAnd, positive(count), positive(instances)));
    const auto execute = compare(spv::OpLogicalAnd, active, fits);
    const auto run_stage = compare(spv::OpLogicalAnd, execute, has_primitives);
    const auto geometry = compare(spv::OpLogicalAnd, has_stage,
        b.unary(spv::OpLogicalNot, b.boolean, tess_control));
    const auto records = b.mul(b.mul(primitives, invocations), instances);
    const auto vertex_count = select(execute, count, zero);
    const auto instance_count = select(execute, instances, zero);
    const auto indexed = positive(b.load(b.u32, cell(vertex, 4 * sizeof(uint32_t))));
    b.store(cell(vertex, 0), vertex_count);
    b.store(cell(vertex, sizeof(uint32_t)), instance_count);
    b.store(cell(vertex, 2 * sizeof(uint32_t)), select(indexed, offset_or_instance, first));
    b.store(cell(vertex, 3 * sizeof(uint32_t)), select(indexed, first_instance, offset_or_instance));
    b.store(cell(vertex, 5 * sizeof(uint32_t)), select(indexed, first, zero));
    b.store(cell(vertex, kVertexStoreDrawIndex * sizeof(uint32_t)), draw_index);
    save(offsetof(Parameters, primitive_count), select(run_stage, primitives, zero));
    save(offsetof(Parameters, first_primitive), zero);
    save(offsetof(Parameters, vertex_count), vertex_count);
    save(offsetof(Parameters, instance_count), instance_count);
    constexpr auto vg = offsetof(Parameters, vertex_dispatch);
    constexpr auto gg = offsetof(Parameters, stage_dispatch);
    save(vg + offsetof(VkDispatchIndirectCommand, x), select(execute, vertex_groups, zero));
    save(vg + offsetof(VkDispatchIndirectCommand, y), select(execute, instance_rows, zero));
    save(vg + offsetof(VkDispatchIndirectCommand, z), select(execute, instance_pages, one));
    save(gg + offsetof(VkDispatchIndirectCommand, x), select(run_stage, stage_groups, zero));
    save(gg + offsetof(VkDispatchIndirectCommand, y),
        select(run_stage, select(tess_control, instances, invocations), zero));
    save(gg + offsetof(VkDispatchIndirectCommand, z),
        select(run_stage, select(tess_control, one, instances), zero));
    constexpr auto replay = offsetof(Parameters, replay);
    const auto replay_vertices = b.mul(records, read(offsetof(Parameters, replay_vertices_per_record)));
    save(replay + offsetof(VkDrawIndexedIndirectCommand, indexCount),
         select(geometry, select(run_stage, replay_vertices, zero), vertex_count));
    save(replay + offsetof(VkDrawIndexedIndirectCommand, instanceCount), select(geometry, one, instance_count));
    save(replay + offsetof(VkDrawIndexedIndirectCommand, firstIndex), zero);
    save(replay + offsetof(VkDrawIndexedIndirectCommand, vertexOffset), zero);
    save(replay + offsetof(VkDrawIndexedIndirectCommand, firstInstance), zero);
    constexpr auto overflow = offsetof(Parameters, overflow);
    save(overflow, u32(spv::OpBitwiseOr, read(overflow),
        select(active, select(fits, zero, one), zero)));
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});

    code = {spv::MagicNumber, address_counter ? 0x10300u : 0x10000u, 0, b.next, 0};
    parameter_shader_prefix(code, address_counter);
    Words entry{spv::ExecutionModelGLCompute, main};
    const auto name = string_words("main");
    entry.insert(entry.end(), name.begin(), name.end());
    put(code, spv::OpEntryPoint, entry);
    put(code, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    for (const auto* section : {&b.annotations, &b.declarations, &b.body})
        code.insert(code.end(), section->begin(), section->end());
    return validate(code, error);
}

bool build_vertex_store_assembly_shader(Words& code, std::string& error) {
    using Parameters = VertexStoreIndirectParameters;
    constexpr auto segment_base = sizeof(Parameters) / sizeof(uint32_t);
    constexpr auto segment_words = sizeof(VertexStoreSegment) / sizeof(uint32_t);
    Builder b(1, spv::StorageClassUniform);
    const auto control = b.buffer(0, 0, false);
    const auto bitmap = b.buffer(0, 1, true);
    const auto glsl = b.id(), main = b.id();
    const auto zero = b.constant(0), one = b.constant(1);
    const auto u32 = [&](spv::Op op, uint32_t lhs, uint32_t rhs) { return b.binary(op, b.u32, lhs, rhs); };
    const auto test = [&](spv::Op op, uint32_t lhs, uint32_t rhs) { return b.binary(op, b.boolean, lhs, rhs); };
    const auto cell = [&](uint32_t buffer, uint32_t word) {
        return b.access(b.storage, b.u32, buffer, {zero, word});
    };
    const auto read = [&](size_t offset) {
        return b.load(b.u32, cell(control, b.constant(uint32_t(offset / sizeof(uint32_t)))));
    };
    const auto save = [&](size_t offset, uint32_t value) {
        b.store(cell(control, b.constant(uint32_t(offset / sizeof(uint32_t)))), value);
    };
    const auto loop_while = [&](const auto& condition, const auto& body) {
        const auto head = b.id(), run = b.id(), next = b.id(), done = b.id();
        put(b.body, spv::OpBranch, {head});
        put(b.body, spv::OpLabel, {head});
        const auto active = condition();
        put(b.body, spv::OpLoopMerge, {done, next, spv::LoopControlMaskNone});
        put(b.body, spv::OpBranchConditional, {active, run, done});
        put(b.body, spv::OpLabel, {run});
        body();
        put(b.body, spv::OpBranch, {next});
        put(b.body, spv::OpLabel, {next});
        put(b.body, spv::OpBranch, {head});
        put(b.body, spv::OpLabel, {done});
    };
    put(b.body, spv::OpFunction, {b.void_type, main, spv::FunctionControlMaskNone, b.fn_type});
    put(b.body, spv::OpLabel, {b.id()});
    const auto fn_uint = b.pointer(spv::StorageClassFunction, b.u32);
    const auto start = b.id(), primitives = b.id(), segments = b.id(), word = b.id(), mask = b.id();
    for (auto variable : {start, primitives, segments, word, mask})
        put(b.body, spv::OpVariable, {fn_uint, variable, spv::StorageClassFunction, zero});
    const auto count = read(offsetof(Parameters, vertex_count));
    const auto width = read(offsetof(Parameters, primitive_width));
    const auto step = read(offsetof(Parameters, primitive_step));
    const auto emit_segment = [&](uint32_t end) {
        const auto first = b.load(b.u32, start);
        const auto length = u32(spv::OpISub, end, first);
        const auto complete = test(spv::OpUGreaterThanEqual, length, width);
        const auto emit = b.id(), done = b.id();
        put(b.body, spv::OpSelectionMerge, {done, spv::SelectionControlMaskNone});
        put(b.body, spv::OpBranchConditional, {complete, emit, done});
        put(b.body, spv::OpLabel, {emit});
        const auto size = b.add(u32(spv::OpUDiv, u32(spv::OpISub, length, width), step), one);
        const auto begin_primitive = b.load(b.u32, primitives);
        const auto end_primitive = b.add(begin_primitive, size);
        const auto segment = b.load(b.u32, segments);
        const auto base = b.add(b.constant(segment_base), b.mul(segment, b.constant(segment_words)));
        b.store(cell(control, base), first);
        b.store(cell(control, b.add(base, one)), begin_primitive);
        b.store(cell(control, b.add(base, b.constant(2))), end_primitive);
        b.store(primitives, end_primitive);
        b.store(segments, b.add(segment, one));
        put(b.body, spv::OpBranch, {done});
        put(b.body, spv::OpLabel, {done});
    };
    // The parallel vertex kernel records one bit per restart. Scan one word
    // at a time and write a compact entry only for a segment with primitives.
    const auto aligned_count = b.add(count, b.constant(31));
    const auto word_count = u32(spv::OpShiftRightLogical, aligned_count, b.constant(5));
    loop_while([&] { return test(spv::OpULessThan, b.load(b.u32, word), word_count); }, [&] {
        const auto index = b.load(b.u32, word);
        b.store(mask, b.load(b.u32, cell(bitmap, index)));
        loop_while([&] { return test(spv::OpINotEqual, b.load(b.u32, mask), zero); }, [&] {
            const auto bits = b.load(b.u32, mask);
            const auto bit = b.unary(spv::OpBitcast, b.u32,
                b.op(spv::OpExtInst, b.i32, {glsl, GLSLstd450FindILsb, bits}));
            const auto restart = b.add(b.mul(index, b.constant(32)), bit);
            emit_segment(restart);
            b.store(start, b.add(restart, one));
            b.store(mask, u32(spv::OpBitwiseAnd, bits, u32(spv::OpISub, bits, one)));
        });
        b.store(word, b.add(index, one));
    });
    emit_segment(count);
    const auto primitive_count = b.load(b.u32, primitives);
    const auto instances = read(offsetof(Parameters, instance_count));
    const auto invocations = read(offsetof(Parameters, stage_invocations));
    const auto tess_control = test(spv::OpINotEqual, read(offsetof(Parameters, tess_control)), zero);
    const auto select = [&](uint32_t condition, uint32_t yes, uint32_t no) {
        return b.op(spv::OpSelect, b.u32, {condition, yes, no});
    };
    constexpr auto group = kVertexStoreWorkGroupSize;
    const auto groups = u32(spv::OpUDiv, b.add(primitive_count, b.constant(group - 1)), b.constant(group));
    save(offsetof(Parameters, primitive_count), primitive_count);
    save(offsetof(Parameters, segment_count), b.load(b.u32, segments));
    constexpr auto dispatch = offsetof(Parameters, stage_dispatch);
    save(dispatch + offsetof(VkDispatchIndirectCommand, x), select(tess_control, primitive_count, groups));
    save(dispatch + offsetof(VkDispatchIndirectCommand, y), select(tess_control, instances, invocations));
    save(dispatch + offsetof(VkDispatchIndirectCommand, z), select(tess_control, one, instances));
    const auto records = b.mul(b.mul(primitive_count, invocations), instances);
    const auto replay_vertices = b.mul(records, read(offsetof(Parameters, replay_vertices_per_record)));
    constexpr auto replay = offsetof(Parameters, replay);
    save(replay + offsetof(VkDrawIndexedIndirectCommand, indexCount),
        select(tess_control, b.mul(primitive_count, width), replay_vertices));
    save(replay + offsetof(VkDrawIndexedIndirectCommand, instanceCount), select(tess_control, instances, one));
    put(b.body, spv::OpReturn, {});
    put(b.body, spv::OpFunctionEnd, {});

    code = {spv::MagicNumber, 0x10000, 0, b.next, 0};
    put(code, spv::OpCapability, {spv::CapabilityShader});
    Words import{glsl};
    const auto glsl_name = string_words("GLSL.std.450");
    import.insert(import.end(), glsl_name.begin(), glsl_name.end());
    put(code, spv::OpExtInstImport, import);
    put(code, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
    Words entry{spv::ExecutionModelGLCompute, main};
    const auto name = string_words("main");
    entry.insert(entry.end(), name.begin(), name.end());
    put(code, spv::OpEntryPoint, entry);
    put(code, spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, 1, 1, 1});
    for (const auto* section : {&b.annotations, &b.declarations, &b.body})
        code.insert(code.end(), section->begin(), section->end());
    return validate(code, error);
}
} // namespace vkfix
