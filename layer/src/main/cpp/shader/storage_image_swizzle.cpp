#include "storage_image_swizzle.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp>

namespace vkfix {
namespace {
using Words = std::vector<uint32_t>;
using Binding = std::pair<uint32_t,uint32_t>;
struct Instruction {
    Words w;
    uint32_t type, result;
    uint32_t op() const { return w[0] & 0xffffu; }
};
spv_result_t parse(void* data, const spv_parsed_instruction_t* inst) {
    static_cast<std::vector<Instruction>*>(data)->push_back({
        Words(inst->words,inst->words + inst->num_words),inst->type_id,inst->result_id});
    return SPV_SUCCESS;
}
void emit(Words& out, spv::Op op, const Words& operands) {
    out.push_back(uint32_t(operands.size() + 1) << 16 | uint32_t(op)); out.insert(out.end(),operands.begin(),operands.end());
}
void append(Words& out, const Words& words) { out.insert(out.end(),words.begin(),words.end()); }
spv_target_env environment(uint32_t version) {
    if (version >= 0x10600) return SPV_ENV_VULKAN_1_3;
    if (version >= 0x10500) return SPV_ENV_VULKAN_1_2;
    if (version >= 0x10400) return SPV_ENV_VULKAN_1_1_SPIRV_1_4;
    if (version >= 0x10100) return SPV_ENV_VULKAN_1_1;
    return SPV_ENV_VULKAN_1_0;
}
struct Lowering {
    uint32_t next, uint_type = 0, bool_type = 0, bool4 = 0, flag_pointer = 0, flags = 0;
    uint32_t changed = 0;
    Words declarations;
    std::map<uint32_t,const Instruction*> defs;
    std::map<uint32_t,uint32_t> metadata;
    std::map<uint32_t,uint32_t> constants;
    std::map<uint32_t,Binding> bindings;
    std::map<Binding,uint32_t> counts, offsets;
    std::set<uint32_t> potential;
    uint32_t id() {
        if (next >= 0x3fffffu) throw std::runtime_error("storage image swizzle exhausted SPIR-V IDs");
        return next++;
    }
    const Instruction& definition(uint32_t id) const { return *defs.at(id); }
    bool storage_type(uint32_t type) const {
        const auto& d = definition(type); const auto& w = d.w;
        if (d.op() == spv::OpTypePointer) return w[2] == spv::StorageClassUniformConstant && storage_type(w[3]);
        if (d.op() == spv::OpTypeArray || d.op() == spv::OpTypeRuntimeArray) return storage_type(w[2]);
        return d.op() == spv::OpTypeImage && w[7] == 2 && w[3] != spv::DimBuffer && w[3] != spv::DimSubpassData;
    }
    uint32_t extent(uint32_t type) const {
        const auto& d = definition(type); const auto& w = d.w;
        if (d.op() == spv::OpTypePointer) return extent(w[3]);
        if (d.op() == spv::OpTypeImage) return 1;
        if (d.op() != spv::OpTypeArray) throw std::runtime_error("storage image swizzle needs a bounded descriptor array");
        const auto& length = definition(w[3]);
        if (length.op() != spv::OpConstant || length.w.size() != 4 || !length.w[3])
            throw std::runtime_error("specialize storage image array lengths before swizzling");
        const uint64_t count = uint64_t(length.w[3]) * extent(w[2]);
        if (count > 0xffffffffu) throw std::runtime_error("storage image descriptor array is too large");
        return uint32_t(count);
    }
    uint32_t literal(uint32_t value) {
        auto& result = constants[value];
        if (!result) { result = id(); emit(declarations,spv::OpConstant,{uint_type,result,value}); }
        return result;
    }
    void types(const std::vector<Instruction>& instructions) {
        for (const auto& inst : instructions) {
            if (inst.op() == spv::OpTypeInt && inst.w[2] == 32 && inst.w[3] == 0) uint_type = inst.result;
            if (inst.op() == spv::OpTypeBool) bool_type = inst.result;
        }
        if (!uint_type) { uint_type = id(); emit(declarations,spv::OpTypeInt,{uint_type,32,0}); }
        if (!bool_type) { bool_type = id(); emit(declarations,spv::OpTypeBool,{bool_type}); }
        for (const auto& inst : instructions) {
            if (inst.op() == spv::OpTypeVector && inst.w[2] == bool_type && inst.w[3] == 4) bool4 = inst.result;
            if (inst.op() == spv::OpTypePointer && inst.w[2] == spv::StorageClassPrivate && inst.w[3] == bool_type) flag_pointer = inst.result;
        }
        if (!bool4) { bool4 = id(); emit(declarations,spv::OpTypeVector,{bool4,bool_type,4}); }
        if (!flag_pointer) { flag_pointer = id(); emit(declarations,spv::OpTypePointer,{flag_pointer,spv::StorageClassPrivate,bool_type}); }
    }
    void table(const std::map<Binding,const std::vector<bool>*>& requested) {
        std::vector<bool> values(1,false); // Undefined handles carry no channel conversion.
        for (const auto& entry : counts) {
            offsets[entry.first] = uint32_t(values.size());
            const auto found = requested.find(entry.first);
            if (found != requested.end() && found->second->size() < entry.second)
                throw std::runtime_error("storage image swizzle snapshot is shorter than the shader array");
            for (uint32_t i = 0; i < entry.second; ++i)
                values.push_back(found != requested.end() && (*found->second)[i]);
        }
        const auto false_id = id(), true_id = id();
        emit(declarations,spv::OpConstantFalse,{bool_type,false_id}); emit(declarations,spv::OpConstantTrue,{bool_type,true_id});
        const auto length = literal(uint32_t(values.size())), array = id(), composite = id(), pointer = id(); flags = id();
        emit(declarations,spv::OpTypeArray,{array,bool_type,length});
        Words constituents{array,composite}; for (bool value : values) constituents.push_back(value ? true_id : false_id);
        emit(declarations,spv::OpConstantComposite,constituents);
        emit(declarations,spv::OpTypePointer,{pointer,spv::StorageClassPrivate,array});
        emit(declarations,spv::OpVariable,{pointer,flags,spv::StorageClassPrivate,composite});
    }
    uint32_t index(Words& out, uint32_t value) {
        const auto type = definition(value).type; if (type == uint_type) return value;
        const auto& integer = definition(type).w;
        if (definition(type).op() != spv::OpTypeInt) throw std::runtime_error("non-integer descriptor index");
        const auto result = id();
        emit(out,integer[2] == 32 ? spv::OpBitcast : spv::OpUConvert,{uint_type,result,value}); return result;
    }
    void companion(Words& out, const Instruction& inst) {
        const auto& w = inst.w; const auto result = metadata.at(inst.result);
        switch (inst.op()) {
        case spv::OpVariable: case spv::OpUndef: return; // Their indices are global constants.
        case spv::OpLoad: case spv::OpCopyObject:
            emit(out,spv::OpCopyObject,{uint_type,result,metadata.at(w[3])}); return;
        case spv::OpSelect:
            emit(out,spv::OpSelect,{uint_type,result,w[3],metadata.at(w[4]),metadata.at(w[5])}); return;
        case spv::OpPhi: {
            Words phi{uint_type,result};
            for (size_t i = 3; i < w.size(); i += 2) { phi.push_back(metadata.at(w[i])); phi.push_back(w[i + 1]); }
            emit(out,spv::OpPhi,phi); return;
        }
        case spv::OpAccessChain: case spv::OpInBoundsAccessChain: {
            auto current = definition(definition(w[3]).type).w[3]; auto offset = metadata.at(w[3]);
            for (size_t i = 4; i < w.size(); ++i) {
                const auto& array = definition(current);
                if (array.op() != spv::OpTypeArray) throw std::runtime_error("unsupported storage image pointer indexing");
                auto at = index(out,w[i]); const auto stride = extent(array.w[2]);
                if (stride != 1) { const auto product = id(); emit(out,spv::OpIMul,{uint_type,product,at,literal(stride)}); at = product; }
                const auto sum = id(); emit(out,spv::OpIAdd,{uint_type,sum,offset,at}); offset = sum; current = array.w[2];
            }
            emit(out,spv::OpCopyObject,{uint_type,result,offset}); return;
        }
        default:
            if (potential.count(inst.result)) throw std::runtime_error("unresolved storage image provenance after inlining");
            emit(out,spv::OpCopyObject,{uint_type,result,literal(0)});
        }
    }
    uint32_t condition(Words& out, uint32_t image) {
        const auto pointer = id(), scalar = id(), vector = id();
        emit(out,spv::OpAccessChain,{flag_pointer,pointer,flags,metadata.at(image)});
        emit(out,spv::OpLoad,{bool_type,scalar,pointer});
        emit(out,spv::OpCompositeConstruct,{bool4,vector,scalar,scalar,scalar,scalar}); return vector;
    }
    uint32_t swizzle(Words& out, uint32_t type, uint32_t value, uint32_t image) {
        const auto& vector = definition(type);
        if (vector.op() != spv::OpTypeVector || vector.w[3] != 4) throw std::runtime_error("storage texel is not a four-component value");
        const auto swapped = id(), selected = id();
        emit(out,spv::OpVectorShuffle,{type,swapped,value,value,2,1,0,3});
        const auto flag = condition(out,image); emit(out,spv::OpSelect,{type,selected,flag,swapped,value}); return selected;
    }
};
}
StorageImageSwizzleResult swizzle_storage_images(Words& code, const std::vector<StorageImageSwizzle>& mappings, std::string& error) {
    error.clear();
    if (std::none_of(mappings.begin(),mappings.end(),[](const auto& m) { return std::find(m.swap_rb.begin(),m.swap_rb.end(),true) != m.swap_rb.end(); }))
        return StorageImageSwizzleResult::Unchanged;
    if (code.size() < 5 || code[0] != spv::MagicNumber) { error = "malformed storage image shader"; return StorageImageSwizzleResult::Invalid; }
    const auto env = environment(code[1]); spvtools::SpirvTools validator(env);
    auto message = [&](spv_message_level_t, const char*, const spv_position_t&, const char* text) {
        if (error.empty() && text) error.assign(text,std::min<size_t>(std::strlen(text),4096));
    };
    validator.SetMessageConsumer(message);
    if (!validator.Validate(code)) return StorageImageSwizzleResult::Invalid;
    try {
        // Inlining carries descriptor pointer/value provenance through helpers
        // without changing their ABI or adding pointer capabilities.
        spvtools::Optimizer normalize(env); normalize.SetMessageConsumer(message);
        normalize.RegisterPass(spvtools::CreateFlattenDecorationPass());
        normalize.RegisterPass(spvtools::CreateInlineExhaustivePass());
        normalize.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
        auto inline_input = code;
        for (size_t at = 5; at < inline_input.size(); at += inline_input[at] >> 16)
            if ((inline_input[at] & 0xffffu) == spv::OpFunction)
                inline_input[at + 3] &= ~spv::FunctionControlDontInlineMask;
        Words normalized;
        // DontInline is an optimization hint, not part of image semantics.
        // Internal specialization needs provenance across these helpers too.
        if (!normalize.Run(inline_input.data(),inline_input.size(),&normalized)) return StorageImageSwizzleResult::Invalid;
        std::vector<Instruction> instructions;
        const auto context = spvContextCreate(env); spv_diagnostic diagnostic = nullptr;
        const auto parsed = spvBinaryParse(context,&instructions,normalized.data(),normalized.size(),nullptr,parse,&diagnostic);
        if (parsed != SPV_SUCCESS && error.empty()) error = diagnostic && diagnostic->error ? diagnostic->error : "cannot parse storage image shader";
        spvDiagnosticDestroy(diagnostic); spvContextDestroy(context);
        if (parsed != SPV_SUCCESS) return StorageImageSwizzleResult::Invalid;
        Lowering lower{normalized[3]};
        for (const auto& inst : instructions) if (inst.result) lower.defs[inst.result] = &inst;
        std::map<uint32_t,uint32_t> sets, bindings;
        for (const auto& inst : instructions) if (inst.op() == spv::OpDecorate && inst.w.size() == 4) {
            if (inst.w[2] == spv::DecorationDescriptorSet) sets[inst.w[1]] = inst.w[3];
            if (inst.w[2] == spv::DecorationBinding) bindings[inst.w[1]] = inst.w[3];
        }
        std::map<Binding,const std::vector<bool>*> requested;
        for (const auto& mapping : mappings) if (!requested.emplace(Binding{mapping.set,mapping.binding},&mapping.swap_rb).second)
            throw std::runtime_error("duplicate storage image swizzle binding");
        bool used = false;
        for (const auto& inst : instructions) if (inst.op() == spv::OpVariable && inst.w[3] == spv::StorageClassUniformConstant && lower.storage_type(inst.type)) {
            if (!sets.count(inst.result) || !bindings.count(inst.result)) throw std::runtime_error("storage image has no descriptor binding");
            const Binding binding{sets.at(inst.result),bindings.at(inst.result)};
            lower.bindings[inst.result] = binding;
            lower.counts[binding] = std::max(lower.counts[binding],lower.extent(inst.type));
            const auto flags = requested.find(binding);
            if (flags != requested.end() && std::find(flags->second->begin(),flags->second->end(),true) != flags->second->end()) {
                lower.potential.insert(inst.result); used = true;
            }
        }
        if (!used) return StorageImageSwizzleResult::Unchanged;
        lower.types(instructions); lower.table(requested);
        for (const auto& inst : instructions) if (inst.result && inst.type && lower.storage_type(inst.type)) {
            const auto binding = lower.bindings.find(inst.result);
            lower.metadata[inst.result] = inst.op() == spv::OpUndef ? lower.literal(0) :
                binding == lower.bindings.end() ? lower.id() : lower.literal(lower.offsets.at(binding->second));
        }
        bool propagated;
        do {
            propagated = false;
            for (const auto& inst : instructions) if (lower.metadata.count(inst.result) && !lower.potential.count(inst.result)) {
                const auto& w = inst.w; bool candidate = false;
                if (inst.op() == spv::OpLoad || inst.op() == spv::OpCopyObject || inst.op() == spv::OpAccessChain || inst.op() == spv::OpInBoundsAccessChain)
                    candidate = lower.potential.count(w[3]);
                else if (inst.op() == spv::OpSelect) candidate = lower.potential.count(w[4]) || lower.potential.count(w[5]);
                else if (inst.op() == spv::OpPhi) for (size_t i = 3; i < w.size(); i += 2) candidate |= lower.potential.count(w[i]);
                else if (inst.op() != spv::OpVariable && inst.op() != spv::OpUndef) candidate = true;
                if (candidate) { lower.potential.insert(inst.result); propagated = true; }
            }
        } while (propagated);
        Words body;
        for (const auto& inst : instructions) {
            const auto& w = inst.w;
            if (inst.op() == spv::OpImageWrite && lower.potential.count(w[1])) {
                const auto value = lower.swizzle(body,lower.definition(w[3]).type,w[3],w[1]);
                auto write = w; write[3] = value; append(body,write); ++lower.changed;
            } else if ((inst.op() == spv::OpImageRead || inst.op() == spv::OpImageSparseRead) && lower.potential.count(w[3])) {
                auto read = w; read[2] = lower.id(); append(body,read);
                if (inst.op() == spv::OpImageRead) {
                    const auto value = lower.swizzle(body,inst.type,read[2],w[3]);
                    emit(body,spv::OpCopyObject,{inst.type,inst.result,value});
                } else {
                    const auto& structure = lower.definition(inst.type).w; const auto residency = lower.id(), texel = lower.id();
                    emit(body,spv::OpCompositeExtract,{structure[2],residency,read[2],0});
                    emit(body,spv::OpCompositeExtract,{structure[3],texel,read[2],1});
                    const auto value = lower.swizzle(body,structure[3],texel,w[3]);
                    emit(body,spv::OpCompositeConstruct,{inst.type,inst.result,residency,value});
                }
                ++lower.changed;
            } else {
                auto original = w;
                if (inst.op() == spv::OpEntryPoint && normalized[1] >= 0x10400) {
                    original.push_back(lower.flags); original[0] += 1u << 16;
                }
                append(body,original);
            }
            if (lower.metadata.count(inst.result)) lower.companion(body,inst);
        }
        if (!lower.changed) return StorageImageSwizzleResult::Unchanged;
        Words result(normalized.begin(),normalized.begin() + 5);
        bool declared = false;
        for (size_t i = 0; i < body.size();) {
            const auto count = body[i] >> 16;
            if (!declared && (body[i] & 0xffffu) == spv::OpFunction) { append(result,lower.declarations); declared = true; }
            result.insert(result.end(),body.begin() + i,body.begin() + i + count); i += count;
        }
        result[3] = lower.next;
        if (!validator.Validate(result)) return StorageImageSwizzleResult::Invalid;
        code.swap(result); error.clear(); return StorageImageSwizzleResult::Changed;
    } catch (const std::runtime_error& failure) { error = failure.what(); }
    catch (const std::out_of_range&) { error = "unknown storage image provenance or type"; }
    return StorageImageSwizzleResult::Invalid;
}
}
