#include "runtime/shader_resources.h"
#include "core/created_shader_module.h"
#include "core/shader_module_cache.h"
#include "core/vertex_store_emulator.h"
#include "shader/shader_rewriter.h"
#include "shader/relaxed_block_layout.h"
#include "shader/storage_buffer_lowering.h"
#include "shader/storage_array_preparation.h"
#include "shader/subgroup_broadcast_lowering.h"
#include "shader/subgroup_basic_lowering.h"
#include "shader/constant_input_lowering.h"
#include "shader/uniform_member_pruning.h"
#include "shader/sampler_alias_dedup.h"
#include <atomic>
#include <cstring>
#include <new>

namespace vkfix::runtime {
static VkResult create_shader_impl(const ShaderResourceDevice& context, const VkShaderModuleCreateInfo *pCreateInfo,
                     VkShaderModule *pShaderModule, vkfix::CreatedShaderModule& owned) {
    const auto device = context.device;
    auto real_fn = context.native ? context.native->CreateShaderModule : nullptr;
    if (!real_fn) real_fn = context.proc<PFN_vkCreateShaderModule>(device, "vkCreateShaderModule");
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;
    auto create = [&](const VkShaderModuleCreateInfo* ci) {
        const auto result = owned.create(real_fn,ci);
        if (result == VK_SUCCESS) {
            *pShaderModule = owned.get();
            VertexStoreEmulator::get().shader(device, owned.get(), ci);
            vkfix::ShaderModuleCache::get().remember(device, owned.get(), ci);
        }
        return result;
    };

    if (!pCreateInfo || !pCreateInfo->pCode ||
        pCreateInfo->codeSize < 5 * sizeof(uint32_t) ||
        (pCreateInfo->codeSize % sizeof(uint32_t)) != 0) {
        return create(pCreateInfo);
    }

    const uint32_t targetVersion = context.max_spirv_version;
    const uint32_t native_extensions = context.shader_routes;
    if (targetVersion == 0) {
        return create(pCreateInfo);
    }

    // Fast path: on a modern driver there is nothing to lower. Checking the
    // header avoids a heap allocation + memcpy for every shader module.
    const uint32_t* code_words = pCreateInfo->pCode;
    const auto broadcast_support = context.broadcast;
    const bool prune_uniforms = context.prune_uniform_members &&
        vkfix::has_large_uniform_block(code_words, pCreateInfo->codeSize / sizeof(uint32_t));
    const bool dedup_samplers = context.dedup_sampler_aliases &&
        vkfix::has_sampler_aliases(code_words, pCreateInfo->codeSize / sizeof(uint32_t));
    const bool legacy_storage = targetVersion < 0x00010300u &&
        !(native_extensions & vkfix::NativeStorageBufferClass) &&
        vkfix::has_storage_buffer_class(code_words, pCreateInfo->codeSize / sizeof(uint32_t));
    const bool legacy_layout = targetVersion < 0x00010300u &&
        !(native_extensions & vkfix::NativeRelaxedBlockLayout) &&
        vkfix::has_block_vectors(code_words, pCreateInfo->codeSize / sizeof(uint32_t));
    const bool aggregate_storage = !legacy_storage &&
        vkfix::has_storage_buffer_array_access(code_words, pCreateInfo->codeSize / sizeof(uint32_t));
    const bool basic_subgroups=targetVersion<0x10300u &&
        vkfix::has_basic_subgroups(code_words,pCreateInfo->codeSize/sizeof(uint32_t));
    const bool singleton_index = !(native_extensions & vkfix::NativeDeviceGroup) &&
        vkfix::has_device_index(code_words, pCreateInfo->codeSize / sizeof(uint32_t));
    const bool deferred_view = !(native_extensions & vkfix::NativeMultiview) &&
        vkfix::has_view_index(code_words, pCreateInfo->codeSize / sizeof(uint32_t));
    if (code_words[0] != 0x07230203u ||
        (code_words[1] <= targetVersion && !broadcast_support && !prune_uniforms && !dedup_samplers &&
         !legacy_storage && !legacy_layout && !aggregate_storage && !basic_subgroups && !singleton_index && !deferred_view)) {
        return create(pCreateInfo);
    }

    std::vector<uint32_t> code(pCreateInfo->codeSize / sizeof(uint32_t));
    memcpy(code.data(), pCreateInfo->pCode, pCreateInfo->codeSize);
    bool index_changed = false;
    if (singleton_index) {
        std::string error;
        const auto result = vkfix::lower_singleton_device_index(code, error);
        if (result == vkfix::DeviceIndexLowering::Invalid) {
            LOGE("Singleton DeviceIndex lowering failed: %s", error.c_str());
            return VK_ERROR_UNKNOWN;
        }
        index_changed = result == vkfix::DeviceIndexLowering::Changed;
    }
    bool basic_changed=false;
    if (basic_subgroups) {
        std::string error;
        const auto result=vkfix::lower_basic_subgroups(code,error);
        if (result==vkfix::BasicSubgroupLowering::Invalid) {
            LOGE("Basic subgroup lowering failed: %s",error.c_str()); return VK_ERROR_UNKNOWN;
        }
        basic_changed=result==vkfix::BasicSubgroupLowering::Changed;
    }

    // A descriptor array whose length is specialized cannot be statically
    // expanded yet. Keep the unspecialized source for each pipeline stage;
    // give the native driver a real, default-specialized module meanwhile.
    // This also lets a 1.0 driver admit the module without modern storage types.
    std::vector<uint32_t> deferred_source;
    // A real default module uses view 0. Keep the application input available
    // for stage-specific view variants; never bake that default into its source.
    if (deferred_view) deferred_source = code;
    bool arrays_changed=false;
    if (legacy_storage || aggregate_storage) {
        std::string error;
        const auto result=vkfix::prepare_storage_arrays(code,deferred_source,native_extensions,error);
        if (result==vkfix::StorageArrayPreparation::FailedSpecialization) {
            LOGE("Storage-buffer default specialization/normalization failed: %s",error.c_str());
            return VK_ERROR_UNKNOWN;
        }
        arrays_changed=result==vkfix::StorageArrayPreparation::Normalized;
    }

    bool broadcast_changed = false;
    if (auto support = broadcast_support) {
        std::string error;
        auto result = vkfix::lower_subgroup_broadcasts(code, support.max_size, support.shuffle, error);
        broadcast_changed = result == vkfix::BroadcastLowering::Changed;
        if (result == vkfix::BroadcastLowering::Invalid)
            LOGW("Subgroup broadcast lowering rejected: %s", error.c_str());
    }
    bool view_changed = false;
    if (deferred_view) {
        std::string error;
        const auto result = vkfix::lower_view_index(code, 0, error);
        if (result == vkfix::ConstantInputLowering::Invalid) {
            LOGE("Default ViewIndex lowering failed: %s", error.c_str()); return VK_ERROR_UNKNOWN;
        }
        view_changed = result == vkfix::ConstantInputLowering::Changed;
    }
    const bool version_changed = ShaderRewriter::get().rewrite(code, targetVersion, native_extensions);
    bool aggregates_changed=false;
    if (aggregate_storage) {
        std::string error;
        const auto result=vkfix::normalize_storage_buffer_arrays(code,error,native_extensions);
        aggregates_changed=result==vkfix::StorageBufferLowering::Changed;
        if (result==vkfix::StorageBufferLowering::Invalid)
            LOGW("Storage-buffer array normalization rejected: %s",error.c_str());
    }
    bool uniforms_changed = false;
    if (prune_uniforms) {
        std::string error;
        const auto result = vkfix::prune_unused_uniform_members(code, targetVersion, error);
        uniforms_changed = result == vkfix::UniformPruneResult::Changed;
        if (result == vkfix::UniformPruneResult::Invalid)
            LOGW("Measured uniform repair rejected: %s", error.c_str());
        if (uniforms_changed) {
            static std::atomic<uint64_t> pruned_modules{0};
            const auto count = pruned_modules.fetch_add(1, std::memory_order_relaxed) + 1;
            if (count == 1 || count % 16 == 0)
                LOGI("Measured uniform repair: pruned unused UBO members in %llu shader module(s)",
                     static_cast<unsigned long long>(count));
        }
    }
    bool samplers_changed = false;
    if (dedup_samplers) {
        std::string error;
        const auto result = vkfix::dedup_sampler_aliases(code, targetVersion, error);
        samplers_changed = result == vkfix::SamplerAliasResult::Changed;
        if (samplers_changed)
            LOGI("Measured sampler repair: deduplicated shader sampler aliases");
    }
    if (!version_changed && !broadcast_changed && !uniforms_changed && !samplers_changed && !aggregates_changed && !arrays_changed && !basic_changed && !index_changed && !view_changed) {
        return create(pCreateInfo);
    }

    VkShaderModuleCreateInfo modified = *pCreateInfo;
    modified.codeSize = code.size() * sizeof(uint32_t);
    modified.pCode = code.data();
    const auto result=create(&modified);
    if (result==VK_SUCCESS && !deferred_source.empty() && pShaderModule && *pShaderModule) {
        auto source=*pCreateInfo;
        source.pCode=deferred_source.data(); source.codeSize=deferred_source.size()*sizeof(uint32_t);
        vkfix::ShaderModuleCache::get().remember(device,*pShaderModule,&source,true,deferred_view);
    }
    return result;
}
VkResult ShaderResources::create(const VkShaderModuleCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkShaderModule* out) {
    if (!out) return VK_ERROR_INITIALIZATION_FAILED;
    *out = VK_NULL_HANDLE;
    auto native_destroy = context_.native ? context_.native->DestroyShaderModule : nullptr;
    if (!native_destroy) native_destroy = context_.proc<PFN_vkDestroyShaderModule>(context_.device, "vkDestroyShaderModule");
    CreatedShaderModule owned(context_.device, native_destroy, allocator);
    // Roll back registrations before the owned native handle is destroyed.
    // A failed native call never gives this guard a handle to retire.
    struct RegistrationRollback {
        VkDevice device;
        CreatedShaderModule& owned;
        ~RegistrationRollback() {
            if (auto module = owned.get()) {
                VertexStoreEmulator::get().erase_shader(device, module);
                ShaderModuleCache::get().forget(device, module);
            }
        }
    } rollback{context_.device, owned};
    try {
        const auto result = create_shader_impl(context_, info, out, owned);
        if (result == VK_SUCCESS) owned.release();
        else *out = VK_NULL_HANDLE;
        return result;
    } catch (const std::bad_alloc&) {
        *out = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
}
void ShaderResources::destroy(VkShaderModule module, const VkAllocationCallbacks* allocator) {
    VertexStoreEmulator::get().erase_shader(context_.device, module);
    ShaderModuleCache::get().forget(context_.device, module);
    auto native = context_.native ? context_.native->DestroyShaderModule : nullptr;
    if (!native) native = context_.proc<PFN_vkDestroyShaderModule>(context_.device, "vkDestroyShaderModule");
    if (native) native(context_.device, module, allocator);
}
VkResult ShaderResources::create_objects(uint32_t count, const VkShaderCreateInfoEXT *infos,
                   const VkAllocationCallbacks *allocator, VkShaderEXT *shaders) {
    const auto device = context_.device;
    if (VertexStoreEmulator::get().enabled(device)) {
        if (shaders)
            for (uint32_t i = 0; i < count; ++i)
                shaders[i] = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto real =
        context_.proc<PFN_vkCreateShadersEXT>(device,"vkCreateShadersEXT");
    return real ? real(device, count, infos, allocator, shaders) : VK_ERROR_FEATURE_NOT_PRESENT;
}
}
