#include "descriptor_resources.h"
#include "core/layer_module.h"
#include "core/descriptor_layout_query.h"
#include "core/vk_pnext.h"
#include "core/vertex_store_emulator.h"
#include "core/multiview_pipeline_layouts.h"
#include "core/multiview_descriptors.h"
namespace vkfix::runtime {
VkResult DescriptorResources::allocate_sets(const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* sets) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    return vkfix::MultiviewDescriptors::get().allocate(context_.device,info,sets,entry(context_.native->AllocateDescriptorSets,"vkAllocateDescriptorSets"));
}
VkResult DescriptorResources::create_pool(const VkDescriptorPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorPool* pool) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto create = entry(context_.native->CreateDescriptorPool,"vkCreateDescriptorPool");
    if (!create) return VK_ERROR_INITIALIZATION_FAILED;
    const auto status = create(context_.device,info,allocator,pool);
    if (status == VK_SUCCESS && info && pool && *pool && track()) {
        try { vkfix::MultiviewDescriptors::get().remember_pool(context_.device,*pool,*info); }
        catch (const std::bad_alloc&) {
            if (const auto destroy = entry(context_.native->DestroyDescriptorPool,"vkDestroyDescriptorPool")) destroy(context_.device,*pool,allocator);
            *pool = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    return status;
}
void DescriptorResources::destroy_pool(VkDescriptorPool pool, const VkAllocationCallbacks* allocator) {
    vkfix::MultiviewDescriptors::get().forget_pool(context_.device,pool,true);
    if (!context_.native) return;
    if (const auto destroy = entry(context_.native->DestroyDescriptorPool,"vkDestroyDescriptorPool")) destroy(context_.device,pool,allocator);
}
VkResult DescriptorResources::free_sets(VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto release = entry(context_.native->FreeDescriptorSets,"vkFreeDescriptorSets");
    if (!release) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = release(context_.device,pool,count,sets);
    if (result == VK_SUCCESS) vkfix::MultiviewDescriptors::get().forget_sets(context_.device,count,sets);
    return result;
}
VkResult DescriptorResources::reset_pool(VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto reset = entry(context_.native->ResetDescriptorPool,"vkResetDescriptorPool");
    if (!reset) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = reset(context_.device,pool,flags);
    if (result == VK_SUCCESS) vkfix::MultiviewDescriptors::get().forget_pool(context_.device,pool);
    return result;
}
void DescriptorResources::send_updates(uint32_t wc, const VkWriteDescriptorSet* writes, uint32_t cc, const VkCopyDescriptorSet* copies, bool translate) {
    if (!context_.native) return;
    const auto update = entry(context_.native->UpdateDescriptorSets,"vkUpdateDescriptorSets");
    if (update && translate && vkfix::MultiviewDescriptors::get().update_native_layouts(context_.device,wc,writes,cc,copies,update)) return;
    if (update) update(context_.device,wc,writes,cc,copies);
}
void DescriptorResources::update(uint32_t wc, const VkWriteDescriptorSet* writes, uint32_t cc, const VkCopyDescriptorSet* copies) {
    vkfix::MultiviewDescriptors::get().update(context_.device,wc,writes,cc,copies);
    send_updates(wc,writes,cc,copies,context_.translate_image_layouts);
}
void DescriptorResources::update_template_native(uint32_t wc, const VkWriteDescriptorSet* writes, uint32_t cc, const VkCopyDescriptorSet* copies) {
    // Template tracking is already applied by update_template. Do not revise
    // the logical set twice or add another template-module callback here.
    send_updates(wc,writes,cc,copies,context_.replay_layouts);
}
VkResult DescriptorResources::create_set_layout(
    const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorSetLayout* pSetLayout
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = (*context_.native);
    PFN_vkCreateDescriptorSetLayout real_fn = dt.CreateDescriptorSetLayout;
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCreateDescriptorSetLayout>(device,"vkCreateDescriptorSetLayout");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    if (!pCreateInfo) return real_fn(device, pCreateInfo, pAllocator, pSetLayout);

    VkDescriptorSetLayoutCreateInfo modInfo = *pCreateInfo;
    std::vector<VkDescriptorSetLayoutBinding> compute_bindings;
    if (VertexStoreEmulator::get().enabled(device) && modInfo.bindingCount) {
        compute_bindings.assign(modInfo.pBindings, modInfo.pBindings + modInfo.bindingCount);
        for (auto& binding : compute_bindings)
            if (binding.stageFlags & (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT |
                                      VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT))
                binding.stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
        modInfo.pBindings = compute_bindings.data();
    }

    if (context_.push_module && context_.push_module->is_enabled()) {
        context_.push_module->on_pre_create_descriptor_set_layout(device, modInfo);
    }

    VkResult res = real_fn(device, &modInfo, pAllocator, pSetLayout);
    if (res == VK_SUCCESS && pSetLayout && *pSetLayout && track()) {
        try { vkfix::MultiviewDescriptors::get().remember_layout(device, *pSetLayout, modInfo); }
        catch (const std::bad_alloc&) {
            destroy_set_layout( *pSetLayout, pAllocator);
            *pSetLayout = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    if (res == VK_SUCCESS)
        VertexStoreEmulator::get().set_layout(device, *pSetLayout, &modInfo, pCreateInfo);

    if (context_.push_module && context_.push_module->is_enabled()) {
        context_.push_module->on_post_create_descriptor_set_layout(device, pCreateInfo, modInfo, res,
            (res == VK_SUCCESS && pSetLayout) ? *pSetLayout : VK_NULL_HANDLE);
    }

    return res;
}

void DescriptorResources::destroy_set_layout(
    VkDescriptorSetLayout descriptorSetLayout,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    if (!context_.native) return;
    vkfix::MultiviewDescriptors::get().forget_layout(device, descriptorSetLayout);
    VertexStoreEmulator::get().erase_set_layout(device, descriptorSetLayout);

    if (context_.push_module && context_.push_module->is_enabled()) {
        context_.push_module->on_destroy_descriptor_set_layout(device, descriptorSetLayout);
    }

    const auto& dt = (*context_.native);
    if (dt.DestroyDescriptorSetLayout) {
        dt.DestroyDescriptorSetLayout(device, descriptorSetLayout, pAllocator);
    } else {
        PFN_vkDestroyDescriptorSetLayout real_fn =
            context_.proc<PFN_vkDestroyDescriptorSetLayout>(device,"vkDestroyDescriptorSetLayout");
        if (real_fn) {
            real_fn(device, descriptorSetLayout, pAllocator);
        }
    }
}

VkResult DescriptorResources::create_pipeline_layout(
    const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkPipelineLayout* pPipelineLayout, bool internal_multiview
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = (*context_.native);
    PFN_vkCreatePipelineLayout real_fn = dt.CreatePipelineLayout;
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCreatePipelineLayout>(device,"vkCreatePipelineLayout");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = real_fn(device, pCreateInfo, pAllocator, pPipelineLayout);
    if (res != VK_SUCCESS) return res; // Failure output handles are undefined.
    if (!pPipelineLayout || !*pPipelineLayout) return VK_ERROR_INITIALIZATION_FAILED;
    try {
        if (pCreateInfo && !internal_multiview && (context_.replay_layouts || context_.replay_vertex_stores)) {
            const auto status = vkfix::MultiviewPipelineLayouts::get().remember(device, *pPipelineLayout, *pCreateInfo,
                context_.create_private_layout, context_.destroy_private_layout);
            if (status != VK_SUCCESS) {
                destroy_pipeline_layout( *pPipelineLayout, pAllocator, internal_multiview);
                *pPipelineLayout = VK_NULL_HANDLE; return status;
            }
        }
        VertexStoreEmulator::get().layout(device, *pPipelineLayout, pCreateInfo);
        if (pCreateInfo) {
            if (context_.dispatch_module && context_.dispatch_module->is_enabled())
                context_.dispatch_module->on_post_create_pipeline_layout(device, pCreateInfo, res, *pPipelineLayout);
            if (context_.push_module && context_.push_module->is_enabled())
                context_.push_module->on_post_create_pipeline_layout(device, pCreateInfo, res, *pPipelineLayout);
        }
    } catch (const std::bad_alloc&) {
        destroy_pipeline_layout( *pPipelineLayout, pAllocator, internal_multiview);
        *pPipelineLayout = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    return res;
}

void DescriptorResources::destroy_pipeline_layout(
    VkPipelineLayout pipelineLayout,
    const VkAllocationCallbacks* pAllocator, bool internal_multiview
) {
    const auto device = context_.device;
    if (!context_.native) return;
    if (!internal_multiview) vkfix::MultiviewPipelineLayouts::get().forget(device, pipelineLayout);
    VertexStoreEmulator::get().erase_layout(device, pipelineLayout);
    if (context_.dispatch_module && context_.dispatch_module->is_enabled())
        context_.dispatch_module->on_destroy_pipeline_layout(device, pipelineLayout);

    if (context_.push_module && context_.push_module->is_enabled()) {
        context_.push_module->on_destroy_pipeline_layout(device, pipelineLayout);
    }

    const auto& dt = (*context_.native);
    if (dt.DestroyPipelineLayout) {
        dt.DestroyPipelineLayout(device, pipelineLayout, pAllocator);
    } else {
        PFN_vkDestroyPipelineLayout real_fn =
            context_.proc<PFN_vkDestroyPipelineLayout>(device,"vkDestroyPipelineLayout");
        if (real_fn) {
            real_fn(device, pipelineLayout, pAllocator);
        }
    }
}

VkResult DescriptorResources::create_template(
    const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    if (!pCreateInfo || !pDescriptorUpdateTemplate) return VK_ERROR_INITIALIZATION_FAILED;
    *pDescriptorUpdateTemplate = VK_NULL_HANDLE;
    auto complete = [&](VkResult result) {
        if (result == VK_SUCCESS && track()) {
            try { vkfix::MultiviewDescriptors::get().remember_template(device, *pDescriptorUpdateTemplate, *pCreateInfo); }
            catch (const std::bad_alloc&) {
                destroy_template( *pDescriptorUpdateTemplate, pAllocator);
                *pDescriptorUpdateTemplate = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
        }
        if (context_.push_module && context_.push_module->is_enabled())
            context_.push_module->on_post_create_descriptor_update_template(device, pCreateInfo,
                result, result == VK_SUCCESS ? *pDescriptorUpdateTemplate : VK_NULL_HANDLE);
        return result;
    };

    VkDescriptorUpdateTemplateCreateInfo modInfo = *pCreateInfo;
    if (context_.push_module && context_.push_module->is_enabled()) {
        context_.push_module->on_pre_create_descriptor_update_template(device, modInfo);
    }

    VkResult res = VK_SUCCESS;
    if (context_.template_module && context_.template_module->is_enabled()) {
        const auto& table = (*context_.native);
        const auto allocator = pAllocator ? pAllocator : table.allocationCallbacks ? &*table.allocationCallbacks : nullptr;
        if (context_.template_module->on_create_descriptor_update_template(
                device, &modInfo, allocator, pDescriptorUpdateTemplate, res)) {
            return complete(res);
        }
    }

    const auto real_fn = (*context_.native).CreateDescriptorUpdateTemplate;
    if (real_fn) {
        return complete(real_fn(device, &modInfo, pAllocator, pDescriptorUpdateTemplate));
    }

    return VK_ERROR_INITIALIZATION_FAILED;
}

void DescriptorResources::destroy_template(
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    if (!context_.native) return;
    vkfix::MultiviewDescriptors::get().forget_template(device, descriptorUpdateTemplate);
    if (context_.push_module && context_.push_module->is_enabled())
        context_.push_module->on_destroy_descriptor_update_template(device, descriptorUpdateTemplate,
                                                              pAllocator);
    if (context_.template_module && context_.template_module->is_enabled()) {
        if (context_.template_module->on_destroy_descriptor_update_template(
                device, descriptorUpdateTemplate, pAllocator)) {
            return;
        }
    }

    const auto real_fn = (*context_.native).DestroyDescriptorUpdateTemplate;
    if (real_fn) {
        real_fn(device, descriptorUpdateTemplate, pAllocator);
    }
}

void DescriptorResources::update_template(
    VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const void* pData
) {
    const auto device = context_.device;
    if (!context_.native) return;
    vkfix::MultiviewDescriptors::get().update_template(device, descriptorSet, descriptorUpdateTemplate, pData);
    if (context_.template_module && context_.template_module->is_enabled()) {
        if (context_.template_module->on_update_descriptor_set_with_template(
                device, descriptorSet, descriptorUpdateTemplate, pData)) {
            return;
        }
    }

    const auto real_fn = (*context_.native).UpdateDescriptorSetWithTemplate;
    if (real_fn) {
        real_fn(device, descriptorSet, descriptorUpdateTemplate, pData);
    }
}

void DescriptorResources::layout_support(
    const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    VkDescriptorSetLayoutSupport* pSupport
) {
    const auto device = context_.device;
    if (!pSupport) return;
    // Query the same native layout that creation would use, without publishing
    // temporary objects in the renderer's descriptor/vertex-emulation metadata.
    vkfix::DescriptorLayoutQuery query;
    if (pCreateInfo) {
        if (query.prepare(*pCreateInfo, VertexStoreEmulator::get().enabled(device)) != VK_SUCCESS) {
            pSupport->supported = VK_FALSE;
            return;
        }
        if (context_.push_module && context_.push_module->is_enabled())
            context_.push_module->on_pre_create_descriptor_set_layout(device, query.info());
        pCreateInfo = &query.info();
    }
    if (context_.maintenance_module && context_.maintenance_module->is_enabled() &&
        context_.maintenance_module->on_get_descriptor_set_layout_support(device, pCreateInfo, pSupport)) return;

    const auto nativeQuery = context_.native->GetDescriptorSetLayoutSupport;
    if (nativeQuery) {
        nativeQuery(device, pCreateInfo, pSupport);
        return;
    }
    pSupport->supported = VK_FALSE;
    if (auto* variable = vku::find_pnext_mut<VkDescriptorSetVariableDescriptorCountLayoutSupport>(
            pSupport->pNext, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT))
        variable->maxVariableDescriptorCount = 0;
    if (!pCreateInfo) return;
    // Variable-count layouts need the native indexing query to report their
    // maximum count. There is no indexing emulation on a legacy driver.
    if (auto* flags = vku::find_pnext<VkDescriptorSetLayoutBindingFlagsCreateInfo>(
            pCreateInfo->pNext, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO))
        if (flags->pBindingFlags)
            for (uint32_t i = 0; i < flags->bindingCount; ++i)
                if (flags->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) return;
    auto create = entry(context_.native->CreateDescriptorSetLayout,"vkCreateDescriptorSetLayout");
    auto destroy = entry(context_.native->DestroyDescriptorSetLayout,"vkDestroyDescriptorSetLayout");
    if (!create || !destroy) return;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    // vkGetDescriptorSetLayoutSupport concerns the implementation's layout
    // representation, not maxPerStage*/pipeline-layout limits. A real native
    // layout is evidence; a limits-only guess can produce both false answers.
    if (create(device, pCreateInfo, nullptr, &layout) == VK_SUCCESS) {
        pSupport->supported = VK_TRUE;
        destroy(device, layout, nullptr);
    }
}

}
