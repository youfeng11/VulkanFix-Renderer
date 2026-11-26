#include "sampler_resources.h"
#include "core/layer_module.h"
#include "core/multiview_attachments.h"
#include <new>

namespace vkfix::runtime {
VkResult SamplerResources::create(
    const VkSamplerCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSampler* pSampler
) {
    const auto device = context_.device;
    const auto& dt = *context_.native;
    PFN_vkCreateSampler real_fn = dt.CreateSampler;
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCreateSampler>(device,"vkCreateSampler");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    if (!pCreateInfo) return real_fn(device, pCreateInfo, pAllocator, pSampler);

    VkSamplerCreateInfo modInfo = *pCreateInfo;
    if (context_.anisotropy_module && context_.anisotropy_module->is_enabled()) {
        context_.anisotropy_module->on_pre_create_sampler(device, modInfo);
    }

    return real_fn(device, &modInfo, pAllocator, pSampler);
}

void SamplerResources::destroy(
    VkSampler sampler,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    if (sampler == VK_NULL_HANDLE) return;

    const auto& dt = *context_.native;
    if (dt.DestroySampler) {
        dt.DestroySampler(device, sampler, pAllocator);
    } else {
        PFN_vkDestroySampler real_fn =
            context_.proc<PFN_vkDestroySampler>(device,"vkDestroySampler");
        if (real_fn) {
            real_fn(device, sampler, pAllocator);
        }
    }
}

VkResult SamplerResources::create_conversion(
    const VkSamplerYcbcrConversionCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSamplerYcbcrConversion* pYcbcrConversion
) {
    const auto device = context_.device;
    PFN_vkCreateSamplerYcbcrConversion real_fn =
        context_.proc<PFN_vkCreateSamplerYcbcrConversion>(device,"vkCreateSamplerYcbcrConversion");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCreateSamplerYcbcrConversion>(device,"vkCreateSamplerYcbcrConversionKHR");
    }
    if (real_fn) {
        const auto status = real_fn(device, pCreateInfo, pAllocator, pYcbcrConversion);
        if (status == VK_SUCCESS && pCreateInfo && pYcbcrConversion && *pYcbcrConversion &&
            !(context_.shader_routes & vkfix::NativeMultiview)) {
            try { vkfix::MultiviewAttachments::get().remember_conversion(device, *pYcbcrConversion, *pCreateInfo); }
            catch (const std::bad_alloc&) {
                auto destroy = context_.proc<PFN_vkDestroySamplerYcbcrConversion>(device,"vkDestroySamplerYcbcrConversion");
                if (!destroy) destroy = context_.proc<PFN_vkDestroySamplerYcbcrConversion>(device,"vkDestroySamplerYcbcrConversionKHR");
                if (destroy) destroy(device, *pYcbcrConversion, pAllocator);
                *pYcbcrConversion = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
        }
        return status;
    }
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

void SamplerResources::destroy_conversion(
    VkSamplerYcbcrConversion ycbcrConversion,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    vkfix::MultiviewAttachments::get().forget_conversion(device, ycbcrConversion);
    PFN_vkDestroySamplerYcbcrConversion real_fn =
        context_.proc<PFN_vkDestroySamplerYcbcrConversion>(device,"vkDestroySamplerYcbcrConversion");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkDestroySamplerYcbcrConversion>(device,"vkDestroySamplerYcbcrConversionKHR");
    }
    if (real_fn) {
        real_fn(device, ycbcrConversion, pAllocator);
    }
}
}
