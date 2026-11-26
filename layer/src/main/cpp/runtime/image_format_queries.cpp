#include "physical_queries.h"
#include "core/layer_module.h"
#include "core/vk_pnext.h"
#include "core/native_instance_state.h"
#include "core/legacy_query_array.h"
#include "core/singleton_device_group.h"
#include "core/volume_attachment.h"
#include "core/image_usage.h"
#include "core/linear_image_aliases.h"
#include <algorithm>
#include <cstring>
#include <new>

namespace vkfix::runtime {
VkResult PhysicalQueries::finish_volume_image_query(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2& original,
    VkImageFormatProperties& properties) {
    constexpr VkImageUsageFlags attachment_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    if (!(original.usage & attachment_usage)) return VK_SUCCESS;
    bool depth = false;
    switch (original.format) {
    case VK_FORMAT_D16_UNORM: case VK_FORMAT_X8_D24_UNORM_PACK32: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_S8_UINT:
    case VK_FORMAT_D16_UNORM_S8_UINT: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_D32_SFLOAT_S8_UINT: depth = true; break;
    default: break;
    }
    const auto query = context_.proc<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties");
    if (!query) return VK_ERROR_INITIALIZATION_FAILED;
    if (!(original.flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)) {
        const auto format_query = context_.proc<PFN_vkGetPhysicalDeviceFormatProperties>("vkGetPhysicalDeviceFormatProperties");
        if (!format_query) return VK_ERROR_INITIALIZATION_FAILED;
        VkFormatProperties format{}; format_query(physical,original.format,&format);
        const auto features = original.tiling == VK_IMAGE_TILING_LINEAR ? format.linearTilingFeatures : format.optimalTilingFeatures;
        const auto required = depth ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        if (!(features & required)) { properties = {}; return VK_ERROR_FORMAT_NOT_SUPPORTED; }
    }
    VkImageFormatProperties backing{};
    const auto usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
        (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    const auto status = query(physical,original.format,VK_IMAGE_TYPE_2D,VK_IMAGE_TILING_OPTIMAL,usage,0,&backing);
    if (status != VK_SUCCESS) { properties = {}; return status; }
    properties.maxExtent.width = std::min(properties.maxExtent.width,backing.maxExtent.width);
    properties.maxExtent.height = std::min(properties.maxExtent.height,backing.maxExtent.height);
    properties.sampleCounts &= backing.sampleCounts & VK_SAMPLE_COUNT_1_BIT;
    return VK_SUCCESS;
}

VkResult PhysicalQueries::prepare_legacy_image_query(VkPhysicalDevice physical, VkPhysicalDeviceImageFormatInfo2& info, LegacyImageQuery& route) {
    route = {};
    const bool volume = info.type == VK_IMAGE_TYPE_3D && (info.flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
    const bool extended = (info.flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0;
    if (!volume && !extended) return VK_SUCCESS;
    const auto properties = context_.proc<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
    const auto enumerate = context_.proc<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
    if (!properties || !enumerate) return VK_ERROR_INITIALIZATION_FAILED;
    VkPhysicalDeviceProperties native{}; properties(physical,&native);
    if (vkfix::limit_native_device_api(physical,native.apiVersion) >= VK_API_VERSION_1_1) return VK_SUCCESS;
    try {
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            uint32_t count = 0; auto status = enumerate(physical,nullptr,&count,nullptr);
            if (status != VK_SUCCESS) return status;
            std::vector<VkExtensionProperties> extensions(count);
            status = count ? enumerate(physical,nullptr,&count,extensions.data()) : VK_SUCCESS;
            if (status == VK_INCOMPLETE) continue;
            if (status != VK_SUCCESS) return status;
            bool native_m1 = false, native_m2 = false;
            for (uint32_t i = 0; i < count; ++i) {
                native_m1 |= !strcmp(extensions[i].extensionName,VK_KHR_MAINTENANCE_1_EXTENSION_NAME);
                native_m2 |= !strcmp(extensions[i].extensionName,VK_KHR_MAINTENANCE_2_EXTENSION_NAME);
            }
            if (volume && !native_m1) {
                VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; image.imageType = info.type;
                image.flags = info.flags; image.usage = info.usage; vkfix::lower_volume_image(image);
                info.flags = image.flags; info.usage = image.usage; route.volume = true;
            }
            // A format which directly supports every requested usage does not
            // need extended usage at the old native boundary. Retain the real
            // usage/format query, including its unsupported-format result.
            if (extended && !native_m2) {
                const auto query = context_.proc<PFN_vkGetPhysicalDeviceFormatProperties>("vkGetPhysicalDeviceFormatProperties");
                if (!query) return VK_ERROR_INITIALIZATION_FAILED;
                VkFormatProperties properties{}; query(physical,info.format,&properties);
                const auto features = info.tiling == VK_IMAGE_TILING_LINEAR ? properties.linearTilingFeatures : properties.optimalTilingFeatures;
                if (!vkfix::native_image_usage_supported(features,info.usage)) {
                    vkfix::LinearImageAliases::Native native{}; native.format_properties = query;
                    native.image_properties = context_.proc<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties");
                    const auto status = vkfix::LinearImageAliases::query(physical,info,native,route.linear_properties);
                    if (status != VK_SUCCESS) return status;
                    route.linear = true;
                }
                info.flags &= ~VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            }
            return VK_SUCCESS;
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
}

void PhysicalQueries::initialize_legacy_image_outputs(VkImageFormatProperties2* output) {
    if (!output) return;
    if (auto* external = vku::find_pnext_mut<VkExternalImageFormatProperties>(output->pNext,VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES))
        external->externalMemoryProperties = {};
    if (auto* ycbcr = vku::find_pnext_mut<VkSamplerYcbcrConversionImageFormatProperties>(output->pNext,VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES))
        ycbcr->combinedImageSamplerDescriptorCount = 1;
    if (auto* cubic = vku::find_pnext_mut<VkFilterCubicImageViewImageFormatPropertiesEXT>(output->pNext,VK_STRUCTURE_TYPE_FILTER_CUBIC_IMAGE_VIEW_IMAGE_FORMAT_PROPERTIES_EXT))
        cubic->filterCubic = cubic->filterCubicMinmax = VK_FALSE;
}

void PhysicalQueries::promote_legacy_format_transfers(VkPhysicalDevice physical, VkFormatProperties& properties) {
    constexpr auto transfer = VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    const auto implicit = [](VkFormatFeatureFlags flags) { return flags && (flags & transfer) != transfer; };
    if (!implicit(properties.linearTilingFeatures) && !implicit(properties.optimalTilingFeatures)) return;
    const auto get_properties = context_.proc<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
    const auto enumerate = context_.proc<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
    if (!get_properties || !enumerate) return;
    VkPhysicalDeviceProperties native{}; get_properties(physical, &native);
    if (native.apiVersion >= VK_API_VERSION_1_1) return;
    try {
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            uint32_t count = 0;
            if (enumerate(physical, nullptr, &count, nullptr) != VK_SUCCESS) return;
            std::vector<VkExtensionProperties> extensions(count);
            const auto status = count ? enumerate(physical, nullptr, &count, extensions.data()) : VK_SUCCESS;
            if (status == VK_INCOMPLETE) continue;
            if (status != VK_SUCCESS) return;
            for (uint32_t i = 0; i < count; ++i)
                if (!std::strcmp(extensions[i].extensionName, VK_KHR_MAINTENANCE_1_EXTENSION_NAME)) return;
            // Without maintenance1, Vulkan1.0 implies transfers for every
            // nonzero image-format feature set. Express that same capability
            // explicitly to Core1.1 callers; bufferFeatures never uses these bits.
            if (properties.linearTilingFeatures) properties.linearTilingFeatures |= transfer;
            if (properties.optimalTilingFeatures) properties.optimalTilingFeatures |= transfer;
            return;
        }
    } catch (const std::bad_alloc&) {
        // A void capability query cannot return allocation errors. Keep the
        // native result if the absence of maintenance1 could not be established.
    }
}

VkResult PhysicalQueries::lower_singleton_image_query_flags(VkPhysicalDevice physical, VkImageCreateFlags& flags) {
    if (!(flags & VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT)) return VK_SUCCESS;
    bool native = false;
    const auto status = vkfix::native_device_group_support(physical,
        context_.proc<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties"),
        context_.proc<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties"),native);
    if (status == VK_SUCCESS && !native) flags &= ~VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT;
    return status;
}

void PhysicalQueries::format(VkFormat format, VkFormatProperties* properties) {
    const auto physical = context_.physical;
    const auto query = context_.proc<PFN_vkGetPhysicalDeviceFormatProperties>("vkGetPhysicalDeviceFormatProperties");
    if (!query) return;
    query(physical, format, properties);
    if (properties) promote_legacy_format_transfers(physical, *properties);
}

void PhysicalQueries::format2(
    VkFormat format,
    VkFormatProperties2* pFormatProperties
) {
    const auto physicalDevice = context_.physical;
    const auto real_fn = context_.query2<PFN_vkGetPhysicalDeviceFormatProperties2>(
        "vkGetPhysicalDeviceFormatProperties2", "vkGetPhysicalDeviceFormatProperties2KHR");
    if (real_fn) {
        real_fn(physicalDevice, format, pFormatProperties);
        if (pFormatProperties) {
            auto real_fp = context_.proc<PFN_vkGetPhysicalDeviceFormatProperties>("vkGetPhysicalDeviceFormatProperties");
            if (real_fp) {
                VkFormatProperties reference{};
                real_fp(physicalDevice, format, &reference);
                const auto &reported = pFormatProperties->formatProperties;
                if (reported.linearTilingFeatures != reference.linearTilingFeatures ||
                    reported.optimalTilingFeatures != reference.optimalTilingFeatures ||
                    reported.bufferFeatures != reference.bufferFeatures) {
                    LOGW("vkGetPhysicalDeviceFormatProperties2 mismatch repaired from legacy query");
                    pFormatProperties->formatProperties = reference;
                }
            }
            promote_legacy_format_transfers(physicalDevice, pFormatProperties->formatProperties);
        }
        return;
    }
    if (pFormatProperties) {
        this->format(format, &pFormatProperties->formatProperties);
    }
}

VkResult PhysicalQueries::image_format(VkFormat format,
    VkImageType type, VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* properties) {
    const auto physical = context_.physical;
    const auto status = lower_singleton_image_query_flags(physical,flags); if (status != VK_SUCCESS) return status;
    auto native = context_.proc<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties");
    if (!native) return VK_ERROR_INITIALIZATION_FAILED;
    VkPhysicalDeviceImageFormatInfo2 original{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
    original.format = format; original.type = type; original.tiling = tiling; original.usage = usage; original.flags = flags;
    auto lowered = original; LegacyImageQuery route;
    const auto prepared = prepare_legacy_image_query(physical,lowered,route);
    if (prepared != VK_SUCCESS) {
        if (prepared == VK_ERROR_FORMAT_NOT_SUPPORTED && properties) *properties = {};
        return prepared;
    }
    if (route.linear) { if (properties) *properties = route.linear_properties; return VK_SUCCESS; }
    const auto result = native(physical,format,type,tiling,lowered.usage,lowered.flags,properties);
    return result == VK_SUCCESS && route.volume && properties ? finish_volume_image_query(physical,original,*properties) : result;
}

VkResult PhysicalQueries::image_format2(
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties
) {
    const auto physicalDevice = context_.physical;
    VkPhysicalDeviceImageFormatInfo2 native_info{};
    VkPhysicalDeviceImageFormatInfo2 original_info{}; LegacyImageQuery query_route;
    if (pImageFormatInfo) {
        native_info = *pImageFormatInfo;
        const auto status = lower_singleton_image_query_flags(physicalDevice,native_info.flags);
        if (status != VK_SUCCESS) return status;
        original_info = native_info;
        const auto prepared = prepare_legacy_image_query(physicalDevice,native_info,query_route);
        if (prepared != VK_SUCCESS) {
            if (prepared == VK_ERROR_FORMAT_NOT_SUPPORTED && pImageFormatProperties) pImageFormatProperties->imageFormatProperties = {};
            return prepared;
        }
        if (query_route.linear) {
            if (!pImageFormatProperties) return VK_ERROR_INITIALIZATION_FAILED;
            initialize_legacy_image_outputs(pImageFormatProperties);
            pImageFormatProperties->imageFormatProperties = query_route.linear_properties;
            return VK_SUCCESS;
        }
        if (query_route.volume) {
            const auto* external = vku::find_pnext<VkPhysicalDeviceExternalImageFormatInfo>(native_info.pNext,VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
            if (external && external->handleType) return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        pImageFormatInfo = &native_info;
    }
    const auto real_fn = context_.query2<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
        "vkGetPhysicalDeviceImageFormatProperties2", "vkGetPhysicalDeviceImageFormatProperties2KHR");
    if (real_fn) {
        const VkResult result = real_fn(physicalDevice, pImageFormatInfo, pImageFormatProperties);
        if (result == VK_SUCCESS && pImageFormatInfo && pImageFormatProperties &&
            pImageFormatInfo->pNext == nullptr) {
            auto real_ifp = context_.proc<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties");
            if (real_ifp) {
                VkImageFormatProperties reference{};
                if (real_ifp(physicalDevice, pImageFormatInfo->format, pImageFormatInfo->type,
                             pImageFormatInfo->tiling, pImageFormatInfo->usage,
                             pImageFormatInfo->flags, &reference) == VK_SUCCESS) {
                    const auto &reported = pImageFormatProperties->imageFormatProperties;
                    if (reported.maxExtent.width != reference.maxExtent.width ||
                        reported.maxExtent.height != reference.maxExtent.height ||
                        reported.maxExtent.depth != reference.maxExtent.depth ||
                        reported.maxMipLevels != reference.maxMipLevels ||
                        reported.maxArrayLayers != reference.maxArrayLayers ||
                        reported.sampleCounts != reference.sampleCounts ||
                        reported.maxResourceSize != reference.maxResourceSize) {
                        LOGW("vkGetPhysicalDeviceImageFormatProperties2 mismatch repaired from legacy query");
                        pImageFormatProperties->imageFormatProperties = reference;
                    }
                }
            }
        }
        if (result == VK_SUCCESS && query_route.volume && pImageFormatProperties)
            return finish_volume_image_query(physicalDevice,original_info,pImageFormatProperties->imageFormatProperties);
        return result;
    }
    if (!pImageFormatInfo || !pImageFormatProperties) return VK_ERROR_INITIALIZATION_FAILED;

    // A 1.0 driver cannot report the 1.1 pNext properties; initialise them so
    // the application never reads uninitialised memory.
    initialize_legacy_image_outputs(pImageFormatProperties);

    PFN_vkGetPhysicalDeviceImageFormatProperties real_ifp =
        context_.proc<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties");
    if (real_ifp) {
        const auto result = real_ifp(
            physicalDevice,
            pImageFormatInfo->format,
            pImageFormatInfo->type,
            pImageFormatInfo->tiling,
            pImageFormatInfo->usage,
            pImageFormatInfo->flags,
            &pImageFormatProperties->imageFormatProperties
        );
        return result == VK_SUCCESS && query_route.volume ? finish_volume_image_query(physicalDevice,original_info,pImageFormatProperties->imageFormatProperties) : result;
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}
}
