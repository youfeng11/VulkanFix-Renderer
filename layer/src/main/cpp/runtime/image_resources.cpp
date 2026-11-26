#include "image_resources.h"
#include "core/layer_module.h"
#include "core/vertex_store_emulator.h"
#include "core/multiview_attachments.h"
#include "core/volume_attachment.h"
#include "core/image_usage.h"
#include "core/image_slice_copy_repair.h"
#include "core/msaa_resolve_image.h"
#include "core/input_pnext_copy.h"
#include "core/imageless_framebuffer_manager.h"
#include "core/vk_pnext.h"

namespace vkfix::runtime {
VkResult ImageResources::create_image(
    const VkImageCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkImage* pImage
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = *context_.native;
    PFN_vkCreateImage real_fn = dt.CreateImage;
    if (!real_fn) {
        real_fn = proc<PFN_vkCreateImage>(device,"vkCreateImage");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    const auto* native_info = pCreateInfo; VkImageCreateInfo singleton_info{};
    if (pCreateInfo && !(context_.shader_routes & vkfix::NativeDeviceGroup)) {
        singleton_info = *pCreateInfo; singleton_info.flags &= ~VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT;
        native_info = &singleton_info;
    }
    VkImageCreateInfo resolve_info{}, resolve_source_info{};
    VkImageCreateInfo maintenance2_info{};
    std::shared_ptr<vkfix::LinearImageAliases> linear_aliases;
    const bool restricted_views = native_info && (native_info->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
        vkfix::has_restricted_image_view_usages(native_info->usage);
    if (native_info && !(context_.shader_routes & vkfix::NativeInputAttachmentAspects) &&
        ((native_info->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) || restricted_views)) {
        maintenance2_info = *native_info;
        const auto physical = context_.physical;
        const auto query = proc<PFN_vkGetPhysicalDeviceFormatProperties>(VK_NULL_HANDLE,"vkGetPhysicalDeviceFormatProperties");
        if (!query) { if (pImage) *pImage = VK_NULL_HANDLE; return VK_ERROR_INITIALIZATION_FAILED; }
        VkFormatProperties properties{}; query(physical,native_info->format,&properties);
        const auto features = native_info->tiling == VK_IMAGE_TILING_LINEAR ? properties.linearTilingFeatures : properties.optimalTilingFeatures;
        const bool base_usage = vkfix::native_image_usage_supported(features,native_info->usage);
        // With one format-feature group, every valid compatible view already
        // supports the whole inherited usage. Keep that native tiling path.
        if (!base_usage || restricted_views) {
            vkfix::LinearImageAliases::Native native{
                query,proc<PFN_vkGetPhysicalDeviceImageFormatProperties>(VK_NULL_HANDLE,"vkGetPhysicalDeviceImageFormatProperties"),
                real_fn,proc<PFN_vkDestroyImage>(device,"vkDestroyImage"),
                proc<PFN_vkGetImageMemoryRequirements>(device,"vkGetImageMemoryRequirements"),
                proc<PFN_vkGetImageSubresourceLayout>(device,"vkGetImageSubresourceLayout"),
                proc<PFN_vkBindImageMemory>(device,"vkBindImageMemory"),dt.GetImageMemoryRequirements2};
            std::unique_ptr<vkfix::LinearImageAliases> owned;
            const auto status = vkfix::LinearImageAliases::create(device,physical,*native_info,native,pAllocator,owned);
            if (status == VK_SUCCESS) {
                try { linear_aliases = std::move(owned); }
                catch (const std::bad_alloc&) { if (pImage) *pImage = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
            } else if (status != VK_ERROR_FORMAT_NOT_SUPPORTED || !base_usage) {
                if (pImage) *pImage = VK_NULL_HANDLE;
                return status;
            }
        }
        maintenance2_info.flags &= ~VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        native_info = &maintenance2_info;
    }
    VkImageCreateInfo volume_info{}; bool volume_attachment = false;
    if (native_info && !(context_.shader_routes & vkfix::NativeMaintenance1)) {
        volume_info = *native_info;
        volume_attachment = vkfix::lower_volume_image(volume_info);
        if (volume_attachment) {
            const auto* external = vku::find_pnext<VkExternalMemoryImageCreateInfo>(volume_info.pNext,VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
            if (external && external->handleTypes) { if (pImage) *pImage = VK_NULL_HANDLE; return VK_ERROR_FORMAT_NOT_SUPPORTED; }
        }
        if (volume_attachment) native_info = &volume_info;
    }
    if (native_info && context_.software_multiview && context_.repair_msaa_resolve) {
        const auto physical = context_.physical;
        const auto query = proc<PFN_vkGetPhysicalDeviceImageFormatProperties>(VK_NULL_HANDLE,"vkGetPhysicalDeviceImageFormatProperties");
        resolve_source_info = *native_info;
        const auto prepared = vkfix::prepare_msaa_resolve_image(physical,query,resolve_source_info,resolve_info);
        if (prepared != VK_SUCCESS) { if (pImage) *pImage = VK_NULL_HANDLE; return prepared; }
        native_info = &resolve_info;
    }
    const auto image_requirements = native_info == &resolve_info &&
        ((resolve_source_info.usage ^ resolve_info.usage) & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) ?
        proc<PFN_vkGetImageMemoryRequirements>(device,"vkGetImageMemoryRequirements") : nullptr;
    VkResult res = linear_aliases ? (*pImage = linear_aliases->image(),VK_SUCCESS) : native_info == &resolve_info ? vkfix::create_msaa_resolve_image(device,resolve_source_info,
        resolve_info,pAllocator,pImage,real_fn,dt.DestroyImage,image_requirements) :
        real_fn(device,native_info,pAllocator,pImage);
    if (res == VK_SUCCESS && pCreateInfo && pImage && *pImage &&
        (!(context_.shader_routes & vkfix::NativeMultiview) || context_.replay_attachments)) {
        try { vkfix::MultiviewAttachments::get().remember_image(device, *pImage, *native_info,volume_attachment,linear_aliases); }
        catch (const std::bad_alloc&) {
            if (!linear_aliases) destroy_image(*pImage, pAllocator);
            *pImage = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    if (res == VK_SUCCESS) VertexStoreEmulator::get().image(device, *pImage, pCreateInfo);
    if (res == VK_SUCCESS && pCreateInfo && pImage && *pImage != VK_NULL_HANDLE) {
        using ImageKind = vkfix::ImageSliceCopyRepair::ImageKind;
        const auto kind = vkfix::ImageSliceCopyRepair::image_kind(*native_info);
        if (kind != ImageKind::Other) {
            const auto physical = kind == ImageKind::Volume ? context_.physical : VK_NULL_HANDLE;
            const auto instance = physical ? context_.instance : VK_NULL_HANDLE;
            vkfix::ImageSliceCopyRepair::get().remember_image(device, *pImage, kind, native_info->arrayLayers,
                                                             instance, physical, context_.instance_proc);
        }
        if (context_.observer && context_.observer->is_enabled()) {
            context_.observer->on_post_create_image(device, pCreateInfo, res, *pImage);
        }
    }
    return res;
}

void ImageResources::destroy_image(
    VkImage image,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    const auto image_info = vkfix::MultiviewAttachments::get().acquire_image(device,image);
    const bool aliased = image_info && image_info->linear_aliases;
    vkfix::MultiviewAttachments::get().forget_image(device, image);
    vkfix::ImageSliceCopyRepair::get().forget_image(device, image);
    VertexStoreEmulator::get().erase_image(device, image);

    if (context_.observer && context_.observer->is_enabled()) {
        context_.observer->on_destroy_image(device, image);
    }
    if (aliased) return; // The registry retired every native alias, including the public root.

    if (!context_.native) return;
    const auto& dt = *context_.native;
    if (dt.DestroyImage) {
        dt.DestroyImage(device, image, pAllocator);
    } else {
        PFN_vkDestroyImage real_fn =
            proc<PFN_vkDestroyImage>(device,"vkDestroyImage");
        if (real_fn) {
            real_fn(device, image, pAllocator);
        }
    }
}

VkResult ImageResources::create_view(
    const VkImageViewCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkImageView* pView
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto& dt = *context_.native;
    PFN_vkCreateImageView real_fn = dt.CreateImageView;
    if (!real_fn) {
        real_fn = proc<PFN_vkCreateImageView>(device,"vkCreateImageView");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    std::shared_ptr<vkfix::VolumeAttachment> placeholder;
    VkImage selected_parent{};
    VkImageViewCreateInfo native_view{};
    try {
    if (pCreateInfo) {
        const auto image = vkfix::MultiviewAttachments::get().acquire_image(device,pCreateInfo->image);
        if (image && image->linear_aliases) {
            const auto* usage = vku::find_pnext<VkImageViewUsageCreateInfo>(pCreateInfo->pNext,VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO);
            const auto status = image->linear_aliases->view_image(pCreateInfo->format,usage ? usage->usage : image->native_usage,selected_parent);
            if (status != VK_SUCCESS) { if (pView) *pView = VK_NULL_HANDLE; return status; }
            native_view = *pCreateInfo; native_view.image = selected_parent;
        }
    }
    if (pCreateInfo && !(context_.shader_routes & vkfix::NativeMaintenance1) &&
        (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D || pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY)) {
        auto image = vkfix::MultiviewAttachments::get().acquire_image(device,pCreateInfo->image);
        if (image && image->emulated_attachment) {
            vkfix::VolumeAttachmentPlan plan;
            auto status = vkfix::VolumeAttachmentPlan::capture(*image,*pCreateInfo,{1,1},1,plan);
            if (status != VK_SUCCESS) { if (pView) *pView = VK_NULL_HANDLE; return status; }
            std::unique_ptr<vkfix::VolumeAttachment> owned;
            status = vkfix::VolumeAttachment::create(device,context_.physical,plan,owned,context_.attachment_requirements);
            if (status != VK_SUCCESS) { if (pView) *pView = VK_NULL_HANDLE; return status; }
            placeholder = std::move(owned);
            native_view = *pCreateInfo; native_view.image = placeholder->image().handle;
            native_view.subresourceRange = {pCreateInfo->subresourceRange.aspectMask,0,1,0,1};
        }
    }
    } catch (const std::bad_alloc&) { if (pView) *pView = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
    const auto* view_info = placeholder || selected_parent ? &native_view : pCreateInfo;
    vkfix::InputPNextCopy view_chain;
    if (view_info && !(context_.shader_routes & vkfix::NativeInputAttachmentAspects) &&
        vku::has_pnext(view_info->pNext,VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO)) {
        const auto status = view_chain.copy(view_info->pNext,vkfix::InputChainKind::ImageViewCreate,false,VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO);
        if (status != VK_SUCCESS) { if (pView) *pView = VK_NULL_HANDLE; return status; }
        native_view = *view_info; native_view.pNext = view_chain.head(); view_info = &native_view;
    }
    VkResult res = real_fn(device, view_info, pAllocator, pView);
    if (res == VK_SUCCESS && pCreateInfo && pView && *pView &&
        (!(context_.shader_routes & vkfix::NativeMultiview) || context_.replay_attachments)) {
        try {
            const auto status = vkfix::MultiviewAttachments::get().remember_view(device, *pView, *pCreateInfo,placeholder,
                (context_.shader_routes & vkfix::NativeInputAttachmentAspects) != 0,selected_parent);
            if (status != VK_SUCCESS) {
                destroy_view(*pView,pAllocator); *pView = VK_NULL_HANDLE; return status;
            }
        }
        catch (const std::bad_alloc&) {
            destroy_view(*pView, pAllocator);
            *pView = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    if (res == VK_SUCCESS) VertexStoreEmulator::get().view(device, *pView, pCreateInfo);
    if (res == VK_SUCCESS && pCreateInfo && pView && *pView != VK_NULL_HANDLE) {
        if (context_.observer && context_.observer->is_enabled()) {
            context_.observer->on_post_create_image_view(device, pCreateInfo, res, *pView);
        }
    }
    return res;
}

void ImageResources::destroy_view(
    VkImageView imageView,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    auto retained_view = vkfix::MultiviewAttachments::get().acquire_view(device,imageView);
    vkfix::MultiviewAttachments::get().forget_view(device, imageView);
    VertexStoreEmulator::get().erase_view(device, imageView);

    if (context_.observer && context_.observer->is_enabled()) {
        context_.observer->on_destroy_image_view(device, imageView);
    }

    // Cached imageless framebuffers reference the view; drop them before the
    // driver destroys it.
    ImagelessFramebufferManager::get().on_destroy_image_view(device, imageView);

    if (!context_.native) return;
    const auto& dt = *context_.native;
    if (dt.DestroyImageView) {
        dt.DestroyImageView(device, imageView, pAllocator);
    } else {
        PFN_vkDestroyImageView real_fn =
            proc<PFN_vkDestroyImageView>(device,"vkDestroyImageView");
        if (real_fn) {
            real_fn(device, imageView, pAllocator);
        }
    }
}

}
