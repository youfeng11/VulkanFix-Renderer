#include "render_pass_resources.h"
#include "core/layer_module.h"
#include "core/multiview_render_pass.h"
#include "core/multiview_attachments.h"
#include "core/volume_attachment.h"
#include "imageless_framebuffer_manager.h"
#include "core/input_pnext_copy.h"
#include "core/singleton_device_group.h"
#include "core/layout_compat.h"
#include "core/vk_pnext.h"
#include "core/vertex_store_emulator.h"
#include <new>
#include <stdexcept>

namespace vkfix::runtime {
namespace {
template<class Info>
bool create_replayed_pass(const RenderPassResourceDevice& context, const Info* info,
                          const VkAllocationCallbacks* allocator, VkRenderPass* pass, VkResult& result) {
    if (!context.max_spirv_version) return false;
    const auto routes = context.shader_routes;
    const bool aspects = (routes & vkfix::NativeInputAttachmentAspects) != 0;
    const bool group = (routes & vkfix::NativeDeviceGroup) != 0;
    auto& passes = vkfix::MultiviewRenderPasses::get();
    const auto create_pass2 = context.native->depth_stencil_resolve ? context.native->CreateRenderPass2 : nullptr;
    const auto fallback = [&](bool include_ordinary, bool vertex_store) {
        return passes.create_fallback(context.device, info, allocator, pass, aspects, result, group,
            include_ordinary, vertex_store, create_pass2, (routes & vkfix::NativeMultiview) != 0);
    };
    if ((context.legacy_layouts || !(routes & vkfix::NativeMultiview)) &&
        fallback(context.legacy_layouts, false))
        return true;
    return info && VertexStoreEmulator::get().enabled(context.device) &&
        fallback(false, true);
}
}

VkResult RenderPassResources::create(
    const VkRenderPassCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkRenderPass* pRenderPass
) {
    const auto device = context_.device;
    const auto routes = context_.shader_routes;
    VkResult replay_result = VK_SUCCESS;
    if (create_replayed_pass(context_, pCreateInfo, pAllocator, pRenderPass, replay_result)) return replay_result;
    const auto& dt = *context_.native;
    PFN_vkCreateRenderPass real_fn = dt.CreateRenderPass;
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCreateRenderPass>(device,"vkCreateRenderPass");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    auto create = [&](const VkRenderPassCreateInfo* info) {
        VkRenderPassCreateInfo aspect_info{};
        vkfix::InputPNextCopy aspect_chain;
        if (info && !(routes & vkfix::NativeInputAttachmentAspects) &&
            vku::has_pnext(info->pNext, VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO)) {
            // An omitted aspect declaration permits all aspects. Dropping this
            // optimization hint preserves every access allowed by the caller.
            const auto status = aspect_chain.copy(info->pNext, vkfix::InputChainKind::RenderPassCreate, false,
                VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO);
            if (status != VK_SUCCESS) { if (pRenderPass) *pRenderPass = VK_NULL_HANDLE; return status; }
            aspect_info = *info; aspect_info.pNext = aspect_chain.head(); info = &aspect_info;
        }
        VkRenderPassCreateInfo lowered{}; std::vector<VkSubpassDependency> dependencies;
        if (info && !(routes & vkfix::NativeDeviceGroup)) {
            try { vkfix::lower_singleton_dependencies(*info,lowered,dependencies); }
            catch (const std::bad_alloc&) { if (pRenderPass) *pRenderPass = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
            info = &lowered;
        }
        VkResult result = real_fn(device, info, pAllocator, pRenderPass);
        if (result != VK_SUCCESS || !pRenderPass || !*pRenderPass) return result;
        try {
            remember(info, *pRenderPass);
            return result;
        } catch (const std::bad_alloc&) { result = VK_ERROR_OUT_OF_HOST_MEMORY; }
        catch (const std::invalid_argument&) { result = VK_ERROR_UNKNOWN; }
        forget(*pRenderPass);
        auto destroy = context_.native->DestroyRenderPass ? context_.native->DestroyRenderPass : context_.proc<PFN_vkDestroyRenderPass>(device,"vkDestroyRenderPass");
        if (destroy) destroy(device, *pRenderPass, pAllocator);
        *pRenderPass = VK_NULL_HANDLE;
        return result;
    };
    if (!pCreateInfo || !LayoutCompat::get().any_emulated()) {
        return create(pCreateInfo);
    }

    std::vector<VkAttachmentDescription> attachments(pCreateInfo->attachmentCount);
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
        attachments[i] = pCreateInfo->pAttachments[i];
        attachments[i].initialLayout = LayoutCompat::sanitize(attachments[i].initialLayout);
        attachments[i].finalLayout = LayoutCompat::sanitize(attachments[i].finalLayout);
    }

    std::vector<std::vector<VkAttachmentReference>> ref_storage(
        static_cast<size_t>(pCreateInfo->subpassCount) * 4);
    std::vector<VkSubpassDescription> subpasses(pCreateInfo->subpassCount);

    auto sanitize_refs = [&](uint32_t subpass, int slot,
                             const VkAttachmentReference* src,
                             uint32_t count) -> const VkAttachmentReference* {
        if (src == nullptr || count == 0) return src;
        auto& storage = ref_storage[static_cast<size_t>(subpass) * 4 + slot];
        storage.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            storage[i] = src[i];
            storage[i].layout = LayoutCompat::sanitize(storage[i].layout);
        }
        return storage.data();
    };

    for (uint32_t s = 0; s < pCreateInfo->subpassCount; ++s) {
        const VkSubpassDescription& in = pCreateInfo->pSubpasses[s];
        VkSubpassDescription& out = subpasses[s];
        out = in;
        out.pInputAttachments = sanitize_refs(s, 0, in.pInputAttachments, in.inputAttachmentCount);
        out.pColorAttachments = sanitize_refs(s, 1, in.pColorAttachments, in.colorAttachmentCount);
        out.pResolveAttachments = sanitize_refs(s, 2, in.pResolveAttachments, in.colorAttachmentCount);
        if (in.pDepthStencilAttachment != nullptr) {
            auto& storage = ref_storage[static_cast<size_t>(s) * 4 + 3];
            storage.resize(1);
            storage[0] = *in.pDepthStencilAttachment;
            storage[0].layout = LayoutCompat::sanitize(storage[0].layout);
            out.pDepthStencilAttachment = storage.data();
        }
    }

    VkRenderPassCreateInfo modified = *pCreateInfo;
    modified.pAttachments = attachments.empty() ? nullptr : attachments.data();
    modified.pSubpasses = subpasses.empty() ? nullptr : subpasses.data();
    return create(&modified);
}

void RenderPassResources::destroy( VkRenderPass renderPass, const VkAllocationCallbacks* pAllocator) {
    const auto device = context_.device;
    forget(renderPass);
    auto real = context_.native->DestroyRenderPass ? context_.native->DestroyRenderPass : context_.proc<PFN_vkDestroyRenderPass>(device,"vkDestroyRenderPass");
    if (real) real(device, renderPass, pAllocator);
}

VkResult RenderPassResources::create_framebuffer(
    const VkFramebufferCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkFramebuffer* pFramebuffer
) {
    const auto device = context_.device;
    const bool vertex_stores = VertexStoreEmulator::get().enabled(device);
    const auto pass = pCreateInfo && !context_.legacy_layouts && vertex_stores ?
        vkfix::MultiviewRenderPasses::get().acquire(device, pCreateInfo->renderPass) : nullptr;
    const bool replay = context_.legacy_layouts || (pass && pass->emulated());
    const bool imageless = pCreateInfo && (pCreateInfo->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT);
    bool may_bind_persistent_depth = false;
    if (imageless && vertex_stores && context_.native->depth_stencil_resolve) {
        const auto* attachments = vku::find_pnext<VkFramebufferAttachmentsCreateInfo>(
            pCreateInfo->pNext, VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO);
        constexpr VkImageUsageFlags transient_depth =
            VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        if (attachments && attachments->pAttachmentImageInfos) {
            for (uint32_t i = 0; i < attachments->attachmentImageInfoCount; ++i)
                may_bind_persistent_depth |= (attachments->pAttachmentImageInfos[i].usage & transient_depth) == transient_depth;
        }
    }
    // Imageless usage must match the actual image usage at begin. Resolve to
    // concrete views here when an image can gain internal transfer usage.
    const bool synthetic = !replay && imageless && pFramebuffer &&
        (may_bind_persistent_depth || ImagelessFramebufferManager::get().is_emulated(device));
    auto create = context_.native->CreateFramebuffer ? context_.native->CreateFramebuffer : context_.proc<PFN_vkCreateFramebuffer>(device,"vkCreateFramebuffer");
    if (!synthetic && !create) return VK_ERROR_INITIALIZATION_FAILED;
    vkfix::backend::FramebufferDispatch deferred;
    if (synthetic) {
        deferred = {device, create, context_.native->DestroyFramebuffer ? context_.native->DestroyFramebuffer :
            context_.proc<PFN_vkDestroyFramebuffer>(device,"vkDestroyFramebuffer")};
    }
    std::vector<VkImageView> native_views;
    VkFramebufferCreateInfo native_info{};
    const auto* args = pCreateInfo;
    if (!replay && !synthetic && vertex_stores && pCreateInfo) {
        const auto status = vkfix::MultiviewAttachments::get().lower_single_layer_depth_views(device, *pCreateInfo, native_views);
        if (status != VK_SUCCESS) { if (pFramebuffer) *pFramebuffer = VK_NULL_HANDLE; return status; }
        if (!native_views.empty()) {
            native_info = *pCreateInfo;
            native_info.pAttachments = native_views.data();
            args = &native_info;
        }
    }
    const auto status = replay ? vkfix::create_replay_framebuffer(device,pCreateInfo,pAllocator,pFramebuffer) :
        synthetic ? ImagelessFramebufferManager::get().create(deferred, pCreateInfo, pFramebuffer) :
        create(device, args, pAllocator, pFramebuffer);
    if (status == VK_SUCCESS && pCreateInfo && pFramebuffer && *pFramebuffer) {
        try {
            if (!(context_.shader_routes & vkfix::NativeMultiview) || replay || vertex_stores)
                vkfix::MultiviewAttachments::get().remember_framebuffer(device, *pFramebuffer, *pCreateInfo);
            VertexStoreEmulator::get().framebuffer(device, *pFramebuffer, pCreateInfo);
        }
        catch (const std::bad_alloc&) {
            vkfix::MultiviewAttachments::get().forget_framebuffer(device, *pFramebuffer);
            if (synthetic) ImagelessFramebufferManager::get().destroy(device, *pFramebuffer);
            else {
                auto destroy = context_.native->DestroyFramebuffer ? context_.native->DestroyFramebuffer : context_.proc<PFN_vkDestroyFramebuffer>(device,"vkDestroyFramebuffer");
                if (destroy) destroy(device, *pFramebuffer, pAllocator);
            }
            *pFramebuffer = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    return status;
}

void RenderPassResources::destroy_framebuffer(
    VkFramebuffer framebuffer,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    vkfix::MultiviewAttachments::get().forget_framebuffer(device, framebuffer);
    VertexStoreEmulator::get().framebuffer(device, framebuffer, nullptr);
    if (ImagelessFramebufferManager::get().destroy(device, framebuffer)) {
        return;
    }

    auto s_real_fn = context_.native->DestroyFramebuffer ? context_.native->DestroyFramebuffer : context_.proc<PFN_vkDestroyFramebuffer>(device,"vkDestroyFramebuffer");
    if (s_real_fn) {
        s_real_fn(device, framebuffer, pAllocator);
    }
}

void RenderPassResources::remember(const VkRenderPassCreateInfo* info,
                                   VkRenderPass pass) {
    const auto device = context_.device;
    vkfix::MultiviewRenderPasses::get().remember(device, pass, info,
        VertexStoreEmulator::get().enabled(device));
    if (context_.rendering_module) context_.rendering_module->track_render_pass(device, info, pass);
}

void RenderPassResources::forget(VkRenderPass pass) {
    const auto device = context_.device;
    vkfix::MultiviewRenderPasses::get().forget(device, pass);
    if (context_.rendering_module) context_.rendering_module->forget_render_pass(device, pass);
}

VkResult RenderPassResources::create2(
    const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkRenderPass* pRenderPass
) {
    const auto device = context_.device;
    const auto routes = context_.shader_routes;
    VkResult replay_result = VK_SUCCESS;
    if (create_replayed_pass(context_, pCreateInfo, pAllocator, pRenderPass, replay_result)) return replay_result;
    VkRenderPassCreateInfo2 native_info{}; std::vector<VkSubpassDependency2> native_dependencies;
    if (pCreateInfo && !(routes & vkfix::NativeDeviceGroup)) {
        try { vkfix::lower_singleton_dependencies(*pCreateInfo,native_info,native_dependencies); }
        catch (const std::bad_alloc&) { if (pRenderPass) *pRenderPass = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
        pCreateInfo = &native_info;
    }
    auto tracked = [&](VkResult result) {
        if (result != VK_SUCCESS || !pRenderPass || !*pRenderPass) return result;
        try {
            vkfix::MultiviewRenderPasses::get().remember(device, *pRenderPass, pCreateInfo,
                VertexStoreEmulator::get().enabled(device));
            if (context_.rendering_module) context_.rendering_module->track_render_pass2(device, pCreateInfo, *pRenderPass);
            return result;
        } catch (const std::bad_alloc&) { result = VK_ERROR_OUT_OF_HOST_MEMORY; }
        catch (const std::invalid_argument&) { result = VK_ERROR_UNKNOWN; }
        // A bookkeeping allocation can fail after the native object exists.
        // Roll back both trackers and use the caller's allocator for that object.
        forget(*pRenderPass);
        auto destroy = context_.native->DestroyRenderPass ? context_.native->DestroyRenderPass : context_.proc<PFN_vkDestroyRenderPass>(device,"vkDestroyRenderPass");
        if (destroy) destroy(device, *pRenderPass, pAllocator);
        *pRenderPass = VK_NULL_HANDLE;
        return result;
    };
    VkResult res = VK_SUCCESS;
    if (context_.renderpass2_module && context_.renderpass2_module->is_enabled()) {
        if (context_.renderpass2_module->on_create_render_pass2(device, pCreateInfo, pAllocator, pRenderPass, res)) {
            return tracked(res);
        }
    }
    const auto& dt = *context_.native;
    if (dt.CreateRenderPass2) {
        return tracked(dt.CreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass));
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

void RenderPassResources::granularity(VkRenderPass pass, VkExtent2D* extent) {
    const auto native = context_.native->GetRenderAreaGranularity ? context_.native->GetRenderAreaGranularity :
        context_.proc<PFN_vkGetRenderAreaGranularity>(context_.device,"vkGetRenderAreaGranularity");
    if (native) native(context_.device,pass,extent);
}
}
