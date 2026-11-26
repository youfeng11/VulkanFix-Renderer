#include "core/multiview_attachments.h"
#include "core/driver_loader.h"
#include <cstdio>
#include <map>
#include <set>
#include <cstring>

using namespace vkfix;
namespace {
template<class T> T handle(uint64_t n) { return (T)(uintptr_t)n; }
unsigned failures = 0, next_handle = 0x10000, conversion_creates = 0;
bool fail_framebuffer = false;
bool native_device_group = false;
std::vector<VkDependencyFlags> last_dependency_flags;
struct View { VkDevice device; VkImageViewCreateInfo info; VkImageUsageFlags usage; };
struct Frame { VkDevice device; VkRenderPass pass; uint32_t width, height, layers; std::vector<VkImageView> views; };
std::map<VkImageView, View> views;
std::map<VkFramebuffer, Frame> frames;
std::set<VkRenderPass> passes;
std::set<VkSamplerYcbcrConversion> conversions;
VkSamplerYcbcrModelConversion last_model{};
void check(bool okay, const char* text) { std::printf("%s: %s\n", okay ? "PASS" : "FAIL", text); failures += !okay; }
VKAPI_ATTR VkResult VKAPI_CALL create_pass(VkDevice, const VkRenderPassCreateInfo* ci,
    const VkAllocationCallbacks* allocator, VkRenderPass* out) {
    if (allocator) return VK_ERROR_UNKNOWN;
    for (auto p = static_cast<const VkBaseInStructure*>(ci->pNext); p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO) return VK_ERROR_FEATURE_NOT_PRESENT;
    last_dependency_flags.clear();
    for (uint32_t i = 0; i < ci->dependencyCount; ++i) {
        auto flags = ci->pDependencies[i].dependencyFlags;
        if ((flags & VK_DEPENDENCY_VIEW_LOCAL_BIT) || (!native_device_group && (flags & VK_DEPENDENCY_DEVICE_GROUP_BIT)))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        last_dependency_flags.push_back(flags);
    }
    *out = handle<VkRenderPass>(++next_handle); passes.insert(*out); return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_pass(VkDevice, VkRenderPass pass, const VkAllocationCallbacks*) { passes.erase(pass); }
VKAPI_ATTR VkResult VKAPI_CALL create_view(VkDevice device, const VkImageViewCreateInfo* ci,
    const VkAllocationCallbacks* allocator, VkImageView* out) {
    if (allocator) return VK_ERROR_UNKNOWN;
    VkImageUsageFlags usage = 0;
    for (auto p = static_cast<const VkBaseInStructure*>(ci->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO)
            usage = reinterpret_cast<const VkImageViewUsageCreateInfo*>(p)->usage;
        if (p->sType == VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO &&
            !conversions.count(reinterpret_cast<const VkSamplerYcbcrConversionInfo*>(p)->conversion)) return VK_ERROR_UNKNOWN;
    }
    *out = handle<VkImageView>(++next_handle);
    views[*out] = {device, *ci, usage}; views[*out].info.pNext = nullptr; return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_view(VkDevice, VkImageView view, const VkAllocationCallbacks*) {
    for (const auto& fb : frames) for (auto attached : fb.second.views)
        if (attached == view) { check(false, "destroy framebuffer before its slice view"); }
    check(views.erase(view) == 1, "destroy each native slice once");
}
VKAPI_ATTR VkResult VKAPI_CALL create_frame(VkDevice device, const VkFramebufferCreateInfo* ci,
    const VkAllocationCallbacks* allocator, VkFramebuffer* out) {
    if (allocator || !passes.count(ci->renderPass)) return VK_ERROR_UNKNOWN;
    if (fail_framebuffer) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    *out = handle<VkFramebuffer>(++next_handle);
    Frame record{device, ci->renderPass, ci->width, ci->height, ci->layers, {}};
    for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
        if (!views.count(ci->pAttachments[i])) return VK_ERROR_UNKNOWN;
        record.views.push_back(ci->pAttachments[i]);
    }
    frames[*out] = std::move(record); return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_frame(VkDevice, VkFramebuffer fb, const VkAllocationCallbacks*) {
    check(frames.erase(fb) == 1, "destroy each internal framebuffer once");
}
VKAPI_ATTR VkResult VKAPI_CALL create_conversion(VkDevice, const VkSamplerYcbcrConversionCreateInfo* ci,
    const VkAllocationCallbacks* allocator, VkSamplerYcbcrConversion* out) {
    if (allocator || ci->pNext) return VK_ERROR_UNKNOWN;
    last_model = ci->ycbcrModel; ++conversion_creates;
    *out = handle<VkSamplerYcbcrConversion>(++next_handle); conversions.insert(*out); return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_conversion(VkDevice, VkSamplerYcbcrConversion conversion, const VkAllocationCallbacks*) {
    conversions.erase(conversion);
}
}
extern "C" VkInstance get_last_instance() { return handle<VkInstance>(1); }
extern "C" void* get_real_proc(VkInstance, VkDevice, const char* name) {
#define PROC(n, f) if (!std::strcmp(name, n)) return reinterpret_cast<void*>(f)
    PROC("vkCreateRenderPass", create_pass); PROC("vkDestroyRenderPass", destroy_pass);
    PROC("vkCreateImageView", create_view); PROC("vkDestroyImageView", destroy_view);
    PROC("vkCreateFramebuffer", create_frame); PROC("vkDestroyFramebuffer", destroy_frame);
    PROC("vkCreateSamplerYcbcrConversion", create_conversion); PROC("vkDestroySamplerYcbcrConversion", destroy_conversion);
#undef PROC
    return nullptr;
}
int main() {
    auto& registry = MultiviewAttachments::get();
    const auto device = handle<VkDevice>(0x100), other = handle<VkDevice>(0x200);
    const auto image = handle<VkImage>(0x100000010ull);
    const auto unused = handle<VkImageView>(0x100000020ull), used = handle<VkImageView>(0x200000020ull);
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D; ici.arrayLayers = 10; ici.mipLevels = 3; ici.extent = {64, 32, 1};
    registry.remember_image(device, image, ici);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = image; vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY; vci.format = VK_FORMAT_R8G8B8A8_UNORM;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 2, VK_REMAINING_MIP_LEVELS, 2, VK_REMAINING_ARRAY_LAYERS};
    registry.remember_view(device, unused, vci); registry.remember_view(device, used, vci);
    auto original_used = registry.acquire_view(device, used);
    VkImageView slice{};
    check(original_used->slice(4, 0, slice) == VK_SUCCESS &&
        views.at(slice).info.subresourceRange.baseArrayLayer == 6 &&
        views.at(slice).info.subresourceRange.layerCount == 1 &&
        views.at(slice).info.subresourceRange.levelCount == 1, "resolve remaining ranges and add sparse view index to base layer");
    const auto original_slice = slice;
    std::vector<VkImageMemoryBarrier> transitions;
    check(original_used->layout_barriers((1u << 0) | (1u << 2) | (1u << 3), true,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions) == VK_SUCCESS && transitions.size() == 2 &&
        transitions[0].image == image && transitions[0].subresourceRange.baseMipLevel == 2 &&
        transitions[0].subresourceRange.baseArrayLayer == 2 && transitions[0].subresourceRange.layerCount == 1 &&
        transitions[1].subresourceRange.baseArrayLayer == 4 && transitions[1].subresourceRange.layerCount == 2 &&
        transitions[0].oldLayout == VK_IMAGE_LAYOUT_GENERAL && transitions[0].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        transitions[0].srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED,
        "unused sparse view transitions preserve the base mip/layer and group only consecutive active views");
    transitions.clear();
    original_used->layout_barriers((1u << 2) | (1u << 3), false, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions);
    original_used->layout_barriers((1u << 3) | (1u << 4), false, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions);
    original_used->layout_barriers((1u << 0) | (1u << 1), false, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions);
    check(transitions.size() == 1 && transitions[0].subresourceRange.baseArrayLayer == 2 && transitions[0].subresourceRange.layerCount == 5,
        "overlapping and adjacent alias ranges are joined into exactly one transition");
    original_used->layout_barriers(1u << 7, false, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions);
    original_used->layout_barriers(1u << 2, false, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions);
    check(transitions.size() == 3 && transitions[1].subresourceRange.baseArrayLayer == 9 &&
        transitions[2].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED,
        "transition merging preserves inactive layer holes and separate UNDEFINED discard semantics");
    check(original_used->slice(4, 0, slice) == VK_SUCCESS && slice == original_slice, "cache same native slice");
    check(original_used->slice(8, 0, slice) == VK_ERROR_FEATURE_NOT_PRESENT, "reject out-of-range layer");

    VkAttachmentDescription descriptions[2]{};
    for (auto& a : descriptions) { a.format = vci.format; a.samples = VK_SAMPLE_COUNT_1_BIT; a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; a.storeOp = VK_ATTACHMENT_STORE_OP_STORE; a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL; }
    VkAttachmentReference color{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{}; subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; subpass.colorAttachmentCount = 1; subpass.pColorAttachments = &color;
    uint32_t mask = (1u << 2) | (1u << 4);
    VkRenderPassMultiviewCreateInfo mv{VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO}; mv.subpassCount = 1; mv.pViewMasks = &mask;
    VkRenderPassCreateInfo pci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO}; pci.pNext = &mv; pci.attachmentCount = 2; pci.pAttachments = descriptions; pci.subpassCount = 1; pci.pSubpasses = &subpass;
    VkRenderPass public_pass{}, compatible{}; VkResult status{};
    auto& render_passes = MultiviewRenderPasses::get();
    VkSubpassDependency dependency{0,0,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
        VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT | VK_DEPENDENCY_DEVICE_GROUP_BIT};
    auto group_ci = pci; group_ci.dependencyCount = 1; group_ci.pDependencies = &dependency;
    VkAttachmentDescription2 group_attachments[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        auto& a = group_attachments[i]; a.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        a.format = descriptions[i].format; a.samples = descriptions[i].samples;
        a.loadOp = descriptions[i].loadOp; a.storeOp = descriptions[i].storeOp;
        a.initialLayout = descriptions[i].initialLayout; a.finalLayout = descriptions[i].finalLayout;
    }
    VkAttachmentReference2 group_color{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2}; group_color.attachment = color.attachment; group_color.layout = color.layout;
    VkSubpassDescription2 group_subpass{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2}; group_subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    group_subpass.viewMask = mask; group_subpass.colorAttachmentCount = 1; group_subpass.pColorAttachments = &group_color;
    VkSubpassDependency2 group_dependency{VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2};
    group_dependency.srcStageMask = dependency.srcStageMask; group_dependency.dstStageMask = dependency.dstStageMask;
    group_dependency.srcAccessMask = dependency.srcAccessMask; group_dependency.dstAccessMask = dependency.dstAccessMask;
    group_dependency.dependencyFlags = dependency.dependencyFlags;
    VkRenderPassCreateInfo2 group_ci2{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2}; group_ci2.attachmentCount = 2; group_ci2.pAttachments = group_attachments;
    group_ci2.subpassCount = group_ci2.dependencyCount = 1; group_ci2.pSubpasses = &group_subpass; group_ci2.pDependencies = &group_dependency;
    for (bool version2 : {false,true}) for (bool group : {false,true}) {
        native_device_group = group;
        const std::vector<VkDependencyFlags> expected{VK_DEPENDENCY_BY_REGION_BIT | (group ? VK_DEPENDENCY_DEVICE_GROUP_BIT : 0u)};
        VkRenderPass routed{};
        const bool handled = version2 ? render_passes.create_fallback(device,&group_ci2,nullptr,&routed,true,status,group) :
            render_passes.create_fallback(device,&group_ci,nullptr,&routed,true,status,group);
        check(handled && status == VK_SUCCESS && last_dependency_flags == expected,
            "legacy/RP2 representative respects the enabled device-group route and preserves BY_REGION");
        auto resource = render_passes.acquire(device,routed); VkRenderPass private_pass{};
        check(resource && resource->native_pass(0,2,true,true,true,private_pass) == VK_SUCCESS && last_dependency_flags == expected,
            "lazy native view pass applies the same device-group dependency normalization");
        check(resource && resource->plan()->dependencies[0].info.dependencyFlags == dependency.dependencyFlags,
            "native dependency normalization leaves the immutable logical plan unchanged");
        render_passes.forget(device,routed); resource.reset(); destroy_pass(device,routed,nullptr);
    }
    native_device_group = false;
    check(render_passes.create_fallback(device, &pci, nullptr, &public_pass, true, status) && status == VK_SUCCESS, "capture multiview pass");
    check(render_passes.create_fallback(device, &pci, nullptr, &compatible, true, status) && status == VK_SUCCESS, "capture compatible active pass");
    VkImageView attachments[] = {unused, used};
    VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO}; fci.renderPass = public_pass;
    fci.width = 16; fci.height = 8; fci.layers = 1; fci.attachmentCount = 2; fci.pAttachments = attachments;
    const auto public_fb = handle<VkFramebuffer>(0x500);
    registry.remember_framebuffer(device, public_fb, fci);
    auto retained_fb = registry.acquire_framebuffer(device, public_fb);
    fci.width = 99; attachments[1] = unused;
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO}; begin.renderPass = compatible; begin.framebuffer = public_fb;
    VkFramebuffer native{};
    check(registry.native_framebuffer(device, begin, 0, 4, true, true, true, native) == VK_SUCCESS &&
        frames.at(native).width == 16 && frames.at(native).height == 8 && frames.at(native).layers == 1 &&
        frames.at(native).views == std::vector<VkImageView>{original_slice}, "own framebuffer CI and compact original attachment indices");
    auto cached = native;
    check(registry.native_framebuffer(device, begin, 0, 4, true, true, true, native) == VK_SUCCESS && native == cached, "reuse same framebuffer chunk");
    registry.forget_view(device, unused);
    check(frames.count(cached) == 1, "destroying unused view keeps live chunk framebuffer");
    begin.renderPass = public_pass;
    check(registry.native_framebuffer(device, begin, 0, 4, true, true, true, native) == VK_SUCCESS && native != cached &&
        frames.at(native).pass != frames.at(cached).pass, "use active compatible pass identity in native cache");
    registry.forget_view(device, used);
    check(frames.empty() && views.empty(), "invalidate dependent framebuffers before native slices");
    registry.remember_view(device, used, vci);
    check(registry.acquire_view(device, used) != original_used, "reused handle gets a new resource identity");
    check(registry.native_framebuffer(device, begin, 0, 4, true, true, true, native) == VK_ERROR_FEATURE_NOT_PRESENT,
        "old framebuffer snapshot cannot attach replacement view with same handle");

    const auto imaginary = handle<VkFramebuffer>(0x600);
    fci.width = 16; fci.flags = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT; fci.pAttachments = nullptr;
    registry.remember_framebuffer(device, imaginary, fci);
    VkImageView bound[] = {used, used};
    VkRenderPassAttachmentBeginInfo attachment_begin{VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO}; attachment_begin.attachmentCount = 2; attachment_begin.pAttachments = bound;
    begin.framebuffer = imaginary; begin.pNext = &attachment_begin;
    fail_framebuffer = true;
    check(registry.native_framebuffer(device, begin, 0, 2, true, true, true, native) == VK_ERROR_OUT_OF_DEVICE_MEMORY && !native,
        "propagate framebuffer creation failure without caching handle");
    fail_framebuffer = false;
    check(registry.native_framebuffer(device, begin, 0, 2, true, true, true, native) == VK_SUCCESS, "retry and resolve imageless attachment views at begin");
    registry.forget_framebuffer(device, imaginary);
    check(frames.empty(), "release imageless internal framebuffers on public destruction");

    registry.remember_image(other, image, ici); registry.remember_view(other, used, vci);
    auto other_used = registry.acquire_view(other, used);
    check(other_used != registry.acquire_view(device, used) && other_used->slice(2, 0, slice) == VK_SUCCESS &&
        views.at(slice).device == other, "qualify identical full-width image/view handles by device");

    const auto ds = handle<VkImageView>(0x710);
    vci.format = VK_FORMAT_D24_UNORM_S8_UINT; vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    registry.remember_view(device, ds, vci);
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    const auto depth_only = handle<VkImageView>(0x711); registry.remember_view(device, depth_only, vci);
    transitions.clear();
    check(registry.acquire_view(device, depth_only)->layout_barriers(1, false, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, transitions) == VK_SUCCESS && transitions.size() == 1 &&
        transitions[0].subresourceRange.aspectMask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) &&
        (transitions[0].srcAccessMask & VK_ACCESS_MEMORY_WRITE_BIT),
        "Core depth/stencil discard transitions cover both aspects and synchronize earlier writes, including depth-only views");
    check(registry.acquire_view(device, ds)->slice(2, VK_IMAGE_ASPECT_STENCIL_BIT, slice) == VK_SUCCESS &&
        views.at(slice).info.subresourceRange.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT, "select stencil-only input attachment slice");

    const auto converted = handle<VkImageView>(0x720); const auto conversion = handle<VkSamplerYcbcrConversion>(0x730);
    VkSamplerYcbcrConversionCreateInfo cci{VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO}; cci.ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
    registry.remember_conversion(device, conversion, cci);
    VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO}; usage.usage = VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    VkSamplerYcbcrConversionInfo converted_info{VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO}; converted_info.conversion = conversion; converted_info.pNext = &usage;
    vci.pNext = &converted_info; vci.format = VK_FORMAT_R8G8B8A8_UNORM; vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    registry.remember_view(device, converted, vci);
    registry.forget_conversion(device, conversion); cci.ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY; usage.usage = 0;
    check(registry.acquire_view(device, converted)->slice(2, 0, slice) == VK_SUCCESS && conversion_creates == 1 &&
        last_model == VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709 && conversions.empty() &&
        views.at(slice).usage == VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, "own usage and conversion parameters beyond original conversion lifetime");
    const auto legacy_usage_view = handle<VkImageView>(0x740);
    usage.usage = VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    auto legacy_usage_info = vci; legacy_usage_info.pNext = &usage;
    registry.remember_view(device,legacy_usage_view,legacy_usage_info,{},false);
    check(registry.acquire_view(device,legacy_usage_view)->slice(2,0,slice) == VK_SUCCESS &&
        !views.at(slice).usage && views.at(slice).info.subresourceRange.baseArrayLayer == legacy_usage_info.subresourceRange.baseArrayLayer + 2,
        "legacy slice views keep their subresource selection without reintroducing an unenabled maintenance2 usage node");

    const auto swapchain = handle<VkSwapchainKHR>(0x800);
    const auto swap_image = handle<VkImage>(0x810);
    const auto swap_view = handle<VkImageView>(0x820);
    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR}; sci.imageArrayLayers = 6;
    registry.remember_swapchain(device, swapchain, sci); registry.remember_swapchain_images(device, swapchain, 1, &swap_image);
    vci.pNext = nullptr; vci.image = swap_image; vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 1, VK_REMAINING_ARRAY_LAYERS};
    registry.remember_view(device, swap_view, vci);
    auto swap_record = registry.acquire_view(device, swap_view);
    const auto image_identity = swap_record->image();
    registry.remember_swapchain_images(device, swapchain, 1, &swap_image);
    check(swap_record->slice(4, 0, slice) == VK_SUCCESS && image_identity == swap_record->image() &&
        views.at(slice).info.subresourceRange.baseArrayLayer == 5, "track swapchain array layers and preserve identity across image enumeration");
    registry.forget_swapchain(device, swapchain);
    check(swap_record->slice(0, 0, slice) == VK_ERROR_FEATURE_NOT_PRESENT, "retire swapchain slices before native swapchain destruction");

    const auto volume = handle<VkImage>(0x900);
    const auto volume_view = handle<VkImageView>(0x910);
    ici.imageType = VK_IMAGE_TYPE_3D; ici.extent.depth = 16; ici.mipLevels = 4; ici.arrayLayers = 1;
    registry.remember_image(device, volume, ici);
    vci.image = volume; vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 2, 1, 1, VK_REMAINING_ARRAY_LAYERS};
    registry.remember_view(device, volume_view, vci);
    transitions.clear();
    check(registry.acquire_view(device, volume_view)->layout_barriers((1u << 0) | (1u << 2), false,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions) == VK_SUCCESS && transitions.size() == 1 &&
        transitions[0].subresourceRange.baseMipLevel == 2 && transitions[0].subresourceRange.levelCount == 1 &&
        transitions[0].subresourceRange.baseArrayLayer == 0 && transitions[0].subresourceRange.layerCount == 1,
        "wholly unused 3D attachments transition the entire mip once rather than depth slices");
    transitions.clear();
    check(registry.acquire_view(device, volume_view)->layout_barriers(1, true,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transitions) == VK_SUCCESS && transitions.empty(),
        "referenced 3D attachments do not repeat their whole-mip transition for unused views");
    check(registry.acquire_view(device, volume_view)->slice(2, 0, slice) == VK_SUCCESS &&
        views.at(slice).info.subresourceRange.baseArrayLayer == 3 &&
        registry.acquire_view(device, volume_view)->slice(3, 0, slice) == VK_ERROR_FEATURE_NOT_PRESENT,
        "2D view of a 3D image uses selected mip depth for remaining layers");
    registry.forget_image(device, volume);
    check(registry.acquire_view(device, volume_view)->slice(0, 0, slice) == VK_ERROR_FEATURE_NOT_PRESENT,
        "image destruction retires retained view slices");

    const auto extended_view = handle<VkImageView>(0x920);
    VkImageViewASTCDecodeModeEXT decode{VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT};
    vci.image = image; vci.pNext = &decode;
    registry.remember_view(device, extended_view, vci);
    check(registry.acquire_view(device, extended_view)->slice(0, 0, slice) == VK_ERROR_FEATURE_NOT_PRESENT,
        "refuse unsupported extension semantics rather than dropping pNext");

    const auto empty_fb = handle<VkFramebuffer>(0x930);
    VkRenderPass empty_pass{};
    pci.attachmentCount = 0; pci.pAttachments = nullptr; subpass.colorAttachmentCount = 0; subpass.pColorAttachments = nullptr;
    check(render_passes.create_fallback(device, &pci, nullptr, &empty_pass, true, status) && status == VK_SUCCESS,
        "capture attachmentless multiview pass");
    fci.renderPass = empty_pass; fci.attachmentCount = 0; fci.pAttachments = nullptr;
    registry.remember_framebuffer(device, empty_fb, fci);
    begin.renderPass = empty_pass; begin.framebuffer = empty_fb; begin.pNext = nullptr;
    check(registry.native_framebuffer(device, begin, 0, 2, true, true, true, native) == VK_SUCCESS &&
        frames.at(native).views.empty(), "attachmentless imageless pass needs no attachment-begin structure");

    {
        auto ordinary_ci = group_ci; ordinary_ci.pNext = nullptr;
        ordinary_ci.dependencyCount = 0; ordinary_ci.pDependencies = nullptr;
        auto ordinary_subpass = subpass; ordinary_subpass.colorAttachmentCount = 1; ordinary_subpass.pColorAttachments = &color;
        ordinary_ci.pSubpasses = &ordinary_subpass;
        check(!MultiviewPassPlan::capture(&ordinary_ci), "ordinary passes keep their native fast path unless explicitly captured");
        const auto ordinary_plan = MultiviewPassPlan::capture(&ordinary_ci,true);
        check(ordinary_plan && !ordinary_plan->multiview && ordinary_plan->subpasses[0].view_mask == 0 &&
            ordinary_plan->replay_mask(0) == 1 && ordinary_plan->lifetimes[1].first[0] == 0,
            "ordinary layered pass has one replay group without fabricating a logical multiview mask");
        const auto linear_chunk = ordinary_plan->chunk(0,0,true,true,{}, {}, {1});
        check(linear_chunk.attachments.size() == 1 && linear_chunk.attachments[0].initialLayout == VK_IMAGE_LAYOUT_GENERAL &&
            linear_chunk.attachments[0].finalLayout == VK_IMAGE_LAYOUT_GENERAL && linear_chunk.colors[0].layout == VK_IMAGE_LAYOUT_GENERAL,
            "linear alias attachments stay GENERAL both at pass boundaries and in subpass references");
        auto scope = ordinary_plan->initial_alias_scope(1,0);
        check(scope.stages == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT && !scope.access,
            "an implicit initial dependency contributes TOP_OF_PIPE with no invented source writes");
        VkSubpassDependency incoming{VK_SUBPASS_EXTERNAL,0,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0};
        auto scoped_ci = ordinary_ci; scoped_ci.dependencyCount = 1; scoped_ci.pDependencies = &incoming;
        auto scoped_plan = MultiviewPassPlan::capture(&scoped_ci,true);
        scope = scoped_plan->initial_alias_scope(1,0);
        check(scope.stages == VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT && scope.access == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            "explicit initial availability preserves COLOR_OUTPUT instead of waiting for unrelated transfer/compute stages");
        incoming.srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        scope = MultiviewPassPlan::capture(&scoped_ci,true)->initial_alias_scope(1,0);
        check(scope.stages == VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT && incoming.srcStageMask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            "subpass ALL_COMMANDS means ALL_GRAPHICS and does not mutate the caller's dependency");
        incoming.srcSubpass = 0;
        incoming.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT; incoming.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        scope = MultiviewPassPlan::capture(&scoped_ci,true)->initial_alias_scope(1,0);
        check(scope.stages == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT && !scope.access,
            "a self dependency authorizes in-pass barriers without inventing an initial execution dependency");
        VkAttachmentReference alias_refs[] = {{0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},{1,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
        VkSubpassDescription alias_subpasses[2]{}; VkAttachmentDescription alias_descriptions[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            alias_subpasses[i].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            alias_subpasses[i].colorAttachmentCount = 1; alias_subpasses[i].pColorAttachments = &alias_refs[i];
            alias_descriptions[i].format = VK_FORMAT_R8G8B8A8_UNORM; alias_descriptions[i].samples = VK_SAMPLE_COUNT_1_BIT;
            alias_descriptions[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; alias_descriptions[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            alias_descriptions[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; alias_descriptions[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkSubpassDependency alias_deps[] = {
            {VK_SUBPASS_EXTERNAL,0,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0},
            {VK_SUBPASS_EXTERNAL,1,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0},
            {0,1,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0}};
        auto alias_ci = ordinary_ci; alias_ci.pAttachments = alias_descriptions; alias_ci.subpassCount = 2; alias_ci.pSubpasses = alias_subpasses;
        alias_ci.dependencyCount = 3; alias_ci.pDependencies = alias_deps;
        auto alias_plan = MultiviewPassPlan::capture(&alias_ci,true);
        check(alias_plan->initial_alias_scope(0,0).stages == VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            "unrelated attachments do not add another subpass's external compute availability to initial transitions");
        alias_descriptions[0].flags = alias_descriptions[1].flags = VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT;
        alias_plan = MultiviewPassPlan::capture(&alias_ci,true);
        scope = alias_plan->initial_alias_scope(0,0);
        check(scope.stages == (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) &&
            scope.access == (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT),
            "MAY_ALIAS initial transitions wait for external availability of other aliased attachment uses too");
        scope = alias_plan->initial_alias_scope(1,1);
        check(scope.stages == (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT),
            "incoming internal dependencies retain earlier subpass availability when another alias first becomes used");
        VkRenderPass ordinary_pass{};
        check(render_passes.create_fallback(device,&ordinary_ci,nullptr,&ordinary_pass,true,status,false,true) && status == VK_SUCCESS,
            "explicitly capture an ordinary legacy pass for attachment lowering");
        const auto array = handle<VkImage>(0x940); const auto array_view = handle<VkImageView>(0x950);
        auto array_ci = ici; array_ci.imageType = VK_IMAGE_TYPE_2D; array_ci.arrayLayers = 48;
        registry.remember_image(device,array,array_ci);
        VkImageViewCreateInfo array_vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; array_vi.image = array;
        array_vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY; array_vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        array_vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,1,1,3,45};
        registry.remember_view(device,array_view,array_vi);
        VkImageView ordinary_views[] = {array_view,array_view};
        auto ordinary_fb_ci = fci; ordinary_fb_ci.flags = 0; ordinary_fb_ci.renderPass = ordinary_pass;
        ordinary_fb_ci.attachmentCount = 2; ordinary_fb_ci.pAttachments = ordinary_views; ordinary_fb_ci.layers = 40;
        const auto ordinary_fb = handle<VkFramebuffer>(0x960); registry.remember_framebuffer(device,ordinary_fb,ordinary_fb_ci);
        auto ordinary_begin = begin; ordinary_begin.renderPass = ordinary_pass; ordinary_begin.framebuffer = ordinary_fb;
        check(registry.native_framebuffer(device,ordinary_begin,0,0,true,true,true,native) == VK_SUCCESS &&
            frames.at(native).layers == 40 && frames.at(native).views.size() == 1 &&
            views.at(frames.at(native).views[0]).info.subresourceRange.baseArrayLayer == 3 &&
            views.at(frames.at(native).views[0]).info.subresourceRange.layerCount == 45,
            "ordinary framebuffer preserves more than32 native layers and the original view base/range");
        const auto ordinary_native = native;
        const auto ordinary_resource = registry.acquire_framebuffer(device,ordinary_fb);
        const auto pass_resource = render_passes.acquire(device,ordinary_pass);
        check(ordinary_resource->native_framebuffer(pass_resource,0,0,true,true,true,ordinary_resource->attachments(),native,{}, {}, {1}) == VK_SUCCESS &&
            native != ordinary_native && ordinary_resource->native_framebuffer(pass_resource,0,0,true,true,true,
                ordinary_resource->attachments(),native) == VK_SUCCESS && native == ordinary_native,
            "framebuffer/pass caches distinguish GENERAL alias references from ordinary attachment references");
        const auto alias_view = handle<VkImageView>(0x970); const auto native_parent = handle<VkImage>(0x980);
        registry.remember_view(device,alias_view,array_vi,{},false,native_parent);
        VkImageView alias_slice{};
        const auto logical_view = registry.acquire_view(device,alias_view);
        check(logical_view->slice(2,0,alias_slice) == VK_SUCCESS && views.at(alias_slice).info.image == native_parent &&
            logical_view->info().image == array && views.at(alias_slice).info.subresourceRange.baseArrayLayer == 5,
            "private slices use the selected native alias while preserving the logical image identity and subresource range");
        registry.forget_view(device,alias_view);
        transitions.clear();
        check(registry.acquire_view(device,array_view)->layout_barriers(1,false,VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,transitions,40) == VK_SUCCESS && transitions.size() == 1 &&
            transitions[0].subresourceRange.baseArrayLayer == 3 && transitions[0].subresourceRange.layerCount == 40,
            "unused ordinary attachments transition framebuffer.layers rather than one simulated view");
        registry.forget_framebuffer(device,ordinary_fb); registry.forget_view(device,array_view); registry.forget_image(device,array);
        render_passes.forget(device,ordinary_pass); destroy_pass(device,ordinary_pass,nullptr);
        auto ordinary_ci2 = group_ci2; ordinary_ci2.dependencyCount = 0;
        auto ordinary_subpass2 = group_subpass; ordinary_subpass2.viewMask = 0; ordinary_ci2.pSubpasses = &ordinary_subpass2;
        const auto ordinary2 = MultiviewPassPlan::capture(&ordinary_ci2,true);
        check(ordinary2 && !ordinary2->multiview && ordinary2->replay_mask(0) == 1 && ordinary2->chunk(0,0,true,true).colors.size() == 1,
            "renderpass2 ordinary plans retain zero viewMask and produce the same single native chunk");
    }

    registry.forget_framebuffer(device, public_fb);
    check(retained_fb->native_framebuffer(render_passes.acquire(device, public_pass), 0, 4, true, true, true,
        retained_fb->attachments(), native) == VK_ERROR_FEATURE_NOT_PRESENT, "retained metadata cannot resurrect destroyed public framebuffer");
    registry.forget_device(device); registry.forget_device(other);
    check(views.empty() && frames.empty(), "device teardown releases retained slice resources");
    check(other_used->slice(0, 0, slice) == VK_ERROR_FEATURE_NOT_PRESENT, "retained view cannot create after device teardown");
    render_passes.forget_device(device); destroy_pass(device, public_pass, nullptr); destroy_pass(device, compatible, nullptr);
    destroy_pass(device, empty_pass, nullptr);
    check(passes.empty(), "release private and public test render passes");
    std::printf("%u failures\n", failures); return failures ? 1 : 0;
}
