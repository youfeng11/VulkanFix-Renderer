#include "runtime/render_pass_resources.h"
#include "runtime/rendering_commands.h"
#include "core/layer_module.h"
#include "core/multiview_render_pass.h"
#include "core/imageless_framebuffer_manager.h"
#include "core/layout_compat.h"
#include "core/vk_pnext.h"
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
const auto pass_handle = (VkRenderPass)uint64_t(0xe19900000055ull);
const auto framebuffer_handle = (VkFramebuffer)uint64_t(0xe18800000055ull);
struct Provider {
    VkDevice device{};
    VkCommandBuffer command{};
    vkfix::backend::DeviceDispatchTable* native = nullptr;
    const VkAllocationCallbacks* allocator = nullptr;
    vkfix::policy::ImageCommandPolicy policy;
    bool valid = true, fail_native = false, handle_create2 = false, handle_dynamic = false, handle_pass2 = false;
    int metadata_error = 0;
    unsigned created = 0, created2 = 0, destroyed = 0, framebuffers = 0, framebuffer_destroys = 0, devices = 0, backends = 0, policies = 0;
    VkImageLayout layout{};
    bool group_chain = false;
    std::vector<std::string> events;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkDevice device) { auto& p = providers[N]; p.valid &= p.device == device; return p; }
template<unsigned N> Provider& command_provider(VkCommandBuffer command) { auto& p = providers[N]; p.valid &= p.command == command; return p; }
VkDevice device(void* owner, VkCommandBuffer command) { auto& p = *static_cast<Provider*>(owner); p.valid &= command == p.command; ++p.devices; return p.device; }
const vkfix::backend::DeviceDispatchTable* backend(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.backends; return p.native; }
vkfix::policy::ImageCommandPolicy policy(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.policies; return p.policy; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
    auto& p = provider<N>(device); ++p.created; p.valid &= allocator == p.allocator && info->attachmentCount == 1 && info->subpassCount == 1;
    p.layout = info->pAttachments[0].initialLayout; *pass = pass_handle; return p.fail_native ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create2(VkDevice device, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
    auto& p = provider<N>(device); ++p.created2; p.valid &= allocator == p.allocator; *pass = pass_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy(VkDevice device, VkRenderPass pass, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); ++p.destroyed;
    p.valid &= pass == pass_handle && allocator == p.allocator && !vkfix::MultiviewRenderPasses::get().acquire(device,pass);
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_framebuffer(VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkFramebuffer* framebuffer) {
    auto& p = provider<N>(device); ++p.framebuffers; p.valid &= allocator == p.allocator && info->renderPass == pass_handle && info->width == 16; *framebuffer = framebuffer_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_framebuffer(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); ++p.framebuffer_destroys; p.valid &= framebuffer == framebuffer_handle && allocator == p.allocator;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL granularity(VkDevice device, VkRenderPass pass, VkExtent2D* extent) {
    auto& p = provider<N>(device); p.valid &= pass == pass_handle; *extent = {4,2};
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL begin1(VkCommandBuffer command, const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
    auto& p = command_provider<N>(command); p.events.push_back("native:begin1"); p.valid &= info->renderPass == pass_handle && info->framebuffer == framebuffer_handle && contents == VK_SUBPASS_CONTENTS_INLINE;
    p.group_chain = vku::has_pnext(info->pNext,VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO);
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL next1(VkCommandBuffer command, VkSubpassContents) { command_provider<N>(command).events.push_back("native:next1"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL end1(VkCommandBuffer command) { command_provider<N>(command).events.push_back("native:end1"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL begin2(VkCommandBuffer command, const VkRenderPassBeginInfo*, const VkSubpassBeginInfo*) { command_provider<N>(command).events.push_back("native:begin2"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL next2(VkCommandBuffer command, const VkSubpassBeginInfo*, const VkSubpassEndInfo*) { command_provider<N>(command).events.push_back("native:next2"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL end2(VkCommandBuffer command, const VkSubpassEndInfo*) { command_provider<N>(command).events.push_back("native:end2"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL begin(VkCommandBuffer command, const VkRenderingInfo*) { command_provider<N>(command).events.push_back("native:dynamic-begin"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL end(VkCommandBuffer command) { command_provider<N>(command).events.push_back("native:dynamic-end"); }
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CreateRenderPass = create<N>; t.CreateRenderPass2 = create2<N>; t.DestroyRenderPass = destroy<N>;
    t.CreateFramebuffer = create_framebuffer<N>; t.DestroyFramebuffer = destroy_framebuffer<N>; t.GetRenderAreaGranularity = granularity<N>;
    t.CmdBeginRenderPass = begin1<N>; t.CmdNextSubpass = next1<N>; t.CmdEndRenderPass = end1<N>;
    t.CmdBeginRenderPass2 = begin2<N>; t.CmdNextSubpass2 = next2<N>; t.CmdEndRenderPass2 = end2<N>;
    t.CmdBeginRendering = begin<N>; t.CmdEndRendering = end<N>; return t;
}
struct Observer : IVulkanLayerModule {
    Provider& p;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "rendering runtime observer"; }
    void tracked(VkDevice device, VkRenderPass pass) {
        p.valid &= device == p.device && bool(vkfix::MultiviewRenderPasses::get().acquire(device,pass));
        if (p.metadata_error == 1) throw std::bad_alloc();
        if (p.metadata_error == 2) throw std::invalid_argument("render-pass metadata test");
    }
    void track_render_pass(VkDevice device, const VkRenderPassCreateInfo*, VkRenderPass pass) override { tracked(device,pass); }
    void track_render_pass2(VkDevice device, const VkRenderPassCreateInfo2*, VkRenderPass pass) override { tracked(device,pass); }
    void forget_render_pass(VkDevice device, VkRenderPass pass) override { p.valid &= device == p.device && !vkfix::MultiviewRenderPasses::get().acquire(device,pass); }
    bool on_create_render_pass2(VkDevice device, const VkRenderPassCreateInfo2* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass, VkResult& result) override {
        if (!p.handle_create2) return false;
        result = p.native->CreateRenderPass2(device,info,allocator,pass); return true;
    }
    bool on_cmd_begin_rendering(VkCommandBuffer, const VkRenderingInfo*) override { p.events.push_back("module:dynamic-begin"); return p.handle_dynamic; }
    bool on_cmd_end_rendering(VkCommandBuffer) override { p.events.push_back("module:dynamic-end"); return p.handle_dynamic; }
    void begin_legacy_rendering(VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents) override { p.events.push_back("track:begin"); }
    void end_legacy_rendering(VkCommandBuffer) override { p.events.push_back("track:end"); }
    bool on_cmd_begin_render_pass2(VkCommandBuffer, const VkRenderPassBeginInfo*, const VkSubpassBeginInfo*) override { p.events.push_back("module:begin2"); return p.handle_pass2; }
    bool on_cmd_next_subpass2(VkCommandBuffer, const VkSubpassBeginInfo*, const VkSubpassEndInfo*) override { p.events.push_back("module:next2"); return p.handle_pass2; }
    bool on_cmd_end_render_pass2(VkCommandBuffer, const VkSubpassEndInfo*) override { p.events.push_back("module:end2"); return p.handle_pass2; }
};
}
void run_rendering_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {};
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    VkAllocationCallbacks allocator{};
    Observer observers[]{Observer(providers[0]),Observer(providers[1])};
    std::array<RenderPassResourceDevice,2> contexts;
    VkAttachmentDescription attachment{}; attachment.format = VK_FORMAT_D32_SFLOAT; attachment.samples = VK_SAMPLE_COUNT_1_BIT; attachment.initialLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL; attachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    VkAttachmentReference depth{0,VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{}; subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; subpass.pDepthStencilAttachment = &depth;
    uint32_t mask = 1; VkRenderPassMultiviewCreateInfo multiview{VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO}; multiview.subpassCount = 1; multiview.pViewMasks = &mask;
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO}; info.pNext = &multiview; info.attachmentCount = info.subpassCount = 1; info.pAttachments = &attachment; info.pSubpasses = &subpass;
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xe101 + i)); p.command = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xe111 + i)); p.native = &native[i]; p.allocator = i ? nullptr : &allocator;
        auto& c = contexts[i]; c.device = p.device; c.native = &native[i]; c.max_spirv_version = 0x10300; c.shader_routes = vkfix::NativeMultiview | vkfix::NativeDeviceGroup | vkfix::NativeInputAttachmentAspects | vkfix::NativeMaintenance1; c.rendering_module = c.renderpass2_module = &observers[i];
        LayoutCompat::get().set_device_emulated(p.device,!i);
        VkRenderPass pass{}; const auto result = RenderPassResources(c).create(&info,p.allocator,&pass);
        check(result == VK_SUCCESS && pass == pass_handle && p.layout == (i ? attachment.initialLayout : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) && attachment.initialLayout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL && depth.layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            "rendering runtime lowers owned legacy layouts without modifying caller render-pass arrays");
        LayoutCompat::get().remove_device(p.device);
    }
    auto retained = vkfix::MultiviewRenderPasses::get().acquire(providers[0].device,pass_handle);
    RenderPassResources(contexts[0]).destroy(pass_handle,providers[0].allocator);
    check(retained && retained->plan()->attachments[0].initialLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL && !vkfix::MultiviewRenderPasses::get().acquire(providers[0].device,pass_handle) && vkfix::MultiviewRenderPasses::get().acquire(providers[1].device,pass_handle),
        "rendering runtime retires one device's handle while preserving retained pass snapshots and equal foreign handles");
    RenderPassResources(contexts[1]).destroy(pass_handle,nullptr); retained.reset();
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; RenderPassResources resources(contexts[i]);
        const auto destroyed = p.destroyed; p.metadata_error = 1; VkRenderPass pass{};
        check(resources.create(&info,p.allocator,&pass) == VK_ERROR_OUT_OF_HOST_MEMORY && !pass && p.destroyed == destroyed + 1 && !vkfix::MultiviewRenderPasses::get().acquire(p.device,pass_handle),
            "rendering runtime rolls back native render-pass success and both trackers after metadata allocation failure");
        p.metadata_error = 0; p.fail_native = true;
        check(resources.create(&info,p.allocator,&pass) == VK_ERROR_OUT_OF_DEVICE_MEMORY && p.destroyed == destroyed + 1 && !vkfix::MultiviewRenderPasses::get().acquire(p.device,pass_handle),
            "rendering runtime never registers or destroys undefined output from failed native render-pass creation");
        p.fail_native = false;
        VkAttachmentDescription2 attachment2{VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2}; attachment2.format = VK_FORMAT_D32_SFLOAT; attachment2.samples = VK_SAMPLE_COUNT_1_BIT; attachment2.loadOp = attachment2.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; attachment2.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 depth2{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2}; depth2.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL; depth2.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        VkSubpassDescription2 subpasses2[2]{};
        for (auto& subpass2 : subpasses2) { subpass2 = {VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2}; subpass2.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; subpass2.viewMask = 1; subpass2.pDepthStencilAttachment = &depth2; }
        VkRenderPassCreateInfo2 info2{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2}; info2.subpassCount = 2; info2.pSubpasses = subpasses2; info2.attachmentCount = 1; info2.pAttachments = &attachment2;
        p.handle_create2 = true;
        check(resources.create2(&info2,p.allocator,&pass) == VK_SUCCESS && p.created2 == 1,
            "rendering runtime tracks handled RenderPass2 creation without issuing another native create");
        resources.destroy(pass,p.allocator); p.metadata_error = 2;
        check(resources.create2(&info2,p.allocator,&pass) == VK_ERROR_UNKNOWN && !pass && !vkfix::MultiviewRenderPasses::get().acquire(p.device,pass_handle),
            "rendering runtime rolls back invalid RenderPass2 metadata with the matching object allocator");
        p.metadata_error = 0;
        check(resources.create2(&info2,p.allocator,&pass) == VK_SUCCESS,
            "rendering runtime can create a usable pass again after metadata rollback");
        VkImageView view = (VkImageView)uint64_t(0xe177); VkFramebufferCreateInfo framebuffer_info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO}; framebuffer_info.renderPass = pass_handle; framebuffer_info.width = framebuffer_info.height = 16; framebuffer_info.layers = 1; framebuffer_info.attachmentCount = 1; framebuffer_info.pAttachments = &view;
        VkFramebuffer framebuffer{}; check(resources.create_framebuffer(&framebuffer_info,p.allocator,&framebuffer) == VK_SUCCESS && framebuffer == framebuffer_handle,
            "rendering runtime forwards ordinary framebuffer creation to the explicitly supplied provider");
        resources.destroy_framebuffer(framebuffer,p.allocator); VkExtent2D extent{}; resources.granularity(pass_handle,&extent);
        check(p.framebuffer_destroys == 1 && extent.width == 4 && extent.height == 2,
            "rendering runtime keeps native framebuffer retirement and render-area queries device-specific");
        VkFormat view_format = VK_FORMAT_D32_SFLOAT;
        VkFramebufferAttachmentImageInfo image_info{VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO}; image_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT; image_info.width = image_info.height = 16; image_info.layerCount = 1; image_info.viewFormatCount = 1; image_info.pViewFormats = &view_format;
        VkFramebufferAttachmentsCreateInfo attachments_info{VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO}; attachments_info.attachmentImageInfoCount = 1; attachments_info.pAttachmentImageInfos = &image_info;
        ImagelessFramebufferManager::get().set_device_emulated(p.device,true); framebuffer_info.flags = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT; framebuffer_info.pNext = &attachments_info;
        check(resources.create_framebuffer(&framebuffer_info,p.allocator,&framebuffer) == VK_SUCCESS && ImagelessFramebufferManager::get().is_imageless(framebuffer) && p.framebuffers == 1,
            "rendering runtime preserves lazy imageless framebuffers without allocating a native framebuffer early");

        RenderingCommandsContext c; c.owner = &p; c.device_for_command = device; c.backend_for_device = backend; c.policy_for_device = policy; c.rendering_module = c.renderpass2_module = &observers[i];
        p.policy.native_routes = i ? vkfix::NativeDeviceGroup : 0;
        RenderingCommands commands(c); VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO}; rendering.layerCount = 1; rendering.renderArea.extent = {16,16}; p.handle_dynamic = true; const auto devices = p.devices, backends = p.backends;
        p.events.clear(); commands.begin(p.command,&rendering); commands.end(p.command);
        check(p.devices == devices && p.backends == backends && p.events == std::vector<std::string>{"module:dynamic-begin","module:dynamic-end"},
            "rendering runtime performs no native lookup after handled dynamic-rendering begin and end");
        p.handle_dynamic = false; p.events.clear(); commands.begin(p.command,&rendering); commands.end(p.command);
        check(p.events == std::vector<std::string>{"module:dynamic-begin","native:dynamic-begin","module:dynamic-end","native:dynamic-end"},
            "rendering runtime preserves dynamic-rendering module and native call order");
        VkRenderPassBeginInfo begin_info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO}; begin_info.renderPass = pass_handle; begin_info.framebuffer = framebuffer;
        p.events.clear(); commands.begin_pass2(p.command,&begin_info,nullptr);
        check(p.events.empty(),"rendering runtime does not enter modules or the native driver when an imageless begin cannot resolve attachment views");
        resources.destroy_framebuffer(framebuffer,p.allocator); ImagelessFramebufferManager::get().remove_device(p.device);
        check(p.framebuffer_destroys == 1,"rendering runtime consumes a synthetic framebuffer without passing its handle to native destruction");
        framebuffer_info.flags = 0; framebuffer_info.pNext = nullptr;
        check(resources.create_framebuffer(&framebuffer_info,p.allocator,&framebuffer) == VK_SUCCESS,
            "rendering runtime creates a live native framebuffer for subsequent rendering commands");

        VkRect2D area{{0,0},{16,16}}; VkDeviceGroupRenderPassBeginInfo group{VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO}; group.deviceMask = 1; group.deviceRenderAreaCount = 1; group.pDeviceRenderAreas = &area;
        begin_info.framebuffer = framebuffer_handle; begin_info.renderArea = area; begin_info.pNext = &group;
        p.events.clear(); commands.begin_pass(p.command,&begin_info,VK_SUBPASS_CONTENTS_INLINE); commands.next_subpass(p.command,VK_SUBPASS_CONTENTS_INLINE); commands.end_pass(p.command);
        check(p.group_chain == bool(i) && begin_info.pNext == &group && group.deviceMask == 1 && p.events == std::vector<std::string>{"track:begin","native:begin1","track:end","native:next1","track:end","native:end1"},
            "rendering runtime lowers singleton begin chains on owned storage and preserves legacy tracking order");
        const auto group_policy_calls = p.policies;
        begin_info.pNext = nullptr;
        p.events.clear(); commands.begin_pass(p.command,&begin_info,VK_SUBPASS_CONTENTS_INLINE); commands.end_pass(p.command);
        check(p.policies == group_policy_calls && !p.group_chain &&
              p.events == std::vector<std::string>{"track:begin","native:begin1","track:end","native:end1"},
            "rendering runtime skips device-group policy lookup for an ordinary render pass");
        begin_info.pNext = &group;
        VkSubpassBeginInfo subpass_begin{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO}; VkSubpassEndInfo subpass_end{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
        native[i].CmdBeginRenderPass2 = nullptr; native[i].CmdNextSubpass2 = nullptr; native[i].CmdEndRenderPass2 = nullptr;
        p.events.clear(); commands.begin_pass2(p.command,&begin_info,&subpass_begin); commands.next_subpass2(p.command,&subpass_begin,&subpass_end); commands.end_pass2(p.command,&subpass_end);
        check(p.events == std::vector<std::string>{"track:begin","module:begin2","native:begin1","track:end","module:next2","native:next1","track:end","module:end2","native:end1"},
            "rendering runtime retains module-first RenderPass2 handling and complete Vulkan 1.0 command fallback");
        p.handle_pass2 = true; const auto before = p.backends; p.events.clear();
        commands.begin_pass2(p.command,&begin_info,&subpass_begin); commands.next_subpass2(p.command,&subpass_begin,&subpass_end); commands.end_pass2(p.command,&subpass_end);
        check(p.backends == before && p.events == std::vector<std::string>{"track:begin","module:begin2","track:end","module:next2","track:end","module:end2"},
            "rendering runtime avoids duplicate native calls after handled RenderPass2 commands");
        resources.destroy_framebuffer(framebuffer,p.allocator); resources.destroy(pass,p.allocator);
    }
    check(providers[0].valid && providers[1].valid,
        "rendering runtime keeps creation, rollback, allocator callbacks and rendering command providers isolated across devices");
}
