#include "layer_manager.h"
#include "backend/native_vulkan.h"
#include "runtime/image_resources.h"
#include "runtime/memory_resources.h"
#include "runtime/descriptor_resources.h"
#include "runtime/pipeline_resources.h"
#include "runtime/shader_resources.h"
#include "runtime/pipeline_preparation.h"
#include "runtime/command_resources.h"
#include "runtime/queue_execution.h"
#include "runtime/draw_commands.h"
#include "runtime/binding_commands.h"
#include "runtime/transfer_commands.h"
#include "runtime/synchronization_commands.h"
#include "runtime/render_pass_resources.h"
#include "runtime/rendering_commands.h"
#include "runtime/device_lifecycle.h"
#include "runtime/physical_queries.h"
#include "runtime/host_sync_resources.h"
#include "runtime/sampler_resources.h"
#include "runtime/query_resources.h"
#include "runtime/instance_lifecycle.h"
#include "runtime/swapchain_resources.h"
#include "runtime/surface_queries.h"
#include "runtime/device_addresses.h"
#include "runtime/query_commands.h"
#include "runtime/debug_tools.h"
#include "runtime/device_group_resources.h"
#include "policy/presentation.h"
#include "image_slice_copy_repair.h"
#include "discard_state_repair.h"
#include "driver_info.h"
#include "vertex_store_emulator.h"
#include "promoted_features.h"
#include "promoted_properties.h"
#include "input_pnext_copy.h"
#include "singleton_device_group.h"
#include "device_group_routes.h"
#include "timeline_scheduler.h"
#include "extension_dependencies.h"
#include "native_instance_state.h"
#include "native_queue_route.h"
#include "public_proc_state.h"
#include "descriptor_layout_query.h"
#include "feature_request_validation.h"
#include "legacy_query_array.h"
#include "driver_loader.h"
#include "pipeline_cache_manager.h"
#include "tbdr_barrier_optimizer.h"
#include "renderdoc_manager.h"
#include "shader/shader_rewriter.h"
#include "shader_module_cache.h"
#include "modules/vulkan_1_1/negative_viewport.h"
#include "core11_aggregate_repair.h"
#include "modules/vulkan_1_1/dispatch_base.h"
#include "modules/vulkan_1_1/descriptor_update_template.h"
#include "modules/vulkan_1_2/renderpass2.h"
#include "modules/vulkan_1_3/dynamic_rendering.h"
#include "modules/vulkan_1_3/synchronization2.h"
#include "modules/vulkan_1_4/push_descriptor.h"
#include "shader/uniform_member_pruning.h"
#include "driver_trust.h"
#include "shader/sampler_alias_dedup.h"
#include "imageless_framebuffer_manager.h"
#include "multiview_render_pass.h"
#include "multiview_pipelines.h"
#include "multiview_attachments.h"
#include "multiview_descriptors.h"
#include "multiview_commands.h"
#include "image_type_copy.h"
#include "volume_attachment.h"
#include "multiview_pipeline_layouts.h"
#include "layout_compat.h"
#include "vk_pnext.h"
#include <stdexcept>

// Internal rewrites always reenter this coordinator, including Debug builds
// where the public Vulkan exports can be preempted by the platform loader.
static VKAPI_ATTR VkResult VKAPI_CALL prepare_graphics(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return LayerManager::get().create_graphics_pipelines(device,cache,count,infos,allocator,pipelines);
}
static VKAPI_ATTR VkResult VKAPI_CALL submit_graphics(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return LayerManager::get().dispatch_create_graphics_pipelines(device,cache,count,infos,allocator,pipelines);
}
static VKAPI_ATTR VkResult VKAPI_CALL submit_compute(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return LayerManager::get().dispatch_create_compute_pipelines(device,cache,count,infos,allocator,pipelines);
}
static VKAPI_ATTR void VKAPI_CALL retire_pipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_pipeline(device,pipeline,allocator);
}
static VKAPI_ATTR VkResult VKAPI_CALL prepare_shader(VkDevice device, const VkShaderModuleCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkShaderModule* module) {
    return LayerManager::get().dispatch_create_shader_module(device,info,allocator,module);
}
static VKAPI_ATTR void VKAPI_CALL retire_shader(VkDevice device, VkShaderModule module, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_shader_module(device,module,allocator);
}

static VKAPI_ATTR void VKAPI_CALL multiview_begin_native(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
    LayerManager::get().dispatch_cmd_begin_render_pass(cmd, info, contents);
}
static VKAPI_ATTR void VKAPI_CALL multiview_end_native(VkCommandBuffer cmd) { LayerManager::get().dispatch_cmd_end_render_pass(cmd); }
static VKAPI_ATTR void VKAPI_CALL multiview_begin2_native(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info,
                                                        const VkSubpassBeginInfo* subpass) {
    LayerManager::get().dispatch_cmd_begin_render_pass2(cmd, info, subpass);
}
static VKAPI_ATTR void VKAPI_CALL multiview_end2_native(VkCommandBuffer cmd, const VkSubpassEndInfo* subpass) {
    LayerManager::get().dispatch_cmd_end_render_pass2(cmd, subpass);
}
static VKAPI_ATTR void VKAPI_CALL multiview_resolve_native(VkCommandBuffer cmd, VkImage source, VkImageLayout source_layout,
    VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageResolve* regions) {
    auto& manager = LayerManager::get();
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto device = manager.get_device_for_cmd(cmd);
    source_layout = vkfix::attachment_image_layout(device,source,source_layout);
    target_layout = vkfix::attachment_image_layout(device,target,target_layout);
    const auto& dt = manager.get_dispatch_table(device);
    dt.CmdResolveImage(cmd,source,source_layout,target,target_layout,count,regions);
}
static VKAPI_ATTR VkResult VKAPI_CALL multiview_layout_create(VkDevice device, const VkPipelineLayoutCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkPipelineLayout* layout) {
    return LayerManager::get().dispatch_create_pipeline_layout(device, info, allocator, layout, true);
}
static VKAPI_ATTR void VKAPI_CALL multiview_layout_destroy(VkDevice device, VkPipelineLayout layout, const VkAllocationCallbacks* allocator) {
    LayerManager::get().dispatch_destroy_pipeline_layout(device, layout, allocator, true);
}
static VKAPI_ATTR void VKAPI_CALL multiview_barrier_native(VkCommandBuffer cmd, VkPipelineStageFlags src,
    VkPipelineStageFlags dst, VkDependencyFlags flags, uint32_t mc, const VkMemoryBarrier* memory,
    uint32_t bc, const VkBufferMemoryBarrier* buffers, uint32_t ic, const VkImageMemoryBarrier* images) {
    LayerManager::get().dispatch_cmd_pipeline_barrier(cmd, src, dst, flags, mc, memory, bc, buffers, ic, images);
}
static VKAPI_ATTR void VKAPI_CALL attachment_requirements(VkDevice device,
    const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* result) {
    LayerManager::get().dispatch_get_image_memory_requirements2(device,info,result);
}
static VKAPI_ATTR void VKAPI_CALL attachment_descriptor_update(VkDevice device, uint32_t wc, const VkWriteDescriptorSet* writes,
    uint32_t cc, const VkCopyDescriptorSet* copies) {
    LayerManager::get().dispatch_update_template_descriptors_native(device,wc,writes,cc,copies);
}

LayerManager& LayerManager::get() {
    static LayerManager s_instance;
    return s_instance;
}

static std::vector<LayerManager::ModuleFactory>& get_registered_factories() {
    static std::vector<LayerManager::ModuleFactory> s_factories;
    return s_factories;
}

void LayerManager::register_module_factory(ModuleFactory factory) {
    get_registered_factories().push_back(std::move(factory));
}

void LayerManager::init_registered_modules() {
    for (const auto& factory : get_registered_factories()) {
        register_module(factory());
    }
    RenderDocManager::get().init();
}

void LayerManager::register_custom_proc(const char* name, PFN_vkVoidFunction proc) {
    if (!name || !proc) return;
    std::unique_lock<std::shared_mutex> lock(m_proc_rw_mutex);
    m_custom_procs[name] = proc;
    m_has_custom_procs.store(true, std::memory_order_release);
    LOGI("LayerManager: registered custom proc '%s' -> %p", name, (void*)proc);
}

PFN_vkVoidFunction LayerManager::get_custom_proc_slow(const char* name) {
    if (!name) return NULL;
    std::shared_lock<std::shared_mutex> lock(m_proc_rw_mutex);
    auto it = m_custom_procs.find(name);
    if (it != m_custom_procs.end()) {
        return it->second;
    }
    return NULL;
}

void LayerManager::register_module(std::unique_ptr<IVulkanLayerModule> module) {
    std::lock_guard<std::recursive_mutex> lock(m_modules_mutex);
    LOGI("Registering Vulkan layer module: %s", module->get_name());
    const char* name = module->get_name();
    if (strcmp(name, "VK_EXT_vertex_attribute_divisor") == 0) m_divisor_mod = module.get();
    else if (strcmp(name, "VK_KHR_dynamic_rendering") == 0) m_dyn_rendering_mod = module.get();
    else if (strcmp(name, "VK_KHR_synchronization2") == 0) m_sync2_mod = module.get();
    else if (strcmp(name, "VK_KHR_push_descriptor") == 0) m_push_desc_mod = module.get();
    else if (strcmp(name, "VK_FEATURE_fillModeNonSolid") == 0) m_fill_mode_mod = module.get();
    else if (strcmp(name, "VK_FEATURE_negativeViewport") == 0) m_negative_viewport_mod = module.get();
    else if (strcmp(name, "VK_FEATURE_dispatchBase") == 0) m_dispatch_base_mod = module.get();
    else if (strcmp(name, "VK_FEATURE_multiDrawIndirect") == 0) m_multi_draw_indirect_mod = module.get();
    else if (strcmp(name, "VK_FEATURE_drawIndirectFirstInstance") == 0) m_draw_indirect_first_instance_mod = module.get();
    else if (strcmp(name, "VK_FEATURE_samplerAnisotropy") == 0) m_sampler_anisotropy_mod = module.get();
    else if (strcmp(name, "VK_KHR_timeline_semaphore") == 0) m_timeline_mod = module.get();
    else if (strcmp(name, "VK_KHR_create_renderpass2") == 0) m_renderpass2_mod = module.get();
    else if (strcmp(name, "VK_KHR_draw_indirect_count") == 0) m_draw_indirect_count_mod = module.get();
    else if (strcmp(name, "VK_KHR_device_group") == 0) m_device_group_mod = module.get();
    else if (strcmp(name, "VK_KHR_swapchain") == 0) m_swapchain_mod = module.get();
    else if (strcmp(name, "VK_KHR_buffer_device_address") == 0) m_bda_mod = module.get();
    else if (strcmp(name, "VK_EXT_host_query_reset") == 0) m_host_query_reset_mod = module.get();
    else if (strcmp(name, "VK_KHR_maintenance1") == 0) m_maintenance_mod = module.get();
    else if (strcmp(name, "VK_KHR_get_memory_requirements2") == 0) m_get_mem_reqs2_mod = module.get();
    else if (strcmp(name, "VK_KHR_descriptor_update_template") == 0) m_desc_template_mod = module.get();
    else if (strcmp(name, "VK_KHR_bind_memory2") == 0) m_bind_mem2_mod = module.get();
    m_modules.push_back(std::move(module));
}

static void* resolve_native_device_proc(void* context, VkDevice device, const char* name) {
    return get_real_proc(static_cast<VkInstance>(context),device,name);
}
void LayerManager::init_device_dispatch_table(VkDevice device, uint32_t nativeApi,
                                            const std::vector<const char*>& nativeExtensions,
                                            const VkAllocationCallbacks* hostAllocator) {
    if (!device) return;
    auto dt = vkfix::backend::load_native_device(device,
        vkfix::backend::DeviceCapabilities(nativeApi,nativeExtensions),resolve_native_device_proc,
        get_last_instance(),hostAllocator);
    if (m_renderpass2_mod && m_renderpass2_mod->is_enabled())
        static_cast<RenderPass2Module*>(m_renderpass2_mod)->set_native_route(device,dt.CreateRenderPass2 != nullptr);
    if (m_desc_template_mod && m_desc_template_mod->is_enabled()) {
        auto* templates = static_cast<DescriptorUpdateTemplateModule*>(m_desc_template_mod);
        templates->set_native_route(device,dt.CreateDescriptorUpdateTemplate != nullptr);
        templates->set_update_callback(attachment_descriptor_update);
    }
    if (m_dispatch_base_mod && m_dispatch_base_mod->is_enabled())
        static_cast<DispatchBaseModule*>(m_dispatch_base_mod)->set_native_route(device,dt.CmdDispatchBase != nullptr);
    std::unique_lock<std::shared_mutex> lock(m_table_rw_mutex);
    m_device_tables[(uint64_t)(uintptr_t)device] = std::make_shared<const DeviceDispatchTable>(std::move(dt));
    refresh_single_device_state_locked();
    m_table_generation.fetch_add(1, std::memory_order_release);
}

void LayerManager::remove_device_dispatch_table(VkDevice device) {
    std::unique_lock<std::shared_mutex> lock(m_table_rw_mutex);
    m_device_tables.erase((uint64_t)(uintptr_t)device);
    refresh_single_device_state_locked();
    m_table_generation.fetch_add(1, std::memory_order_release);
}

void LayerManager::refresh_single_device_state_locked() {
    VkDevice single = VK_NULL_HANDLE;
    uint32_t bypass = 0;
    if (m_device_tables.size() == 1) {
        const auto key = m_device_tables.begin()->first;
        single = (VkDevice)(uintptr_t)key;
        auto flags = m_device_bypass_flags.find(key);
        if (flags != m_device_bypass_flags.end()) {
            if (flags->second.bypass_draw && flags->second.bypass_negative_viewport)
                bypass |= kBypassDraw;
            if (flags->second.bypass_multi_draw && flags->second.bypass_negative_viewport)
                bypass |= kBypassMultiDraw;
        }
    }
    // Both values are derived under the table lock. Fast paths are disabled
    // before a second device can return from creation, and restored only for
    // the surviving device. Valid calls on that survivor may use its old fast
    // path throughout another device's creation/destruction.
    m_single_device_bypass.store(bypass, std::memory_order_release);
    m_single_device.store(single, std::memory_order_release);
}

void LayerManager::update_device_bypass_flags(VkDevice device) {
    if (device == VK_NULL_HANDLE) return;

    // Select this after all device modules have been notified. Compute replay
    // needs ordinary descriptor sets representing the recorded push writes.
    if (m_push_desc_mod && m_push_desc_mod->is_enabled() && VertexStoreEmulator::get().enabled(device))
        static_cast<PushDescriptorModule*>(m_push_desc_mod)->use_snapshots_for_replay(device);

    DeviceBypassFlags flags{};

    flags.bypass_draw = (m_divisor_mod == nullptr || !m_divisor_mod->is_enabled() || m_divisor_mod->is_device_native(device));
    flags.bypass_multi_draw = (m_multi_draw_indirect_mod == nullptr || !m_multi_draw_indirect_mod->is_enabled() || m_multi_draw_indirect_mod->is_device_native(device));
    flags.bypass_sync2 = (m_sync2_mod == nullptr || !m_sync2_mod->is_enabled() || m_sync2_mod->is_device_native(device));
    flags.bypass_submit2 = flags.bypass_sync2 && (!m_sync2_mod || !m_sync2_mod->is_enabled() ||
        !static_cast<Synchronization2Module *>(m_sync2_mod)->prefers_legacy_submit(device));
    flags.bypass_reset_event2 = flags.bypass_sync2 && (!m_sync2_mod || !m_sync2_mod->is_enabled() ||
        !static_cast<Synchronization2Module *>(m_sync2_mod)->prefers_legacy_reset(device));
    flags.bypass_dynamic_rendering = (m_dyn_rendering_mod == nullptr || !m_dyn_rendering_mod->is_enabled() || m_dyn_rendering_mod->is_device_native(device));
    flags.bypass_push_descriptor = (m_push_desc_mod == nullptr || !m_push_desc_mod->is_enabled() || m_push_desc_mod->is_device_native(device));
    flags.bypass_timeline = (m_timeline_mod == nullptr || !m_timeline_mod->is_enabled() || m_timeline_mod->is_device_native(device));
    flags.bypass_renderpass2 = (m_renderpass2_mod == nullptr || !m_renderpass2_mod->is_enabled() || m_renderpass2_mod->is_device_native(device));
    flags.bypass_draw_indirect_count = (m_draw_indirect_count_mod == nullptr || !m_draw_indirect_count_mod->is_enabled() || m_draw_indirect_count_mod->is_device_native(device));
    flags.bypass_device_group = (m_device_group_mod == nullptr || !m_device_group_mod->is_enabled() || m_device_group_mod->is_device_native(device));
    flags.bypass_bda = (m_bda_mod == nullptr || !m_bda_mod->is_enabled() || m_bda_mod->is_device_native(device));
    flags.bypass_host_query_reset = (m_host_query_reset_mod == nullptr || !m_host_query_reset_mod->is_enabled() || m_host_query_reset_mod->is_device_native(device));
    flags.bypass_negative_viewport = (m_negative_viewport_mod == nullptr || !m_negative_viewport_mod->is_enabled() ||
                                      !static_cast<NegativeViewportModule *>(m_negative_viewport_mod)->is_device_emulating(device));

    {
        std::unique_lock<std::shared_mutex> lock(m_table_rw_mutex);
        m_device_bypass_flags[(uint64_t)(uintptr_t)device] = flags;
        refresh_single_device_state_locked();
    }

    if (flags.bypass_draw) {
        LOGI("Device %p: Divisor bypass active (Trampoline enabled, 0-overhead draw/bind)", device);
    } else {
        LOGI("Device %p: Divisor emulation active (sub-draw batching)", device);
    }

    LOGI("Device %p bypass flags: draw=%d, multi_draw=%d, sync2=%d, dyn_render=%d, push_desc=%d, timeline=%d, rp2=%d",
         device, flags.bypass_draw, flags.bypass_multi_draw, flags.bypass_sync2, flags.bypass_dynamic_rendering,
         flags.bypass_push_descriptor, flags.bypass_timeline, flags.bypass_renderpass2);
}

void LayerManager::remove_device_bypass_flags(VkDevice device) {
    std::unique_lock<std::shared_mutex> lock(m_table_rw_mutex);
    m_device_bypass_flags.erase((uint64_t)(uintptr_t)device);
    refresh_single_device_state_locked();
}

bool LayerManager::should_intercept_device_proc(VkDevice device, const char* pName) {
    if (VertexStoreEmulator::get().enabled(device)) return true;

    if (!pName) return true;
    if (!(get_device_spirv_extensions(device) & vkfix::NativeMaintenance1) &&
        (!strcmp(pName,"vkEndCommandBuffer") || !strcmp(pName,"vkResetCommandPool")))
        return true; // Preserve staging error reporting and resource retirement on the legacy route.
    const bool discard_repair = vkfix::DiscardStateRepair::get().enabled(device);
    if (!strcmp(pName,"vkCmdSetViewportWithCount") || !strcmp(pName,"vkCmdSetViewportWithCountEXT"))
        return discard_repair || (m_negative_viewport_mod && m_negative_viewport_mod->is_enabled() &&
            static_cast<NegativeViewportModule*>(m_negative_viewport_mod)->is_device_emulating(device));
    for (const auto *name : {"vkCmdSetScissorWithCount", "vkCmdSetScissorWithCountEXT",
                            "vkCmdSetRasterizerDiscardEnable", "vkCmdSetRasterizerDiscardEnableEXT",
                            "vkCmdBindShadersEXT", "vkCmdExecuteGeneratedCommandsEXT",
                            "vkCmdExecuteGeneratedCommandsNV", "vkCmdBindPipelineShaderGroupNV"})
        if (!strcmp(pName, name)) return discard_repair;
    if (discard_repair &&
        (!strcmp(pName, "vkCmdBindPipeline") || !strcmp(pName, "vkCmdBindShadersEXT") ||
         !strncmp(pName, "vkCmdSetViewport", 16) || !strncmp(pName, "vkCmdSetScissor", 15) ||
         !strncmp(pName, "vkCmdSetRasterizerDiscardEnable", 30) ||
         !strcmp(pName, "vkCmdExecuteCommands")))
        return true;
    // Copies can become repairable after their command pointers are queried.
    if (!strcmp(pName, "vkCreateCommandPool") || !strcmp(pName, "vkDestroyCommandPool"))
        return true;
    // Compute replay needs the currently bound pipeline even when every
    // graphics feature can otherwise use a raw native binding shortcut.
    if (m_dispatch_base_mod && m_dispatch_base_mod->is_enabled() &&
        !m_dispatch_base_mod->is_device_native(device) && !strcmp(pName,"vkCmdBindPipeline"))
        return true;
    // Both public spellings must use the actual enabled Core/KHR backend.
    // A raw loader pointer can belong to an unenabled spelling or bypass
    // dispatch-base emulation on a legacy application API target.
    for (const char* name : {"vkCmdSetDeviceMask", "vkCmdSetDeviceMaskKHR",
                            "vkCmdDispatchBase", "vkCmdDispatchBaseKHR",
                            "vkGetDeviceGroupPeerMemoryFeatures", "vkGetDeviceGroupPeerMemoryFeaturesKHR",
                            "vkTrimCommandPool", "vkTrimCommandPoolKHR",
                            "vkGetDescriptorSetLayoutSupport", "vkGetDescriptorSetLayoutSupportKHR",
                            "vkGetBufferMemoryRequirements2", "vkGetBufferMemoryRequirements2KHR",
                            "vkGetImageMemoryRequirements2", "vkGetImageMemoryRequirements2KHR",
                            "vkGetImageSparseMemoryRequirements2", "vkGetImageSparseMemoryRequirements2KHR",
                            "vkCreateDescriptorUpdateTemplate", "vkCreateDescriptorUpdateTemplateKHR",
                            "vkDestroyDescriptorUpdateTemplate", "vkDestroyDescriptorUpdateTemplateKHR",
                            "vkUpdateDescriptorSetWithTemplate", "vkUpdateDescriptorSetWithTemplateKHR"})
        if (!strcmp(pName, name)) return true;
    if (!(get_device_spirv_extensions(device) & vkfix::NativeDeviceGroup) &&
        (!strcmp(pName,"vkCmdPipelineBarrier") || !strcmp(pName,"vkCmdSetDeviceMask") ||
         !strcmp(pName,"vkCmdSetDeviceMaskKHR"))) return true;
    if (image_command_policy(device).replay_attachments) {
        if (!strncmp(pName,"vkCmd",5)) return true;
        for (const char* name : {"vkQueueSubmit","vkQueueSubmit2","vkQueueSubmit2KHR",
            "vkCreateImage","vkDestroyImage","vkCreateImageView","vkDestroyImageView",
            "vkGetDeviceImageMemoryRequirements","vkGetDeviceImageMemoryRequirementsKHR",
            "vkCreateFramebuffer","vkDestroyFramebuffer","vkCreateRenderPass","vkDestroyRenderPass",
            "vkBindImageMemory","vkBindImageMemory2","vkBindImageMemory2KHR","vkAllocateMemory",
            "vkGetImageMemoryRequirements","vkGetImageMemoryRequirements2","vkGetImageMemoryRequirements2KHR",
            "vkCreateGraphicsPipelines","vkDestroyPipeline","vkCreateShaderModule","vkDestroyShaderModule",
            "vkCreatePipelineLayout","vkDestroyPipelineLayout","vkCreateDescriptorSetLayout","vkDestroyDescriptorSetLayout",
            "vkAllocateDescriptorSets","vkFreeDescriptorSets","vkCreateDescriptorPool","vkResetDescriptorPool",
            "vkDestroyDescriptorPool","vkUpdateDescriptorSets"}) if (!strcmp(pName,name)) return true;
    }
    if (!(get_device_spirv_extensions(device) & vkfix::NativeMultiview) &&
        (!strcmp(pName, "vkAllocateDescriptorSets") || !strcmp(pName, "vkFreeDescriptorSets") ||
         !strcmp(pName, "vkCreateDescriptorPool") || !strcmp(pName, "vkResetDescriptorPool") ||
         !strcmp(pName, "vkDestroyDescriptorPool") || !strcmp(pName, "vkUpdateDescriptorSets"))) return true;
    // Keep both public spellings on the same enabled backend route. Returning
    // a raw core pointer here would bypass the KHR alias on a Vulkan 1.1 device.
    if (!strcmp(pName, "vkCreateRenderPass2") || !strcmp(pName, "vkCreateRenderPass2KHR") ||
        !strcmp(pName, "vkCmdBeginRenderPass2") || !strcmp(pName, "vkCmdBeginRenderPass2KHR") ||
        !strcmp(pName, "vkCmdNextSubpass2") || !strcmp(pName, "vkCmdNextSubpass2KHR") ||
        !strcmp(pName, "vkCmdEndRenderPass2") || !strcmp(pName, "vkCmdEndRenderPass2KHR"))
        return true;
    // Viewport sign tracking must see every call; the module falls through to
    // the native command when emulation is not active.
    if (!strcmp(pName, "vkCmdSetViewport")) return true;
    if (m_negative_viewport_mod && m_negative_viewport_mod->is_enabled() &&
        static_cast<NegativeViewportModule *>(m_negative_viewport_mod)->is_device_emulating(device)) {
        if (!strcmp(pName, "vkCmdSetViewport") || !strncmp(pName, "vkCmdDraw", 9) ||
            !strcmp(pName, "vkCmdBindPipeline"))
            return true;
    }
    // Tiler scope/lifetime tracking is required even for native entry points.
    if (m_dyn_rendering_mod && m_dyn_rendering_mod->needs_tiler_tracking(device)) {
        if (!strncmp(pName, "vkCmdDraw", 9) ||
            !strncmp(pName, "vkCmdBeginRenderPass", 20) ||
            !strncmp(pName, "vkCmdEndRenderPass", 18) ||
            !strncmp(pName, "vkCmdNextSubpass", 16) ||
            !strncmp(pName, "vkCmdBeginQuery", 15) ||
            !strncmp(pName, "vkCmdEndQuery", 13) ||
            !strcmp(pName, "vkCmdBeginTransformFeedbackEXT") ||
            !strcmp(pName, "vkCmdEndTransformFeedbackEXT") ||
            !strcmp(pName, "vkCmdBeginTransformFeedback2EXT") ||
            !strcmp(pName, "vkCmdEndTransformFeedback2EXT") ||
            !strcmp(pName, "vkCmdBeginConditionalRenderingEXT") ||
            !strcmp(pName, "vkCmdEndConditionalRenderingEXT") ||
            !strcmp(pName, "vkCreateRenderPass2") || !strcmp(pName, "vkCreateRenderPass2KHR") ||
            !strcmp(pName, "vkCreateCommandPool") || !strcmp(pName, "vkResetCommandPool") ||
            !strcmp(pName, "vkDestroyCommandPool")) return true;
    }
    if (m_push_desc_mod && m_push_desc_mod->is_enabled() &&
        !m_push_desc_mod->is_device_native(device) &&
        (!strcmp(pName, "vkCmdBindDescriptorSets") ||
         !strcmp(pName, "vkCmdBindDescriptorSets2") ||
         !strcmp(pName, "vkCmdBindDescriptorSets2KHR") ||
         !strcmp(pName, "vkResetCommandPool") || !strcmp(pName, "vkDestroyCommandPool") ||
         !strcmp(pName, "vkEndCommandBuffer")))
        return true;
    // These were direct driver calls before vertex emulation introduced state tracking.
    for (const char* name : {"vkCreateBuffer", "vkDestroyBuffer", "vkDestroyShaderModule",
                            "vkResetCommandPool", "vkCreateQueryPool", "vkDestroyQueryPool",
                            "vkEndCommandBuffer", "vkCmdBindDescriptorSets", "vkCmdBindIndexBuffer",
                            "vkCmdPushConstants", "vkCmdBeginQuery", "vkCmdEndQuery",
                            "vkCmdBindDescriptorSets2", "vkCmdBindDescriptorSets2KHR",
                            "vkCmdPushConstants2", "vkCmdPushConstants2KHR",
                            "vkCmdBindIndexBuffer2", "vkCmdBindIndexBuffer2KHR",
                            "vkCmdSetPrimitiveRestartIndexEXT",
                            "vkCmdSetPrimitiveRestartEnable", "vkCmdSetPrimitiveRestartEnableEXT",
                            "vkCmdSetPrimitiveTopology", "vkCmdSetPrimitiveTopologyEXT",
                            "vkCmdSetVertexInputEXT",
                            "vkCmdBeginConditionalRenderingEXT", "vkCmdEndConditionalRenderingEXT",
                            "vkCmdDrawMultiEXT", "vkCmdDrawMultiIndexedEXT", "vkCreateShadersEXT"}) {
        if (strcmp(pName, name) == 0) return false;
    }

    // Retrieve bypass flags for this device
    DeviceBypassFlags flags;
    bool found = false;
    {
        std::shared_lock<std::shared_mutex> lock(m_table_rw_mutex);
        auto it = m_device_bypass_flags.find((uint64_t)(uintptr_t)device);
        if (it != m_device_bypass_flags.end()) {
            flags = it->second;
            found = true;
        }
    }

    if (!found) {
        // Device not yet registered or untracked: maintain layer interception for safety
        return true;
    }

    // Hot path 1: vkCmd...
    if (pName[0] == 'v' && pName[1] == 'k' && pName[2] == 'C' && pName[3] == 'm' && pName[4] == 'd') {
        const char* cmd = pName + 5; // e.g. "DrawIndexed", "BindPipeline", "PipelineBarrier2", etc.
        const char c0 = cmd[0];

        bool tbdr_active = TBDRBarrierOptimizer::get().is_enabled();

        if (!tbdr_active) {
            if (flags.bypass_draw && (c0 == 'D' || c0 == 'B')) {
                if (strcmp(cmd, "DrawIndexed") == 0 ||
                    strcmp(cmd, "Draw") == 0 ||
                    strcmp(cmd, "BindPipeline") == 0 ||
                    strcmp(cmd, "BindVertexBuffers") == 0 ||
                    strcmp(cmd, "BindVertexBuffers2") == 0 ||
                    strcmp(cmd, "BindVertexBuffers2EXT") == 0) {
                    return false; // Direct bypass! Driver native!
                }
            }
            if (flags.bypass_multi_draw && c0 == 'D') {
                if (strcmp(cmd, "DrawIndirect") == 0 ||
                    strcmp(cmd, "DrawIndexedIndirect") == 0) {
                    return false; // Direct bypass! Driver native!
                }
            }
        }
        // Pipeline barriers are intercepted for TBDR Tile flush optimization when optimizer is active
        if (c0 == 'P' && !tbdr_active) {
            if (strcmp(cmd, "PipelineBarrier") == 0) {
                return false;
            }
        }
        if (flags.bypass_sync2) {
            if (c0 == 'P' && !tbdr_active) {
                if (strcmp(cmd, "PipelineBarrier2") == 0 ||
                    strcmp(cmd, "PipelineBarrier2KHR") == 0) {
                    return false;
                }
            }
            if (c0 == 'S' || c0 == 'W') {
                if (strcmp(cmd, "SetEvent2") == 0 ||
                    strcmp(cmd, "SetEvent2KHR") == 0 ||
                    strcmp(cmd, "WaitEvents2") == 0 ||
                    strcmp(cmd, "WaitEvents2KHR") == 0 ||
                    strcmp(cmd, "WriteTimestamp2") == 0 ||
                    strcmp(cmd, "WriteTimestamp2KHR") == 0) {
                    return false;
                }
            }
        }
        if (flags.bypass_reset_event2 && c0 == 'R' &&
            (strcmp(cmd, "ResetEvent2") == 0 || strcmp(cmd, "ResetEvent2KHR") == 0)) {
            return false;
        }
        if (!tbdr_active) {
            if (flags.bypass_dynamic_rendering && (c0 == 'B' || c0 == 'E')) {
                if (strcmp(cmd, "BeginRendering") == 0 ||
                    strcmp(cmd, "BeginRenderingKHR") == 0 ||
                    strcmp(cmd, "EndRendering") == 0 ||
                    strcmp(cmd, "EndRenderingKHR") == 0) {
                    return false;
                }
            }
            if (flags.bypass_push_descriptor && c0 == 'P') {
                if (strcmp(cmd, "PushDescriptorSetKHR") == 0 ||
                    strcmp(cmd, "PushDescriptorSetWithTemplateKHR") == 0) {
                    return false;
                }
            }
            if (flags.bypass_draw_indirect_count && c0 == 'D') {
                if (strcmp(cmd, "DrawIndirectCount") == 0 ||
                    strcmp(cmd, "DrawIndirectCountKHR") == 0 ||
                    strcmp(cmd, "DrawIndirectCountAMD") == 0 ||
                    strcmp(cmd, "DrawIndexedIndirectCount") == 0 ||
                    strcmp(cmd, "DrawIndexedIndirectCountKHR") == 0 ||
                    strcmp(cmd, "DrawIndexedIndirectCountAMD") == 0) {
                    return false;
                }
            }
            if (flags.bypass_renderpass2 && (c0 == 'B' || c0 == 'N' || c0 == 'E')) {
                if (strcmp(cmd, "BeginRenderPass2") == 0 ||
                    strcmp(cmd, "BeginRenderPass2KHR") == 0 ||
                    strcmp(cmd, "NextSubpass2") == 0 ||
                    strcmp(cmd, "NextSubpass2KHR") == 0 ||
                    strcmp(cmd, "EndRenderPass2") == 0 ||
                    strcmp(cmd, "EndRenderPass2KHR") == 0) {
                    return false;
                }
            }
            if (flags.bypass_device_group && (c0 == 'S' || c0 == 'D')) {
                if (strcmp(cmd, "SetDeviceMask") == 0 ||
                    strcmp(cmd, "SetDeviceMaskKHR") == 0 ||
                    strcmp(cmd, "DispatchBase") == 0 ||
                    strcmp(cmd, "DispatchBaseKHR") == 0) {
                    return false;
                }
            }
        }
        return true;
    }

    // Queue submissions:
    if (flags.bypass_submit2 && flags.bypass_timeline) {
        if (strcmp(pName, "vkQueueSubmit2") == 0 ||
            strcmp(pName, "vkQueueSubmit2KHR") == 0) {
            return false;
        }
    }

    // Timeline Semaphores:
    if (flags.bypass_timeline) {
        if (strcmp(pName, "vkWaitSemaphores") == 0 ||
            strcmp(pName, "vkWaitSemaphoresKHR") == 0 ||
            strcmp(pName, "vkSignalSemaphore") == 0 ||
            strcmp(pName, "vkSignalSemaphoreKHR") == 0 ||
            strcmp(pName, "vkGetSemaphoreCounterValue") == 0 ||
            strcmp(pName, "vkGetSemaphoreCounterValueKHR") == 0) {
            return false;
        }
    }

    // Buffer Device Address:
    if (flags.bypass_bda) {
        if (strcmp(pName, "vkGetBufferDeviceAddress") == 0 ||
            strcmp(pName, "vkGetBufferDeviceAddressKHR") == 0 ||
            strcmp(pName, "vkGetBufferDeviceAddressEXT") == 0) {
            return false;
        }
    }

    // Host Query Reset:
    if (flags.bypass_host_query_reset) {
        if (strcmp(pName, "vkResetQueryPool") == 0 ||
            strcmp(pName, "vkResetQueryPoolEXT") == 0) {
            return false;
        }
    }

    // RenderPass2 creation:
    if (flags.bypass_renderpass2) {
        if (strcmp(pName, "vkCreateRenderPass2") == 0 ||
            strcmp(pName, "vkCreateRenderPass2KHR") == 0) {
            return false;
        }
    }

    return true; // Keep intercepting for non-bypassed commands
}

std::shared_ptr<const DeviceDispatchTable> LayerManager::get_dispatch_table_slow(VkDevice device) {
    {
        std::shared_lock<std::shared_mutex> lock(m_table_rw_mutex);
        auto it = m_device_tables.find((uint64_t)(uintptr_t)device);
        if (it != m_device_tables.end()) {
            return it->second;
        }
    }
    if (device != VK_NULL_HANDLE) {
        init_device_dispatch_table(device);
        std::shared_lock<std::shared_mutex> lock(m_table_rw_mutex);
        auto it = m_device_tables.find((uint64_t)(uintptr_t)device);
        if (it != m_device_tables.end()) {
            return it->second;
        }
    }
    static const auto s_empty = std::make_shared<const DeviceDispatchTable>();
    return s_empty;
}

VkDevice LayerManager::get_device_for_cmd_slow(VkCommandBuffer cmd) {
    return m_execution.command_device(cmd);
}
VkDevice LayerManager::get_device_for_queue_slow(VkQueue queue) {
    return m_execution.queue_device(queue);
}

void LayerManager::add_emulated_device(VkDevice device) {
    m_devices.enable_compatibility(device);
}
void LayerManager::remove_emulated_device(VkDevice device) {
    m_devices.disable_compatibility(device);
}

void LayerManager::set_device_max_spirv_version(VkDevice device, uint32_t version) { m_shader_devices.set_version(device,version); }

uint32_t LayerManager::get_device_max_spirv_version(VkDevice device) { return m_shader_devices.get(device).max_spirv_version; }

uint32_t LayerManager::get_device_spirv_extensions(VkDevice device) { return m_shader_devices.get(device).native_routes; }
bool LayerManager::uses_software_multiview(VkDevice device) { return m_shader_devices.get(device).software_multiview; }

vkfix::SubgroupBroadcastSupport LayerManager::get_device_subgroup_broadcast(VkDevice device) { return m_shader_devices.get(device).broadcast; }

bool LayerManager::should_prune_uniform_members(VkDevice device) {
    return m_device_repairs.get(device).uniform_members.enabled;
}
bool LayerManager::should_dedup_sampler_aliases(VkDevice device) {
    return m_device_repairs.get(device).sampler_aliases.enabled;
}
bool LayerManager::should_repair_msaa_array_resolve(VkDevice device) {
    return m_device_repairs.get(device).msaa_array_resolve.enabled;
}

VkResult LayerManager::dispatch_enumerate_device_extensions(VkPhysicalDevice physical, const char* layer, uint32_t* count, VkExtensionProperties* properties) {
    return vkfix::runtime::PhysicalQueries(physical_query_context(physical)).extensions(layer,count,properties);
}

void LayerManager::dispatch_get_physical_device_features(VkPhysicalDevice physical, VkPhysicalDeviceFeatures* features) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).features(features);
}

void LayerManager::dispatch_get_physical_device_features2(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* features) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).features2(features);
}

void LayerManager::dispatch_get_physical_device_properties2(VkPhysicalDevice physical, VkPhysicalDeviceProperties2* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).properties2(properties);
}

void LayerManager::dispatch_get_physical_device_properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).properties(properties);
}

static VKAPI_ATTR VkResult VKAPI_CALL inventory_public_extensions(VkPhysicalDevice physical, const char* layer, uint32_t* count, VkExtensionProperties* values) {
    return LayerManager::get().dispatch_enumerate_device_extensions(physical,layer,count,values);
}
vkfix::runtime::InstanceLifecycleContext LayerManager::instance_lifecycle_context() {
    init_real_vulkan();
    static std::atomic<uint32_t> loader_version{0};
    vkfix::runtime::InstanceLifecycleContext context;
    context.resolve = [](void*, VkInstance instance, const char* name) { return get_real_proc(instance,VK_NULL_HANDLE,name); };
    context.loader_version = &loader_version; context.instances = &vkfix::state::InstanceState::get();
    context.promote_version = claim_vulkan_1_2(); context.device_group_module = m_device_group_mod;
    context.public_device_extensions = inventory_public_extensions;
    context.prepare_capture = [](void*) { auto& capture = RenderDocManager::get(); capture.init(); return capture.is_available(); };
    context.destroy_capture = [](void*, VkInstance instance) { RenderDocManager::get().on_instance_destroyed(instance); };
    context.publish_instance = [](void*, VkInstance instance) { set_last_instance(instance); };
    context.retire_instance = [](void*, VkInstance instance) { if (get_last_instance() == instance) set_last_instance(VK_NULL_HANDLE); };
    return context;
}

static void* resolve_physical_instance_proc(void*, VkInstance instance, const char* name) {
    if (auto resolver = get_real_instance_proc_addr())
        return reinterpret_cast<void*>(resolver(instance, name));
    return get_real_proc(instance, VK_NULL_HANDLE, name);
}

vkfix::runtime::PhysicalQueryContext LayerManager::physical_query_context(VkPhysicalDevice physical) {
    vkfix::runtime::PhysicalQueryContext context;
    context.physical = physical;
    if (const auto owner = vkfix::native_physical_query_context(physical)) {
        context.instance = owner->instance;
        context.query_route = owner->query2;
        context.external_memory = owner->external_memory;
        context.external_fence = owner->external_fence;
        context.external_semaphore = owner->external_semaphore;
    } else {
        context.instance = vkfix::native_instance_for_physical(physical);
        if (!context.instance) context.instance = get_last_instance();
    }
    context.provider_context = context.instance;
    context.resolve = resolve_physical_instance_proc;
    context.modules = &m_modules;
    return context;
}

static VKAPI_ATTR void VKAPI_CALL query_public_features_for_create(VkPhysicalDevice physical,
                                                       VkPhysicalDeviceFeatures2* features) {
    LayerManager::get().dispatch_get_physical_device_features2(physical, features);
}

vkfix::runtime::DeviceLifecycleContext LayerManager::device_lifecycle_context(VkPhysicalDevice physical) {
    vkfix::runtime::DeviceLifecycleContext context;
    context.physical = physical; context.instance = vkfix::native_instance_for_physical(physical);
    if (!context.instance) context.instance = get_last_instance();
    context.provider_context = context.instance; context.resolve_device = resolve_native_device_proc;
    context.resolve_instance = resolve_physical_instance_proc;
    context.instance_proc = get_real_instance_proc_addr(); context.public_features = query_public_features_for_create;
    context.modules = &m_modules; context.timeline_module = m_timeline_mod;
    context.renderpass2_module = m_renderpass2_mod; context.template_module = m_desc_template_mod;
    context.scheduler = &vkfix::TimelineScheduler::get(); context.identities = &m_devices; context.execution = &m_execution;
    context.shaders = &m_shader_devices; context.swapchains = &m_swapchains; context.repairs = &m_device_repairs; context.device_count = &m_device_count; context.owner = this;
    context.initialize_dispatch = [](void* owner, VkDevice device, uint32_t api, const std::vector<const char*>& names, const VkAllocationCallbacks* allocator) {
        static_cast<LayerManager*>(owner)->init_device_dispatch_table(device,api,names,allocator);
    };
    context.native_dispatch = [](void* owner, VkDevice device) { return &static_cast<LayerManager*>(owner)->get_dispatch_table(device); };
    context.update_bypass = [](void* owner, VkDevice device) { static_cast<LayerManager*>(owner)->update_device_bypass_flags(device); };
    context.remove_dispatch = [](void* owner, VkDevice device) {
        auto& manager = *static_cast<LayerManager*>(owner);
        manager.remove_device_bypass_flags(device); manager.remove_device_dispatch_table(device);
    };
    return context;
}

VkResult LayerManager::dispatch_create_device(VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator, VkDevice* device) {
    return vkfix::runtime::DeviceLifecycle(device_lifecycle_context(physical)).create(info,allocator,device);
}

void LayerManager::dispatch_destroy_device(VkDevice device, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::DeviceLifecycle(device_lifecycle_context(get_physical_device_for(device))).destroy(device,allocator);
}

vkfix::runtime::PipelinePreparationDevice LayerManager::pipeline_preparation_device(VkDevice device) {
    const auto policy = image_command_policy(device);
    return {device,policy.native_routes,policy.replay_attachments,m_dyn_rendering_mod,
        prepare_shader,retire_shader,prepare_graphics,retire_pipeline,submit_graphics,submit_compute};
}
VkResult LayerManager::create_graphics_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return vkfix::runtime::PipelinePreparation(pipeline_preparation_device(device)).create_graphics(cache,count,infos,allocator,pipelines);
}
VkResult LayerManager::create_compute_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return vkfix::runtime::PipelinePreparation(pipeline_preparation_device(device)).create_compute(cache,count,infos,allocator,pipelines);
}

vkfix::runtime::ShaderResourceDevice LayerManager::shader_resource_device(VkDevice device) {
    vkfix::runtime::ShaderResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.max_spirv_version = get_device_max_spirv_version(device);
    context.broadcast = get_device_subgroup_broadcast(device);
    context.prune_uniform_members = should_prune_uniform_members(device);
    context.dedup_sampler_aliases = should_dedup_sampler_aliases(device);
    return context;
}
VkResult LayerManager::dispatch_create_shader_module(VkDevice device, const VkShaderModuleCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkShaderModule* out) {
    return vkfix::runtime::ShaderResources(shader_resource_device(device)).create(info,allocator,out);
}
void LayerManager::dispatch_destroy_shader_module(VkDevice device, VkShaderModule module,
    const VkAllocationCallbacks* allocator) {
    vkfix::runtime::ShaderResources(shader_resource_device(device)).destroy(module,allocator);
}

vkfix::runtime::PipelineResourceDevice LayerManager::pipeline_resource_device(VkDevice device) {
    vkfix::runtime::PipelineResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.compatibility_enabled = is_emulated_device(device);
    context.fill_module = m_fill_mode_mod; context.divisor_module = m_divisor_mod; context.rendering_module = m_dyn_rendering_mod;
    context.viewport_module = m_negative_viewport_mod; context.dispatch_module = m_dispatch_base_mod; context.observers = &m_modules;
    return context;
}
VkResult LayerManager::dispatch_create_graphics_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count, const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return vkfix::runtime::PipelineResources(pipeline_resource_device(device)).create_graphics(cache,count,infos,allocator,pipelines);
}
VkResult LayerManager::dispatch_create_compute_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    return vkfix::runtime::PipelineResources(pipeline_resource_device(device)).create_compute(cache,count,infos,allocator,pipelines);
}
VkResult LayerManager::dispatch_create_pipeline_cache(VkDevice device, const VkPipelineCacheCreateInfo* info, const VkAllocationCallbacks* allocator, VkPipelineCache* cache) {
    return vkfix::runtime::PipelineResources(pipeline_resource_device(device)).create_cache(info,allocator,cache);
}
void LayerManager::dispatch_destroy_pipeline_cache(VkDevice device, VkPipelineCache cache, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::PipelineResources(pipeline_resource_device(device)).destroy_cache(cache,allocator);
}
VkResult LayerManager::dispatch_get_pipeline_cache_data(VkDevice device, VkPipelineCache cache, size_t* size, void* data) {
    return vkfix::runtime::PipelineResources(pipeline_resource_device(device)).cache_data(cache,size,data);
}
VkResult LayerManager::dispatch_merge_pipeline_caches(VkDevice device, VkPipelineCache cache, uint32_t count, const VkPipelineCache* sources) {
    return vkfix::runtime::PipelineResources(pipeline_resource_device(device)).merge_caches(cache,count,sources);
}

vkfix::runtime::DescriptorResourceDevice LayerManager::descriptor_resource_device(VkDevice device) {
    vkfix::runtime::DescriptorResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    const auto attachments = image_command_policy(device);
    context.replay_layouts = attachments.replay_attachments;
    context.translate_image_layouts = attachments.legacy_layouts;
    context.replay_vertex_stores = VertexStoreEmulator::get().enabled(device);
    context.push_module = m_push_desc_mod; context.dispatch_module = m_dispatch_base_mod; context.template_module = m_desc_template_mod; context.maintenance_module = m_maintenance_mod;
    context.create_private_layout = multiview_layout_create; context.destroy_private_layout = multiview_layout_destroy;
    return context;
}
VkResult LayerManager::dispatch_allocate_descriptor_sets(VkDevice device, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* sets) {
    return vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).allocate_sets(info,sets);
}
VkResult LayerManager::dispatch_create_descriptor_pool(VkDevice device, const VkDescriptorPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorPool* pool) {
    return vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).create_pool(info,allocator,pool);
}
void LayerManager::dispatch_destroy_descriptor_pool(VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).destroy_pool(pool,allocator);
}
VkResult LayerManager::dispatch_free_descriptor_sets(VkDevice device, VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets) {
    return vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).free_sets(pool,count,sets);
}
VkResult LayerManager::dispatch_reset_descriptor_pool(VkDevice device, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
    return vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).reset_pool(pool,flags);
}
void LayerManager::dispatch_update_descriptor_sets(VkDevice device, uint32_t wc, const VkWriteDescriptorSet* writes, uint32_t cc, const VkCopyDescriptorSet* copies) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).update(wc,writes,cc,copies);
}
void LayerManager::dispatch_update_template_descriptors_native(VkDevice device, uint32_t wc, const VkWriteDescriptorSet* writes, uint32_t cc, const VkCopyDescriptorSet* copies) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).update_template_native(wc,writes,cc,copies);
}
VkResult LayerManager::dispatch_create_descriptor_set_layout(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorSetLayout* layout) {
    return vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).create_set_layout(info,allocator,layout);
}
void LayerManager::dispatch_destroy_descriptor_set_layout(VkDevice device, VkDescriptorSetLayout layout, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).destroy_set_layout(layout,allocator);
}
VkResult LayerManager::dispatch_create_pipeline_layout(VkDevice device, const VkPipelineLayoutCreateInfo* info, const VkAllocationCallbacks* allocator, VkPipelineLayout* layout, bool internal_multiview) {
    return vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).create_pipeline_layout(info,allocator,layout,internal_multiview);
}
void LayerManager::dispatch_destroy_pipeline_layout(VkDevice device, VkPipelineLayout layout, const VkAllocationCallbacks* allocator, bool internal_multiview) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).destroy_pipeline_layout(layout,allocator,internal_multiview);
}

static VkDevice binding_command_device(void* owner, VkCommandBuffer command) {
    return static_cast<LayerManager*>(owner)->get_device_for_cmd(command);
}
static vkfix::runtime::CommandBackend draw_command_backend(void* owner, VkCommandBuffer command) {
    auto& manager = *static_cast<LayerManager*>(owner);
    const auto device = manager.get_device_for_cmd(command);
    return {device,&manager.get_dispatch_table(device)};
}
static void* command_native_proc(void* owner, VkDevice device, const char* name) {
    auto& manager = *static_cast<LayerManager*>(owner);
    const auto physical = manager.get_physical_device_for(device);
    const auto instance = vkfix::native_instance_for_physical(physical);
    return get_real_proc(instance ? instance : get_last_instance(),device,name);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw(VkCommandBuffer command, uint32_t count, uint32_t instances, uint32_t first, uint32_t first_instance) {
    LayerManager::get().dispatch_cmd_draw(command,count,instances,first,first_instance);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw_indexed(VkCommandBuffer command, uint32_t count, uint32_t instances, uint32_t first, int32_t vertex_offset, uint32_t first_instance) {
    LayerManager::get().dispatch_cmd_draw_indexed(command,count,instances,first,vertex_offset,first_instance);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw_indirect(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride) {
    LayerManager::get().dispatch_cmd_draw_indirect(command,buffer,offset,count,stride);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw_indexed_indirect(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride) {
    LayerManager::get().dispatch_cmd_draw_indexed_indirect(command,buffer,offset,count,stride);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw_indirect_byte_count(VkCommandBuffer cmd, uint32_t instances,
    uint32_t first_instance, VkBuffer counter, VkDeviceSize offset, uint32_t counter_offset, uint32_t stride) {
    LayerManager::get().dispatch_cmd_draw_indirect_byte_count(cmd, instances, first_instance, counter,
                                                             offset, counter_offset, stride);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw_indirect_byte_count_address(VkCommandBuffer cmd, uint32_t instances,
    uint32_t first_instance, const VkBindTransformFeedbackBuffer2InfoEXT* counter, uint32_t counter_offset, uint32_t stride) {
    LayerManager::get().dispatch_cmd_draw_indirect_byte_count_address(cmd, instances, first_instance, counter,
                                                                     counter_offset, stride);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw_indirect_count(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer counter, VkDeviceSize counter_offset, uint32_t count, uint32_t stride) {
    LayerManager::get().dispatch_cmd_draw_indirect_count(command,buffer,offset,counter,counter_offset,count,stride);
}
static VKAPI_ATTR void VKAPI_CALL replay_draw_indexed_indirect_count(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer counter, VkDeviceSize counter_offset, uint32_t count, uint32_t stride) {
    LayerManager::get().dispatch_cmd_draw_indexed_indirect_count(command,buffer,offset,counter,counter_offset,count,stride);
}
vkfix::runtime::DrawCommandsContext LayerManager::draw_commands_context() {
    static_assert(kBypassDraw == vkfix::runtime::DirectDrawBypass && kBypassMultiDraw == vkfix::runtime::MultiDrawBypass);
    vkfix::runtime::DrawCommandsContext context;
    context.owner = this; context.backend_for_command = draw_command_backend; context.resolve_proc = command_native_proc;
    context.bypass = &m_single_device_bypass; context.rendering_module = m_dyn_rendering_mod;
    context.viewport_module = m_negative_viewport_mod; context.divisor_module = m_divisor_mod;
    context.multi_draw_module = m_multi_draw_indirect_mod; context.indirect_count_module = m_draw_indirect_count_mod;
    context.dispatch_module = m_dispatch_base_mod; context.device_group_module = m_device_group_mod;
    return context;
}

static VKAPI_ATTR void VKAPI_CALL replay_bind_pipeline(VkCommandBuffer command, VkPipelineBindPoint point, VkPipeline pipeline) {
    LayerManager::get().dispatch_cmd_bind_pipeline(command,point,pipeline);
}
static VKAPI_ATTR void VKAPI_CALL replay_set_viewport(VkCommandBuffer command, uint32_t first, uint32_t count, const VkViewport* values) {
    LayerManager::get().dispatch_cmd_set_viewport(command,first,count,values);
}
static VKAPI_ATTR void VKAPI_CALL replay_bind_vertices(VkCommandBuffer command, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    LayerManager::get().dispatch_cmd_bind_vertex_buffers(command,first,count,buffers,offsets);
}
static VKAPI_ATTR void VKAPI_CALL replay_bind_sets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count, const VkDescriptorSet* sets, uint32_t dynamic_count, const uint32_t* offsets) {
    LayerManager::get().dispatch_cmd_bind_sets(cmd,point,layout,first,count,sets,dynamic_count,offsets);
}
static VKAPI_ATTR void VKAPI_CALL replay_bind_index(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    LayerManager::get().dispatch_cmd_bind_index(cmd,buffer,offset,type);
}
static VKAPI_ATTR void VKAPI_CALL replay_push_constants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* data) {
    LayerManager::get().dispatch_cmd_push_constants(cmd,layout,stages,offset,size,data);
}
vkfix::runtime::BindingCommandsContext LayerManager::binding_commands_context() {
    vkfix::runtime::BindingCommandsContext context;
    context.owner = this; context.backend_for_command = draw_command_backend; context.resolve_proc = command_native_proc;
    context.device_for_command = binding_command_device; context.bypass = &m_single_device_bypass;
    context.dispatch_module = m_dispatch_base_mod; context.viewport_module = m_negative_viewport_mod;
    context.divisor_module = m_divisor_mod; context.push_module = m_push_desc_mod; context.template_module = m_desc_template_mod;
    context.apply_viewport_count = [](IVulkanLayerModule* viewport, VkCommandBuffer cmd, uint32_t count,
                                      const VkViewport* values, PFN_vkCmdSetViewportWithCount native) {
        return static_cast<NegativeViewportModule*>(viewport)->apply_viewports(cmd, 0, count, values, native);
    };
    return context;
}

static VKAPI_ATTR void VKAPI_CALL replay_clear_attachments(VkCommandBuffer command, uint32_t count,
    const VkClearAttachment* attachments, uint32_t rect_count, const VkClearRect* rects) {
    LayerManager::get().dispatch_cmd_clear_attachments(command,count,attachments,rect_count,rects);
}
static VKAPI_ATTR void VKAPI_CALL replay_timestamp(VkCommandBuffer command, VkPipelineStageFlagBits stage, VkQueryPool pool, uint32_t query) {
    LayerManager::get().dispatch_cmd_write_timestamp(command,stage,pool,query);
}
vkfix::policy::ImageCommandPolicy LayerManager::image_command_policy(VkDevice device) {
    const auto state = m_shader_devices.get(device);
    return vkfix::policy::image_command_policy(state.max_spirv_version,state.native_routes,state.software_multiview);
}
vkfix::runtime::ImageCommandContext LayerManager::image_command_context() {
    vkfix::runtime::ImageCommandContext context;
    context.owner = this; context.backend_for_command = draw_command_backend; context.resolve_proc = command_native_proc;
    context.device_for_command = binding_command_device; context.execution = &m_execution;
    context.backend_for_device = [](void* owner, VkDevice device) { return &static_cast<LayerManager*>(owner)->get_dispatch_table(device); };
    context.policy_for_device = [](void* owner, VkDevice device) { return static_cast<LayerManager*>(owner)->image_command_policy(device); };
    context.physical_for_device = [](void* owner, VkDevice device) { return static_cast<LayerManager*>(owner)->get_physical_device_for(device); };
    return context;
}
vkfix::runtime::SynchronizationCommandsContext LayerManager::synchronization_commands_context() {
    vkfix::runtime::SynchronizationCommandsContext context;
    static_cast<vkfix::runtime::ImageCommandContext&>(context) = image_command_context();
    context.synchronization_module = m_sync2_mod;
    context.invalidate_secondary_state = [](void* owner, VkCommandBuffer command) {
        auto& manager = *static_cast<LayerManager*>(owner);
        if (auto* viewport = static_cast<NegativeViewportModule*>(manager.m_negative_viewport_mod))
            viewport->forget_recording(command);
        if (auto* dispatch = static_cast<DispatchBaseModule*>(manager.m_dispatch_base_mod))
            dispatch->forget_bound_pipeline(command);
    };
    return context;
}

vkfix::runtime::RenderPassResourceDevice LayerManager::render_pass_resource_device(VkDevice device) {
    vkfix::runtime::RenderPassResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.max_spirv_version = get_device_max_spirv_version(device);
    context.legacy_layouts = image_command_policy(device).legacy_layouts;
    context.rendering_module = m_dyn_rendering_mod; context.renderpass2_module = m_renderpass2_mod;
    return context;
}
vkfix::runtime::RenderingCommandsContext LayerManager::rendering_commands_context() {
    vkfix::runtime::RenderingCommandsContext context;
    static_cast<vkfix::runtime::ImageCommandContext&>(context) = image_command_context();
    context.rendering_module = m_dyn_rendering_mod; context.renderpass2_module = m_renderpass2_mod;
    return context;
}

static void queue_post_present(VkDevice device, VkResult result) {
    RenderDocManager::get().on_post_present(device,result);
}
vkfix::runtime::QueueExecutionDevice LayerManager::queue_execution_device(VkDevice device) {
    vkfix::runtime::QueueExecutionDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.execution = &m_execution; context.scheduler = &vkfix::TimelineScheduler::get();
    context.timeline_module = m_timeline_mod; context.synchronization_module = m_sync2_mod;
    context.push_module = m_push_desc_mod; context.swapchain_module = m_swapchain_mod;
    context.widen_attachment_stages = image_command_policy(device).volume_sync();
    context.post_present = queue_post_present;
    return context;
}
VkResult LayerManager::dispatch_queue_bind_sparse(VkQueue queue, uint32_t count, const VkBindSparseInfo* infos, VkFence fence) {
    return vkfix::runtime::QueueExecution(queue_execution_device(get_device_for_queue(queue))).bind_sparse(queue,count,infos,fence);
}
VkResult LayerManager::dispatch_get_fence_status(VkDevice device, VkFence fence) {
    return vkfix::runtime::QueueExecution(queue_execution_device(device)).fence_status(fence);
}
VkResult LayerManager::dispatch_wait_for_fences(VkDevice device, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t timeout) {
    return vkfix::runtime::QueueExecution(queue_execution_device(device)).wait_fences(count,fences,all,timeout);
}

vkfix::runtime::CommandResourceDevice LayerManager::command_resource_device(VkDevice device) {
    vkfix::runtime::CommandResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.execution = &m_execution; context.observers = &m_modules;
    context.rendering_module = m_dyn_rendering_mod; context.dispatch_module = m_dispatch_base_mod;
    context.push_module = m_push_desc_mod; context.maintenance_module = m_maintenance_mod;
    context.replay_attachments = image_command_policy(device).replay_attachments;
    context.replay = {multiview_begin_native,multiview_end_native,multiview_barrier_native,
        should_repair_msaa_array_resolve(device) && context.native->CmdResolveImage ? multiview_resolve_native : nullptr,
        context.physical,attachment_requirements,multiview_begin2_native,multiview_end2_native,context.native->CmdCopyImage};
    return context;
}
VkResult LayerManager::dispatch_allocate_command_buffers(VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* buffers) {
    return vkfix::runtime::CommandResources(command_resource_device(device)).allocate(info,buffers);
}
void LayerManager::dispatch_free_command_buffers(VkDevice device, VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    vkfix::runtime::CommandResources(command_resource_device(device)).free(pool,count,buffers);
}
VkResult LayerManager::dispatch_begin_command_buffer(VkCommandBuffer command, const VkCommandBufferBeginInfo* info) {
    return vkfix::runtime::CommandResources(command_resource_device(get_device_for_cmd(command))).begin(command,info);
}
VkResult LayerManager::dispatch_reset_command_buffer(VkCommandBuffer command, VkCommandBufferResetFlags flags) {
    return vkfix::runtime::CommandResources(command_resource_device(get_device_for_cmd(command))).reset(command,flags);
}
VkResult LayerManager::dispatch_end_command_buffer(VkCommandBuffer command) {
    return vkfix::runtime::CommandResources(command_resource_device(get_device_for_cmd(command))).end(command);
}
VkResult LayerManager::dispatch_create_command_pool(VkDevice device, const VkCommandPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkCommandPool* pool) {
    return vkfix::runtime::CommandResources(command_resource_device(device)).create_pool(info,allocator,pool);
}
void LayerManager::dispatch_destroy_command_pool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::CommandResources(command_resource_device(device)).destroy_pool(pool,allocator);
}
VkResult LayerManager::dispatch_reset_command_pool(VkDevice device, VkCommandPool pool, VkCommandPoolResetFlags flags) {
    return vkfix::runtime::CommandResources(command_resource_device(device)).reset_pool(pool,flags);
}

VkResult LayerManager::dispatch_create_descriptor_update_template(VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorUpdateTemplate* handle) {
    return vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).create_template(info,allocator,handle);
}
void LayerManager::dispatch_destroy_descriptor_update_template(VkDevice device, VkDescriptorUpdateTemplate handle, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).destroy_template(handle,allocator);
}

VkResult LayerManager::command_recording_error(VkCommandBuffer cmd) {
    return vkfix::runtime::CommandResources(command_resource_device(get_device_for_cmd(cmd))).recording_error(cmd);
}

void LayerManager::track_descriptor_binding(VkCommandBuffer command, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count) {
    vkfix::runtime::BindingCommands(binding_commands_context()).track_descriptor_binding(command,point,layout,first,count);
}

void LayerManager::remember_command_pool_family(VkDevice device, VkCommandPool pool, uint32_t family) {
    vkfix::runtime::CommandResources(command_resource_device(device)).remember_pool(pool,family);
}
void LayerManager::track_command_pool_reset(VkDevice device, VkCommandPool pool, bool destroyed) {
    vkfix::runtime::CommandResources(command_resource_device(device)).retire_pool(pool,destroyed);
}

void LayerManager::dispatch_cmd_push_descriptor_set(VkCommandBuffer command, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t set, uint32_t count, const VkWriteDescriptorSet* writes) {
    vkfix::runtime::BindingCommands(binding_commands_context()).push_descriptors(command,point,layout,set,count,writes);
}

static VKAPI_ATTR void VKAPI_CALL push_template_writes(VkCommandBuffer command, VkPipelineBindPoint point,
    VkPipelineLayout layout, uint32_t set, uint32_t count, const VkWriteDescriptorSet* writes) {
    LayerManager::get().dispatch_cmd_push_descriptor_set(command, point, layout, set, count, writes);
}

void LayerManager::dispatch_cmd_push_descriptor_set_with_template(VkCommandBuffer command, VkDescriptorUpdateTemplate handle, VkPipelineLayout layout, uint32_t set, const void* data) {
    vkfix::runtime::BindingCommands(binding_commands_context()).push_template(command,handle,layout,set,data,push_template_writes);
}

vkfix::runtime::DeviceContext LayerManager::resource_device(VkDevice device) {
    const auto physical = get_physical_device_for(device);
    const auto owner = vkfix::native_instance_for_physical(physical);
    const auto instance = owner ? owner : get_last_instance();
    return {device,physical,instance,&get_dispatch_table(device),get_device_spirv_extensions(device),
        resolve_native_device_proc,instance,get_real_instance_proc_addr()};
}
static uint32_t preferred_present_images(void*) { return vkfix::preferred_swapchain_images(getenv("VULKAN_FIX_SWAPCHAIN_MIN_IMAGES")); }
vkfix::runtime::SwapchainDevice LayerManager::swapchain_device(VkDevice device) {
    vkfix::runtime::SwapchainDevice context;
    context.device = device; context.owner = this; context.resolve = command_native_proc;
    context.lookup_dispatch = [](void* owner, VkDevice target) { return &static_cast<LayerManager*>(owner)->get_dispatch_table(target); };
    context.metadata = &m_swapchains; context.module = m_swapchain_mod;
    context.observers = &m_modules; context.observers_mutex = &m_modules_mutex;
    context.track_images = [](void* owner, VkDevice target) {
        const auto state = static_cast<LayerManager*>(owner)->m_shader_devices.get(target);
        return !(state.native_routes & vkfix::NativeMultiview) || VertexStoreEmulator::get().enabled(target) ||
            vkfix::policy::image_command_policy(state.max_spirv_version,state.native_routes,state.software_multiview).replay_attachments;
    };
    context.preferred_images = preferred_present_images;
    return context;
}
vkfix::runtime::SurfaceContext LayerManager::surface_context(VkInstance instance, VkPhysicalDevice physical) {
    if (!instance && physical) instance = vkfix::native_instance_for_physical(physical);
    if (!instance) instance = get_last_instance();
    return {instance,physical,nullptr,
        [](void*, VkInstance owner, const char* name) { return get_real_proc(owner,VK_NULL_HANDLE,name); },
        m_swapchain_mod,preferred_present_images};
}
vkfix::runtime::DeviceAddressContext LayerManager::device_address_context(VkDevice device) {
    return {device,this,m_bda_mod,nullptr,
        [](void* owner, VkDevice target) { return &static_cast<LayerManager*>(owner)->get_dispatch_table(target); }};
}
static VKAPI_ATTR void VKAPI_CALL replay_query_begin(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags) {
    LayerManager::get().dispatch_query_begin(cmd,pool,query,flags);
}
static VKAPI_ATTR void VKAPI_CALL replay_query_end(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query) {
    LayerManager::get().dispatch_query_end(cmd,pool,query);
}
static VKAPI_ATTR void VKAPI_CALL replay_device_mask(VkCommandBuffer command, uint32_t mask) { LayerManager::get().dispatch_cmd_set_device_mask(command,mask); }
vkfix::runtime::QueryCommandsContext LayerManager::query_commands_context() {
    vkfix::runtime::QueryCommandsContext context;
    context.owner = this; context.backend_for_command = draw_command_backend; context.resolve_proc = command_native_proc;
    context.device_for_command = binding_command_device; context.rendering_module = m_dyn_rendering_mod;
    return context;
}
vkfix::runtime::DebugToolsContext LayerManager::debug_tools_context() {
    vkfix::runtime::DebugToolsContext context;
    context.owner = this; context.backend_for_command = draw_command_backend;
    context.backend_for_device = [](void* owner, VkDevice device) { return &static_cast<LayerManager*>(owner)->get_dispatch_table(device); };
    context.resolve_instance = [](void*, VkInstance instance, const char* name) { return get_real_proc(instance,VK_NULL_HANDLE,name); };
    return context;
}
vkfix::runtime::DeviceGroupResourceDevice LayerManager::device_group_resource_device(VkDevice device) {
    vkfix::runtime::DeviceGroupResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device); context.module = m_device_group_mod;
    return context;
}
vkfix::runtime::HostSyncDevice LayerManager::host_sync_device(VkDevice device) {
    vkfix::runtime::HostSyncDevice context;
    // Submission conversion may classify many semaphores before touching the
    // driver. Resolve its dispatch table only after a timeline module declines.
    context.device = device; context.timeline_module = m_timeline_mod;
    context.resolve = command_native_proc; context.resolver_context = this;
    context.dispatch_owner = this;
    context.lookup_dispatch = [](void* owner, VkDevice target) { return &static_cast<LayerManager*>(owner)->get_dispatch_table(target); };
    return context;
}
vkfix::runtime::SamplerResourceDevice LayerManager::sampler_resource_device(VkDevice device) {
    vkfix::runtime::SamplerResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.anisotropy_module = m_sampler_anisotropy_mod;
    return context;
}
vkfix::runtime::QueryResourceDevice LayerManager::query_resource_device(VkDevice device) {
    vkfix::runtime::QueryResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.reset_module = m_host_query_reset_mod;
    return context;
}
vkfix::runtime::ImageResourceDevice LayerManager::image_resource_device(VkDevice device) {
    vkfix::runtime::ImageResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.vertex_stores = VertexStoreEmulator::get().enabled(device);
    context.replay_attachments = image_command_policy(device).replay_attachments || context.vertex_stores;
    context.software_multiview = uses_software_multiview(device);
    context.repair_msaa_resolve = should_repair_msaa_array_resolve(device);
    context.attachment_requirements = attachment_requirements;
    context.observer = m_dyn_rendering_mod;
    return context;
}
vkfix::runtime::MemoryResourceDevice LayerManager::memory_resource_device(VkDevice device) {
    vkfix::runtime::MemoryResourceDevice context;
    static_cast<vkfix::runtime::DeviceContext&>(context) = resource_device(device);
    context.bind_module = m_bind_mem2_mod; context.requirements_module = m_get_mem_reqs2_mod;
    return context;
}
VkResult LayerManager::dispatch_create_image(VkDevice device, const VkImageCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkImage* image) {
    return vkfix::runtime::ImageResources(image_resource_device(device)).create_image(info,allocator,image);
}
void LayerManager::dispatch_get_device_image_memory_requirements(VkDevice device,
    const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* output) {
    vkfix::runtime::ImageResources(image_resource_device(device)).device_requirements(info, output);
}
void LayerManager::dispatch_destroy_image(VkDevice device, VkImage image, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::ImageResources(image_resource_device(device)).destroy_image(image,allocator);
}
VkResult LayerManager::dispatch_create_image_view(VkDevice device, const VkImageViewCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkImageView* view) {
    return vkfix::runtime::ImageResources(image_resource_device(device)).create_view(info,allocator,view);
}
void LayerManager::dispatch_destroy_image_view(VkDevice device, VkImageView view, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::ImageResources(image_resource_device(device)).destroy_view(view,allocator);
}

VkResult LayerManager::dispatch_create_sampler(VkDevice device, const VkSamplerCreateInfo* info, const VkAllocationCallbacks* allocator, VkSampler* sampler) {
    return vkfix::runtime::SamplerResources(sampler_resource_device(device)).create(info,allocator,sampler);
}

void LayerManager::dispatch_destroy_sampler(VkDevice device, VkSampler sampler, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::SamplerResources(sampler_resource_device(device)).destroy(sampler,allocator);
}

void LayerManager::dispatch_cmd_begin_rendering(VkCommandBuffer command, const VkRenderingInfo* info) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).begin(command,info);
}

void LayerManager::dispatch_cmd_end_rendering(VkCommandBuffer command) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).end(command);
}

void LayerManager::dispatch_destroy_pipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::PipelineResources(pipeline_resource_device(device)).destroy(pipeline,allocator);
}

void LayerManager::dispatch_cmd_bind_pipeline(VkCommandBuffer command, VkPipelineBindPoint point, VkPipeline pipeline) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_pipeline(command,point,pipeline,replay_bind_pipeline);
}

void LayerManager::dispatch_cmd_set_viewport(VkCommandBuffer command, uint32_t first, uint32_t count, const VkViewport* values) {
    vkfix::runtime::BindingCommands(binding_commands_context()).set_viewport(command,first,count,values,replay_set_viewport);
}

void LayerManager::dispatch_cmd_bind_vertex_buffers(VkCommandBuffer command, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_vertices(command,first,count,buffers,offsets,replay_bind_vertices);
}

void LayerManager::dispatch_cmd_bind_vertex_buffers2(VkCommandBuffer command, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* sizes, const VkDeviceSize* strides) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_vertices2(command,first,count,buffers,offsets,sizes,strides);
}

void LayerManager::block_tiler_split(VkCommandBuffer command, bool begin) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).block_split(command,begin);
}

void LayerManager::track_render_pass(VkDevice device, const VkRenderPassCreateInfo* info, VkRenderPass pass) {
    vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).remember(info,pass);
}

void LayerManager::forget_render_pass(VkDevice device, VkRenderPass pass) {
    vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).forget(pass);
}

void LayerManager::dispatch_cmd_draw(VkCommandBuffer command, uint32_t count, uint32_t instances, uint32_t first, uint32_t first_instance) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw(command,count,instances,first,first_instance,replay_draw);
}

void LayerManager::dispatch_cmd_draw_indexed(VkCommandBuffer command, uint32_t count, uint32_t instances, uint32_t first, int32_t vertex_offset, uint32_t first_instance) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_indexed(command,count,instances,first,vertex_offset,first_instance,replay_draw_indexed);
}

void LayerManager::dispatch_cmd_draw_indirect(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_indirect(command,buffer,offset,count,stride,replay_draw_indirect);
}

void LayerManager::dispatch_cmd_draw_indexed_indirect(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_indexed_indirect(command,buffer,offset,count,stride,replay_draw_indexed_indirect);
}

void LayerManager::dispatch_cmd_begin_render_pass(VkCommandBuffer command, const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).begin_pass(command,info,contents);
}

void LayerManager::dispatch_cmd_next_subpass(VkCommandBuffer command, VkSubpassContents contents) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).next_subpass(command,contents);
}

void LayerManager::dispatch_cmd_end_render_pass(VkCommandBuffer command) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).end_pass(command);
}

void LayerManager::dispatch_cmd_dispatch(VkCommandBuffer command, uint32_t x, uint32_t y, uint32_t z) {
    vkfix::runtime::DrawCommands(draw_commands_context()).dispatch(command,x,y,z);
}

void LayerManager::dispatch_cmd_dispatch_indirect(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset) {
    vkfix::runtime::DrawCommands(draw_commands_context()).dispatch_indirect(command,buffer,offset);
}

void LayerManager::dispatch_cmd_copy_buffer(VkCommandBuffer command, VkBuffer source, VkBuffer target, uint32_t count, const VkBufferCopy* regions) {
    vkfix::runtime::TransferCommands(image_command_context()).copy_buffer(command,source,target,count,regions);
}

void LayerManager::dispatch_cmd_copy_image(VkCommandBuffer command, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageCopy* regions) {
    vkfix::runtime::TransferCommands(image_command_context()).copy_image(command,source,source_layout,target,target_layout,count,regions);
}

void LayerManager::dispatch_cmd_blit_image(VkCommandBuffer command, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageBlit* regions, VkFilter filter) {
    vkfix::runtime::TransferCommands(image_command_context()).blit_image(command,source,source_layout,target,target_layout,count,regions,filter);
}

void LayerManager::dispatch_cmd_clear_attachments(VkCommandBuffer command, uint32_t count, const VkClearAttachment* attachments, uint32_t rect_count, const VkClearRect* rects) {
    vkfix::runtime::TransferCommands(image_command_context()).clear_attachments(command,count,attachments,rect_count,rects,replay_clear_attachments);
}

void LayerManager::dispatch_cmd_clear_color_image(VkCommandBuffer command, VkImage image, VkImageLayout layout, const VkClearColorValue* color, uint32_t count, const VkImageSubresourceRange* ranges) {
    vkfix::runtime::TransferCommands(image_command_context()).clear_color(command,image,layout,color,count,ranges);
}

void LayerManager::dispatch_cmd_clear_depth_stencil_image(VkCommandBuffer command, VkImage image, VkImageLayout layout, const VkClearDepthStencilValue* value, uint32_t count, const VkImageSubresourceRange* ranges) {
    vkfix::runtime::TransferCommands(image_command_context()).clear_depth_stencil(command,image,layout,value,count,ranges);
}

void LayerManager::dispatch_cmd_execute_commands(VkCommandBuffer command, uint32_t count, const VkCommandBuffer* commands) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).execute(command,count,commands);
}

void LayerManager::dispatch_get_device_queue(VkDevice device, uint32_t family, uint32_t index, VkQueue* queue) {
    vkfix::runtime::QueueExecution(queue_execution_device(device)).get_queue(family,index,queue);
}

void LayerManager::dispatch_get_device_queue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue) {
    vkfix::runtime::QueueExecution(queue_execution_device(device)).get_queue2(info,queue);
}

bool LayerManager::get_device_queue_info(VkDevice device, VkQueue& outQueue, uint32_t& outQueueFamily) {
    const auto queue = m_execution.device_queue(device);
    if (!queue) return false;
    outQueue = queue->handle; outQueueFamily = queue->family; return true;
}

void LayerManager::dispatch_cmd_set_event2(VkCommandBuffer command, VkEvent event, const VkDependencyInfo* info) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).set_event2(command,event,info);
}

void LayerManager::dispatch_cmd_reset_event2(VkCommandBuffer command, VkEvent event, VkPipelineStageFlags2 stages) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).reset_event2(command,event,stages);
}

void LayerManager::dispatch_cmd_wait_events2(VkCommandBuffer command, uint32_t count, const VkEvent* events, const VkDependencyInfo* infos) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).wait_events2(command,count,events,infos);
}

void LayerManager::dispatch_cmd_pipeline_barrier(VkCommandBuffer command, VkPipelineStageFlags source, VkPipelineStageFlags target, VkDependencyFlags flags, uint32_t memory_count, const VkMemoryBarrier* memory, uint32_t buffer_count, const VkBufferMemoryBarrier* buffers, uint32_t image_count, const VkImageMemoryBarrier* images) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).barrier(command,source,target,flags,memory_count,memory,buffer_count,buffers,image_count,images,multiview_barrier_native);
}

void LayerManager::dispatch_cmd_pipeline_barrier2(VkCommandBuffer command, const VkDependencyInfo* info) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).barrier2(command,info);
}

void LayerManager::dispatch_cmd_write_timestamp2(VkCommandBuffer command, VkPipelineStageFlags2 stage, VkQueryPool pool, uint32_t query) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).timestamp2(command,stage,pool,query);
}

VkResult LayerManager::dispatch_queue_submit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* infos, VkFence fence) {
    return vkfix::runtime::QueueExecution(queue_execution_device(get_device_for_queue(queue))).submit2(queue,count,infos,fence);
}

VkResult LayerManager::dispatch_queue_submit(VkQueue queue, uint32_t count, const VkSubmitInfo* infos, VkFence fence) {
    return vkfix::runtime::QueueExecution(queue_execution_device(get_device_for_queue(queue))).submit(queue,count,infos,fence);
}

VkResult LayerManager::dispatch_queue_wait_idle(VkQueue queue) {
    return vkfix::runtime::QueueExecution(queue_execution_device(get_device_for_queue(queue))).queue_idle(queue);
}

VkResult LayerManager::dispatch_device_wait_idle(VkDevice device) {
    return vkfix::runtime::QueueExecution(queue_execution_device(device)).device_idle();
}

bool LayerManager::is_timeline_semaphore(VkDevice device, VkSemaphore semaphore) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).is_timeline(semaphore);
}

bool LayerManager::has_native_timeline_submit(VkDevice device) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).native_timeline();
}

VkResult LayerManager::dispatch_create_semaphore(VkDevice device, const VkSemaphoreCreateInfo* info, const VkAllocationCallbacks* allocator, VkSemaphore* semaphore) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).create_semaphore(info,allocator,semaphore);
}

void LayerManager::dispatch_destroy_semaphore(VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::HostSyncResources(host_sync_device(device)).destroy_semaphore(semaphore,allocator);
}

VkResult LayerManager::dispatch_get_semaphore_counter_value(VkDevice device, VkSemaphore semaphore, uint64_t* value) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).counter(semaphore,value);
}

VkResult LayerManager::dispatch_wait_semaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).wait(info,timeout);
}

VkResult LayerManager::dispatch_signal_semaphore(VkDevice device, const VkSemaphoreSignalInfo* info) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).signal(info);
}

void LayerManager::dispatch_reset_query_pool(VkDevice device, VkQueryPool pool, uint32_t first, uint32_t count) {
    vkfix::runtime::QueryResources(query_resource_device(device)).reset(pool,first,count);
}

VkResult LayerManager::dispatch_create_render_pass2(VkDevice device, const VkRenderPassCreateInfo2* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
    return vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).create2(info,allocator,pass);
}

void LayerManager::dispatch_cmd_begin_render_pass2(VkCommandBuffer command, const VkRenderPassBeginInfo* info, const VkSubpassBeginInfo* subpass) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).begin_pass2(command,info,subpass);
}

void LayerManager::dispatch_cmd_next_subpass2(VkCommandBuffer command, const VkSubpassBeginInfo* begin, const VkSubpassEndInfo* end) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).next_subpass2(command,begin,end);
}

void LayerManager::dispatch_cmd_end_render_pass2(VkCommandBuffer command, const VkSubpassEndInfo* info) {
    vkfix::runtime::RenderingCommands(rendering_commands_context()).end_pass2(command,info);
}

void LayerManager::dispatch_cmd_draw_indirect_byte_count(VkCommandBuffer cmd, uint32_t instances, uint32_t first_instance,
                                                        VkBuffer counter, VkDeviceSize offset, uint32_t counter_offset, uint32_t stride) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_indirect_byte_count(cmd, instances, first_instance,
        counter, offset, counter_offset, stride, replay_draw_indirect_byte_count);
}

void LayerManager::dispatch_cmd_draw_indirect_byte_count_address(VkCommandBuffer cmd, uint32_t instances,
    uint32_t first_instance, const VkBindTransformFeedbackBuffer2InfoEXT* counter, uint32_t counter_offset, uint32_t stride) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_indirect_byte_count_address(cmd, instances, first_instance,
        counter, counter_offset, stride, replay_draw_indirect_byte_count_address);
}

void LayerManager::dispatch_cmd_draw_indirect_count(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, VkBuffer counter, VkDeviceSize counter_offset, uint32_t count, uint32_t stride) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_indirect_count(command,buffer,offset,counter,counter_offset,count,stride,
        replay_draw_indirect_count);
}

void LayerManager::dispatch_cmd_draw_indexed_indirect_count(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, VkBuffer counter, VkDeviceSize counter_offset, uint32_t count, uint32_t stride) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_indexed_indirect_count(command,buffer,offset,counter,counter_offset,count,stride,
        replay_draw_indexed_indirect_count);
}

VkDeviceAddress LayerManager::dispatch_get_buffer_device_address(VkDevice device, const VkBufferDeviceAddressInfo* info) {
    return vkfix::runtime::DeviceAddresses(device_address_context(device)).buffer(info);
}

uint64_t LayerManager::dispatch_get_buffer_opaque_capture_address(VkDevice device, const VkBufferDeviceAddressInfo* info) {
    return vkfix::runtime::DeviceAddresses(device_address_context(device)).buffer_capture(info);
}

uint64_t LayerManager::dispatch_get_device_memory_opaque_capture_address(VkDevice device, const VkDeviceMemoryOpaqueCaptureAddressInfo* info) {
    return vkfix::runtime::DeviceAddresses(device_address_context(device)).memory_capture(info);
}

// ============================================================================
// Vulkan 1.1 Core / Promoted Features Dispatchers
// ============================================================================

VkResult LayerManager::dispatch_create_buffer(VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).create_buffer(info,allocator,buffer);
}
void LayerManager::dispatch_destroy_buffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).destroy_buffer(buffer,allocator);
}
VkResult LayerManager::dispatch_allocate_memory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).allocate(info,allocator,memory);
}
void LayerManager::dispatch_free_memory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).free(memory,allocator);
}
VkResult LayerManager::dispatch_map_memory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void** data) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).map(memory,offset,size,flags,data);
}
void LayerManager::dispatch_unmap_memory(VkDevice device, VkDeviceMemory memory) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).unmap(memory);
}
VkResult LayerManager::dispatch_bind_buffer_memory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).bind_buffer(buffer,memory,offset);
}
VkResult LayerManager::dispatch_bind_image_memory(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).bind_image(image,memory,offset);
}
void LayerManager::dispatch_get_buffer_memory_requirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements* output) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).buffer_requirements(buffer,output);
}
void LayerManager::dispatch_get_image_memory_requirements(VkDevice device, VkImage image, VkMemoryRequirements* output) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).image_requirements(image,output);
}
VkResult LayerManager::dispatch_bind_buffer_memory2(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo* infos) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).bind_buffers(count,infos);
}
VkResult LayerManager::dispatch_bind_image_memory2(VkDevice device, uint32_t count, const VkBindImageMemoryInfo* infos) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).bind_images(count,infos);
}
void LayerManager::dispatch_get_buffer_memory_requirements2(VkDevice device, const VkBufferMemoryRequirementsInfo2* info, VkMemoryRequirements2* result) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).buffer_requirements2(info,result);
}
void LayerManager::dispatch_get_image_memory_requirements2(VkDevice device, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* result) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).image_requirements2(info,result);
}
void LayerManager::dispatch_get_image_sparse_memory_requirements2(VkDevice device, const VkImageSparseMemoryRequirementsInfo2* info, uint32_t* count, VkSparseImageMemoryRequirements2* result) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).sparse_image_requirements2(info,count,result);
}

void LayerManager::dispatch_update_descriptor_set_with_template(VkDevice device, VkDescriptorSet set, VkDescriptorUpdateTemplate handle, const void* data) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).update_template(set,handle,data);
}

VkPhysicalDevice LayerManager::get_physical_device_for(VkDevice device) {
    return m_devices.physical(device);
}

void LayerManager::dispatch_get_descriptor_set_layout_support(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info, VkDescriptorSetLayoutSupport* support) {
    vkfix::runtime::DescriptorResources(descriptor_resource_device(device)).layout_support(info,support);
}

void LayerManager::dispatch_cmd_dispatch_base(VkCommandBuffer command, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
    vkfix::runtime::DrawCommands(draw_commands_context()).dispatch_base(command,bx,by,bz,x,y,z);
}

VkResult LayerManager::dispatch_enumerate_physical_device_groups(
    VkInstance instance,
    uint32_t* pPhysicalDeviceGroupCount,
    VkPhysicalDeviceGroupProperties* pPhysicalDeviceGroupProperties
) {
    VkResult res = VK_SUCCESS;
    if (m_device_group_mod && m_device_group_mod->is_enabled()) {
        if (m_device_group_mod->on_enumerate_physical_device_groups(
                instance, pPhysicalDeviceGroupCount, pPhysicalDeviceGroupProperties, res)) {
            return res;
        }
    }

    return vkfix::enumerate_layer_device_groups(instance,pPhysicalDeviceGroupCount,pPhysicalDeviceGroupProperties);
}

void LayerManager::dispatch_trim_command_pool(VkDevice device, VkCommandPool pool, VkCommandPoolTrimFlags flags) {
    vkfix::runtime::CommandResources(command_resource_device(device)).trim_pool(pool,flags);
}

void LayerManager::dispatch_cmd_set_device_mask(VkCommandBuffer command, uint32_t mask) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).device_mask(command,mask,replay_device_mask);
}

void LayerManager::dispatch_get_device_group_peer_memory_features(VkDevice device, uint32_t heap, uint32_t local, uint32_t remote, VkPeerMemoryFeatureFlags* features) {
    vkfix::runtime::DeviceGroupResources(device_group_resource_device(device)).peer_memory(heap,local,remote,features);
}

// ============================================================================
// Swapchain & Surface Dispatches
// ============================================================================

VkResult LayerManager::dispatch_create_swapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain) {
    return vkfix::runtime::SwapchainResources(swapchain_device(device)).create(info,allocator,swapchain);
}

void LayerManager::dispatch_destroy_swapchain(VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::SwapchainResources(swapchain_device(device)).destroy(swapchain,allocator);
}

VkResult LayerManager::dispatch_get_swapchain_images(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count, VkImage* images) {
    return vkfix::runtime::SwapchainResources(swapchain_device(device)).images(swapchain,count,images);
}

VkResult LayerManager::dispatch_acquire_next_image(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore, VkFence fence, uint32_t* index) {
    return vkfix::runtime::SwapchainResources(swapchain_device(device)).acquire(swapchain,timeout,semaphore,fence,index);
}

VkResult LayerManager::dispatch_acquire_next_image2(VkDevice device, const VkAcquireNextImageInfoKHR* info, uint32_t* index) {
    return vkfix::runtime::SwapchainResources(swapchain_device(device)).acquire2(info,index);
}

VkResult LayerManager::dispatch_queue_present(VkQueue queue, const VkPresentInfoKHR* info) {
    return vkfix::runtime::QueueExecution(queue_execution_device(get_device_for_queue(queue))).present(queue,info);
}

VkResult LayerManager::dispatch_get_physical_device_surface_support(VkPhysicalDevice physical, uint32_t family, VkSurfaceKHR surface, VkBool32* supported) {
    return vkfix::runtime::SurfaceQueries(surface_context(VK_NULL_HANDLE,physical)).support(family,surface,supported);
}

VkResult LayerManager::dispatch_get_physical_device_surface_capabilities(VkPhysicalDevice physical, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR* capabilities) {
    return vkfix::runtime::SurfaceQueries(surface_context(VK_NULL_HANDLE,physical)).capabilities(surface,capabilities);
}

VkResult LayerManager::dispatch_get_physical_device_surface_capabilities2(VkPhysicalDevice physical, const VkPhysicalDeviceSurfaceInfo2KHR* info, VkSurfaceCapabilities2KHR* capabilities) {
    return vkfix::runtime::SurfaceQueries(surface_context(VK_NULL_HANDLE,physical)).capabilities2(info,capabilities);
}

VkResult LayerManager::dispatch_get_physical_device_surface_formats(VkPhysicalDevice physical, VkSurfaceKHR surface, uint32_t* count, VkSurfaceFormatKHR* formats) {
    return vkfix::runtime::SurfaceQueries(surface_context(VK_NULL_HANDLE,physical)).formats(surface,count,formats);
}

VkResult LayerManager::dispatch_get_physical_device_surface_formats2(VkPhysicalDevice physical, const VkPhysicalDeviceSurfaceInfo2KHR* info, uint32_t* count, VkSurfaceFormat2KHR* formats) {
    return vkfix::runtime::SurfaceQueries(surface_context(VK_NULL_HANDLE,physical)).formats2(info,count,formats);
}

VkResult LayerManager::dispatch_get_physical_device_surface_present_modes(VkPhysicalDevice physical, VkSurfaceKHR surface, uint32_t* count, VkPresentModeKHR* modes) {
    return vkfix::runtime::SurfaceQueries(surface_context(VK_NULL_HANDLE,physical)).modes(surface,count,modes);
}

VkResult LayerManager::dispatch_create_android_surface(VkInstance instance, const VkAndroidSurfaceCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkSurfaceKHR* surface) {
    return vkfix::runtime::SurfaceQueries(surface_context(instance,VK_NULL_HANDLE)).create(info,allocator,surface);
}

void LayerManager::dispatch_destroy_surface(VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::SurfaceQueries(surface_context(instance,VK_NULL_HANDLE)).destroy(surface,allocator);
}

void LayerManager::dispatch_cmd_begin_debug_utils_label(VkCommandBuffer command, const VkDebugUtilsLabelEXT* label) {
    vkfix::runtime::DebugTools(debug_tools_context()).begin_label(command,label);
}

void LayerManager::dispatch_cmd_end_debug_utils_label(VkCommandBuffer command) {
    vkfix::runtime::DebugTools(debug_tools_context()).end_label(command);
}

void LayerManager::dispatch_cmd_insert_debug_utils_label(VkCommandBuffer command, const VkDebugUtilsLabelEXT* label) {
    vkfix::runtime::DebugTools(debug_tools_context()).insert_label(command,label);
}

VkResult LayerManager::dispatch_set_debug_utils_object_name(VkDevice device, const VkDebugUtilsObjectNameInfoEXT* info) {
    return vkfix::runtime::DebugTools(debug_tools_context()).object_name(device,info);
}

VkResult LayerManager::dispatch_set_debug_utils_object_tag(VkDevice device, const VkDebugUtilsObjectTagInfoEXT* info) {
    return vkfix::runtime::DebugTools(debug_tools_context()).object_tag(device,info);
}

void LayerManager::dispatch_cmd_draw_multi(VkCommandBuffer cmd, uint32_t count, const VkMultiDrawInfoEXT* info, uint32_t instances, uint32_t first_instance, uint32_t stride) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_multi(cmd,count,info,instances,first_instance,stride);
}

void LayerManager::dispatch_cmd_draw_multi_indexed(VkCommandBuffer cmd, uint32_t count, const VkMultiDrawIndexedInfoEXT* info, uint32_t instances, uint32_t first_instance, uint32_t stride, const int32_t* vertex_offset) {
    vkfix::runtime::DrawCommands(draw_commands_context()).draw_multi_indexed(cmd,count,info,instances,first_instance,stride,vertex_offset);
}

void LayerManager::dispatch_cmd_bind_sets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count, const VkDescriptorSet* sets, uint32_t dynamic_count, const uint32_t* offsets) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_sets(cmd,point,layout,first,count,sets,dynamic_count,offsets,replay_bind_sets);
}

void LayerManager::dispatch_cmd_bind_index(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_index(cmd,buffer,offset,type,replay_bind_index);
}

void LayerManager::dispatch_cmd_push_constants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* data) {
    vkfix::runtime::BindingCommands(binding_commands_context()).push_constants(cmd,layout,stages,offset,size,data,replay_push_constants);
}

void LayerManager::dispatch_cmd_viewport_count(VkCommandBuffer cmd, uint32_t count, const VkViewport* values, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).viewport_count(cmd,count,values,name);
}

void LayerManager::dispatch_cmd_scissor_count(VkCommandBuffer cmd, uint32_t count, const VkRect2D* values, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).scissor_count(cmd,count,values,name);
}

void LayerManager::dispatch_cmd_discard_enable(VkCommandBuffer cmd, VkBool32 value, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).discard_enable(cmd,value,name);
}

void LayerManager::dispatch_cmd_bind_shaders(VkCommandBuffer cmd, uint32_t count, const VkShaderStageFlagBits* stages, const VkShaderEXT* shaders) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_shaders(cmd,count,stages,shaders);
}

void LayerManager::dispatch_cmd_shader_group(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline, uint32_t group) {
    vkfix::runtime::BindingCommands(binding_commands_context()).shader_group(cmd,point,pipeline,group);
}

void LayerManager::dispatch_cmd_bind_sets2(VkCommandBuffer cmd, const VkBindDescriptorSetsInfo* info, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_sets2(cmd,info,name);
}

void LayerManager::dispatch_cmd_push_constants2(VkCommandBuffer cmd, const VkPushConstantsInfo* info, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).push_constants2(cmd,info,name);
}

void LayerManager::dispatch_cmd_bind_index2(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType type, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).bind_index2(cmd,buffer,offset,size,type,name);
}

void LayerManager::dispatch_cmd_set_primitive_restart_index(VkCommandBuffer cmd, uint32_t index) {
    vkfix::runtime::BindingCommands(binding_commands_context()).set_primitive_restart_index(cmd, index);
}

void LayerManager::dispatch_cmd_set_primitive_restart_enable(VkCommandBuffer cmd, VkBool32 enabled, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).set_primitive_restart_enable(cmd, enabled, name);
}

void LayerManager::dispatch_cmd_set_primitive_topology(VkCommandBuffer cmd, VkPrimitiveTopology topology, const char* name) {
    vkfix::runtime::BindingCommands(binding_commands_context()).set_primitive_topology(cmd, topology, name);
}

void LayerManager::dispatch_cmd_set_vertex_input(VkCommandBuffer cmd, uint32_t binding_count,
    const VkVertexInputBindingDescription2EXT* bindings, uint32_t attribute_count,
    const VkVertexInputAttributeDescription2EXT* attributes) {
    vkfix::runtime::BindingCommands(binding_commands_context()).set_vertex_input(
        cmd, binding_count, bindings, attribute_count, attributes);
}

void LayerManager::dispatch_cmd_set_scissor(VkCommandBuffer command, uint32_t first, uint32_t count, const VkRect2D* values) {
    vkfix::runtime::BindingCommands(binding_commands_context()).set_scissor(command,first,count,values);
}

void LayerManager::dispatch_cmd_buffer_to_image(VkCommandBuffer command, VkBuffer source, VkImage target, VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions) {
    vkfix::runtime::TransferCommands(image_command_context()).buffer_to_image(command,source,target,layout,count,regions);
}

void LayerManager::dispatch_cmd_image_to_buffer(VkCommandBuffer command, VkImage source, VkImageLayout layout, VkBuffer target, uint32_t count, const VkBufferImageCopy* regions) {
    vkfix::runtime::TransferCommands(image_command_context()).image_to_buffer(command,source,layout,target,count,regions);
}

void LayerManager::dispatch_cmd_fill_buffer(VkCommandBuffer command, VkBuffer target, VkDeviceSize offset, VkDeviceSize size, uint32_t value) {
    vkfix::runtime::TransferCommands(image_command_context()).fill_buffer(command,target,offset,size,value);
}

void LayerManager::dispatch_cmd_update_buffer(VkCommandBuffer command, VkBuffer target, VkDeviceSize offset, VkDeviceSize size, const void* values) {
    vkfix::runtime::TransferCommands(image_command_context()).update_buffer(command,target,offset,size,values);
}

void LayerManager::dispatch_cmd_resolve_image(VkCommandBuffer command, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageResolve* regions) {
    vkfix::runtime::TransferCommands(image_command_context()).resolve_image(command,source,source_layout,target,target_layout,count,regions);
}

void LayerManager::dispatch_cmd_copy_query_results(VkCommandBuffer command, VkQueryPool pool, uint32_t first, uint32_t count, VkBuffer target, VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags) {
    vkfix::runtime::TransferCommands(image_command_context()).copy_query_results(command,pool,first,count,target,offset,stride,flags);
}

void LayerManager::dispatch_cmd_set_event(VkCommandBuffer command, VkEvent event, VkPipelineStageFlags stages) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).set_event(command,event,stages);
}

void LayerManager::dispatch_cmd_reset_event(VkCommandBuffer command, VkEvent event, VkPipelineStageFlags stages) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).reset_event(command,event,stages);
}

void LayerManager::dispatch_cmd_wait_events(VkCommandBuffer command, uint32_t count, const VkEvent* events, VkPipelineStageFlags source, VkPipelineStageFlags target, uint32_t memory_count, const VkMemoryBarrier* memory, uint32_t buffer_count, const VkBufferMemoryBarrier* buffers, uint32_t image_count, const VkImageMemoryBarrier* images) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).wait_events(command,count,events,source,target,memory_count,memory,buffer_count,buffers,image_count,images);
}

void LayerManager::dispatch_cmd_write_timestamp(VkCommandBuffer command, VkPipelineStageFlagBits stage, VkQueryPool pool, uint32_t query) {
    vkfix::runtime::SynchronizationCommands(synchronization_commands_context()).timestamp(command,stage,pool,query,replay_timestamp);
}

VkResult LayerManager::dispatch_create_render_pass(VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
    return vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).create(info,allocator,pass);
}

void LayerManager::dispatch_destroy_render_pass(VkDevice device, VkRenderPass pass, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).destroy(pass,allocator);
}

VkResult LayerManager::dispatch_create_framebuffer(VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkFramebuffer* framebuffer) {
    return vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).create_framebuffer(info,allocator,framebuffer);
}

void LayerManager::dispatch_destroy_framebuffer(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).destroy_framebuffer(framebuffer,allocator);
}

void LayerManager::dispatch_get_render_area_granularity(VkDevice device, VkRenderPass pass, VkExtent2D* extent) {
    vkfix::runtime::RenderPassResources(render_pass_resource_device(device)).granularity(pass,extent);
}

void LayerManager::dispatch_format(VkPhysicalDevice physical, VkFormat format, VkFormatProperties* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).format(format,properties);
}

void LayerManager::dispatch_format2(VkPhysicalDevice physical, VkFormat format, VkFormatProperties2* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).format2(format,properties);
}

VkResult LayerManager::dispatch_image_format(VkPhysicalDevice physical, VkFormat format, VkImageType type, VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* properties) {
    return vkfix::runtime::PhysicalQueries(physical_query_context(physical)).image_format(format,type,tiling,usage,flags,properties);
}

VkResult LayerManager::dispatch_image_format2(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* properties) {
    return vkfix::runtime::PhysicalQueries(physical_query_context(physical)).image_format2(info,properties);
}

void LayerManager::dispatch_queue_families2(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties2* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).queue_families2(count,properties);
}

void LayerManager::dispatch_memory2(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties2* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).memory2(properties);
}

void LayerManager::dispatch_sparse_format2(VkPhysicalDevice physical, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).sparse_format2(info,count,properties);
}

void LayerManager::dispatch_external_buffer(VkPhysicalDevice physical, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).external_buffer(info,properties);
}

void LayerManager::dispatch_external_fence(VkPhysicalDevice physical, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).external_fence(info,properties);
}

void LayerManager::dispatch_external_semaphore(VkPhysicalDevice physical, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* properties) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).external_semaphore(info,properties);
}

void LayerManager::dispatch_queue_families(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties* values) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).queue_families(count,values);
}

void LayerManager::dispatch_memory(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties* values) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).memory(values);
}

void LayerManager::dispatch_sparse_format(VkPhysicalDevice physical, VkFormat format, VkImageType type, VkSampleCountFlagBits samples, VkImageUsageFlags usage, VkImageTiling tiling, uint32_t* count, VkSparseImageFormatProperties* values) {
    vkfix::runtime::PhysicalQueries(physical_query_context(physical)).sparse_format(format,type,samples,usage,tiling,count,values);
}

VkResult LayerManager::dispatch_create_conversion(VkDevice device, const VkSamplerYcbcrConversionCreateInfo* info, const VkAllocationCallbacks* allocator, VkSamplerYcbcrConversion* conversion) {
    return vkfix::runtime::SamplerResources(sampler_resource_device(device)).create_conversion(info,allocator,conversion);
}

void LayerManager::dispatch_destroy_conversion(VkDevice device, VkSamplerYcbcrConversion conversion, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::SamplerResources(sampler_resource_device(device)).destroy_conversion(conversion,allocator);
}

VkResult LayerManager::dispatch_create_fence(VkDevice device, const VkFenceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).create_fence(pCreateInfo,pAllocator,pFence);
}

void LayerManager::dispatch_destroy_fence(VkDevice device, VkFence fence, const VkAllocationCallbacks* pAllocator) {
    vkfix::runtime::HostSyncResources(host_sync_device(device)).destroy_fence(fence,pAllocator);
}

VkResult LayerManager::dispatch_reset_fences(VkDevice device, uint32_t fenceCount, const VkFence* pFences) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).reset_fences(fenceCount,pFences);
}

VkResult LayerManager::dispatch_create_event(VkDevice device, const VkEventCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkEvent* pEvent) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).create_event(pCreateInfo,pAllocator,pEvent);
}

void LayerManager::dispatch_destroy_event(VkDevice device, VkEvent event, const VkAllocationCallbacks* pAllocator) {
    vkfix::runtime::HostSyncResources(host_sync_device(device)).destroy_event(event,pAllocator);
}

VkResult LayerManager::dispatch_event_status(VkDevice device, VkEvent event) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).event_status(event);
}

VkResult LayerManager::dispatch_set_event(VkDevice device, VkEvent event) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).set_event(event);
}

VkResult LayerManager::dispatch_reset_event(VkDevice device, VkEvent event) {
    return vkfix::runtime::HostSyncResources(host_sync_device(device)).reset_event(event);
}

VkResult LayerManager::dispatch_create_query_pool(VkDevice device, const VkQueryPoolCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkQueryPool* pQueryPool) {
    return vkfix::runtime::QueryResources(query_resource_device(device)).create(pCreateInfo,pAllocator,pQueryPool);
}

void LayerManager::dispatch_destroy_query_pool(VkDevice device, VkQueryPool queryPool, const VkAllocationCallbacks* pAllocator) {
    vkfix::runtime::QueryResources(query_resource_device(device)).destroy(queryPool,pAllocator);
}

VkResult LayerManager::dispatch_query_results(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount, size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags flags) {
    return vkfix::runtime::QueryResources(query_resource_device(device)).results(queryPool,firstQuery,queryCount,dataSize,pData,stride,flags);
}

VkResult LayerManager::dispatch_instance_create(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator, VkInstance* instance) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).create(info,allocator,instance);
}

void LayerManager::dispatch_instance_destroy(VkInstance instance, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).destroy(instance,allocator);
}

VkResult LayerManager::dispatch_instance_physicals(VkInstance instance, uint32_t* count, VkPhysicalDevice* physicals) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).physicals(instance,count,physicals);
}

VkResult LayerManager::dispatch_instance_extensions(const char* layer, uint32_t* count, VkExtensionProperties* properties) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).extensions(layer,count,properties);
}

VkResult LayerManager::dispatch_instance_version(uint32_t* version) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).version(version);
}

VkResult LayerManager::dispatch_instance_groups(VkInstance instance, uint32_t* count, VkPhysicalDeviceGroupProperties* groups) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).groups(instance,count,groups);
}

VkResult LayerManager::dispatch_instance_layers(uint32_t* count, VkLayerProperties* properties) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).layers(count,properties);
}

VkResult LayerManager::dispatch_instance_device_layers(VkPhysicalDevice physical, uint32_t* count, VkLayerProperties* properties) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).device_layers(physical,count,properties);
}

VkResult LayerManager::dispatch_group_capabilities(VkDevice device, VkDeviceGroupPresentCapabilitiesKHR* capabilities) {
    return vkfix::runtime::SwapchainResources(swapchain_device(device)).group_capabilities(capabilities);
}

VkResult LayerManager::dispatch_group_modes(VkDevice device, VkSurfaceKHR surface, VkDeviceGroupPresentModeFlagsKHR* modes) {
    return vkfix::runtime::SwapchainResources(swapchain_device(device)).group_modes(surface,modes);
}

VkResult LayerManager::dispatch_create_buffer_view(VkDevice device, const VkBufferViewCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkBufferView* pView) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).create_view(pCreateInfo,pAllocator,pView);
}

void LayerManager::dispatch_destroy_buffer_view(VkDevice device, VkBufferView bufferView, const VkAllocationCallbacks* pAllocator) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).destroy_view(bufferView,pAllocator);
}

VkResult LayerManager::dispatch_flush_mapped_memory(VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).flush(memoryRangeCount,pMemoryRanges);
}

VkResult LayerManager::dispatch_invalidate_mapped_memory(VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges) {
    return vkfix::runtime::MemoryResources(memory_resource_device(device)).invalidate(memoryRangeCount,pMemoryRanges);
}

void LayerManager::dispatch_memory_commitment(VkDevice device, VkDeviceMemory memory, VkDeviceSize* pCommittedMemoryInBytes) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).commitment(memory,pCommittedMemoryInBytes);
}

void LayerManager::dispatch_image_subresource_layout(VkDevice device, VkImage image, const VkImageSubresource* pSubresource, VkSubresourceLayout* pLayout) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).subresource_layout(image,pSubresource,pLayout);
}

void LayerManager::dispatch_image_sparse_requirements(VkDevice device, VkImage image, uint32_t* pSparseMemoryRequirementCount, VkSparseImageMemoryRequirements* pSparseMemoryRequirements) {
    vkfix::runtime::MemoryResources(memory_resource_device(device)).sparse_image_requirements(image,pSparseMemoryRequirementCount,pSparseMemoryRequirements);
}

void LayerManager::dispatch_query_begin(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags) {
    vkfix::runtime::QueryCommands(query_commands_context()).begin(cmd,pool,query,flags,replay_query_begin,replay_query_end);
}

void LayerManager::dispatch_query_end(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query) {
    vkfix::runtime::QueryCommands(query_commands_context()).end(cmd,pool,query,replay_query_end);
}

void LayerManager::dispatch_query_reset(VkCommandBuffer command, VkQueryPool pool, uint32_t first, uint32_t count) {
    vkfix::runtime::QueryCommands(query_commands_context()).reset(command,pool,first,count);
}

void LayerManager::dispatch_query_begin_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags, uint32_t index) {
    vkfix::runtime::QueryCommands(query_commands_context()).begin_indexed(cmd,pool,query,flags,index);
}

void LayerManager::dispatch_query_end_indexed(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, uint32_t index) {
    vkfix::runtime::QueryCommands(query_commands_context()).end_indexed(cmd,pool,query,index);
}

void LayerManager::dispatch_query_bind_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                 const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* sizes) {
    vkfix::runtime::QueryCommands(query_commands_context()).bind_feedback(cmd,first,count,buffers,offsets,sizes);
}

void LayerManager::dispatch_query_begin_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    vkfix::runtime::QueryCommands(query_commands_context()).begin_feedback(cmd,first,count,buffers,offsets);
}

void LayerManager::dispatch_query_end_feedback(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    vkfix::runtime::QueryCommands(query_commands_context()).end_feedback(cmd,first,count,buffers,offsets);
}

void LayerManager::dispatch_query_bind_feedback_address(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                        const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    vkfix::runtime::QueryCommands(query_commands_context()).bind_feedback_address(cmd, first, count, infos);
}

void LayerManager::dispatch_query_begin_feedback_address(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                         const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    vkfix::runtime::QueryCommands(query_commands_context()).begin_feedback_address(cmd, first, count, infos);
}

void LayerManager::dispatch_query_end_feedback_address(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                                       const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    vkfix::runtime::QueryCommands(query_commands_context()).end_feedback_address(cmd, first, count, infos);
}

void LayerManager::dispatch_query_begin_conditional(VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT* info) {
    vkfix::runtime::QueryCommands(query_commands_context()).begin_conditional(cmd,info);
}

void LayerManager::dispatch_query_end_conditional(VkCommandBuffer cmd) {
    vkfix::runtime::QueryCommands(query_commands_context()).end_conditional(cmd);
}

void LayerManager::dispatch_state_blend_constants(VkCommandBuffer commandBuffer, const float blendConstants[4]) {
    vkfix::runtime::BindingCommands(binding_commands_context()).blend_constants(commandBuffer,blendConstants);
}

void LayerManager::dispatch_state_depth_bias(VkCommandBuffer commandBuffer, float depthBiasConstantFactor, float depthBiasClamp, float depthBiasSlopeFactor) {
    vkfix::runtime::BindingCommands(binding_commands_context()).depth_bias(commandBuffer,depthBiasConstantFactor,depthBiasClamp,depthBiasSlopeFactor);
}

void LayerManager::dispatch_state_depth_bounds(VkCommandBuffer commandBuffer, float minDepthBounds, float maxDepthBounds) {
    vkfix::runtime::BindingCommands(binding_commands_context()).depth_bounds(commandBuffer,minDepthBounds,maxDepthBounds);
}

void LayerManager::dispatch_state_line_width(VkCommandBuffer commandBuffer, float lineWidth) {
    vkfix::runtime::BindingCommands(binding_commands_context()).line_width(commandBuffer,lineWidth);
}

void LayerManager::dispatch_state_stencil_compare_mask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t compareMask) {
    vkfix::runtime::BindingCommands(binding_commands_context()).stencil_compare_mask(commandBuffer,faceMask,compareMask);
}

void LayerManager::dispatch_state_stencil_reference(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t reference) {
    vkfix::runtime::BindingCommands(binding_commands_context()).stencil_reference(commandBuffer,faceMask,reference);
}

void LayerManager::dispatch_state_stencil_write_mask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t writeMask) {
    vkfix::runtime::BindingCommands(binding_commands_context()).stencil_write_mask(commandBuffer,faceMask,writeMask);
}

void LayerManager::dispatch_execute_generated(VkCommandBuffer cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoEXT* info) {
    vkfix::runtime::DrawCommands(draw_commands_context()).execute_generated(cmd,preprocessed,info);
}

void LayerManager::dispatch_execute_generated_nv(VkCommandBuffer cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoNV* info) {
    vkfix::runtime::DrawCommands(draw_commands_context()).execute_generated_nv(cmd,preprocessed,info);
}

VkResult LayerManager::dispatch_create_shader_objects(VkDevice device, uint32_t count, const VkShaderCreateInfoEXT* infos, const VkAllocationCallbacks* allocator, VkShaderEXT* shaders) {
    return vkfix::runtime::ShaderResources(shader_resource_device(device)).create_objects(count,infos,allocator,shaders);
}

VkResult LayerManager::dispatch_debug_create_messenger(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* info, const VkAllocationCallbacks* allocator, VkDebugUtilsMessengerEXT* messenger) {
    return vkfix::runtime::DebugTools(debug_tools_context()).create_messenger(instance,info,allocator,messenger);
}

void LayerManager::dispatch_debug_destroy_messenger(VkInstance instance, VkDebugUtilsMessengerEXT messenger, const VkAllocationCallbacks* allocator) {
    vkfix::runtime::DebugTools(debug_tools_context()).destroy_messenger(instance,messenger,allocator);
}

void LayerManager::dispatch_debug_submit_message(VkInstance instance, VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types, const VkDebugUtilsMessengerCallbackDataEXT* data) {
    vkfix::runtime::DebugTools(debug_tools_context()).submit_message(instance,severity,types,data);
}

VkResult LayerManager::dispatch_instance_device_extensions(VkInstance instance, std::vector<std::string>& extensions) {
    return vkfix::runtime::InstanceLifecycle(instance_lifecycle_context()).device_extensions(instance,extensions);
}
