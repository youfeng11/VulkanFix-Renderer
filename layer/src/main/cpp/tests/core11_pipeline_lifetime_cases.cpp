#include "core/vk_pnext.h"
#include "core/layer_manager.h"
#include "core/shader_module_cache.h"
#include "core/device_object_key.h"
#include "modules/vulkan_1_1/dispatch_base.h"
#include "modules/vulkan_1_1/negative_viewport.h"
#include "diagnostics/driver_post_shaders.h"
#include <map>
#include <set>

namespace {
bool active = false;
bool recording_lookup = true;
bool reject_shader = false;
NegativeViewportModule* viewport_observer{};
unsigned private_chains_checked{};
VkPipelineCache last_graphics_cache{};
unsigned active_variant_creates{}, active_variant_destroys{}, retired_variant_destroys{};
using Key = vkfix::DeviceObjectKey;
struct Less {
    bool operator()(const Key& a, const Key& b) const {
        return a.device != b.device ? std::less<VkDevice>{}(a.device, b.device) : a.handle < b.handle;
    }
};
const auto physical = (VkPhysicalDevice)(uintptr_t)0xe1000;
const auto a = (VkDevice)(uintptr_t)0xe2000, b = (VkDevice)(uintptr_t)0xe2001;
unsigned checked_robustness_snapshots{}, checked_compute_snapshots{}, public_flags2_calls{}, private_flags2_calls{};
unsigned next_device = 0, dispatches = 0, draws = 0, wrong_parent = 0;
bool flags_valid = true;
VkResult variant_error = VK_SUCCESS;
DispatchBaseModule* dispatch_observer{};
unsigned reentrant_layout_destroys{}, reentrant_compute_destroys{}, failed_layout_destroys{};
bool reject_layout = false;
std::map<VkDevice, unsigned> layouts, compute_variants, layout_frees, viewport_frees;
std::map<VkCommandBuffer, VkPipeline> bound;
std::set<Key, Less> live;
template<class Base> struct Module : Base { bool is_enabled() const override { return active; } };
VkResult VKAPI_CALL create(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice* out) {
    *out = next_device++ ? b : a; return VK_SUCCESS;
}
void VKAPI_CALL properties(VkPhysicalDevice, VkPhysicalDeviceProperties* out) { *out = {}; out->apiVersion = VK_API_VERSION_1_1; }
void VKAPI_CALL destroy_device(VkDevice, const VkAllocationCallbacks*) {}
VkResult VKAPI_CALL allocate(VkDevice device, const VkCommandBufferAllocateInfo*, VkCommandBuffer* out) {
    *out = (VkCommandBuffer)(uintptr_t(device) + 0x10000); return VK_SUCCESS;
}
VkResult VKAPI_CALL layout(VkDevice device, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout* out) {
    if (reject_layout) {
        *out = (VkPipelineLayout)uint64_t(0xbad);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    *out = (VkPipelineLayout)uint64_t(0x700 + layouts[device]++); return VK_SUCCESS;
}
void VKAPI_CALL destroy_layout(VkDevice device, VkPipelineLayout handle, const VkAllocationCallbacks*) {
    if (handle == (VkPipelineLayout)uint64_t(0xbad)) ++failed_layout_destroys;
    if (handle == (VkPipelineLayout)uint64_t(0x701)) {
        ++layout_frees[device];
        if (dispatch_observer) {
            dispatch_observer->is_device_native(device);
            ++reentrant_layout_destroys;
        }
    }
}
VkResult VKAPI_CALL shader(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule* out) {
    *out = (VkShaderModule)uint64_t(0x901); return reject_shader ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
void VKAPI_CALL destroy_shader(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {}
VkResult VKAPI_CALL compute(VkDevice device, VkPipelineCache, uint32_t count,
    const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks*, VkPipeline* out) {
    for (uint32_t i = 0; i < count; ++i) {
        flags_valid &= !(infos[i].flags & VK_PIPELINE_CREATE_DISPATCH_BASE_BIT);
        if (device == b) {
            const bool private_variant = infos[i].layout == (VkPipelineLayout)uint64_t(0x701);
            bool saw_flags = false, saw_feedback = false;
            for (auto* node = static_cast<const VkBaseInStructure*>(infos[i].pNext); node; node = node->pNext) {
                if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO) {
                    saw_flags = reinterpret_cast<const VkPipelineCreateFlags2CreateInfo*>(node)->flags ==
                                VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT;
                } else if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
                    auto* feedback = reinterpret_cast<const VkPipelineCreationFeedbackCreateInfo*>(node);
                    feedback->pPipelineCreationFeedback->duration = private_variant ? 0 : 12345;
                    saw_feedback = true;
                }
            }
            if (saw_flags && private_variant && !saw_feedback) ++private_flags2_calls;
            if (saw_flags && !private_variant && saw_feedback) ++public_flags2_calls;
        }
        if (infos[i].layout == (VkPipelineLayout)uint64_t(0x701)) {
            const auto& stage = infos[i].stage;
            const auto* group = static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(stage.pNext);
            const auto* spec = stage.pSpecializationInfo;
            uint32_t value{};
            if (spec && spec->dataSize == sizeof(value) && spec->pData) memcpy(&value,spec->pData,sizeof(value));
            const uint32_t expected = device == a ? 16 : 32;
            const auto* stage_policy = vku::find_pnext<VkPipelineRobustnessCreateInfo>(stage.pNext,VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO);
            const auto* pipeline_policy = vku::find_pnext<VkPipelineRobustnessCreateInfo>(infos[i].pNext,VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO);
            if (pipeline_policy && !pipeline_policy->pNext &&
                pipeline_policy->storageBuffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS &&
                (device == a ? !stage_policy : stage_policy && !stage_policy->pNext &&
                 stage_policy->storageBuffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2))
                ++checked_robustness_snapshots;
            if (group && group->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO &&
                group->pNext == stage_policy && group->requiredSubgroupSize == expected && spec && spec->mapEntryCount == 1 &&
                spec->pMapEntries[0].constantID == 7 && value == expected + 1) ++checked_compute_snapshots;
            if (variant_error != VK_SUCCESS) return variant_error;
            out[i] = (VkPipeline)uint64_t(0x501 + compute_variants[device]++);
            live.insert(Key::make(device, out[i]));
        } else out[i] = (VkPipeline)uint64_t(0x500);
    }
    return VK_SUCCESS;
}
VkResult VKAPI_CALL graphics(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks*, VkPipeline* out) {
    last_graphics_cache = cache;
    if (viewport_observer && viewport_observer->is_device_emulating(device)) ++active_variant_creates;
    for (uint32_t i = 0; i < count; ++i) {
        auto* flags = static_cast<const VkPipelineCreateFlags2CreateInfo*>(infos[i].pNext);
        if (flags && flags->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO &&
            flags->flags == VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT &&
            !infos[i].basePipelineHandle && infos[i].basePipelineIndex == -1 && flags->pNext &&
            static_cast<const VkBaseInStructure*>(flags->pNext)->sType == VK_STRUCTURE_TYPE_MAX_ENUM)
            ++private_chains_checked;
        for (auto* node = static_cast<const VkBaseInStructure*>(infos[i].pNext); node; node = node->pNext)
            if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO)
                reinterpret_cast<const VkPipelineCreationFeedbackCreateInfo*>(node)->pPipelineCreationFeedback->duration = 0;
        out[i] = (VkPipeline)uint64_t(0x801); live.insert(Key::make(device, out[i]));
    }
    return VK_SUCCESS;
}
void VKAPI_CALL destroy_pipeline(VkDevice device, VkPipeline handle, const VkAllocationCallbacks*) {
    if (handle == (VkPipeline)uint64_t(0x500) || handle == (VkPipeline)uint64_t(0x800)) return;
    if (dispatch_observer && handle != (VkPipeline)uint64_t(0x801)) {
        dispatch_observer->is_device_native(device);
        ++reentrant_compute_destroys;
    }
    wrong_parent += live.erase(Key::make(device, handle)) != 1;
    if (handle == (VkPipeline)uint64_t(0x801)) {
        ++viewport_frees[device];
        if (viewport_observer && viewport_observer->is_device_emulating(device)) ++active_variant_destroys;
        else ++retired_variant_destroys;
    }
}
void VKAPI_CALL bind(VkCommandBuffer cmd, VkPipelineBindPoint, VkPipeline pipeline) { bound[cmd] = pipeline; }
void VKAPI_CALL dispatch(VkCommandBuffer, uint32_t, uint32_t, uint32_t) { ++dispatches; }
void VKAPI_CALL execute_secondary(VkCommandBuffer,uint32_t,const VkCommandBuffer*) {}
std::vector<VkViewport> counted_viewports;
void VKAPI_CALL viewport_count(VkCommandBuffer, uint32_t count, const VkViewport* values) {
    counted_viewports.assign(values, values + count);
}
void VKAPI_CALL viewport(VkCommandBuffer, uint32_t, uint32_t, const VkViewport*) {}
void VKAPI_CALL draw(VkCommandBuffer cmd, uint32_t, uint32_t, uint32_t, uint32_t) {
    if (bound[cmd] == (VkPipeline)uint64_t(0x801)) ++draws;
}
} // namespace
void* core11_pipeline_mock_proc(const char* name) {
    if (!active) return nullptr;
    if (!recording_lookup && (!strcmp(name,"vkCmdSetViewport") || !strcmp(name,"vkCmdDraw") ||
                              !strcmp(name,"vkCmdBindPipeline"))) return nullptr;
#define PROC(command, function) if (!strcmp(name, #command)) return (void*)function
    PROC(vkCreateDevice, create); PROC(vkDestroyDevice, destroy_device);
    PROC(vkGetPhysicalDeviceProperties, properties); PROC(vkAllocateCommandBuffers, allocate);
    PROC(vkCreatePipelineLayout, layout); PROC(vkDestroyPipelineLayout, destroy_layout);
    PROC(vkCreateShaderModule, shader); PROC(vkDestroyShaderModule, destroy_shader);
    PROC(vkCreateComputePipelines, compute); PROC(vkCreateGraphicsPipelines, graphics);
    PROC(vkDestroyPipeline, destroy_pipeline); PROC(vkCmdBindPipeline, bind);
    PROC(vkCmdSetViewportWithCount, viewport_count); PROC(vkCmdSetViewportWithCountEXT, viewport_count);
    PROC(vkCmdDispatch, dispatch); PROC(vkCmdExecuteCommands, execute_secondary); PROC(vkCmdSetViewport, viewport); PROC(vkCmdDraw, draw);
#undef PROC
    return nullptr;
}
void run_core11_pipeline_regressions(void (*check)(bool, const char*)) {
    active = true;
    setenv("VULKAN_FIX_EMULATE_DISPATCH_BASE", "1", 1);
    auto& manager = LayerManager::get();
    auto compute_module = std::make_unique<Module<DispatchBaseModule>>();
    auto* compute_state = compute_module.get();
    dispatch_observer = compute_state;
    manager.register_module(std::move(compute_module));
    auto viewport_module = std::make_unique<Module<NegativeViewportModule>>();
    auto* viewport_state = viewport_module.get();
    viewport_observer = viewport_state;
    manager.register_module(std::move(viewport_module));
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    VkDevice devices[2]{};
    VkCommandBuffer commands[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        check(manager.dispatch_create_device(physical, &device_info, nullptr, &devices[i]) == VK_SUCCESS,
              "core11 lifetime: create an independently tracked emulated device");
        auto device = devices[i];
        VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocation.commandBufferCount = 1;
        check(manager.dispatch_allocate_command_buffers(device, &allocation, &commands[i]) == VK_SUCCESS,
              "core11 lifetime: establish command ownership through allocation");
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout source{};
        check(manager.dispatch_create_pipeline_layout(device, &li, nullptr, &source) == VK_SUCCESS,
              "core11 lifetime: retain a compatible private pipeline layout");
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = sizeof(post_push_comp); si.pCode = post_push_comp;
        auto module = (VkShaderModule)uint64_t(0x600);
        vkfix::ShaderModuleCache::get().remember(device, module, &si);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT; ci.layout = source;
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = module; ci.stage.pName = "main";
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo group{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        group.requiredSubgroupSize = i ? 32 : 16;
        uint32_t value = group.requiredSubgroupSize + 1;
        VkSpecializationMapEntry mapping{7,0,sizeof(value)};
        VkSpecializationInfo spec{1,&mapping,sizeof(value),&value};
        ci.stage.pNext = &group;
        ci.stage.pSpecializationInfo = &spec;
        VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
        flags2.flags = VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT | VK_PIPELINE_CREATE_2_DISPATCH_BASE_BIT;
        VkPipelineCreationFeedback compile_feedback{};
        VkPipelineCreationFeedbackCreateInfo feedback_info{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};
        feedback_info.pNext = &flags2; feedback_info.pPipelineCreationFeedback = &compile_feedback;
        if (device == b) ci.pNext = &feedback_info;
        VkPipelineRobustnessCreateInfo pipeline_policy{VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO};
        pipeline_policy.storageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
        if (device == b) flags2.pNext = &pipeline_policy;
        else ci.pNext = &pipeline_policy;
        VkPipelineRobustnessCreateInfo stage_policy{VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO};
        if (device == b) {
            stage_policy.storageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
            stage_policy.pNext = &group;
            ci.stage.pNext = &stage_policy;
        }
        std::vector<uint32_t> inline_code;
        VkShaderModuleCreateInfo inline_shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        if (device == b) {
            inline_code.assign(si.pCode, si.pCode + si.codeSize / sizeof(uint32_t));
            inline_shader.pCode = inline_code.data();
            inline_shader.codeSize = si.codeSize;
            inline_shader.pNext = ci.stage.pNext;
            ci.stage.pNext = &inline_shader;
            ci.stage.module = VK_NULL_HANDLE;
        }
        VkPipeline pipeline{};
        check(manager.dispatch_create_compute_pipelines(device, {}, 1, &ci, nullptr, &pipeline) == VK_SUCCESS &&
                  ci.flags == VK_PIPELINE_CREATE_DISPATCH_BASE_BIT,
              "core11 lifetime: remove unsupported native flags without changing caller input");
        if (device == b) {
            check(public_flags2_calls == 1 && compile_feedback.duration == 12345 &&
                  (flags2.flags & VK_PIPELINE_CREATE_2_DISPATCH_BASE_BIT) && feedback_info.pNext == &flags2 && ci.pNext == &feedback_info,
                  "compute creation clears dispatch-base only on its owned flags2 chain and preserves feedback output");
            flags2.flags = 0;
        }
        stage_policy.storageBuffers = pipeline_policy.storageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED;
        std::fill(inline_code.begin(), inline_code.end(), 0u);
        inline_shader.pCode = nullptr;
        group.requiredSubgroupSize = 0; mapping.constantID = 255; value = 0;
        vkfix::ShaderModuleCache::get().forget(device, module);
        // Reusing the same module handle must not change the existing pipeline.
        si.codeSize = sizeof(post_spirv14_comp); si.pCode = post_spirv14_comp;
        vkfix::ShaderModuleCache::get().remember(device, module, &si);
        manager.dispatch_destroy_pipeline_layout(device, source, nullptr);
        check(layout_frees[device] == 0, "core11 lifetime: source-layout destruction retains pipeline-owned layout");
        manager.dispatch_cmd_bind_pipeline(commands[i], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        manager.dispatch_cmd_dispatch_base(commands[i], 1, 0, 0, 1, 1, 1);
        check(compute_variants[device] == 1 && manager.command_recording_error(commands[i]) == VK_SUCCESS &&
                  bound[commands[i]] == pipeline,
              "core11 lifetime: dispatch survives destroyed/reused shader and destroyed application layout");

        si.codeSize = sizeof(post_draw_vert); si.pCode = post_draw_vert;
        vkfix::ShaderModuleCache::get().remember(device, module, &si);
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT; stage.module = module; stage.pName = "main";
        VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        view.viewportCount = 1;
        VkDynamicState state = VK_DYNAMIC_STATE_VIEWPORT;
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 1; dynamic.pDynamicStates = &state;
        VkGraphicsPipelineCreateInfo graphics_info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        graphics_info.stageCount = 1; graphics_info.pStages = &stage;
        graphics_info.pViewportState = &view; graphics_info.pDynamicState = &dynamic;
        std::vector<void*> allocations;
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        viewport_state->on_modify_pipeline_create_info(device, 0, graphics_info, vi, allocations);
        check(graphics_info.pStages == &stage && graphics_info.pViewportState == &view && allocations.empty(),
              "dynamic viewport variant preparation leaves original pipeline stage and viewport storage in place");
        const auto graphics_pipeline = (VkPipeline)uint64_t(0x800);
        VkBaseInStructure tail{VK_STRUCTURE_TYPE_MAX_ENUM,nullptr};
        VkPipelineCreationFeedback feedback{}; feedback.duration = 12345;
        VkPipelineCreationFeedbackCreateInfo report{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};
        report.pNext = &tail; report.pPipelineCreationFeedback = &feedback;
        VkPipelineCreateFlags2CreateInfo flags{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
        flags.flags = VK_PIPELINE_CREATE_2_DERIVATIVE_BIT | VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT;
        flags.pNext = &report; graphics_info.pNext = &flags;
        graphics_info.basePipelineHandle = graphics_pipeline;
        const auto graphics_cache = (VkPipelineCache)uint64_t(0x820 + i);
        viewport_state->on_post_create_graphics_pipelines(device, 1, &graphics_info, &graphics_pipeline, graphics_cache);
        check(last_graphics_cache == graphics_cache, "private viewport compilation shares the caller's active cache");
        check(private_chains_checked == i+1 && feedback.duration == 12345 &&
              graphics_info.pNext == &flags && flags.pNext == &report && report.pNext == &tail &&
              (flags.flags & VK_PIPELINE_CREATE_2_DERIVATIVE_BIT) && graphics_info.basePipelineHandle == graphics_pipeline,
              "private viewport compilation preserves application feedback, flags2 and original extension links");
        for (auto allocation : allocations) free(allocation);
        allocations.clear();
        VkViewport fixed{0,16,16,-16,0,1};
        view.pViewports = &fixed;
        graphics_info.pDynamicState = nullptr;
        reject_shader = true;
        viewport_state->on_modify_pipeline_create_info(device, 0, graphics_info, vi, allocations);
        reject_shader = false;
        check(graphics_info.pStages == &stage && graphics_info.pViewportState == &view &&
              fixed.height == -16 && fixed.y == 16 && stage.module == module,
              "failed static viewport shader creation preserves the original coordinates and stages");
        for (auto allocation : allocations) free(allocation);
    }
    check(private_flags2_calls == 1, "deferred dispatch variant retains flags2 after caller mutation without retaining feedback pointers");
    check(checked_robustness_snapshots == 2,
          "deferred variants retain pipeline robustness and a distinct optional stage override after caller mutation");
    check(compute_variants[b] == 1,
          "dispatch-base variant is compiled from inline SPIR-V after the caller overwrites its source");
    check(checked_compute_snapshots == 2,
          "deferred dispatch variants retain independent subgroup sizes, specialization mappings and data after caller mutation");
    check(flags_valid && dispatches == 2, "core11 lifetime: both devices dispatch with legal native flags");
    manager.dispatch_destroy_device(a, nullptr);
    check(viewport_frees[a] == 1 && viewport_frees[b] == 0 && layout_frees[a] == 1 && layout_frees[b] == 0 && !wrong_parent,
          "core11 lifetime: destroying device A cannot destroy device B's variants or private layout");
    const auto cmd = commands[1];
    const auto original = (VkPipeline)uint64_t(0x500);
    manager.dispatch_cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, original);
    manager.dispatch_cmd_dispatch_base(cmd, 1, 0, 0, 1, 1, 1);
    manager.dispatch_cmd_dispatch_base(cmd, 2, 0, 0, 1, 1, 1);
    check(compute_variants[b] == 2 && dispatches == 4 && manager.command_recording_error(cmd) == VK_SUCCESS,
          "core11 lifetime: surviving device retains cached variants and can create new bases");
    const auto child = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xee01));
    manager.dispatch_cmd_execute_commands(cmd, 1, &child);
    check(!compute_state->on_cmd_dispatch_base(cmd,2,0,0,1,1,1) && dispatches == 4,
          "secondary execution invalidates the primary dispatch-base pipeline binding");
    manager.dispatch_cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, original);
    variant_error = VK_ERROR_OUT_OF_HOST_MEMORY;
    manager.dispatch_cmd_dispatch_base(cmd, 3, 0, 0, 1, 1, 1);
    check(manager.command_recording_error(cmd) == VK_ERROR_OUT_OF_HOST_MEMORY && dispatches == 4,
          "core11 lifetime: failed internal creation reports recording error instead of silently losing dispatch");
    manager.dispatch_cmd_execute_commands(cmd, 1, &child);
    manager.dispatch_cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, original);
    check(manager.command_recording_error(cmd) == VK_ERROR_OUT_OF_HOST_MEMORY &&
          compute_state->on_cmd_dispatch_base(cmd,2,0,0,1,1,1) && dispatches == 4,
          "secondary execution and a subsequent rebind preserve a prior dispatch-base recording error");
    variant_error = VK_SUCCESS;
    compute_state->on_reset_command_buffer(cmd, 0);
    manager.dispatch_cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, original);
    manager.dispatch_cmd_dispatch_base(cmd, 3, 0, 0, 1, 1, 1);
    check(manager.command_recording_error(cmd) == VK_SUCCESS && dispatches == 5,
          "core11 lifetime: resetting the command buffer permits retry after allocation failure");
    manager.dispatch_cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)uint64_t(0x800));
    recording_lookup = false;
    VkViewport negative{0, 16, 16, -16, 0, 1};
    check(viewport_state->on_cmd_set_viewport(cmd, 0, 1, &negative), "core11 viewport: surviving command records negative viewport");
    manager.dispatch_cmd_draw(cmd, 3, 1, 0, 0);
    recording_lookup = true;
    check(draws == 1 && bound[cmd] == (VkPipeline)uint64_t(0x800),
          "core11 viewport: surviving device draws with the flipped pipeline and restores the original using cached functions");
    for (const char* name : {"vkCmdSetViewportWithCount","vkCmdSetViewportWithCountEXT"}) {
        VkViewport values[]{negative, {0,0,16,16,0,1}};
        manager.dispatch_cmd_viewport_count(cmd,2,values,name);
        check(counted_viewports.size() == 2 && counted_viewports[0].y == 0 && counted_viewports[0].height == 16 &&
              values[0].height == -16 && viewport_state->on_cmd_draw(cmd,3,1,0,0),
              "counted viewport preserves the input, converts native coordinates and selects the flipped variant");
        manager.dispatch_cmd_viewport_count(cmd,1,values+1,name);
        check(counted_viewports.size() == 1 && !viewport_state->on_cmd_draw(cmd,3,1,0,0),
              "a shorter positive counted viewport replaces the prior flipped recording");
    }
    manager.dispatch_cmd_viewport_count(cmd,1,&negative,"vkCmdSetViewportWithCount");
    const auto secondary = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xee01));
    manager.dispatch_cmd_execute_commands(cmd, 1, &secondary);
    viewport_state->on_cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)uint64_t(0x800));
    check(!viewport_state->on_cmd_draw(cmd, 3, 1, 0, 0),
          "executing secondary commands invalidates previously recorded negative viewport slots in the primary");
    viewport_state->on_cmd_set_viewport(cmd, 0, 1, &negative);
    viewport_state->on_reset_command_buffer(cmd, 0);
    viewport_state->on_cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)uint64_t(0x800));
    check(!viewport_state->on_cmd_draw(cmd, 3, 1, 0, 0),
          "a reset command buffer cannot inherit negative viewport slots when its pipeline is rebound");
    vkfix::state::ViewportRecording slots{};
    const VkViewport positive{0, 0, 16, 16, 0, 1};
    slots.update(2, 1, &negative);
    slots.update(5, 1, &positive);
    check(slots.needs_flip(true, 2) && !slots.needs_flip(true, 5) && !slots.needs_flip(false, 0) &&
          !slots.needs_flip(true, UINT32_MAX) && !slots.would_mix(5, 1, &negative) &&
          slots.would_mix(3, 1, &negative), "partial viewport updates preserve untouched slots and predict mixed dynamic indices");
    slots.update(5, 1, &negative);
    check(slots.needs_flip(true, UINT32_MAX),
          "a dynamically selected viewport can use the flipped variant when every recorded slot is negative");
    slots.update(0, 1, &positive, true);
    check(slots.flipped.size() == 1 && !slots.needs_flip(true, 2) && !slots.needs_flip(true, UINT32_MAX) &&
          !slots.would_mix(0, 1, &negative, true), "counted replacement discards out-of-range viewport slots");
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    const auto extra_layout = (VkPipelineLayout)uint64_t(0x779);
    reject_layout = true;
    compute_state->on_post_create_pipeline_layout(b, &layout_info, VK_SUCCESS, extra_layout);
    reject_layout = false;
    compute_state->on_destroy_pipeline_layout(b, extra_layout);
    check(!failed_layout_destroys, "failed dispatch-base layout clone does not destroy undefined native output");
    manager.dispatch_destroy_pipeline(b, original, nullptr);
    check(layout_frees[b] == 1, "core11 lifetime: the last owning pipeline releases its private layout");
    manager.dispatch_destroy_pipeline(b, (VkPipeline)uint64_t(0x800), nullptr);
    check(viewport_frees[b] == 1, "core11 viewport: application pipeline destruction retires its flipped variant immediately");
    VkShaderModuleCreateInfo many{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    many.codeSize = sizeof(post_push_comp); many.pCode = post_push_comp;
    const auto first_module = (VkShaderModule)uint64_t(0x100000);
    for (uint64_t i = 0; i < 4097; ++i)
        vkfix::ShaderModuleCache::get().remember(b, (VkShaderModule)(0x100000 + i), &many);
    auto snapshot = vkfix::ShaderModuleCache::get().acquire(b, first_module);
    check(snapshot && snapshot->size() == sizeof(post_push_comp) / 4 &&
              snapshot == vkfix::ShaderModuleCache::get().acquire(b, first_module),
          "core11 shader cache: 4097 live modules cannot evict another live module and snapshots share immutable bytes");
    std::weak_ptr<const std::vector<uint32_t>> lifetime = snapshot;
    manager.dispatch_destroy_device(b, nullptr);
    check(snapshot && !vkfix::ShaderModuleCache::get().acquire(b, first_module),
          "core11 shader cache: device retirement clears lookup ownership without invalidating an acquired snapshot");
    snapshot.reset();
    check(lifetime.expired(), "core11 shader cache: the last snapshot releases its bytes after device retirement");
    check(live.empty() && !wrong_parent, "core11 lifetime: all private pipelines have exactly one device-correct destruction");
    unsetenv("VULKAN_FIX_EMULATE_DISPATCH_BASE");
    check(active_variant_creates == 2 && active_variant_destroys == 1 && retired_variant_destroys == 1,
          "viewport driver callbacks can inspect active pipeline ownership and detached device retirement");
    check(reentrant_layout_destroys == 2 && reentrant_compute_destroys == compute_variants[a] + compute_variants[b],
          "dispatch-base layout and pipeline destruction allows reentrant device state inspection");
    dispatch_observer = nullptr;
    viewport_observer = nullptr;
    active = false;
}
