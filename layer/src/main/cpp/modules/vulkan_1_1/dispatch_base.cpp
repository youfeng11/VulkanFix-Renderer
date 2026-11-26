#include "dispatch_base.h"
#include "core/vk_pnext.h"
#include "layer_manager.h"
#include "shader/shader_rewriter.h"
#include "shader_module_cache.h"
#include "vk_common.h"

#include <cstdlib>
#include <cstring>
#include <vector>

REGISTER_LAYER_MODULE(DispatchBaseModule);

void DispatchBaseModule::set_native_route(VkDevice device, bool available) {
    const char *force = getenv("VULKAN_FIX_EMULATE_DISPATCH_BASE");
    if (force && (!strcmp(force, "1") || strcasecmp(force, "true") == 0 ||
                  strcasecmp(force, "force") == 0))
        available = false;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_devices[device].emulate = !available;
}

void DispatchBaseModule::on_post_create_device(VkPhysicalDevice physicalDevice,
                                               VkDevice device, VkResult result,
                                               void *) {
    if (result != VK_SUCCESS || device == VK_NULL_HANDLE) return;
    // Conservative until LayerManager installs the actual enabled route.
    set_native_route(device, false);
}

bool DispatchBaseModule::is_emulating(VkDevice device) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_devices.find(device);
    return it != m_devices.end() && it->second.emulate;
}

bool DispatchBaseModule::is_device_native(VkDevice device) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto it = m_devices.find(device);
    return it != m_devices.end() && !it->second.emulate;
}

DispatchBaseModule::RetainedLayout::~RetainedLayout() {
    if (handle) native->DestroyPipelineLayout(device, handle, nullptr);
}
DispatchBaseModule::PipelineRecord::~PipelineRecord() {
    for (const auto& item : variants)
        info.layout->native->DestroyPipeline(info.layout->device, item.second, nullptr);
}
void DispatchBaseModule::on_post_create_pipeline_layout(VkDevice device, const VkPipelineLayoutCreateInfo* info,
                                                        VkResult result, VkPipelineLayout handle) {
    if (result != VK_SUCCESS || !info || !handle || !is_emulating(device)) return;
    auto retained = std::make_shared<RetainedLayout>();
    retained->device = device;
    retained->native = LayerManager::get().get_dispatch_table_slow(device);
    if (retained->native->CreatePipelineLayout && retained->native->DestroyPipelineLayout) {
        VkPipelineLayout copy{};
        retained->result = retained->native->CreatePipelineLayout(device, info, nullptr, &copy);
        if (retained->result == VK_SUCCESS) retained->handle = copy;
    }
    std::lock_guard lock(m_mutex);
    m_devices.at(device).layouts.emplace(handle, retained);
}
void DispatchBaseModule::on_destroy_pipeline_layout(VkDevice device, VkPipelineLayout handle) {
    std::shared_ptr<RetainedLayout> retired;
    {
        std::lock_guard lock(m_mutex);
        auto owner = m_devices.find(device);
        if (owner == m_devices.end()) return;
        auto node = owner->second.layouts.extract(handle);
        if (!node.empty()) retired = std::move(node.mapped());
    }
}
void DispatchBaseModule::on_modify_compute_pipeline_create_info(VkDevice device, VkComputePipelineCreateInfo& info) {
    if (is_emulating(device)) info.flags &= ~VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
}
void DispatchBaseModule::on_post_create_compute_pipelines(VkDevice device, uint32_t count,
    const VkComputePipelineCreateInfo* infos, const VkPipeline* pipelines) {
    if (!infos || !pipelines || !is_emulating(device)) return;
    for (uint32_t i = 0; i < count; ++i) {
        if (!pipelines[i]) continue;
        const auto& ci = infos[i];
        auto record = std::make_shared<PipelineRecord>(ci.stage);
        auto& info = record->info;
        info.flags = ci.flags;
        if (auto flags = vku::find_pnext<VkPipelineCreateFlags2CreateInfo>(ci.pNext, VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO))
            info.flags2 = flags->flags;
        if (auto robustness = vku::find_pnext<VkPipelineRobustnessCreateInfo>(ci.pNext, VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO)) {
            info.robustness = *robustness;
            info.robustness->pNext = nullptr;
        }
        // A shader module and its numeric handle may be destroyed/reused as
        // soon as the application has created its pipeline. Own these bytes.
        info.code = vkfix::ShaderModuleCache::get().acquire_stage(device, ci.stage);
        std::lock_guard lock(m_mutex);
        auto& objects = m_devices.at(device);
        auto layout = objects.layouts.find(ci.layout);
        if (layout != objects.layouts.end()) info.layout = layout->second;
        objects.pipelines.emplace(pipelines[i], std::move(record));
    }
}
void DispatchBaseModule::on_destroy_pipeline(VkDevice device, VkPipeline pipeline) {
    std::shared_ptr<PipelineRecord> retired;
    {
        std::lock_guard lock(m_mutex);
        auto owner = m_devices.find(device);
        if (owner == m_devices.end()) return;
        auto node = owner->second.pipelines.extract(pipeline);
        if (!node.empty()) retired = std::move(node.mapped());
    }
}
void DispatchBaseModule::on_destroy_device(VkDevice device) {
    decltype(m_devices)::node_type retired;
    {
        std::lock_guard lock(m_mutex);
        retired = m_devices.extract(device);
        for (auto it = m_recordings.begin(); it != m_recordings.end();) {
            if (it->second.device == device) it = m_recordings.erase(it);
            else ++it;
        }
    }
}
void DispatchBaseModule::on_begin_command_buffer(VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo*) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_recordings.erase(commandBuffer);
}
void DispatchBaseModule::on_reset_command_buffer(VkCommandBuffer cmd, VkCommandBufferResetFlags) {
    on_begin_command_buffer(cmd, nullptr);
}
void DispatchBaseModule::on_free_command_buffers(VkDevice, uint32_t count, const VkCommandBuffer* commands) {
    if (commands) for (uint32_t i = 0; i < count; ++i) on_begin_command_buffer(commands[i], nullptr);
}
VkResult DispatchBaseModule::command_recording_error(VkCommandBuffer cmd) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto found = m_recordings.find(cmd);
    return found == m_recordings.end() ? VK_SUCCESS : found->second.error;
}
void DispatchBaseModule::forget_bound_pipeline(VkCommandBuffer cmd) {
    std::lock_guard lock(m_mutex);
    auto record = m_recordings.find(cmd);
    if (record != m_recordings.end()) record->second.pipeline = VK_NULL_HANDLE;
}
void DispatchBaseModule::on_cmd_bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    if (point != VK_PIPELINE_BIND_POINT_COMPUTE) return;
    const auto device = LayerManager::get().get_device_for_cmd(cmd);
    if (!is_emulating(device)) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& record = m_recordings[cmd];
    record.device = device;
    record.pipeline = pipeline;
}
VkPipeline DispatchBaseModule::variant_for(VkDevice device, VkPipeline pipeline,
    const uint32_t base[3], bool* no_offset, VkResult& result) {
    if (no_offset) *no_offset = false;
    result = VK_ERROR_UNKNOWN;
    const std::array<uint32_t,3> key{base[0],base[1],base[2]};
    std::shared_ptr<PipelineRecord> record;
    {
        std::lock_guard lock(m_mutex);
        const auto owner = m_devices.find(device);
        if (owner == m_devices.end()) return VK_NULL_HANDLE;
        const auto found = owner->second.pipelines.find(pipeline);
        if (found == owner->second.pipelines.end()) return VK_NULL_HANDLE;
        record = found->second;
        auto cached = record->variants.find(key);
        if (cached != record->variants.end()) { result = VK_SUCCESS; return cached->second; }
    }
    const ComputeInfo& info = record->info;
    if (!info.code || info.code->empty()) return VK_NULL_HANDLE;
    auto code = *info.code;
    if (!ShaderRewriter::get().offset_invocation_ids(code, base[0], base[1], base[2], info.stage.entry.c_str(), no_offset)) {
        if (no_offset && *no_offset) result = VK_SUCCESS;
        return VK_NULL_HANDLE;
    }
    if (!info.layout || info.layout->result != VK_SUCCESS) {
        if (info.layout) result = info.layout->result;
        return VK_NULL_HANDLE;
    }
    const auto& native = *info.layout->native;
    const auto create_shader = native.CreateShaderModule;
    const auto destroy_shader = native.DestroyShaderModule;
    const auto create_pipeline = native.CreateComputePipelines;
    const auto destroy_pipeline = native.DestroyPipeline;
    if (!create_shader || !destroy_shader || !create_pipeline || !destroy_pipeline) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader.codeSize = code.size() * sizeof(uint32_t);
    shader.pCode = code.data();
    VkShaderModule module{};
    result = create_shader(device, &shader, nullptr, &module);
    if (result != VK_SUCCESS) return VK_NULL_HANDLE;
    VkSpecializationInfo spec{};
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.flags = info.flags & ~(VK_PIPELINE_CREATE_DERIVATIVE_BIT | VK_PIPELINE_CREATE_DISPATCH_BASE_BIT);
    VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    if (info.robustness) ci.pNext = &*info.robustness;
    if (info.flags2) {
        flags2.flags = *info.flags2 & ~(VK_PIPELINE_CREATE_2_DERIVATIVE_BIT | VK_PIPELINE_CREATE_2_DISPATCH_BASE_BIT);
        flags2.pNext = ci.pNext;
        ci.pNext = &flags2;
        ci.flags = 0;
    }
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{};
    ci.stage = info.stage.describe(module, spec, subgroup);
    ci.layout = info.layout->handle;
    ci.basePipelineIndex = -1;
    VkPipeline variant{};
    result = create_pipeline(device, VK_NULL_HANDLE, 1, &ci, nullptr, &variant);
    destroy_shader(device, module, nullptr);
    if (result != VK_SUCCESS) { if (variant) destroy_pipeline(device, variant, nullptr); return VK_NULL_HANDLE; }
    VkPipeline selected{};
    try {
        std::lock_guard lock(m_mutex);
        const auto inserted = record->variants.emplace(key, variant);
        if (inserted.second) return variant;
        selected = inserted.first->second;
    } catch (const std::bad_alloc&) {
        result = VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    destroy_pipeline(device, variant, nullptr);
    return selected;
}
bool DispatchBaseModule::on_cmd_dispatch_base(VkCommandBuffer cmd, uint32_t bx, uint32_t by,
    uint32_t bz, uint32_t gx, uint32_t gy, uint32_t gz) {
    const auto device = LayerManager::get().get_device_for_cmd(cmd);
    if (!is_emulating(device)) return false;
    if (command_recording_error(cmd) != VK_SUCCESS) return true;
    const auto& native = LayerManager::get().get_dispatch_table(device);
    const auto dispatch = native.CmdDispatch;
    const auto bind = native.CmdBindPipeline;
    if (!dispatch || !bind) return false;
    if (!(bx | by | bz)) { dispatch(cmd, gx, gy, gz); return true; }
    VkPipeline original{};
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto found = m_recordings.find(cmd);
        if (found == m_recordings.end() || found->second.device != device || !found->second.pipeline) return false;
        original = found->second.pipeline;
    }
    const uint32_t base[]{bx, by, bz};
    bool no_offset = false;
    VkResult result;
    VkPipeline variant = variant_for(device, original, base, &no_offset, result);
    if (!variant && !no_offset) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_recordings.at(cmd).error = result;
        return true;
    }
    if (variant) bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, variant);
    dispatch(cmd, gx, gy, gz);
    if (variant) bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, original);
    return true;
}
