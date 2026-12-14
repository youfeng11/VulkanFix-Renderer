#include "runtime/binding_commands.h"
#include "core/layer_module.h"
#include "core/discard_state_repair.h"
#include "core/tbdr_barrier_optimizer.h"
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct Provider {
    VkDevice device{};
    VkCommandBuffer command{};
    vkfix::backend::DeviceDispatchTable* native = nullptr;
    bool valid = true;
    unsigned lookups = 0, device_lookups = 0, proc_lookups = 0, vertices = 0, vertices2 = 0, viewports = 0, scissors = 0, sets = 0, pushes = 0, indices = 0, extended = 0;
    VkDeviceSize stride = 0;
    std::vector<std::string> events, names;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkCommandBuffer command) { auto& p = providers[N]; p.valid &= command == p.command; return p; }
vkfix::runtime::CommandBackend backend(void* owner, VkCommandBuffer command) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= command == p.command; ++p.lookups; p.events.push_back("backend"); return {p.device,p.native};
}
VkDevice device(void* owner, VkCommandBuffer command) { auto& p = *static_cast<Provider*>(owner); p.valid &= command == p.command; ++p.device_lookups; return p.device; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL bind(VkCommandBuffer command, VkPipelineBindPoint, VkPipeline) { provider<N>(command).events.push_back("native:bind"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL vertices(VkCommandBuffer command, uint32_t first, uint32_t count, const VkBuffer*, const VkDeviceSize* offsets) {
    auto& p = provider<N>(command); ++p.vertices; p.valid &= first == 2 && count == 1 && offsets[0] == 64;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL vertices2(VkCommandBuffer command, uint32_t first, uint32_t count, const VkBuffer*, const VkDeviceSize* offsets, const VkDeviceSize* sizes, const VkDeviceSize* strides) {
    auto& p = provider<N>(command); ++p.vertices2; p.valid &= first == 2 && count == 1 && offsets[0] == 64 && sizes[0] == 128; p.stride = strides[0];
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL viewport(VkCommandBuffer command, uint32_t first, uint32_t count, const VkViewport* values) {
    auto& p = provider<N>(command); ++p.viewports; p.valid &= !first && count == 1 && values[0].width == 32;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL scissor(VkCommandBuffer command, uint32_t first, uint32_t count, const VkRect2D* values) {
    auto& p = provider<N>(command); ++p.scissors; p.valid &= !first && count == 1 && values[0].extent.width == 32;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL sets(VkCommandBuffer command, VkPipelineBindPoint, VkPipelineLayout, uint32_t first, uint32_t count, const VkDescriptorSet*, uint32_t dynamic_count, const uint32_t* offsets) {
    auto& p = provider<N>(command); ++p.sets; p.events.push_back("native:sets"); p.valid &= first == 2 && count == 1 && dynamic_count == 1 && offsets[0] == 48;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL push(VkCommandBuffer command, VkPipelineLayout, VkShaderStageFlags, uint32_t offset, uint32_t size, const void* values) {
    auto& p = provider<N>(command); ++p.pushes; p.valid &= offset == 4 && size == 4 && *static_cast<const uint32_t*>(values) == 0x1234abcd;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL index(VkCommandBuffer command, VkBuffer, VkDeviceSize offset, VkIndexType type) {
    auto& p = provider<N>(command); ++p.indices; p.valid &= offset == 32 && type == VK_INDEX_TYPE_UINT16;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL sets2(VkCommandBuffer command, const VkBindDescriptorSetsInfo* info) {
    auto& p = provider<N>(command); ++p.extended; p.valid &= info->firstSet == 2 && info->descriptorSetCount == 1;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL push2(VkCommandBuffer command, const VkPushConstantsInfo* info) {
    auto& p = provider<N>(command); ++p.extended; p.valid &= info->size == 4 && *static_cast<const uint32_t*>(info->pValues) == 0x1234abcd;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL index2(VkCommandBuffer command, VkBuffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType type) {
    auto& p = provider<N>(command); ++p.extended; p.valid &= offset == 32 && size == 128 && type == VK_INDEX_TYPE_UINT16;
}
void* resolve(void* owner, VkDevice target, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= target == p.device; ++p.proc_lookups; p.names.emplace_back(name);
    const bool first = target == providers[0].device;
    if (!std::strcmp(name,"vkCmdBindDescriptorSets2KHR")) return first ? (void*)sets2<0> : (void*)sets2<1>;
    if (!std::strcmp(name,"vkCmdPushConstants2KHR")) return first ? (void*)push2<0> : (void*)push2<1>;
    if (!std::strcmp(name,"vkCmdBindIndexBuffer2")) return first ? (void*)index2<0> : (void*)index2<1>;
    p.valid = false; return nullptr;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CmdBindPipeline = bind<N>; t.CmdBindVertexBuffers = vertices<N>; t.CmdBindVertexBuffers2 = vertices2<N>;
    t.CmdSetViewport = viewport<N>; t.CmdSetScissor = scissor<N>; t.CmdBindDescriptorSets = sets<N>; t.CmdPushConstants = push<N>; t.CmdBindIndexBuffer = index<N>;
    return t;
}
struct Observer : IVulkanLayerModule {
    Provider& p; const char* label;
    bool handle_viewport = false, handle_push = false;
    unsigned descriptor_binds = 0;
    Observer(Provider& p, const char* label) : p(p), label(label) {}
    const char* get_name() const override { return label; }
    void on_cmd_bind_pipeline(VkCommandBuffer command, VkPipelineBindPoint, VkPipeline) override { p.valid &= command == p.command; p.events.push_back(label); }
    void on_cmd_bind_vertex_buffers(VkCommandBuffer command, uint32_t, uint32_t, const VkBuffer*, const VkDeviceSize*) override { p.valid &= command == p.command; p.events.push_back(label); }
    void on_cmd_bind_vertex_buffers2(VkCommandBuffer command, uint32_t, uint32_t count, const VkBuffer*, const VkDeviceSize*, VkDeviceSize* strides) override {
        p.valid &= command == p.command && count == 1; strides[0] = 0;
    }
    bool on_cmd_set_viewport(VkCommandBuffer command, uint32_t, uint32_t, const VkViewport*) override { p.valid &= command == p.command; return handle_viewport; }
    void on_cmd_bind_descriptor_sets(VkCommandBuffer command, VkPipelineBindPoint, VkPipelineLayout,
                                     uint32_t, uint32_t, VkDevice device) override {
        ++descriptor_binds;
        p.valid &= command == p.command && device == p.device;
        p.events.push_back("track:sets");
    }
    bool on_cmd_push_descriptor_set(VkCommandBuffer command, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkWriteDescriptorSet*) override { p.valid &= command == p.command; return handle_push; }
    bool on_cmd_push_descriptor_set_with_template(VkCommandBuffer command, VkDescriptorUpdateTemplate, VkPipelineLayout, uint32_t, const void*) override { p.valid &= command == p.command; return handle_push; }
};
}
void run_binding_command_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {};
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    auto& optimizer = TBDRBarrierOptimizer::get(); const bool enabled = optimizer.is_enabled(); optimizer.set_enabled(true);
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xf101 + i)); p.command = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xf111 + i)); p.native = &native[i];
        std::atomic<uint32_t> bypass{DirectDrawBypass};
        Observer dispatch(p,"dispatch"), viewport_module(p,"viewport"), divisor(p,"divisor"), push_module(p,"push");
        BindingCommandsContext context; context.owner = &p; context.backend_for_command = backend; context.device_for_command = device; context.resolve_proc = resolve; context.bypass = &bypass;
        context.dispatch_module = &dispatch; context.viewport_module = &viewport_module; context.divisor_module = &divisor; context.push_module = &push_module;
        BindingCommands service(context);
        const auto pipeline = (VkPipeline)uint64_t(0xf122);
        const auto layout = (VkPipelineLayout)uint64_t(0xf133);
        const auto buffer = (VkBuffer)uint64_t(0xf144);
        const auto set = (VkDescriptorSet)uint64_t(0xf155);
        service.bind_pipeline(p.command,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline,nullptr);
        check(p.lookups == 1 && !p.device_lookups && !p.proc_lookups && p.events == std::vector<std::string>{"dispatch","viewport","backend","native:bind"},
            "binding runtime publishes compute and viewport tracking before native pipeline bypass");
        bypass = 0; p.events.clear(); service.bind_pipeline(p.command,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline,nullptr);
        check(p.events == std::vector<std::string>{"dispatch","viewport","divisor","backend","native:bind"},
            "binding runtime preserves divisor tracking outside the pipeline bypass path");
        VkDeviceSize offset = 64, size = 128, stride = 8;
        service.bind_vertices2(p.command,2,1,&buffer,&offset,&size,&stride);
        check(p.vertices2 == 1 && !p.stride && stride == 8 && offset == 64 && size == 128,
            "binding runtime rewrites only owned dynamic strides for divisor emulation");
        native[i].CmdBindVertexBuffers2 = nullptr;
        service.bind_vertices2(p.command,2,1,&buffer,&offset,&size,&stride);
        check(p.vertices == 1 && stride == 8,
            "binding runtime retains the legacy vertex-binding fallback when bind2 is unavailable");
        bypass = DirectDrawBypass; const auto lookups = p.lookups;
        VkViewport vp{0,0,32,32,0,1}; viewport_module.handle_viewport = true;
        service.set_viewport(p.command,0,1,&vp,nullptr);
        check(p.lookups == lookups && !p.viewports,
            "binding runtime avoids native lookup when viewport emulation handles the command");
        viewport_module.handle_viewport = false; service.set_viewport(p.command,0,1,&vp,nullptr);
        uint32_t dynamic_offset = 48; p.events.clear();
        service.bind_sets(p.command,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,2,1,&set,1,&dynamic_offset,nullptr);
        check(p.sets == 1 && p.events == std::vector<std::string>{"backend","track:sets","native:sets"} && dynamic_offset == 48,
            "binding runtime shares the device lookup with descriptor tracking and preserves caller arrays");
        uint32_t value = 0x1234abcd;
        service.push_constants(p.command,layout,VK_SHADER_STAGE_VERTEX_BIT,4,4,&value,nullptr);
        service.bind_index(p.command,buffer,32,VK_INDEX_TYPE_UINT16,nullptr);
        check(p.pushes == 1 && p.indices == 1 && !p.proc_lookups && value == 0x1234abcd,
            "binding runtime uses cached device functions for push constants and index bindings");
        VkBindDescriptorSetsInfo info{VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO}; info.layout = layout; info.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;
        info.firstSet = 2; info.descriptorSetCount = 1; info.pDescriptorSets = &set;
        service.bind_sets2(p.command,&info,"vkCmdBindDescriptorSets2KHR");
        VkPushConstantsInfo push_info{VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO}; push_info.layout = layout; push_info.stageFlags = VK_SHADER_STAGE_VERTEX_BIT; push_info.offset = 4; push_info.size = 4; push_info.pValues = &value;
        service.push_constants2(p.command,&push_info,"vkCmdPushConstants2KHR"); service.bind_index2(p.command,buffer,32,128,VK_INDEX_TYPE_UINT16,"vkCmdBindIndexBuffer2");
        check(push_module.descriptor_binds == 3 && p.extended == 3 && p.names == std::vector<std::string>{"vkCmdBindDescriptorSets2KHR","vkCmdPushConstants2KHR","vkCmdBindIndexBuffer2"},
            "binding runtime tracks both descriptor stage domains and preserves exact core or KHR resolver names");
        push_module.handle_push = true; const auto before_push = p.lookups, before_device = p.device_lookups;
        service.push_descriptors(p.command,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,0,0,nullptr);
        service.push_template(p.command,(VkDescriptorUpdateTemplate)uint64_t(0xf166),layout,0,&value,nullptr);
        check(p.lookups == before_push && p.device_lookups == before_device,
            "binding runtime avoids native lookup after handled push-descriptor and template commands");

        VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2}; memory.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; memory.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        memory.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; memory.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; dependency.memoryBarrierCount = 1; dependency.pMemoryBarriers = &memory;
        VkDependencyInfo optimized{}; TBDRBarrierOptimizer::ScratchStorage2 scratch;
        optimizer.on_cmd_begin(p.command);
        const bool first = optimizer.optimize_dependency_info(p.command,&dependency,optimized,scratch);
        service.bind_pipeline(p.command,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline,nullptr); service.bind_vertices(p.command,2,1,&buffer,&offset,nullptr);
        const bool duplicate = optimizer.optimize_dependency_info(p.command,&dependency,optimized,scratch);
        check(first && !duplicate,"binding runtime keeps ordinary pipeline and vertex binds inside the exact-barrier deduplication window");

        auto& repair = vkfix::DiscardStateRepair::get(); repair.enable(p.device,1);
        VkPipelineRasterizationStateCreateInfo raster[2]{{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO},{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}}; raster[0].rasterizerDiscardEnable = VK_TRUE;
        VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; view.viewportCount = view.scissorCount = 1;
        VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR}; VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO}; dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = states;
        VkGraphicsPipelineCreateInfo infos[2]{}; VkPipeline pipelines[]{pipeline,(VkPipeline)uint64_t(0xf177)};
        for (unsigned n = 0; n < 2; ++n) { infos[n] = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO}; infos[n].pRasterizationState = &raster[n]; infos[n].pViewportState = &view; infos[n].pDynamicState = &dynamic; }
        repair.remember_pipelines(p.device,2,infos,pipelines);
        service.set_viewport(p.command,0,1,&vp,nullptr); VkRect2D rect{{0,0},{32,32}}; service.set_scissor(p.command,0,1,&rect);
        const auto vp_before = p.viewports, sc_before = p.scissors;
        service.bind_pipeline(p.command,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelines[0],nullptr);
        service.bind_pipeline(p.command,VK_PIPELINE_BIND_POINT_COMPUTE,pipelines[1],nullptr);
        service.bind_pipeline(p.command,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelines[1],nullptr);
        check(p.viewports == vp_before + 1 && p.scissors == sc_before + 1 && p.proc_lookups == 3,
            "binding runtime restores measured discard state after native binding without disturbing a pending graphics restore on compute binds");
        repair.forget_device(p.device); optimizer.on_cmd_free(p.command);
    }
    optimizer.set_enabled(enabled);
    check(providers[0].valid && providers[1].valid,
        "binding runtime isolates command providers, cached native entry points and caller values across devices");
}
