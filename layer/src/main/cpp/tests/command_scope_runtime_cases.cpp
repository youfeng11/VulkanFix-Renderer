#include "runtime/query_commands.h"
#include "runtime/debug_tools.h"
#include "runtime/binding_commands.h"
#include "runtime/device_group_resources.h"
#include "core/layer_module.h"
#include "core/tbdr_barrier_optimizer.h"
#include "pipe/command_replay.h"
#include <array>
#include <cstring>
#include <string>
#include <vector>
namespace {
struct Provider {
    VkDevice device{}; VkInstance instance{}; VkCommandBuffer command{};
    vkfix::backend::DeviceDispatchTable* native = nullptr;
    const VkAllocationCallbacks* allocator = nullptr;
    bool valid = true, omit = false, handle_peer = false;
    int depth = 0;
    unsigned device_lookups = 0, backend_lookups = 0, labels = 0, messages = 0, peers = 0;
    std::vector<std::string> events;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& command_provider(VkCommandBuffer command) { auto& p = providers[N]; p.valid &= command == p.command; return p; }
VkDevice device(void* owner, VkCommandBuffer command) { auto& p = *static_cast<Provider*>(owner); p.valid &= command == p.command; ++p.device_lookups; return p.device; }
const vkfix::backend::DeviceDispatchTable* table(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.backend_lookups; p.events.push_back("backend"); return p.native; }
vkfix::runtime::CommandBackend backend(void* owner, VkCommandBuffer command) { const auto d = device(owner,command); return {d,table(owner,d)}; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL begin(VkCommandBuffer command, VkQueryPool, uint32_t query, VkQueryControlFlags flags) { auto& p = command_provider<N>(command); p.valid &= query == 2 && flags == 0 && p.depth > 0; p.events.push_back("query:begin"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL end(VkCommandBuffer command, VkQueryPool, uint32_t query) { auto& p = command_provider<N>(command); p.valid &= query == 2 && !p.depth; p.events.push_back("query:end"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL reset(VkCommandBuffer command, VkQueryPool, uint32_t first, uint32_t count) { auto& p = command_provider<N>(command); p.valid &= first == 2 && count == 1; p.events.push_back("query:reset"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL begin_indexed(VkCommandBuffer command, VkQueryPool, uint32_t query, VkQueryControlFlags, uint32_t index) { auto& p = command_provider<N>(command); p.valid &= query == 2 && index == 3 && p.depth > 0; p.events.push_back("indexed:begin"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL end_indexed(VkCommandBuffer command, VkQueryPool, uint32_t query, uint32_t index) { auto& p = command_provider<N>(command); p.valid &= query == 2 && index == 3 && p.depth > 0; p.events.push_back("indexed:end"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL begin_feedback(VkCommandBuffer command, uint32_t first, uint32_t count, const VkBuffer*, const VkDeviceSize* offsets) { auto& p = command_provider<N>(command); p.valid &= first == 0 && count == 1 && offsets[0] == 64 && p.depth > 0; p.events.push_back("feedback:begin"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL end_feedback(VkCommandBuffer command, uint32_t first, uint32_t count, const VkBuffer*, const VkDeviceSize* offsets) { auto& p = command_provider<N>(command); p.valid &= first == 0 && count == 1 && offsets[0] == 64 && p.depth > 0; p.events.push_back("feedback:end"); }
constexpr VkBindTransformFeedbackBuffer2InfoEXT address_feedback_info{
    VK_STRUCTURE_TYPE_BIND_TRANSFORM_FEEDBACK_BUFFER_2_INFO_EXT, nullptr, {0x100000040ull, 96},
    VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR | VK_ADDRESS_COMMAND_TRANSFORM_FEEDBACK_BUFFER_USAGE_BIT_KHR,
};
template<unsigned N> VKAPI_ATTR void VKAPI_CALL bind_feedback_address(VkCommandBuffer command, uint32_t first,
    uint32_t count, const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    auto& p = command_provider<N>(command);
    p.valid &= !p.depth && first == 0 && count == 1 && infos &&
        infos[0].addressRange.address == address_feedback_info.addressRange.address &&
        infos[0].addressRange.size == address_feedback_info.addressRange.size &&
        infos[0].addressFlags == address_feedback_info.addressFlags;
    p.events.push_back("feedback address:bind");
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL begin_feedback_address(VkCommandBuffer command, uint32_t first,
    uint32_t count, const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    auto& p = command_provider<N>(command);
    p.valid &= p.depth > 0 && first == 0 && count == 0 && !infos;
    p.events.push_back("feedback address:begin");
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL end_feedback_address(VkCommandBuffer command, uint32_t first,
    uint32_t count, const VkBindTransformFeedbackBuffer2InfoEXT* infos) {
    auto& p = command_provider<N>(command);
    p.valid &= p.depth > 0 && first == 0 && count == 0 && !infos;
    p.events.push_back("feedback address:end");
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL conditional(VkCommandBuffer command, const VkConditionalRenderingBeginInfoEXT* info) { auto& p = command_provider<N>(command); p.valid &= info->offset == 64 && p.depth > 0; p.events.push_back("conditional:begin"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL conditional_end(VkCommandBuffer command) { auto& p = command_provider<N>(command); p.valid &= !p.depth; p.events.push_back("conditional:end"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL restore_predicate(VkCommandBuffer command, const VkConditionalRenderingBeginInfoEXT* info) {
    auto& p = command_provider<N>(command);
    p.valid &= info && info->buffer == (VkBuffer)uint64_t(0xc744) && info->offset == 64 &&
        info->flags == VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
    p.events.push_back("predicate:restore");
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL line(VkCommandBuffer command, float value) { auto& p = command_provider<N>(command); p.valid &= value == 1.25f; p.events.push_back("state:line"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL blend(VkCommandBuffer command, const float values[4]) { auto& p = command_provider<N>(command); p.valid &= values[0] == 0.25f && values[3] == 1; p.events.push_back("state:blend"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL label(VkCommandBuffer command, const VkDebugUtilsLabelEXT* info) { auto& p = command_provider<N>(command); ++p.labels; p.valid &= !std::strcmp(info->pLabelName,"scope"); }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL label_end(VkCommandBuffer command) { ++command_provider<N>(command).labels; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL object_name(VkDevice device, const VkDebugUtilsObjectNameInfoEXT* info) { auto& p = providers[N]; p.valid &= device == p.device && info->objectHandle == 0xfeedface12345678ull; return VK_ERROR_OUT_OF_HOST_MEMORY; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_messenger(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks* allocator, VkDebugUtilsMessengerEXT* output) { auto& p = providers[N]; p.valid &= instance == p.instance && allocator == p.allocator; *output = (VkDebugUtilsMessengerEXT)uint64_t(0xc811); ++p.messages; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_messenger(VkInstance instance, VkDebugUtilsMessengerEXT messenger, const VkAllocationCallbacks* allocator) { auto& p = providers[N]; p.valid &= instance == p.instance && messenger == (VkDebugUtilsMessengerEXT)uint64_t(0xc811) && allocator == p.allocator; ++p.messages; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL message(VkInstance instance, VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types, const VkDebugUtilsMessengerCallbackDataEXT* data) { auto& p = providers[N]; p.valid &= instance == p.instance && severity == VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT && types == VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT && data->messageIdNumber == 17; ++p.messages; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL peer(VkDevice device, uint32_t heap, uint32_t local, uint32_t remote, VkPeerMemoryFeatureFlags* output) { auto& p = providers[N]; p.valid &= device == p.device && heap == 1 && local == 2 && remote == 3; ++p.peers; *output = VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT; }
void* resolve(void* owner, VkDevice target, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= target == p.device; const bool first = target == providers[0].device;
    if (p.omit) return nullptr;
#define ROUTE(vk, fn) if (!std::strcmp(name,vk)) return first ? (void*)fn<0> : (void*)fn<1>
    ROUTE("vkCmdBeginQueryIndexedEXT",begin_indexed); ROUTE("vkCmdEndQueryIndexedEXT",end_indexed); ROUTE("vkCmdBeginTransformFeedbackEXT",begin_feedback); ROUTE("vkCmdEndTransformFeedbackEXT",end_feedback); ROUTE("vkCmdBeginConditionalRenderingEXT",conditional); ROUTE("vkCmdEndConditionalRenderingEXT",conditional_end); ROUTE("vkCmdSetLineWidth",line); ROUTE("vkCmdSetBlendConstants",blend);
    ROUTE("vkCmdBindTransformFeedbackBuffers2EXT", bind_feedback_address);
    ROUTE("vkCmdBeginTransformFeedback2EXT", begin_feedback_address);
    ROUTE("vkCmdEndTransformFeedback2EXT", end_feedback_address);
#undef ROUTE
    p.valid = false; return nullptr;
}
void* resolve_instance(void* owner, VkInstance instance, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= instance == p.instance; const bool first = instance == providers[0].instance;
    if (p.omit) return nullptr;
#define ROUTE(vk, fn) if (!std::strcmp(name,vk)) return first ? (void*)fn<0> : (void*)fn<1>
    ROUTE("vkCreateDebugUtilsMessengerEXT",create_messenger); ROUTE("vkDestroyDebugUtilsMessengerEXT",destroy_messenger); ROUTE("vkSubmitDebugUtilsMessageEXT",message);
#undef ROUTE
    p.valid = false; return nullptr;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable native_table() { vkfix::backend::DeviceDispatchTable t; t.CmdBeginQuery = begin<N>; t.CmdEndQuery = end<N>; t.CmdResetQueryPool = reset<N>; t.CmdBeginDebugUtilsLabelEXT = label<N>; t.CmdEndDebugUtilsLabelEXT = label_end<N>; t.CmdInsertDebugUtilsLabelEXT = label<N>; t.SetDebugUtilsObjectNameEXT = object_name<N>; t.GetDeviceGroupPeerMemoryFeatures = peer<N>; return t; }
struct Observer : IVulkanLayerModule {
    Provider& p; explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "command scope observer"; }
    void block_tiler_split(VkCommandBuffer command, bool begin) override { p.valid &= command == p.command; p.depth += begin ? 1 : -1; p.valid &= p.depth >= 0; p.events.push_back(begin ? "block" : "unblock"); }
    bool on_get_device_group_peer_memory_features(VkDevice device, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags* output) override { p.valid &= device == p.device; *output = VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT; return p.handle_peer; }
};
}
void run_command_scope_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {}; std::array<vkfix::backend::DeviceDispatchTable,2> native{native_table<0>(),native_table<1>()}; VkAllocationCallbacks allocator{};
    auto& optimizer = TBDRBarrierOptimizer::get(); const bool enabled = optimizer.is_enabled(); optimizer.set_enabled(true);
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xc701 + i)); p.command = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xc711 + i)); p.instance = reinterpret_cast<VkInstance>(uintptr_t(0xc721 + i)); p.native = &native[i]; p.allocator = i ? nullptr : &allocator; Observer observer(p);
        QueryCommandsContext q; q.owner = &p; q.backend_for_command = backend; q.device_for_command = device; q.resolve_proc = resolve; q.rendering_module = &observer; QueryCommands query(q);
        const auto pool = (VkQueryPool)uint64_t(0xc733); const auto buffer = (VkBuffer)uint64_t(0xc744); const VkDeviceSize offset = 64;
        query.begin(p.command,pool,2,0,nullptr,nullptr); query.begin_feedback(p.command,0,1,&buffer,&offset); query.end_feedback(p.command,0,1,&buffer,&offset); query.end(p.command,pool,2,nullptr);
        check(!p.depth && p.events == std::vector<std::string>{"block","backend","query:begin","block","feedback:begin","feedback:end","unblock","unblock","backend","query:end"},
            "command scope runtime retains nested query and feedback boundaries and their native-call ordering");
        p.events.clear();
        query.bind_feedback_address(p.command, 0, 1, &address_feedback_info);
        query.begin_feedback_address(p.command, 0, 0, nullptr);
        query.end_feedback(p.command, 0, 1, &buffer, &offset);
        query.begin_feedback(p.command, 0, 1, &buffer, &offset);
        query.end_feedback_address(p.command, 0, 0, nullptr);
        check(!p.depth && p.events == std::vector<std::string>{"feedback address:bind", "block", "feedback address:begin",
            "feedback:end", "unblock", "block", "feedback:begin", "feedback address:end", "unblock"},
            "buffer and device address feedback commands share the same tiler split scope");
        p.events.clear(); query.begin_indexed(p.command,pool,2,0,3); query.end_indexed(p.command,pool,2,3);
        check(!p.depth && p.events == std::vector<std::string>{"block","indexed:begin","indexed:end","unblock"},
            "command scope runtime ends indexed native queries before releasing the tiler split block");
        VkConditionalRenderingBeginInfoEXT conditional_info{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT}; conditional_info.buffer = buffer; conditional_info.offset = 64; p.events.clear(); query.begin_conditional(p.command,&conditional_info); query.end_conditional(p.command);
        check(!p.depth && p.events == std::vector<std::string>{"block","conditional:begin","unblock","conditional:end"} && conditional_info.offset == 64,
            "command scope runtime preserves conditional-rendering guard order and caller input");
        p.events.clear();
        conditional_info.flags = VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
        const auto resume = i ? restore_predicate<1> : restore_predicate<0>;
        const auto pause = i ? conditional_end<1> : conditional_end<0>;
        {
            const vkfix::pipe::ScopedConditionalPause scope(p.command, &conditional_info, resume, pause);
            check(scope.valid() && p.events == std::vector<std::string>{"conditional:end"},
                "query aggregation pauses the native predicate before recording work");
            p.events.push_back("aggregate");
        }
        check(p.events == std::vector<std::string>{"conditional:end", "aggregate", "predicate:restore"},
            "query aggregation restores the exact predicate after recording work");
        p.events.clear();
        {
            const vkfix::pipe::ScopedConditionalPause scope(p.command, &conditional_info, nullptr, pause);
            check(!scope.valid(), "query aggregation requires both native predicate commands");
        }
        check(p.events.empty(), "missing predicate commands leave the active scope intact");
        p.omit = true; p.events.clear(); query.begin_feedback(p.command,0,1,&buffer,&offset); query.end_feedback(p.command,0,1,&buffer,&offset);
        check(!p.depth && p.events == std::vector<std::string>{"block","unblock"},
            "command scope runtime balances extension scopes even when the selected provider has no native command");
        p.omit = false;
        VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2}; memory.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; memory.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; dependency.memoryBarrierCount = 1; dependency.pMemoryBarriers = &memory; VkDependencyInfo optimized{}; TBDRBarrierOptimizer::ScratchStorage2 scratch;
        optimizer.on_cmd_begin(p.command); optimizer.optimize_dependency_info(p.command,&dependency,optimized,scratch); query.reset(p.command,pool,2,1);
        check(optimizer.optimize_dependency_info(p.command,&dependency,optimized,scratch),
            "command scope runtime marks native query reset as an action between otherwise identical barriers");
        DebugToolsContext d; static_cast<CommandContext&>(d) = q; d.backend_for_device = table; d.resolve_instance = resolve_instance; DebugTools debug(d);
        VkDebugUtilsLabelEXT label_info{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT}; label_info.pLabelName = "scope";
        debug.begin_label(p.command,&label_info); debug.insert_label(p.command,&label_info); debug.end_label(p.command);
        check(p.labels == 3 && !optimizer.optimize_dependency_info(p.command,&dependency,optimized,scratch),
            "debug runtime keeps marker commands inside the exact-barrier deduplication window");
        VkDebugUtilsObjectNameInfoEXT name{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT}; name.objectHandle = 0xfeedface12345678ull;
        check(debug.object_name(p.device,&name) == VK_ERROR_OUT_OF_HOST_MEMORY,
            "debug runtime propagates native object-name errors without truncating object identity");
        VkDebugUtilsMessengerCreateInfoEXT messenger_info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT}; VkDebugUtilsMessengerEXT messenger{};
        const auto created = debug.create_messenger(p.instance,&messenger_info,p.allocator,&messenger); debug.destroy_messenger(p.instance,messenger,p.allocator);
        VkDebugUtilsMessengerCallbackDataEXT data{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT}; data.messageIdNumber = 17; debug.submit_message(p.instance,VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT,VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT,&data);
        check(created == VK_SUCCESS && p.messages == 3,
            "debug runtime resolves messenger creation, destruction and messages from each explicit instance provider");
        p.omit = true;
        check(debug.create_messenger(p.instance,&messenger_info,p.allocator,&messenger) == VK_SUCCESS && p.messages == 3,
            "debug runtime preserves no-op tooling behavior when the native messenger extension is absent");
        p.omit = false;
        BindingCommandsContext b; static_cast<CommandContext&>(b) = q; b.device_for_command = device; BindingCommands binding(b); const float colors[]{0.25f,0.5f,0.75f,1}; const auto before = p.backend_lookups;
        binding.line_width(p.command,1.25f); binding.blend_constants(p.command,colors);
        check(p.backend_lookups == before && colors[0] == 0.25f && colors[3] == 1,
            "dynamic state runtime retains provider-only dispatch and unchanged caller blend constants");
        DeviceGroupResourceDevice g; g.device = p.device; g.native = &native[i]; g.module = &observer; DeviceGroupResources group(g); VkPeerMemoryFeatureFlags features{};
        p.handle_peer = true; group.peer_memory(1,2,3,&features);
        check(features == VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT && !p.peers,
            "device group runtime returns handled peer-memory features without native execution");
        p.handle_peer = false; group.peer_memory(1,2,3,&features); native[i].GetDeviceGroupPeerMemoryFeatures = nullptr; group.peer_memory(1,2,3,&features);
        check(p.peers == 1 && !features,"device group runtime preserves native peer queries and the legacy zero-feature fallback");
        optimizer.on_cmd_free(p.command);
    }
    optimizer.set_enabled(enabled);
    check(providers[0].valid && providers[1].valid,
        "command and debug runtime isolate providers, native scope arguments and allocation callbacks across devices");
}
