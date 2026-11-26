#include "runtime/draw_commands.h"
#include "core/layer_module.h"
#include <algorithm>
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
    unsigned lookups = 0, proc_lookups = 0, draws = 0, indexed = 0, indirect = 0, count = 0, dispatches = 0, bases = 0, multis = 0;
    uint64_t vertices = 0;
    uint32_t indirect_work = 0;
    int32_t vertex_offset = 0;
    std::vector<std::string> events;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkCommandBuffer command) {
    auto& p = providers[N]; p.valid &= command == p.command; return p;
}
vkfix::runtime::CommandBackend backend(void* owner, VkCommandBuffer command) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= command == p.command; ++p.lookups; p.events.push_back("backend");
    return {p.device,p.native};
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL draw(VkCommandBuffer command, uint32_t count, uint32_t instances, uint32_t first, uint32_t first_instance) {
    auto& p = provider<N>(command); ++p.draws; p.events.push_back("native:draw");
    p.valid &= count == UINT32_MAX && instances == 2 && first == 7 && first_instance == 9;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL indexed(VkCommandBuffer command, uint32_t count, uint32_t instances, uint32_t first, int32_t offset, uint32_t first_instance) {
    auto& p = provider<N>(command); ++p.indexed; p.vertex_offset = offset;
    p.valid &= count == 6 && instances == 2 && first == 3 && offset == -17 && first_instance == 9;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL indirect(VkCommandBuffer command, VkBuffer, VkDeviceSize offset, uint32_t count, uint32_t stride) {
    auto& p = provider<N>(command); ++p.indirect; p.valid &= offset == 64 && count == 4 && stride == 20;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL counted(VkCommandBuffer command, VkBuffer, VkDeviceSize offset, VkBuffer, VkDeviceSize count_offset, uint32_t count, uint32_t stride) {
    auto& p = provider<N>(command); ++p.count; p.valid &= offset == 64 && count_offset == 8 && count == 16 && stride == 20;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL dispatch(VkCommandBuffer command, uint32_t x, uint32_t y, uint32_t z) {
    auto& p = provider<N>(command); ++p.dispatches; p.valid &= x == 3 && y == 5 && z == 7;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL dispatch_indirect(VkCommandBuffer command, VkBuffer, VkDeviceSize offset) {
    auto& p = provider<N>(command); ++p.dispatches; p.valid &= offset == 64;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL dispatch_base(VkCommandBuffer command, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
    auto& p = provider<N>(command); ++p.bases; p.valid &= bx == 1 && by == 2 && bz == 4 && x == 3 && y == 5 && z == 7;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL multi(VkCommandBuffer command, uint32_t count, const VkMultiDrawInfoEXT*, uint32_t instances, uint32_t first_instance, uint32_t stride) {
    auto& p = provider<N>(command); ++p.multis; p.valid &= count == 1 && instances == 2 && first_instance == 9 && stride == sizeof(VkMultiDrawInfoEXT);
}
void* resolve(void* owner, VkDevice device, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.proc_lookups;
    if (!std::strcmp(name,"vkCmdDispatch")) return p.device == providers[0].device ? (void*)dispatch<0> : (void*)dispatch<1>;
    if (!std::strcmp(name,"vkCmdDrawMultiEXT")) return p.device == providers[0].device ? (void*)multi<0> : (void*)multi<1>;
    p.valid = false; return nullptr;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CmdDraw = draw<N>; t.CmdDrawIndexed = indexed<N>; t.CmdDrawIndirect = indirect<N>; t.CmdDrawIndexedIndirect = indirect<N>;
    t.CmdDrawIndirectCount = counted<N>; t.CmdDrawIndexedIndirectCount = counted<N>;
    t.CmdDispatch = dispatch<N>; t.CmdDispatchIndirect = dispatch_indirect<N>; t.CmdDispatchBase = dispatch_base<N>;
    return t;
}
struct Observer : IVulkanLayerModule {
    Provider& p;
    const char* label;
    bool handle = false, enabled = true;
    Observer(Provider& p, const char* label) : p(p), label(label) {}
    const char* get_name() const override { return label; }
    bool is_enabled() const override { return enabled; }
    void before_draw(VkCommandBuffer command, uint64_t vertices, uint32_t indirect_work) override {
        p.valid &= command == p.command; p.events.push_back("before"); p.vertices = vertices; p.indirect_work = indirect_work;
    }
    bool intercept(VkCommandBuffer command) { p.valid &= command == p.command; p.events.push_back(label); return handle; }
    bool on_cmd_draw(VkCommandBuffer command, uint32_t, uint32_t, uint32_t, uint32_t) override { return intercept(command); }
    bool on_cmd_draw_indexed(VkCommandBuffer command, uint32_t, uint32_t, uint32_t, int32_t, uint32_t) override { return intercept(command); }
    bool on_cmd_draw_indirect(VkCommandBuffer command, VkBuffer, VkDeviceSize, uint32_t, uint32_t) override { return intercept(command); }
    bool on_cmd_draw_indexed_indirect(VkCommandBuffer command, VkBuffer, VkDeviceSize, uint32_t, uint32_t) override { return intercept(command); }
    bool on_cmd_draw_indirect_count(VkCommandBuffer command, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t) override { return intercept(command); }
    bool on_cmd_draw_indexed_indirect_count(VkCommandBuffer command, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t) override { return intercept(command); }
    bool on_cmd_dispatch_base(VkCommandBuffer command, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override { return intercept(command); }
};
}
void run_draw_command_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {};
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xff01 + i));
        p.command = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xff11 + i)); p.native = &native[i];
        std::atomic<uint32_t> bypass{DirectDrawBypass | MultiDrawBypass};
        Observer rendering(p,"rendering"), viewport(p,"viewport"), divisor(p,"divisor"), multi_draw(p,"multi"), count(p,"count"), base(p,"base"), group(p,"group");
        rendering.enabled = false;
        DrawCommandsContext context; context.owner = &p; context.backend_for_command = backend; context.resolve_proc = resolve; context.bypass = &bypass;
        context.rendering_module = &rendering; context.viewport_module = &viewport; context.divisor_module = &divisor;
        context.multi_draw_module = &multi_draw; context.indirect_count_module = &count; context.dispatch_module = &base; context.device_group_module = &group;
        DrawCommands service(context);
        const auto buffer = (VkBuffer)uint64_t(0xff22), counter = (VkBuffer)uint64_t(0xff33);
        service.draw(p.command,UINT32_MAX,2,7,9,nullptr);
        check(p.lookups == 1 && p.draws == 1 && p.vertices == uint64_t(UINT32_MAX) * 2 &&
            p.events == std::vector<std::string>{"before","viewport","backend","native:draw"},
            "draw runtime preserves pre-draw ordering and 64-bit work estimates with one native fast-path lookup");
        service.draw_indexed(p.command,6,2,3,-17,9,nullptr);
        check(p.lookups == 2 && p.indexed == 1 && p.vertex_offset == -17,
            "draw runtime preserves indexed arguments and resolves only the supplied command backend");
        viewport.handle = true; p.events.clear(); const auto initial = p.lookups;
        service.draw(p.command,UINT32_MAX,2,7,9,nullptr);
        check(p.lookups == initial && p.events == std::vector<std::string>{"before","viewport"},
            "draw runtime avoids native ownership queries when viewport emulation handles a draw");
        viewport.handle = false; divisor.handle = true; bypass = 0; p.events.clear();
        service.draw(p.command,UINT32_MAX,2,7,9,nullptr);
        check(p.lookups == initial && p.events == std::vector<std::string>{"before","viewport","divisor"},
            "draw runtime keeps divisor interception before backend resolution outside the bypass path");
        divisor.handle = false;
        service.draw(p.command,UINT32_MAX,2,7,9,nullptr);
        check(p.lookups == initial + 1 && p.draws == 2,
            "draw runtime submits an unhandled direct draw exactly once");
        bypass = MultiDrawBypass; multi_draw.handle = true; p.events.clear();
        service.draw_indirect(p.command,buffer,64,4,20,nullptr);
        service.draw_indexed_indirect(p.command,buffer,64,4,20,nullptr);
        check(p.indirect == 2 && p.lookups == initial + 3 && p.indirect_work == 4 &&
            std::find(p.events.begin(),p.events.end(),"multi") == p.events.end(),
            "draw runtime keeps native indirect bypass ahead of multidraw emulation");
        bypass = 0; const auto before_indirect = p.lookups;
        service.draw_indirect(p.command,buffer,64,4,20,nullptr);
        check(p.lookups == before_indirect && p.indirect == 2,
            "draw runtime does not resolve a backend for a fully emulated indirect draw");
        count.handle = true;
        service.draw_indirect_count(p.command,buffer,64,counter,8,16,20);
        check(p.lookups == before_indirect && !p.count && p.indirect_work == 16,
            "draw runtime retains counted-draw interception and its indirect work budget");
        count.handle = false;
        service.draw_indexed_indirect_count(p.command,buffer,64,counter,8,16,20);
        check(p.count == 1 && p.lookups == before_indirect + 1,
            "draw runtime forwards an unhandled indexed counted draw to its device backend once");
        base.handle = true; const auto before_compute = p.lookups;
        service.dispatch_base(p.command,1,2,4,3,5,7);
        base.handle = false; group.handle = true;
        service.dispatch_base(p.command,1,2,4,3,5,7);
        check(p.lookups == before_compute && !p.bases,
            "draw runtime preserves dispatch-base and device-group interception before native resolution");
        group.handle = false;
        service.dispatch_base(p.command,1,2,4,3,5,7);
        native[i].CmdDispatchBase = nullptr;
        service.dispatch_base(p.command,0,0,0,3,5,7);
        const auto proc_count = p.proc_lookups;
        service.dispatch_base(p.command,1,0,0,3,5,7);
        check(p.bases == 1 && p.dispatches == 1 && p.proc_lookups == proc_count && proc_count == 1,
            "draw runtime lowers zero dispatch base through the explicit provider without dispatching an unsupported nonzero base");
        service.dispatch(p.command,3,5,7); service.dispatch_indirect(p.command,buffer,64);
        VkMultiDrawInfoEXT info{7,3}; service.draw_multi(p.command,1,&info,2,9,sizeof info);
        check(p.dispatches == 3 && p.multis == 1 && p.proc_lookups == 2 && info.firstVertex == 7 && info.vertexCount == 3,
            "draw runtime routes compute and EXT multidraw calls through the supplied command owner and resolver");
    }
    check(providers[0].valid && providers[1].valid,
        "draw runtime keeps backend functions and arguments isolated across logical devices");
}
