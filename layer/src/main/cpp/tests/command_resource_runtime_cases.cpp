#include "runtime/command_resources.h"
#include "state/execution_state.h"
#include "core/layer_module.h"
#include "core/multiview_commands.h"
#include <array>

namespace {
const auto pool_handle = (VkCommandPool)uint64_t(0xfd8800000055ull);
struct Provider {
    VkDevice device{};
    VkCommandBuffer command{};
    vkfix::state::ExecutionState* state = nullptr;
    const VkAllocationCallbacks* allocator = nullptr;
    bool valid = true, fail_allocation = false, fail_reset = false;
    VkResult end_result = VK_SUCCESS;
    unsigned native_frees = 0, pool_destroys = 0;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkDevice device) {
    auto& p = providers[N]; p.valid &= p.device == device; return p;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_pool(VkDevice device,
    const VkCommandPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkCommandPool* pool) {
    auto& p = provider<N>(device); p.valid &= info->queueFamilyIndex == N + 3 && allocator == p.allocator;
    *pool = pool_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice device,
    const VkCommandBufferAllocateInfo* info, VkCommandBuffer* commands) {
    auto& p = provider<N>(device); p.valid &= info->commandPool == pool_handle && info->commandBufferCount == 1;
    *commands = p.command; return p.fail_allocation ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL free(VkDevice device, VkCommandPool pool,
    uint32_t count, const VkCommandBuffer* commands) {
    auto& p = provider<N>(device); p.valid &= pool == pool_handle && count == 1 && *commands == p.command && !p.state->command(p.command);
    ++p.native_frees;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL begin(VkCommandBuffer command, const VkCommandBufferBeginInfo* info) {
    auto& p = providers[N]; p.valid &= command == p.command && info->flags == VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL end(VkCommandBuffer command) {
    auto& p = providers[N]; p.valid &= command == p.command; return p.end_result;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL reset_pool(VkDevice device, VkCommandPool pool, VkCommandPoolResetFlags) {
    auto& p = provider<N>(device); p.valid &= pool == pool_handle;
    return p.fail_reset ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_pool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); p.valid &= pool == pool_handle && allocator == p.allocator && !p.state->command(p.command);
    ++p.pool_destroys;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CreateCommandPool = create_pool<N>; t.DestroyCommandPool = destroy_pool<N>; t.ResetCommandPool = reset_pool<N>;
    t.AllocateCommandBuffers = allocate<N>; t.FreeCommandBuffers = free<N>; t.BeginCommandBuffer = begin<N>; t.EndCommandBuffer = end<N>;
    return t;
}
struct Observer : IVulkanLayerModule {
    Provider& p;
    unsigned allocations = 0, resets = 0, frees = 0, begins = 0, errors = 0;
    VkResult error = VK_SUCCESS;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "command runtime observer"; }
    void on_post_allocate_command_buffers(VkDevice device, const VkCommandBufferAllocateInfo*, VkResult, VkCommandBuffer*) override {
        ++allocations; const auto owner = p.state->command(p.command);
        p.valid &= owner && owner->device == device && owner->pool == pool_handle;
    }
    void on_free_command_buffers(VkDevice device, uint32_t count, const VkCommandBuffer* commands) override {
        ++frees; p.valid &= device == p.device && count == 1 && *commands == p.command && !p.state->command(p.command);
    }
    void on_reset_command_buffer(VkCommandBuffer command, VkCommandBufferResetFlags) override {
        ++resets; const auto owner = p.state->command(command); p.valid &= owner && owner->device == p.device;
    }
    void on_begin_command_buffer(VkCommandBuffer command, const VkCommandBufferBeginInfo*) override {
        ++begins; p.valid &= command == p.command;
    }
    VkResult command_recording_error(VkCommandBuffer command) override {
        ++errors; p.valid &= command == p.command; return error;
    }
};
}
void run_command_resource_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {};
    vkfix::state::ExecutionState state;
    VkAllocationCallbacks allocator{};
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    std::array<std::vector<std::unique_ptr<IVulkanLayerModule>>,2> observers;
    std::array<CommandResourceDevice,2> context;
    std::array<Observer*,2> observer{};
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xfd81 + i));
        p.command = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xfd91 + i)); p.state = &state;
        p.allocator = i ? nullptr : &allocator;
        auto module = std::make_unique<Observer>(p); observer[i] = module.get(); observers[i].push_back(std::move(module));
        auto& c = context[i]; c.device = p.device; c.native = &native[i]; c.execution = &state;
        c.shader_routes = vkfix::NativeMaintenance1 | vkfix::NativeDeviceGroup;
        c.observers = &observers[i]; c.dispatch_module = observer[i];
        CommandResources service(c);
        VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; info.queueFamilyIndex = i + 3;
        VkCommandPool pool{}; VkCommandBuffer command{};
        VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocation.commandPool = pool_handle; allocation.commandBufferCount = 1;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        check(service.create_pool(&info,p.allocator,&pool) == VK_SUCCESS && pool == pool_handle &&
            service.allocate(&allocation,&command) == VK_SUCCESS && state.command_family(p.device,command) == i + 3,
            "command runtime registers full pool identity and ownership before module callbacks");
        VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(service.begin(command,&begin_info) == VK_SUCCESS && observer[i]->begins == 1 &&
            begin_info.flags == VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT && !begin_info.pNext,
            "command runtime begins through its supplied backend and preserves caller inputs");
        p.fail_reset = true;
        check(service.reset_pool(pool,0) == VK_ERROR_OUT_OF_DEVICE_MEMORY && !observer[i]->resets && state.command(command),
            "command runtime leaves pool ownership and module recordings intact after native pool reset failure");
        p.fail_reset = false;
        check(service.reset_pool(pool,0) == VK_SUCCESS && observer[i]->resets == 1 && state.command(command),
            "command runtime resets recordings outside the state lock without losing command ownership");
        observer[i]->error = VK_ERROR_OUT_OF_HOST_MEMORY; p.end_result = VK_ERROR_DEVICE_LOST;
        check(service.end(command) == VK_ERROR_DEVICE_LOST && !observer[i]->errors,
            "command runtime preserves native end failure ahead of deferred recording errors");
        p.end_result = VK_SUCCESS;
        check(service.end(command) == VK_ERROR_OUT_OF_HOST_MEMORY && observer[i]->errors == 1,
            "command runtime reports deferred recording failure after successful native end");
    }
    CommandResources first(context[0]), second(context[1]);
    auto& replay = vkfix::MultiviewCommands::get();
    VkCommandBufferBeginInfo replay_begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    const auto track_state = [&](const Provider& p) {
        check(replay.begin(p.device, p.command, pool_handle, replay_begin, true, {}) == VK_SUCCESS,
            "start state recording on a provider-owned command buffer");
        auto retained = std::make_shared<unsigned>(0);
        const auto weak = std::weak_ptr<unsigned>(retained);
        replay.capture(p.command, true, [&] {
            return [state = std::move(retained)](VkCommandBuffer, uint32_t) {
                ++*state;
                return VK_SUCCESS;
            };
        });
        return weak;
    };
    const auto first_state = track_state(providers[0]);
    const auto second_state = track_state(providers[1]);
    check(!first_state.expired() && !second_state.expired(), "replay state retains its captured references");
    check(second.reset_pool(pool_handle, 0) == VK_SUCCESS && second_state.expired() && !first_state.expired(),
        "recycling command-pool capacity releases old state without affecting another device");
    const auto rerecorded_state = track_state(providers[1]);
    replay.reset(providers[1].command, false);
    check(rerecorded_state.expired(), "recycling a command buffer leaves only empty recording storage");
    check(second.reset_pool(pool_handle, VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS,
        "a pool reset can release already parked recording storage");

    first.destroy_pool(pool_handle,&allocator);
    check(!state.command(providers[0].command) && state.command(providers[1].command) &&
        observer[0]->frees == 1 && !providers[0].native_frees && first_state.expired(),
        "command runtime pool destruction retires one device's commands without native double-free or cross-device loss");
    second.free(pool_handle,1,&providers[1].command);
    providers[1].fail_allocation = true;
    VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocation.commandPool = pool_handle; allocation.commandBufferCount = 1;
    VkCommandBuffer failed{};
    check(second.allocate(&allocation,&failed) == VK_ERROR_OUT_OF_HOST_MEMORY &&
        !state.command(failed) && observer[1]->allocations == 1,
        "command runtime does not publish garbage command output from failed native allocation");
    second.destroy_pool(pool_handle,nullptr);
    check(!state.counts().commands && !state.counts().pools && !state.counts().families &&
        providers[0].valid && providers[1].valid && providers[1].native_frees == 1 &&
        providers[0].pool_destroys == 1 && providers[1].pool_destroys == 1,
        "command runtime frees metadata before backend calls and preserves each provider and allocator");
}
