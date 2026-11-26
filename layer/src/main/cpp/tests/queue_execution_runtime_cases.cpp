#include "runtime/queue_execution.h"
#include "state/execution_state.h"
#include "core/layer_module.h"
#include "core/timeline_scheduler.h"
#include "core/vk_pnext.h"
#include <array>
#include <string>
#include <vector>

namespace {
struct Provider {
    VkDevice device{};
    VkQueue queue{};
    bool valid = true, group = false;
    VkPipelineStageFlags wait_stage = 0;
    VkPipelineStageFlags2 wait_stage2 = 0, signal_stage2 = 0;
    VkResult submit_result = VK_SUCCESS, idle_result = VK_SUCCESS, present_result = VK_SUBOPTIMAL_KHR;
    unsigned submits = 0, submits2 = 0, sparse = 0;
    uint64_t timeout = 0;
    std::vector<std::string> events;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkQueue queue) { auto& p = providers[N]; p.valid &= queue == p.queue; return p; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL get_queue(VkDevice device, uint32_t family, uint32_t index, VkQueue* queue) {
    auto& p = providers[N]; p.valid &= device == p.device && family == N + 2 && index == 0; *queue = p.queue;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL submit(VkQueue queue, uint32_t count, const VkSubmitInfo* infos, VkFence) {
    auto& p = provider<N>(queue); ++p.submits; p.events.push_back("native:submit");
    p.valid &= count == 1 && infos[0].waitSemaphoreCount == 1;
    p.wait_stage = infos[0].pWaitDstStageMask[0];
    p.group = vku::has_pnext(infos[0].pNext,VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO);
    return p.submit_result;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL submit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* infos, VkFence) {
    auto& p = provider<N>(queue); ++p.submits2;
    p.valid &= count == 1 && infos[0].waitSemaphoreInfoCount == 1 && infos[0].signalSemaphoreInfoCount == 1;
    p.wait_stage2 = infos[0].pWaitSemaphoreInfos[0].stageMask;
    p.signal_stage2 = infos[0].pSignalSemaphoreInfos[0].stageMask;
    return p.submit_result;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL sparse(VkQueue queue, uint32_t count, const VkBindSparseInfo* infos, VkFence) {
    auto& p = provider<N>(queue); ++p.sparse; p.valid &= count == 1;
    p.group = vku::has_pnext(infos[0].pNext,VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO); return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL queue_idle(VkQueue queue) { return provider<N>(queue).idle_result; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL device_idle(VkDevice device) {
    auto& p = providers[N]; p.valid &= device == p.device; return p.idle_result;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL present(VkQueue queue, const VkPresentInfoKHR*) {
    auto& p = provider<N>(queue); p.events.push_back("native:present"); return p.present_result;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL fence_status(VkDevice device, VkFence) {
    auto& p = providers[N]; p.valid &= device == p.device; return VK_NOT_READY;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL wait_fences(VkDevice device, uint32_t count, const VkFence*, VkBool32 all, uint64_t timeout) {
    auto& p = providers[N]; p.valid &= device == p.device && count == 1 && all; p.timeout = timeout; return VK_TIMEOUT;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.GetDeviceQueue = get_queue<N>; t.QueueSubmit = submit<N>; t.QueueSubmit2 = submit2<N>;
    t.QueueBindSparse = sparse<N>; t.QueueWaitIdle = queue_idle<N>; t.DeviceWaitIdle = device_idle<N>;
    t.QueuePresent = present<N>; t.GetFenceStatus = fence_status<N>; t.WaitForFences = wait_fences<N>;
    return t;
}
struct Observer : IVulkanLayerModule {
    Provider& p;
    bool enabled = true, handle_submit = false, handle_submit2 = false, handle_present = false;
    unsigned submits = 0, submits2 = 0, queue_waits = 0, device_waits = 0;
    VkPipelineStageFlags stage = 0;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "queue runtime observer"; }
    bool is_enabled() const override { return enabled; }
    bool on_queue_submit(VkQueue queue, uint32_t count, const VkSubmitInfo* infos, VkFence, VkResult& result) override {
        ++submits; p.valid &= queue == p.queue && count == 1; stage = infos[0].pWaitDstStageMask[0];
        result = VK_ERROR_OUT_OF_DEVICE_MEMORY; return handle_submit;
    }
    bool on_queue_submit2(VkQueue queue, uint32_t count, const VkSubmitInfo2*, VkFence, VkResult& result) override {
        ++submits2; p.valid &= queue == p.queue && count == 1; result = VK_ERROR_OUT_OF_HOST_MEMORY; return handle_submit2;
    }
    void on_queue_wait_idle(VkQueue queue) override { ++queue_waits; p.valid &= queue == p.queue; }
    void on_device_wait_idle(VkDevice device) override { ++device_waits; p.valid &= device == p.device; }
    bool on_queue_present(VkDevice device, VkQueue queue, const VkPresentInfoKHR*, VkResult& result) override {
        p.valid &= device == p.device && queue == p.queue; p.events.push_back("module:present"); result = p.present_result; return handle_present;
    }
};
void post_present(VkDevice device, VkResult result) {
    for (auto& p : providers) if (device == p.device) {
        p.valid &= result == p.present_result; p.events.push_back("capture:present"); return;
    }
    providers[0].valid = false;
}
}
void run_queue_execution_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {};
    vkfix::state::ExecutionState execution;
    vkfix::TimelineScheduler scheduler;
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xfe01 + i));
        p.queue = reinterpret_cast<VkQueue>(uintptr_t(0xfe11 + i));
        Observer observer(p);
        QueueExecutionDevice context; context.device = p.device; context.native = &native[i];
        context.execution = &execution; context.scheduler = &scheduler; context.timeline_module = &observer;
        context.widen_attachment_stages = !i; context.shader_routes = i ? vkfix::NativeDeviceGroup : 0;
        context.post_present = post_present;
        QueueExecution service(context);
        VkDeviceQueueInfo2 queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2}; queue_info.queueFamilyIndex = i + 2;
        VkQueue queue{}; service.get_queue2(&queue_info,&queue);
        check(queue == p.queue && execution.queue_device(queue) == p.device && execution.device_queue(p.device)->family == i + 2,
            "queue runtime records ownership through the explicit legacy queue provider");
        queue_info.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT; service.get_queue2(&queue_info,&queue);
        check(!queue,"queue runtime does not substitute an ordinary queue for an unavailable flagged queue route");

        VkSemaphore wait = (VkSemaphore)uint64_t(0xfe21), signal = (VkSemaphore)uint64_t(0xfe22);
        uint32_t index = 0;
        VkDeviceGroupSubmitInfo group{VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO};
        group.waitSemaphoreCount = group.signalSemaphoreCount = 1;
        group.pWaitSemaphoreDeviceIndices = group.pSignalSemaphoreDeviceIndices = &index;
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO}; info.pNext = &group; info.waitSemaphoreCount = info.signalSemaphoreCount = 1;
        info.pWaitSemaphores = &wait; info.pSignalSemaphores = &signal; info.pWaitDstStageMask = &stage;
        const auto expected_stage = i ? stage : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        check(service.submit(p.queue,1,&info,VK_NULL_HANDLE) == VK_SUCCESS && p.wait_stage == expected_stage &&
            observer.stage == expected_stage && p.group == bool(i) && stage == VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT && info.pNext == &group,
            "queue runtime preserves attachment wait coverage, singleton lowering and immutable caller submits");
        observer.handle_submit = true;
        check(service.submit(p.queue,1,&info,VK_NULL_HANDLE) == VK_ERROR_OUT_OF_DEVICE_MEMORY && p.submits == 1,
            "queue runtime returns a handled timeline result without submitting the same batch natively");
        observer.handle_submit = false;

        VkSemaphoreSubmitInfo wait2{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}, signal2{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wait2.semaphore = wait; signal2.semaphore = signal;
        wait2.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT; signal2.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        VkSubmitInfo2 info2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2}; info2.waitSemaphoreInfoCount = info2.signalSemaphoreInfoCount = 1;
        info2.pWaitSemaphoreInfos = &wait2; info2.pSignalSemaphoreInfos = &signal2;
        check(service.submit2(p.queue,1,&info2,VK_NULL_HANDLE) == VK_SUCCESS &&
            p.wait_stage2 == (i ? wait2.stageMask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) &&
            p.signal_stage2 == (i ? signal2.stageMask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) &&
            wait2.stageMask == VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT && signal2.stageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            "queue runtime expands both submit2 semaphore scopes only for its supplied attachment repair policy");
        observer.enabled = false; observer.handle_submit2 = true; context.synchronization_module = &observer;
        native[i].QueueSubmit2 = nullptr;
        check(QueueExecution(context).submit2(p.queue,1,&info2,VK_NULL_HANDLE) == VK_ERROR_OUT_OF_HOST_MEMORY && observer.submits2 == 1 && p.submits2 == 1,
            "queue runtime retains the submit2 emulation fallback when its raw backend entry is missing");
        observer.enabled = true;

        VkDeviceGroupBindSparseInfo sparse_group{VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO};
        VkBindSparseInfo sparse_info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO}; sparse_info.pNext = &sparse_group;
        check(service.bind_sparse(p.queue,1,&sparse_info,VK_NULL_HANDLE) == VK_SUCCESS && p.sparse == 1 && p.group == bool(i) && sparse_info.pNext == &sparse_group,
            "queue runtime routes sparse bindings through the same device-specific group policy");
        check(service.queue_idle(p.queue) == VK_SUCCESS && service.device_idle() == VK_SUCCESS && observer.queue_waits == 1 && observer.device_waits == 1,
            "queue runtime publishes timeline idle completion after native success");
        p.idle_result = VK_ERROR_DEVICE_LOST;
        check(service.queue_idle(p.queue) == VK_ERROR_DEVICE_LOST && service.device_idle() == VK_ERROR_DEVICE_LOST && observer.queue_waits == 1 && observer.device_waits == 1,
            "queue runtime preserves native idle failures without publishing false completion");
        VkFence fence = (VkFence)uint64_t(0xfe31);
        check(service.fence_status(fence) == VK_NOT_READY && service.wait_fences(1,&fence,VK_TRUE,123456) == VK_TIMEOUT && p.timeout == 123456,
            "queue runtime keeps native fence status and timeout semantics when asynchronous scheduling is inactive");

        p.events.clear();
        VkPresentInfoKHR present_info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        check(service.present(p.queue,&present_info) == VK_SUBOPTIMAL_KHR && p.events == std::vector<std::string>{"native:present","capture:present"},
            "queue runtime reports native presentation to the injected capture observer exactly once");
        p.events.clear(); observer.handle_present = true; context.swapchain_module = &observer;
        check(QueueExecution(context).present(p.queue,&present_info) == VK_SUBOPTIMAL_KHR && p.events == std::vector<std::string>{"module:present","capture:present"},
            "queue runtime preserves handled swapchain presentation and capture ordering without a second native present");
    }
    check(providers[0].valid && providers[1].valid,
        "queue runtime uses the supplied backend, modules and diagnostics for each logical device");
}
