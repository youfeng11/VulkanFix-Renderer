#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix { class TimelineScheduler; namespace state { class ExecutionState; } }
namespace vkfix::runtime {
struct QueueExecutionDevice : DeviceContext {
    state::ExecutionState* execution = nullptr;
    TimelineScheduler* scheduler = nullptr;
    IVulkanLayerModule* timeline_module = nullptr;
    IVulkanLayerModule* synchronization_module = nullptr;
    IVulkanLayerModule* push_module = nullptr;
    IVulkanLayerModule* swapchain_module = nullptr;
    bool widen_attachment_stages = false;
    void (*post_present)(VkDevice, VkResult) = nullptr;
};
// Queue ownership is selected before entry. All frontend submissions, deferred
// timeline work and host completion waits keep their established ordering.
class QueueExecution {
public:
    explicit QueueExecution(QueueExecutionDevice device) : context_(device) {}
    void get_queue(uint32_t family, uint32_t index, VkQueue*);
    void get_queue2(const VkDeviceQueueInfo2*, VkQueue*);
    VkResult submit(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
    VkResult submit2(VkQueue, uint32_t, const VkSubmitInfo2*, VkFence);
    VkResult bind_sparse(VkQueue, uint32_t, const VkBindSparseInfo*, VkFence);
    VkResult queue_idle(VkQueue);
    VkResult device_idle();
    VkResult present(VkQueue, const VkPresentInfoKHR*);
    VkResult fence_status(VkFence);
    VkResult wait_fences(uint32_t, const VkFence*, VkBool32, uint64_t);
private:
    QueueExecutionDevice context_;
};
}
