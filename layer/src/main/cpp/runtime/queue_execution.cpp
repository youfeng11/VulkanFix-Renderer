#include "queue_execution.h"
#include "state/execution_state.h"
#include "core/layer_module.h"
#include "core/timeline_scheduler.h"
#include "core/native_queue_route.h"
#include "core/singleton_device_group.h"
#include "core/tbdr_barrier_optimizer.h"
#include "core/vertex_store_emulator.h"
#include <chrono>
#include <thread>
#include <algorithm>
#include <new>

namespace vkfix::runtime {
void QueueExecution::get_queue(
    uint32_t queueFamilyIndex,
    uint32_t queueIndex,
    VkQueue* pQueue
) {
    const auto device = context_.device;
    const auto& dt = *context_.native;
    PFN_vkGetDeviceQueue real_fn = dt.GetDeviceQueue;
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkGetDeviceQueue>(device, "vkGetDeviceQueue");
    }
    if (real_fn) {
        real_fn(device, queueFamilyIndex, queueIndex, pQueue);
        if (pQueue && *pQueue != VK_NULL_HANDLE) {
            context_.execution->remember_queue(device,*pQueue,queueFamilyIndex);
        }
    }
}

void QueueExecution::get_queue2(
    const VkDeviceQueueInfo2* pQueueInfo,
    VkQueue* pQueue
) {
    const auto device = context_.device;
    if (!pQueue) return;
    *pQueue = VK_NULL_HANDLE;
    if (!pQueueInfo) return;
    const auto& dt = *context_.native;
    auto legacy = dt.GetDeviceQueue;
    if (!pQueueInfo->flags && !legacy)
        legacy = context_.proc<PFN_vkGetDeviceQueue>(device, "vkGetDeviceQueue");
    *pQueue = vkfix::get_created_queue(device, *pQueueInfo, legacy, dt.GetDeviceQueue2);

    if (pQueue && *pQueue != VK_NULL_HANDLE && pQueueInfo) {
        context_.execution->remember_queue(device,*pQueue,pQueueInfo->queueFamilyIndex);
    }
}

VkResult QueueExecution::submit2(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2* pSubmits,
    VkFence fence
) {
    const auto device = context_.device;
    std::vector<VkSubmitInfo2> attachment_submits;
    std::vector<std::vector<VkSemaphoreSubmitInfo>> attachment_waits, attachment_signals;
    if (context_.widen_attachment_stages && submitCount && pSubmits) {
        try {
            attachment_submits.assign(pSubmits,pSubmits + submitCount);
            attachment_waits.resize(submitCount); attachment_signals.resize(submitCount);
            for (uint32_t i = 0; i < submitCount; ++i) {
                auto& submit = attachment_submits[i];
                if (submit.waitSemaphoreInfoCount) {
                    attachment_waits[i].assign(submit.pWaitSemaphoreInfos,submit.pWaitSemaphoreInfos + submit.waitSemaphoreInfoCount);
                    for (auto& wait : attachment_waits[i]) wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    submit.pWaitSemaphoreInfos = attachment_waits[i].data();
                }
                if (submit.signalSemaphoreInfoCount) {
                    attachment_signals[i].assign(submit.pSignalSemaphoreInfos,submit.pSignalSemaphoreInfos + submit.signalSemaphoreInfoCount);
                    for (auto& signal : attachment_signals[i]) signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    submit.pSignalSemaphoreInfos = attachment_signals[i].data();
                }
            }
            pSubmits = attachment_submits.data();
        } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    }
    VkResult res = VK_SUCCESS;
    if (context_.synchronization_module && context_.synchronization_module->is_enabled()) {
        if (context_.synchronization_module->on_queue_submit2(queue, submitCount, pSubmits, fence, res)) {
            return res;
        }
    }

    const auto& dt = *context_.native;
    if (dt.QueueSubmit2) {
        return dt.QueueSubmit2(queue, submitCount, pSubmits, fence);
    }

    // Safety fallback: if dt.QueueSubmit2 is NULL, force module emulation
    if (context_.synchronization_module) {
        LOGW("vkQueueSubmit2: dt.QueueSubmit2 is NULL, forcing emulation fallback");
        if (context_.synchronization_module->on_queue_submit2(queue, submitCount, pSubmits, fence, res)) {
            return res;
        }
    }

    LOGE("vkQueueSubmit2: neither handled by module nor found in native driver!");
    return VK_ERROR_INITIALIZATION_FAILED;
}

VkResult QueueExecution::submit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo* pSubmits,
    VkFence fence
) {
    const auto device = context_.device;
    std::vector<VkSubmitInfo> attachment_submits;
    std::vector<std::vector<VkPipelineStageFlags>> attachment_waits;
    if (context_.widen_attachment_stages && submitCount && pSubmits) {
        try {
            attachment_submits.assign(pSubmits,pSubmits + submitCount); attachment_waits.resize(submitCount);
            for (uint32_t i = 0; i < submitCount; ++i) if (pSubmits[i].waitSemaphoreCount) {
                attachment_waits[i].assign(pSubmits[i].waitSemaphoreCount,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                attachment_submits[i].pWaitDstStageMask = attachment_waits[i].data();
            }
            pSubmits = attachment_submits.data();
        } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    }
    vkfix::SingletonGroupBatch group_batch;
    if (!(context_.shader_routes & vkfix::NativeDeviceGroup)) {
        const auto status = group_batch.submits(submitCount,pSubmits,pSubmits);
        if (status != VK_SUCCESS) return status;
    }
    VkResult res = VK_SUCCESS;
    if (context_.scheduler->submit(queue, submitCount, pSubmits, fence, res)) return res;
    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        if (context_.timeline_module->on_queue_submit(queue, submitCount, pSubmits, fence, res)) {
            return res;
        }
    }

    const auto& dt = *context_.native;
    if (dt.QueueSubmit) {
        return dt.QueueSubmit(queue, submitCount, pSubmits, fence);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VkResult QueueExecution::queue_idle(VkQueue queue) {
    VkResult scheduled = VK_SUCCESS;
    if (context_.scheduler->queue_idle(queue, scheduled)) return scheduled;
    const auto device = context_.device;
    const auto& dt = *context_.native;
    PFN_vkQueueWaitIdle real_fn = dt.QueueWaitIdle ? dt.QueueWaitIdle :
        context_.proc<PFN_vkQueueWaitIdle>(device, "vkQueueWaitIdle");
    VkResult res = real_fn ? real_fn(queue) : VK_SUCCESS;
    if (res == VK_SUCCESS) {
        if (context_.timeline_module && context_.timeline_module->is_enabled()) {
            context_.timeline_module->on_queue_wait_idle(queue);
        }
    }
    return res;
}

VkResult QueueExecution::device_idle() {
    const auto device = context_.device;
    VkResult scheduled = VK_SUCCESS;
    if (context_.scheduler->device_idle(device, scheduled)) return scheduled;
    const auto& dt = *context_.native;
    PFN_vkDeviceWaitIdle real_fn = dt.DeviceWaitIdle ? dt.DeviceWaitIdle :
        context_.proc<PFN_vkDeviceWaitIdle>(device, "vkDeviceWaitIdle");
    VkResult res = real_fn ? real_fn(device) : VK_SUCCESS;
    if (res == VK_SUCCESS) {
        if (context_.timeline_module && context_.timeline_module->is_enabled()) {
            context_.timeline_module->on_device_wait_idle(device);
        }
    }
    return res;
}

VkResult QueueExecution::present(VkQueue queue, const VkPresentInfoKHR *pPresentInfo) {
    auto scheduled = context_.scheduler->before_present(queue, pPresentInfo);
    if (scheduled != VK_SUCCESS)
        return scheduled;

    auto result = context_.scheduler->native_queue_call(queue, [&]() -> VkResult {
        VkResult res = VK_SUCCESS;
        if (is_debug_logging() && TBDRBarrierOptimizer::get().is_enabled()) {
            TBDRBarrierOptimizer::get().maybe_log_stats();
        }
        if (is_debug_logging() && context_.push_module && context_.push_module->is_enabled()) {
            VkResult stats_result = VK_SUCCESS;
            context_.push_module->on_queue_present(context_.device, queue, pPresentInfo, stats_result);
        }
        if (context_.swapchain_module && context_.swapchain_module->is_enabled()) {
            if (context_.swapchain_module->on_queue_present(context_.device, queue, pPresentInfo, res)) {
                if (context_.post_present) context_.post_present(context_.device,res);
                return res;
            }
        }
        const auto device = context_.device;
        const auto &dt = *context_.native;
        if (dt.QueuePresent) {
            res = dt.QueuePresent(queue, pPresentInfo);
        } else {
            PFN_vkQueuePresentKHR real_fn = context_.proc<PFN_vkQueuePresentKHR>(device,"vkQueuePresentKHR");
            if (real_fn) {
                res = real_fn(queue, pPresentInfo);
            } else {
                res = VK_ERROR_EXTENSION_NOT_PRESENT;
            }
        }
        if (context_.post_present) context_.post_present(device,res);
        return res;
    });
    context_.scheduler->after_present(queue, pPresentInfo, result);
    VertexStoreEmulator::get().on_present(context_.device);
    return result;
}

VkResult QueueExecution::bind_sparse(VkQueue queue, uint32_t count,
                                                      const VkBindSparseInfo *infos,
                                                      VkFence fence) {
    const auto device = context_.device;
    vkfix::SingletonGroupBatch group_batch;
    if (!(context_.shader_routes & vkfix::NativeDeviceGroup)) {
        const auto status = group_batch.sparse(count,infos,infos);
        if (status != VK_SUCCESS) return status;
    }
    VkResult result = VK_SUCCESS;
    if (context_.scheduler->bind_sparse(queue, count, infos, fence, result))
        return result;
    auto native =
        context_.native->QueueBindSparse ? context_.native->QueueBindSparse : context_.proc<PFN_vkQueueBindSparse>(device, "vkQueueBindSparse");
    return native ? native(queue, count, infos, fence) : VK_ERROR_INITIALIZATION_FAILED;
}

VkResult QueueExecution::fence_status(VkFence fence) {
    const auto device = context_.device;
    auto error = context_.scheduler->error(device);
    if (error != VK_SUCCESS)
        return error;
    auto native =
        context_.native->GetFenceStatus ? context_.native->GetFenceStatus : context_.proc<PFN_vkGetFenceStatus>(device,"vkGetFenceStatus");
    return native ? context_.scheduler->native_fence_call(
                        device, [&] { return native(device, fence); })
                  : VK_ERROR_INITIALIZATION_FAILED;
}

VkResult QueueExecution::wait_fences(uint32_t count,
                                                    const VkFence *fences, VkBool32 all,
                                                    uint64_t timeout) {
    const auto device = context_.device;
    auto native =
        context_.native->WaitForFences ? context_.native->WaitForFences : context_.proc<PFN_vkWaitForFences>(device,"vkWaitForFences");
    if (!native)
        return VK_ERROR_INITIALIZATION_FAILED;
    auto &scheduler = *context_.scheduler;
    if (!scheduler.active(device))
        return native(device, count, fences, all, timeout);
    auto began = std::chrono::steady_clock::now();
    while (true) {
        auto error = scheduler.error(device);
        if (error != VK_SUCCESS)
            return error;
        // The worker can still be about to submit the application's fence.
        // Probe while excluding that native call, then sleep outside the lock
        // so an unsignaled fence cannot prevent its own submission.
        auto result = scheduler.native_fence_call(
            device, [&] { return native(device, count, fences, all, 0); });
        if (result != VK_TIMEOUT)
            return result;
        auto elapsed = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - began)
                               .count());
        if (timeout != UINT64_MAX && elapsed >= timeout)
            return VK_TIMEOUT;
        auto remaining = timeout == UINT64_MAX ? 1000000ULL : timeout - elapsed;
        std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<uint64_t>(remaining, 1000000ULL)));
    }
}
}
