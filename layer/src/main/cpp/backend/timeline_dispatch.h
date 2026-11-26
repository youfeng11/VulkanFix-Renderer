#pragma once
#include "device_proc.h"
namespace vkfix::backend {
// Owned function-pointer snapshot for the asynchronous submission worker.
// The resolver and its context are needed only while loading this snapshot.
struct TimelineDispatch {
    VkDevice device{};
    PFN_vkQueueSubmit submit = nullptr;
    PFN_vkQueueBindSparse sparse = nullptr;
    PFN_vkCreateSemaphore create_sem = nullptr;
    PFN_vkDestroySemaphore destroy_sem = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkGetFenceStatus fence_status = nullptr;
    PFN_vkGetSemaphoreCounterValue counter = nullptr;
    PFN_vkQueueWaitIdle queue_idle = nullptr;
    PFN_vkDeviceWaitIdle device_idle = nullptr;
    PFN_vkGetDeviceQueue get_queue = nullptr;
    PFN_vkGetDeviceQueue2 get_queue2 = nullptr;
};
TimelineDispatch load_timeline_dispatch(VkDevice, DeviceProcResolver, void* context);
}
