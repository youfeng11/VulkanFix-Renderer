#include "timeline_dispatch.h"
namespace vkfix::backend {
TimelineDispatch load_timeline_dispatch(VkDevice device, DeviceProcResolver resolve, void* context) {
    TimelineDispatch result;
    result.device = device;
    if (!device || !resolve) return result;
#define LOAD(field, name) result.field = reinterpret_cast<decltype(result.field)>(resolve(context,device,name))
    LOAD(submit,"vkQueueSubmit");
    LOAD(sparse,"vkQueueBindSparse");
    LOAD(create_sem,"vkCreateSemaphore");
    LOAD(destroy_sem,"vkDestroySemaphore");
    LOAD(create_fence,"vkCreateFence");
    LOAD(destroy_fence,"vkDestroyFence");
    LOAD(fence_status,"vkGetFenceStatus");
    LOAD(counter,"vkGetSemaphoreCounterValue");
    if (!result.counter) LOAD(counter,"vkGetSemaphoreCounterValueKHR");
    LOAD(queue_idle,"vkQueueWaitIdle");
    LOAD(device_idle,"vkDeviceWaitIdle");
    LOAD(get_queue,"vkGetDeviceQueue");
    LOAD(get_queue2,"vkGetDeviceQueue2");
#undef LOAD
    return result;
}
}
