#include "host_sync_resources.h"
#include "core/layer_module.h"
#include "core/input_pnext_copy.h"
#include <new>

namespace vkfix::runtime {
VkResult HostSyncResources::create_semaphore(
    const VkSemaphoreCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSemaphore* pSemaphore
) {
    const auto device = context_.device;
    const auto& dt = context_.dispatch();
    PFN_vkCreateSemaphore real_fn = dt.CreateSemaphore;
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkCreateSemaphore>(device,"vkCreateSemaphore");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    if (!pCreateInfo) return real_fn(device, pCreateInfo, pAllocator, pSemaphore);

    VkSemaphoreCreateInfo modInfo = *pCreateInfo;
    vkfix::InputPNextCopy input;
    if (context_.timeline_module && context_.timeline_module->is_enabled() && !context_.timeline_module->is_device_native(device)) {
        auto copied = input.copy(modInfo.pNext, vkfix::InputChainKind::Semaphore);
        if (copied != VK_SUCCESS) return copied;
        modInfo.pNext = input.head();
    }
    void* user_data = nullptr;
    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        context_.timeline_module->on_pre_create_semaphore(device, modInfo, user_data);
    }

    VkResult res = real_fn(device, &modInfo, pAllocator, pSemaphore);

    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        try {
            context_.timeline_module->on_post_create_semaphore(device, pCreateInfo, res,
                res == VK_SUCCESS && pSemaphore ? *pSemaphore : VK_NULL_HANDLE, user_data);
        } catch (const std::bad_alloc&) {
            if (res==VK_SUCCESS && pSemaphore && *pSemaphore) {
                auto destroy=context_.dispatch().DestroySemaphore ? context_.dispatch().DestroySemaphore : context_.proc<PFN_vkDestroySemaphore>(device,"vkDestroySemaphore");
                if(destroy)destroy(device,*pSemaphore,pAllocator);
                *pSemaphore=VK_NULL_HANDLE;
            }
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    return res;
}

void HostSyncResources::destroy_semaphore(
    VkSemaphore semaphore,
    const VkAllocationCallbacks* pAllocator
) {
    const auto device = context_.device;
    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        context_.timeline_module->on_destroy_semaphore(device, semaphore);
    }

    const auto& dt = context_.dispatch();
    if (dt.DestroySemaphore) {
        dt.DestroySemaphore(device, semaphore, pAllocator);
    } else {
        PFN_vkDestroySemaphore real_fn =
            context_.proc<PFN_vkDestroySemaphore>(device,"vkDestroySemaphore");
        if (real_fn) {
            real_fn(device, semaphore, pAllocator);
        }
    }
}

VkResult HostSyncResources::counter(
    VkSemaphore semaphore,
    uint64_t* pValue
) {
    const auto device = context_.device;
    VkResult res = VK_SUCCESS;
    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        if (context_.timeline_module->on_get_semaphore_counter_value(device, semaphore, pValue, res)) {
            return res;
        }
    }
    const auto& dt = context_.dispatch();
    if (dt.GetSemaphoreCounterValue) {
        return dt.GetSemaphoreCounterValue(device, semaphore, pValue);
    }
    PFN_vkGetSemaphoreCounterValueKHR real_fn =
        context_.proc<PFN_vkGetSemaphoreCounterValueKHR>(device,"vkGetSemaphoreCounterValueKHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkGetSemaphoreCounterValueKHR>(device,"vkGetSemaphoreCounterValue");
    }
    if (real_fn) {
        return real_fn(device, semaphore, pValue);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VkResult HostSyncResources::wait(
    const VkSemaphoreWaitInfo* pWaitInfo,
    uint64_t timeout
) {
    const auto device = context_.device;
    VkResult res = VK_SUCCESS;
    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        if (context_.timeline_module->on_wait_semaphores(device, pWaitInfo, timeout, res)) {
            return res;
        }
    }
    const auto& dt = context_.dispatch();
    if (dt.WaitSemaphores) {
        return dt.WaitSemaphores(device, pWaitInfo, timeout);
    }
    PFN_vkWaitSemaphoresKHR real_fn =
        context_.proc<PFN_vkWaitSemaphoresKHR>(device,"vkWaitSemaphoresKHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkWaitSemaphoresKHR>(device,"vkWaitSemaphores");
    }
    if (real_fn) {
        return real_fn(device, pWaitInfo, timeout);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VkResult HostSyncResources::signal(
    const VkSemaphoreSignalInfo* pSignalInfo
) {
    const auto device = context_.device;
    VkResult res = VK_SUCCESS;
    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        if (context_.timeline_module->on_signal_semaphore(device, pSignalInfo, res)) {
            return res;
        }
    }
    const auto& dt = context_.dispatch();
    if (dt.SignalSemaphore) {
        return dt.SignalSemaphore(device, pSignalInfo);
    }
    PFN_vkSignalSemaphoreKHR real_fn =
        context_.proc<PFN_vkSignalSemaphoreKHR>(device,"vkSignalSemaphoreKHR");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkSignalSemaphoreKHR>(device,"vkSignalSemaphore");
    }
    if (real_fn) {
        return real_fn(device, pSignalInfo);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

bool HostSyncResources::is_timeline(VkSemaphore semaphore) {
    const auto device = context_.device;
    if (semaphore == VK_NULL_HANDLE) return false;
    if (context_.timeline_module && context_.timeline_module->is_enabled()) {
        return context_.timeline_module->is_timeline_semaphore(device, semaphore);
    }
    return false;
}

bool HostSyncResources::native_timeline() {
    const auto device = context_.device;
    return context_.timeline_module && context_.timeline_module->is_enabled() && context_.timeline_module->is_device_native(device);
}

VkResult HostSyncResources::create_fence(const VkFenceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    const auto device = context_.device;
    auto fn = context_.dispatch().CreateFence ? context_.dispatch().CreateFence : context_.proc<PFN_vkCreateFence>(device,"vkCreateFence");
    return fn ? fn(device, pCreateInfo, pAllocator, pFence) : VK_ERROR_INITIALIZATION_FAILED;
}

void HostSyncResources::destroy_fence(VkFence fence, const VkAllocationCallbacks* pAllocator) {
    const auto device = context_.device;
    auto fn = context_.dispatch().DestroyFence ? context_.dispatch().DestroyFence : context_.proc<PFN_vkDestroyFence>(device,"vkDestroyFence");
    if (fn) fn(device, fence, pAllocator);
}

VkResult HostSyncResources::reset_fences(uint32_t fenceCount, const VkFence* pFences) {
    const auto device = context_.device;
    auto fn = context_.dispatch().ResetFences ? context_.dispatch().ResetFences : context_.proc<PFN_vkResetFences>(device,"vkResetFences");
    return fn ? fn(device, fenceCount, pFences) : VK_ERROR_INITIALIZATION_FAILED;
}

VkResult HostSyncResources::create_event(const VkEventCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkEvent* pEvent) {
    const auto device = context_.device;
    auto fn = context_.dispatch().CreateEvent ? context_.dispatch().CreateEvent : context_.proc<PFN_vkCreateEvent>(device,"vkCreateEvent");
    return fn ? fn(device, pCreateInfo, pAllocator, pEvent) : VK_ERROR_INITIALIZATION_FAILED;
}

void HostSyncResources::destroy_event(VkEvent event, const VkAllocationCallbacks* pAllocator) {
    const auto device = context_.device;
    auto fn = context_.dispatch().DestroyEvent ? context_.dispatch().DestroyEvent : context_.proc<PFN_vkDestroyEvent>(device,"vkDestroyEvent");
    if (fn) fn(device, event, pAllocator);
}

VkResult HostSyncResources::event_status(VkEvent event) {
    const auto device = context_.device;
    auto fn = context_.dispatch().GetEventStatus ? context_.dispatch().GetEventStatus : context_.proc<PFN_vkGetEventStatus>(device,"vkGetEventStatus");
    return fn ? fn(device, event) : VK_ERROR_INITIALIZATION_FAILED;
}

VkResult HostSyncResources::set_event(VkEvent event) {
    const auto device = context_.device;
    auto fn = context_.dispatch().SetEvent ? context_.dispatch().SetEvent : context_.proc<PFN_vkSetEvent>(device,"vkSetEvent");
    return fn ? fn(device, event) : VK_ERROR_INITIALIZATION_FAILED;
}

VkResult HostSyncResources::reset_event(VkEvent event) {
    const auto device = context_.device;
    auto fn = context_.dispatch().ResetEvent ? context_.dispatch().ResetEvent : context_.proc<PFN_vkResetEvent>(device,"vkResetEvent");
    return fn ? fn(device, event) : VK_ERROR_INITIALIZATION_FAILED;
}
}
