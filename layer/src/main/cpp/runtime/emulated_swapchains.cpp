#include "emulated_swapchains.h"
#include "swapchain_window.h"
#include "backend/device_dispatch.h"
#include "core/vk_common.h"
#include <algorithm>
#include <atomic>

namespace vkfix::runtime {
VkResult EmulatedSwapchains::create(VkDevice device, std::shared_ptr<const backend::DeviceDispatchTable> native,
        std::shared_ptr<ANativeWindow> window, const VkPhysicalDeviceMemoryProperties& memory_properties,
        const VkSwapchainCreateInfoKHR& modifiedInfo, const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
    *pSwapchain = VK_NULL_HANDLE;
    if (modifiedInfo.oldSwapchain) {
        const auto previous = lookup(device, modifiedInfo.oldSwapchain);
        if (!previous || previous->retired) return VK_ERROR_OUT_OF_DATE_KHR;
        previous->retired = true;
    }
    VkResult outResult;
    std::shared_ptr<EmulatedSwapchain> sc;
    try { sc = std::make_shared<EmulatedSwapchain>(); }
    catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    sc->device = device;
    sc->native = native;
    sc->width = modifiedInfo.imageExtent.width;
    sc->height = modifiedInfo.imageExtent.height;
    sc->format = modifiedInfo.imageFormat;

    sc->window = std::move(window);

    if (sc->window) {
        outResult = vkfix::runtime::configure_swapchain_window(sc->window.get(), modifiedInfo.imageExtent, sc->format);
        if (outResult != VK_SUCCESS) return outResult;
    }

    outResult = vkfix::runtime::allocate_swapchain_images(device, *native, modifiedInfo,
        modifiedInfo.minImageCount, memory_properties, pAllocator, sc->images);
    if (outResult != VK_SUCCESS) return outResult;

    if (sc->window) {
        uint32_t family = 0;
        VkQueue queue{};
        queues_.queue_info(device, queue, family);
        outResult = vkfix::runtime::create_swapchain_readback(device, *native, modifiedInfo.imageExtent,
            family, memory_properties, pAllocator, sc->readback);
        if (outResult != VK_SUCCESS) {
            vkfix::runtime::release_swapchain_images(device, *native, pAllocator, sc->images);
            return outResult;
        }
    }

    static std::atomic<uint64_t> s_fake_sc_id{0x6A000000};
    VkSwapchainKHR fakeSc = (VkSwapchainKHR)s_fake_sc_id.fetch_add(1, std::memory_order_relaxed);

    try {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_swapchains[vkfix::DeviceObjectKey::make(device, fakeSc)] = sc;
    } catch (const std::bad_alloc&) {
        vkfix::runtime::release_swapchain_readback(device, *native, pAllocator, sc->readback);
        vkfix::runtime::release_swapchain_images(device, *native, pAllocator, sc->images);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    *pSwapchain = fakeSc;
    LOGI("Created emulated VkSwapchainKHR %p (%ux%u, %zu images, window=%p)",
         VK_HANDLE(fakeSc), sc->width, sc->height, sc->images.size(), sc->window.get());
    return VK_SUCCESS;
}

bool EmulatedSwapchains::owns(VkDevice device, VkSwapchainKHR swapchain) {
    return swapchain && lookup(device, swapchain) != nullptr;
}

std::shared_ptr<EmulatedSwapchains::EmulatedSwapchain> EmulatedSwapchains::lookup(VkDevice device, VkSwapchainKHR swapchain) {
    std::lock_guard lock(m_mutex);
    const auto found = m_swapchains.find(vkfix::DeviceObjectKey::make(device, swapchain));
    return found == m_swapchains.end() ? nullptr : found->second;
}

bool EmulatedSwapchains::destroy(
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks* pAllocator
) {
    std::shared_ptr<EmulatedSwapchain> sc = nullptr;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_swapchains.find(vkfix::DeviceObjectKey::make(device, swapchain));
        if (it != m_swapchains.end()) {
            sc = it->second;
            m_swapchains.erase(it);
        }
    }
    if (!sc) return false;

    vkfix::runtime::release_swapchain_readback(device, *sc->native, pAllocator, sc->readback);
    vkfix::runtime::release_swapchain_images(device, *sc->native, pAllocator, sc->images);

    LOGI("Destroyed emulated VkSwapchainKHR %p", VK_HANDLE(swapchain));
    return true;
}

bool EmulatedSwapchains::images(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint32_t* pSwapchainImageCount,
    VkImage* pSwapchainImages,
    VkResult& outResult
) {
    auto sc = lookup(device, swapchain);
    if (!sc) return false;

    if (!pSwapchainImages) {
        *pSwapchainImageCount = (uint32_t)sc->images.size();
        outResult = VK_SUCCESS;
        return true;
    }

    uint32_t toCopy = std::min(*pSwapchainImageCount, (uint32_t)sc->images.size());
    for (uint32_t i = 0; i < toCopy; ++i) {
        pSwapchainImages[i] = sc->images[i].image;
    }
    *pSwapchainImageCount = toCopy;
    outResult = (toCopy < sc->images.size()) ? VK_INCOMPLETE : VK_SUCCESS;
    return true;
}

bool EmulatedSwapchains::acquire(
    VkDevice device,
    VkSwapchainKHR swapchain,
    VkSemaphore semaphore,
    VkFence fence,
    uint32_t* pImageIndex,
    VkResult& outResult
) {
    auto sc = lookup(device, swapchain);
    if (!sc) return false;

    if (sc->retired) {
        outResult = VK_ERROR_OUT_OF_DATE_KHR;
        return true;
    }
    if (!pImageIndex || sc->images.empty()) {
        outResult = VK_ERROR_INITIALIZATION_FAILED;
        return true;
    }

    if (semaphore || fence) {
        VkQueue queue{};
        uint32_t family = 0;
        queues_.queue_info(sc->device, queue, family);
        if (!queue) {
            outResult = VK_ERROR_INITIALIZATION_FAILED;
            return true;
        }
        VkSubmitInfo signal{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        if (semaphore) {
            signal.signalSemaphoreCount = 1;
            signal.pSignalSemaphores = &semaphore;
        }
        const uint32_t count = semaphore ? 1 : 0;
        const auto* submission = semaphore ? &signal : nullptr;
        outResult = queues_.submit(queue, count, submission, fence, sc->native->QueueSubmit);
        if (outResult != VK_SUCCESS) return true;
    }
    *pImageIndex = sc->nextImageIndex;
    sc->nextImageIndex = (sc->nextImageIndex + 1) % sc->images.size();

    outResult = VK_SUCCESS;
    return true;
}

bool EmulatedSwapchains::present(
    VkDevice device, VkQueue queue,
    const VkPresentInfoKHR* pPresentInfo,
    VkResult& outResult
) {
    if (!pPresentInfo || pPresentInfo->swapchainCount == 0) {
        outResult = VK_SUCCESS;
        return true;
    }

    auto sc = lookup(device, pPresentInfo->pSwapchains[0]);
    if (!sc) return false;

    auto fail_remaining = [&](uint32_t first, VkResult status) {
        if (pPresentInfo->pResults)
            std::fill(pPresentInfo->pResults + first, pPresentInfo->pResults + pPresentInfo->swapchainCount, status);
        outResult = status;
        return true;
    };

    if (pPresentInfo->waitSemaphoreCount) {
        std::vector<VkPipelineStageFlags> stages(pPresentInfo->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo wait{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        wait.waitSemaphoreCount = pPresentInfo->waitSemaphoreCount;
        wait.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
        wait.pWaitDstStageMask = stages.data();
        const auto status = queues_.submit(queue, 1, &wait, VK_NULL_HANDLE, sc->native->QueueSubmit);
        if (status != VK_SUCCESS) return fail_remaining(0, status);
    }

    outResult = VK_SUCCESS;
    // 2. Read back & post to ANativeWindow if window is attached
    for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
        auto curSc = lookup(device, pPresentInfo->pSwapchains[i]);
        if (!curSc) return fail_remaining(i, VK_ERROR_INITIALIZATION_FAILED);

        uint32_t imgIdx = pPresentInfo->pImageIndices[i];
        if (imgIdx >= curSc->images.size()) return fail_remaining(i, VK_ERROR_INITIALIZATION_FAILED);

        if (curSc->window) {
            const auto& native = *curSc->native;
            if (!native.QueueWaitIdle) return fail_remaining(i, VK_ERROR_INITIALIZATION_FAILED);
            auto status = vkfix::runtime::record_swapchain_readback(native, curSc->readback,
                curSc->images[imgIdx].image, {curSc->width, curSc->height});
            if (status != VK_SUCCESS) return fail_remaining(i, status);

            VkSubmitInfo copySubmit{};
            copySubmit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            copySubmit.commandBufferCount = 1;
            copySubmit.pCommandBuffers = &curSc->readback.command;
            status = queues_.submit(queue, 1, &copySubmit, VK_NULL_HANDLE, native.QueueSubmit);
            if (status != VK_SUCCESS) return fail_remaining(i, status);
            status = queues_.wait_idle(queue);
            if (status != VK_SUCCESS) return fail_remaining(i, status);

            status = vkfix::runtime::post_swapchain_pixels(curSc->window.get(), {curSc->width, curSc->height},
                curSc->format, curSc->readback.mapped);
            if (status != VK_SUCCESS) {
                outResult = status;
                if (pPresentInfo->pResults) pPresentInfo->pResults[i] = status;
                continue;
            }
        }
        if (pPresentInfo->pResults) pPresentInfo->pResults[i] = VK_SUCCESS;
    }
    return true;
}
}
