#pragma once
#include "swapchain_images.h"
#include "swapchain_readback.h"
#include "state/device_object_key.h"
#include <memory>
#include <mutex>
#include <unordered_map>

struct ANativeWindow;
namespace vkfix::runtime {
struct SwapchainQueueOperations {
    bool (*queue_info)(VkDevice, VkQueue&, uint32_t&);
    VkResult (*submit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence, PFN_vkQueueSubmit);
    VkResult (*wait_idle)(VkQueue);
};

class EmulatedSwapchains {
public:
    explicit EmulatedSwapchains(SwapchainQueueOperations queues) : queues_(queues) {}
    bool owns(VkDevice device, VkSwapchainKHR swapchain);
    VkResult create(VkDevice, std::shared_ptr<const backend::DeviceDispatchTable>, std::shared_ptr<ANativeWindow>,
                    const VkPhysicalDeviceMemoryProperties&, const VkSwapchainCreateInfoKHR&,
                    const VkAllocationCallbacks*, VkSwapchainKHR*);
    bool destroy(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks*);
    bool images(VkDevice, VkSwapchainKHR, uint32_t*, VkImage*, VkResult&);
    bool acquire(VkDevice, VkSwapchainKHR, VkSemaphore, VkFence, uint32_t*, VkResult&);
    bool present(VkDevice, VkQueue, const VkPresentInfoKHR*, VkResult&);
private:
    SwapchainQueueOperations queues_;
    struct EmulatedSwapchain {
        std::shared_ptr<const vkfix::backend::DeviceDispatchTable> native;
        VkDevice device = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat format = VK_FORMAT_UNDEFINED;
        std::vector<vkfix::runtime::SwapchainImage> images;
        uint32_t nextImageIndex = 0;
        bool retired = false;
        std::shared_ptr<ANativeWindow> window;

        vkfix::runtime::SwapchainReadback readback;
    };

    std::mutex m_mutex;
    std::shared_ptr<EmulatedSwapchain> lookup(VkDevice, VkSwapchainKHR);
    std::unordered_map<vkfix::DeviceObjectKey, std::shared_ptr<EmulatedSwapchain>,
                       vkfix::DeviceObjectKeyHash> m_swapchains;
};
}
