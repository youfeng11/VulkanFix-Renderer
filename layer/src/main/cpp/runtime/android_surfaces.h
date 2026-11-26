#pragma once
#include <android/native_window.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>
#include <map>
#include <memory>
#include <mutex>

namespace vkfix::runtime {
struct SurfaceWindow {
    std::shared_ptr<ANativeWindow> window;
    bool synthetic = false;
    VkSurfaceCapabilitiesKHR capabilities(uint32_t preferred_images) const;
};
class AndroidSurfaces {
public:
    static VkResult formats(uint32_t* count, VkSurfaceFormatKHR* output);
    static VkResult present_modes(uint32_t* count, VkPresentModeKHR* output);
    SurfaceWindow lookup(VkInstance, VkSurfaceKHR) const;
    VkResult create(VkInstance, const VkAndroidSurfaceCreateInfoKHR*, const VkAllocationCallbacks*,
                    VkSurfaceKHR*, PFN_vkCreateAndroidSurfaceKHR, PFN_vkDestroySurfaceKHR);
    void destroy(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks*, PFN_vkDestroySurfaceKHR);
private:
    mutable std::mutex mutex_;
    std::map<std::pair<VkInstance, VkSurfaceKHR>, SurfaceWindow> surfaces_;
};
}
