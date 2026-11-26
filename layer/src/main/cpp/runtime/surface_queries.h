#pragma once
#include "backend/device_proc.h"
#include <vulkan/vulkan_android.h>
class IVulkanLayerModule;
namespace vkfix::runtime {
struct SurfaceContext {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    void* owner = nullptr;
    backend::InstanceProcResolver resolve = nullptr;
    IVulkanLayerModule* module = nullptr;
    uint32_t (*preferred_images)(void*) = nullptr;
    template<class T> T proc(const char* name) const { return resolve ? reinterpret_cast<T>(resolve(owner,instance,name)) : nullptr; }
};
class SurfaceQueries {
public:
    explicit SurfaceQueries(SurfaceContext context) : context_(context) {}
    VkResult support(uint32_t, VkSurfaceKHR, VkBool32*);
    VkResult capabilities(VkSurfaceKHR, VkSurfaceCapabilitiesKHR*);
    VkResult capabilities2(const VkPhysicalDeviceSurfaceInfo2KHR*, VkSurfaceCapabilities2KHR*);
    VkResult formats(VkSurfaceKHR, uint32_t*, VkSurfaceFormatKHR*);
    VkResult formats2(const VkPhysicalDeviceSurfaceInfo2KHR*, uint32_t*, VkSurfaceFormat2KHR*);
    VkResult modes(VkSurfaceKHR, uint32_t*, VkPresentModeKHR*);
    VkResult create(const VkAndroidSurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR*);
    void destroy(VkSurfaceKHR, const VkAllocationCallbacks*);
private:
    SurfaceContext context_;
};
}
