#include "timeline_support.h"
#include <algorithm>
#include "device_extension_query.h"

namespace vkfix::backend {
bool query_timeline_support(VkInstance instance, VkPhysicalDevice physical, uint32_t target_api,
                            std::optional<NativeQuery2Route> route, InstanceProcResolver resolve, void* context) {
    if (!resolve || !physical) return false;
    const auto proc = [&](const char* name) { return resolve(context, instance, name); };
    const auto features = resolve_physical_query<PFN_vkGetPhysicalDeviceFeatures2>(route,
        [&](const char* name) { return reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(proc(name)); },
        "vkGetPhysicalDeviceFeatures2", "vkGetPhysicalDeviceFeatures2KHR");
    if (!features) return false;
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(proc("vkGetPhysicalDeviceProperties"));
    if (!properties) return false;
    VkPhysicalDeviceProperties native{};
    properties(physical, &native);
    VkPhysicalDeviceFeatures2 root{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (std::min(native.apiVersion, target_api) >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan12Features aggregate{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        root.pNext = &aggregate;
        features(physical, &root);
        if (aggregate.timelineSemaphore) return true;
    }
    const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(proc("vkEnumerateDeviceExtensionProperties"));
    if (!has_device_extension(physical, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME, enumerate)) return false;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    root.pNext = &timeline;
    features(physical, &root);
    return timeline.timelineSemaphore;
}
}
