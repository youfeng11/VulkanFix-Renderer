#pragma once
#include "backend/device_proc.h"
#include "backend/physical_query_route.h"
#include <memory>
#include <vector>
class IVulkanLayerModule;
namespace vkfix::runtime {
struct PhysicalQueryContext {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    void* provider_context = nullptr;
    backend::InstanceProcResolver resolve = nullptr;
    const std::vector<std::unique_ptr<IVulkanLayerModule>>* modules = nullptr;
    std::optional<NativeQuery2Route> query_route;
    std::optional<NativeQuery2Route> external_memory, external_fence, external_semaphore;
    template<class T> T routed(std::optional<NativeQuery2Route> route, const char* core, const char* khr) const {
        return backend::resolve_physical_query<T>(route,
            [&](const char* name) { return proc<T>(name); }, core, khr);
    }
    template<class T> T query2(const char* core, const char* khr) const {
        return routed<T>(query_route, core, khr);
    }
    template<class T> T proc(const char* name) const {
        return resolve ? reinterpret_cast<T>(resolve(provider_context,instance,name)) : nullptr;
    }
};
class PhysicalQueries {
public:
    explicit PhysicalQueries(PhysicalQueryContext context) : context_(context) {}
    VkResult extensions(const char*, uint32_t*, VkExtensionProperties*);
    void features(VkPhysicalDeviceFeatures*);
    void features2(VkPhysicalDeviceFeatures2*);
    void properties(VkPhysicalDeviceProperties*);
    void properties2(VkPhysicalDeviceProperties2*);
    void format(VkFormat, VkFormatProperties*);
    void format2(VkFormat, VkFormatProperties2*);
    VkResult image_format(VkFormat, VkImageType, VkImageTiling, VkImageUsageFlags, VkImageCreateFlags, VkImageFormatProperties*);
    VkResult image_format2(const VkPhysicalDeviceImageFormatInfo2*, VkImageFormatProperties2*);
    void queue_families(uint32_t*, VkQueueFamilyProperties*);
    void queue_families2(uint32_t*, VkQueueFamilyProperties2*);
    void memory(VkPhysicalDeviceMemoryProperties*);
    void memory2(VkPhysicalDeviceMemoryProperties2*);
    void sparse_format(VkFormat, VkImageType, VkSampleCountFlagBits, VkImageUsageFlags, VkImageTiling, uint32_t*, VkSparseImageFormatProperties*);
    void sparse_format2(const VkPhysicalDeviceSparseImageFormatInfo2*, uint32_t*, VkSparseImageFormatProperties2*);
    void external_buffer(const VkPhysicalDeviceExternalBufferInfo*, VkExternalBufferProperties*);
    void external_fence(const VkPhysicalDeviceExternalFenceInfo*, VkExternalFenceProperties*);
    void external_semaphore(const VkPhysicalDeviceExternalSemaphoreInfo*, VkExternalSemaphoreProperties*);
private:
    struct LegacyImageQuery { bool volume = false, linear = false; VkImageFormatProperties linear_properties{}; };
    VkResult lower_singleton_image_query_flags(VkPhysicalDevice, VkImageCreateFlags&);
    void promote_legacy_format_transfers(VkPhysicalDevice, VkFormatProperties&);
    VkResult prepare_legacy_image_query(VkPhysicalDevice, VkPhysicalDeviceImageFormatInfo2&, LegacyImageQuery&);
    VkResult finish_volume_image_query(VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2&, VkImageFormatProperties&);
    static void initialize_legacy_image_outputs(VkImageFormatProperties2*);
    PhysicalQueryContext context_;
};
}
