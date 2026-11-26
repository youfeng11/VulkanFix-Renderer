#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct QueryResourceDevice : DeviceContext { IVulkanLayerModule* reset_module = nullptr; };
class QueryResources {
public:
    explicit QueryResources(QueryResourceDevice context) : context_(context) {}
    VkResult create(const VkQueryPoolCreateInfo*, const VkAllocationCallbacks*, VkQueryPool*);
    void destroy(VkQueryPool, const VkAllocationCallbacks*);
    void reset(VkQueryPool, uint32_t, uint32_t);
    VkResult results(VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkQueryResultFlags);
private:
    QueryResourceDevice context_;
};
}
