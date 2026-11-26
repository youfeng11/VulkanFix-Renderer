#include "query_resources.h"
#include "core/layer_module.h"
#include <new>

namespace vkfix::runtime {
void QueryResources::reset(
    VkQueryPool queryPool,
    uint32_t firstQuery,
    uint32_t queryCount
) {
    const auto device = context_.device;
    if (context_.reset_module && context_.reset_module->is_enabled()) {
        if (context_.reset_module->on_reset_query_pool(device, queryPool, firstQuery, queryCount)) {
            return;
        }
    }
    const auto& dt = *context_.native;
    if (dt.ResetQueryPool) {
        dt.ResetQueryPool(device, queryPool, firstQuery, queryCount);
        return;
    }
    PFN_vkResetQueryPool real_fn =
        context_.proc<PFN_vkResetQueryPool>(device,"vkResetQueryPool");
    if (!real_fn) {
        real_fn = context_.proc<PFN_vkResetQueryPool>(device,"vkResetQueryPoolEXT");
    }
    if (real_fn) {
        real_fn(device, queryPool, firstQuery, queryCount);
    }
}

VkResult QueryResources::create(const VkQueryPoolCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkQueryPool* pQueryPool) {
    const auto device = context_.device;
    auto fn = context_.native->CreateQueryPool ? context_.native->CreateQueryPool : context_.proc<PFN_vkCreateQueryPool>(device,"vkCreateQueryPool");
    return fn ? fn(device, pCreateInfo, pAllocator, pQueryPool) : VK_ERROR_INITIALIZATION_FAILED;
}

void QueryResources::destroy(VkQueryPool queryPool, const VkAllocationCallbacks* pAllocator) {
    const auto device = context_.device;
    auto fn = context_.native->DestroyQueryPool ? context_.native->DestroyQueryPool : context_.proc<PFN_vkDestroyQueryPool>(device,"vkDestroyQueryPool");
    if (fn) fn(device, queryPool, pAllocator);
}

VkResult QueryResources::results(VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount, size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags flags) {
    const auto device = context_.device;
    auto fn = context_.native->GetQueryPoolResults ? context_.native->GetQueryPoolResults : context_.proc<PFN_vkGetQueryPoolResults>(device,"vkGetQueryPoolResults");
    return fn ? fn(device, queryPool, firstQuery, queryCount, dataSize, pData, stride, flags) : VK_ERROR_INITIALIZATION_FAILED;
}
}
