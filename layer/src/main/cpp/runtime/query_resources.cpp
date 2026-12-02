#include "query_resources.h"
#include "core/layer_module.h"
#include "core/vertex_store_emulator.h"
#include <new>

namespace vkfix::runtime {
void QueryResources::reset(
    VkQueryPool queryPool,
    uint32_t firstQuery,
    uint32_t queryCount
) {
    const auto device = context_.device;
    VertexStoreEmulator::get().reset_occlusion_totals(device, VK_NULL_HANDLE, queryPool, firstQuery, queryCount);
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
    if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = fn(device, pCreateInfo, pAllocator, pQueryPool);
    if (result != VK_SUCCESS || !pCreateInfo || pCreateInfo->queryType != VK_QUERY_TYPE_OCCLUSION)
        return result;
    try {
        VertexStoreEmulator::get().occlusion_query_pool(device, *pQueryPool, pCreateInfo->queryCount);
    } catch (const std::bad_alloc&) {
        destroy(*pQueryPool, pAllocator);
        *pQueryPool = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return result;
}

void QueryResources::destroy(VkQueryPool queryPool, const VkAllocationCallbacks* pAllocator) {
    const auto device = context_.device;
    VertexStoreEmulator::get().occlusion_query_pool(device, queryPool, 0);
    auto fn = context_.native->DestroyQueryPool ? context_.native->DestroyQueryPool : context_.proc<PFN_vkDestroyQueryPool>(device,"vkDestroyQueryPool");
    if (fn) fn(device, queryPool, pAllocator);
}

VkResult QueryResources::results(VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount, size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags flags) {
    const auto device = context_.device;
    auto fn = context_.native->GetQueryPoolResults ? context_.native->GetQueryPoolResults : context_.proc<PFN_vkGetQueryPoolResults>(device,"vkGetQueryPoolResults");
    VkResult result;
    if (fn && VertexStoreEmulator::get().segmented_occlusion_results(device, queryPool, firstQuery, queryCount,
        dataSize, pData, stride, flags, fn, result)) return result;
    return fn ? fn(device, queryPool, firstQuery, queryCount, dataSize, pData, stride, flags) : VK_ERROR_INITIALIZATION_FAILED;
}
}
