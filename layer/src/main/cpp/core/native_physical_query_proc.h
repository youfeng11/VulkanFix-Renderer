#pragma once
#include "driver_loader.h"
#include "native_instance_state.h"
#include "backend/physical_query_route.h"

namespace vkfix {
template<class Function>
Function native_physical_query_proc(VkPhysicalDevice physical, const char* core, const char* khr) {
    const auto context = native_physical_query_context(physical);
    if (context && context->query2 == NativeQuery2Route::Legacy) return nullptr;
    VkInstance instance = context ? context->instance : native_instance_for_physical(physical);
    if (!context && !instance) instance = get_last_instance();
    const auto gipa = get_real_instance_proc_addr();
    auto resolve = [&](const char* name) -> Function {
        if (gipa) return reinterpret_cast<Function>(gipa(instance, name));
        return reinterpret_cast<Function>(get_real_proc(instance, VK_NULL_HANDLE, name));
    };
    return backend::resolve_physical_query<Function>(
        context ? std::optional(context->query2) : std::nullopt, resolve, core, khr);
}
}
