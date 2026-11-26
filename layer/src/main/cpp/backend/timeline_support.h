#pragma once
#include "device_proc.h"
#include "physical_query_route.h"

namespace vkfix::backend {
bool query_timeline_support(VkInstance, VkPhysicalDevice, uint32_t target_api,
                            std::optional<NativeQuery2Route>, InstanceProcResolver, void* context);
}
