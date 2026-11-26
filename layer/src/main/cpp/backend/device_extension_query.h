#pragma once
#include <vulkan/vulkan.h>
#include <cstring>
#include <vector>

namespace vkfix::backend {
inline bool has_device_extension(VkPhysicalDevice physical, const char* name,
                                 PFN_vkEnumerateDeviceExtensionProperties enumerate) {
    if (!enumerate) return false;
    for (unsigned attempt = 0; attempt < 8; ++attempt) {
        uint32_t count = 0;
        if (enumerate(physical, nullptr, &count, nullptr) != VK_SUCCESS || !count) return false;
        std::vector<VkExtensionProperties> values(count);
        const auto status = enumerate(physical, nullptr, &count, values.data());
        if (status == VK_INCOMPLETE) continue;
        if (status != VK_SUCCESS) return false;
        for (uint32_t i = 0; i < count; ++i)
            if (!std::strcmp(values[i].extensionName, name)) return true;
        return false;
    }
    return false;
}
}
