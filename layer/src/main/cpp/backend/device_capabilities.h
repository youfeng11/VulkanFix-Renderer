#pragma once
#include <vulkan/vulkan.h>
#include "shader_capabilities.h"
#include <string>
#include <unordered_set>
#include <vector>

namespace vkfix::backend {
// Describes the created native device, not the public API version or the
// driver's available-extension list. Only the successful enablement plan is
// admitted. It is shared by function loading and shader capability selection.
class DeviceCapabilities {
public:
    DeviceCapabilities() = default;
    DeviceCapabilities(uint32_t api, const std::vector<const char*>& enabled);
    uint32_t api_version() const { return api_; }
    bool extension_enabled(const char*) const;
    bool supports(uint32_t promoted, const char* extension) const {
        return api_ >= promoted || extension_enabled(extension);
    }
    uint32_t shader_routes() const { return shader_routes_; }
private:
    uint32_t api_ = VK_API_VERSION_1_0, shader_routes_ = 0;
    std::unordered_set<std::string> extensions_;
};
}
