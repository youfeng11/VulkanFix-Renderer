#pragma once
#include "device_context.h"
#include "backend/shader_capabilities.h"

namespace vkfix::runtime {
struct ShaderResourceDevice : DeviceContext {
    uint32_t max_spirv_version = 0;
    SubgroupBroadcastSupport broadcast;
    bool prune_uniform_members = false;
    bool dedup_sampler_aliases = false;
};

// Owns native creation, transformed-source registration and transactional
// retirement. Device capabilities and measured repairs are supplied by callers.
class ShaderResources {
public:
    explicit ShaderResources(ShaderResourceDevice device) : context_(device) {}
    VkResult create(const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule*);
    void destroy(VkShaderModule, const VkAllocationCallbacks*);
    VkResult create_objects(uint32_t, const VkShaderCreateInfoEXT*, const VkAllocationCallbacks*, VkShaderEXT*);
private:
    ShaderResourceDevice context_;
};
}
