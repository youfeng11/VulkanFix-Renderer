#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct SamplerResourceDevice : DeviceContext { IVulkanLayerModule* anisotropy_module = nullptr; };
class SamplerResources {
public:
    explicit SamplerResources(SamplerResourceDevice context) : context_(context) {}
    VkResult create(const VkSamplerCreateInfo*, const VkAllocationCallbacks*, VkSampler*);
    void destroy(VkSampler, const VkAllocationCallbacks*);
    VkResult create_conversion(const VkSamplerYcbcrConversionCreateInfo*, const VkAllocationCallbacks*, VkSamplerYcbcrConversion*);
    void destroy_conversion(VkSamplerYcbcrConversion, const VkAllocationCallbacks*);
private:
    SamplerResourceDevice context_;
};
}
