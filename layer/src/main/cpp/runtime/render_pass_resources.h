#pragma once
#include "device_context.h"
class IVulkanLayerModule;
namespace vkfix::runtime {
struct RenderPassResourceDevice : DeviceContext {
    uint32_t max_spirv_version = 0;
    bool legacy_layouts = false;
    IVulkanLayerModule* rendering_module = nullptr;
    IVulkanLayerModule* renderpass2_module = nullptr;
};
class RenderPassResources {
public:
    explicit RenderPassResources(RenderPassResourceDevice device) : context_(device) {}
    VkResult create(const VkRenderPassCreateInfo*, const VkAllocationCallbacks*, VkRenderPass*);
    VkResult create2(const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*, VkRenderPass*);
    void destroy(VkRenderPass, const VkAllocationCallbacks*);
    void remember(const VkRenderPassCreateInfo*, VkRenderPass);
    void forget(VkRenderPass);
    VkResult create_framebuffer(const VkFramebufferCreateInfo*, const VkAllocationCallbacks*, VkFramebuffer*);
    void destroy_framebuffer(VkFramebuffer, const VkAllocationCallbacks*);
    void granularity(VkRenderPass, VkExtent2D*);
private:
    RenderPassResourceDevice context_;
};
}
