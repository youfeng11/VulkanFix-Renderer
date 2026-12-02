#pragma once
#include "device_context.h"

class IVulkanLayerModule;
namespace vkfix::runtime {
// Per-call snapshot assembled by the coordinator. The resource service never
// selects a "last device" or enters LayerManager to discover its dependencies.
struct ImageResourceDevice : DeviceContext {
    bool replay_attachments = false, software_multiview = false, repair_msaa_resolve = false;
    bool vertex_stores = false;
    PFN_vkGetImageMemoryRequirements2 attachment_requirements = nullptr;
    IVulkanLayerModule* observer = nullptr;
};
class ImageResources {
public:
    explicit ImageResources(ImageResourceDevice device) : context_(device) {}
    VkResult create_image(const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage*);
    void destroy_image(VkImage, const VkAllocationCallbacks*);
    VkResult create_view(const VkImageViewCreateInfo*, const VkAllocationCallbacks*, VkImageView*);
    void destroy_view(VkImageView, const VkAllocationCallbacks*);
    void device_requirements(const VkDeviceImageMemoryRequirements*, VkMemoryRequirements2*);
private:
    bool prepare_depth_staging_image(const VkImageCreateInfo&, VkImageCreateInfo&);
    template<class T> T proc(VkDevice device, const char* name) const {
        return context_.proc<T>(device,name);
    }
    ImageResourceDevice context_;
};
}
