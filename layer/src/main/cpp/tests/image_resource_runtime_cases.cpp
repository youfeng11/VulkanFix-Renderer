#include "runtime/image_resources.h"
#include "core/layer_module.h"
#include "core/multiview_attachments.h"
#include <array>
#include <cstring>
#include <stdexcept>

namespace {
template<class T> T handle(uint64_t value) {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(static_cast<uintptr_t>(value));
    else return static_cast<T>(value);
}
struct Provider {
    VkDevice device{};
    VkPhysicalDevice physical{};
    const VkImageCreateInfo* logical_image = nullptr;
    const VkImageViewCreateInfo* logical_view = nullptr;
    const VkAllocationCallbacks* allocator = nullptr;
    bool native_m2 = false, valid = true, fail_image = false, fail_view = false;
    unsigned resolutions = 0;
    std::vector<std::string> events;
};
std::array<Provider,2> providers;
const auto image_handle = handle<VkImage>(0xfd1234000055ull);
const auto view_handle = handle<VkImageView>(0xfd2234000055ull);
Provider& provider(VkDevice device) {
    for (auto& p : providers) if (p.device == device) return p;
    throw std::runtime_error("resource callback used another device");
}
VKAPI_ATTR VkResult VKAPI_CALL create_image(VkDevice device, const VkImageCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkImage* output) {
    auto& p = provider(device); p.events.push_back("native:image:create");
    p.valid &= allocator == p.allocator && info->usage == VK_IMAGE_USAGE_SAMPLED_BIT && info->tiling == VK_IMAGE_TILING_OPTIMAL &&
        (p.native_m2 ? info->flags == p.logical_image->flags :
            !(info->flags & (VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT)));
    *output = p.fail_image ? handle<VkImage>(0xbad) : image_handle;
    return p.fail_image ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_image(VkDevice device, VkImage image, const VkAllocationCallbacks* allocator) {
    auto& p = provider(device); p.events.push_back("native:image:destroy");
    p.valid &= image == image_handle && allocator == p.allocator && !vkfix::MultiviewAttachments::get().acquire_image(device,image);
}
VKAPI_ATTR VkResult VKAPI_CALL create_view(VkDevice device, const VkImageViewCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkImageView* output) {
    auto& p = provider(device); p.events.push_back("native:view:create");
    p.valid &= allocator == p.allocator && info->image == image_handle &&
        info->subresourceRange.baseMipLevel == 1 && info->subresourceRange.baseArrayLayer == 2 &&
        (p.native_m2 ? info->pNext == p.logical_view->pNext : !info->pNext);
    *output = p.fail_view ? handle<VkImageView>(0xbad) : view_handle;
    return p.fail_view ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_view(VkDevice device, VkImageView view, const VkAllocationCallbacks* allocator) {
    auto& p = provider(device); p.events.push_back("native:view:destroy");
    p.valid &= view == view_handle && allocator == p.allocator && !vkfix::MultiviewAttachments::get().acquire_view(device,view);
}
VKAPI_ATTR void VKAPI_CALL format_properties(VkPhysicalDevice physical, VkFormat, VkFormatProperties* output) {
    bool known = false; for (const auto& p : providers) known |= p.physical == physical;
    if (!known) throw std::runtime_error("resource format query used another physical device");
    *output = {}; output->linearTilingFeatures = output->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
}
void* resolve(void* context, VkDevice device, const char* name) {
    auto& p = *static_cast<Provider*>(context); ++p.resolutions;
    p.valid &= !device || device == p.device;
    if (!std::strcmp(name,"vkCreateImage")) return reinterpret_cast<void*>(create_image);
    if (!std::strcmp(name,"vkDestroyImage")) return reinterpret_cast<void*>(destroy_image);
    if (!std::strcmp(name,"vkCreateImageView")) return reinterpret_cast<void*>(create_view);
    if (!std::strcmp(name,"vkDestroyImageView")) return reinterpret_cast<void*>(destroy_view);
    if (!std::strcmp(name,"vkGetPhysicalDeviceFormatProperties")) return reinterpret_cast<void*>(format_properties);
    return nullptr;
}
struct Observer : IVulkanLayerModule {
    const char* get_name() const override { return "image-resource-observer"; }
    void on_post_create_image(VkDevice device, const VkImageCreateInfo* info, VkResult result, VkImage image) override {
        auto& p = provider(device); p.events.push_back("observer:image:create");
        p.valid &= info == p.logical_image && result == VK_SUCCESS && image == image_handle &&
            bool(vkfix::MultiviewAttachments::get().acquire_image(device,image));
    }
    void on_post_create_image_view(VkDevice device, const VkImageViewCreateInfo* info, VkResult result, VkImageView view) override {
        auto& p = provider(device); p.events.push_back("observer:view:create");
        p.valid &= info == p.logical_view && result == VK_SUCCESS && view == view_handle &&
            bool(vkfix::MultiviewAttachments::get().acquire_view(device,view));
    }
    void on_destroy_image(VkDevice device, VkImage image) override {
        auto& p = provider(device); p.events.push_back("observer:image:destroy");
        p.valid &= !vkfix::MultiviewAttachments::get().acquire_image(device,image);
    }
    void on_destroy_image_view(VkDevice device, VkImageView view) override {
        auto& p = provider(device); p.events.push_back("observer:view:destroy");
        p.valid &= !vkfix::MultiviewAttachments::get().acquire_view(device,view);
    }
};
}
void run_image_resource_runtime_regressions(void (*check)(bool,const char*)) {
    providers = {};
    Observer observer;
    std::array<vkfix::backend::DeviceDispatchTable,2> native;
    std::array<VkAllocationCallbacks,2> allocators{};
    std::array<vkfix::runtime::ImageResourceDevice,2> contexts{};
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; image.imageType = VK_IMAGE_TYPE_2D;
    image.flags = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT;
    image.format = VK_FORMAT_R8G8B8A8_UNORM; image.extent = {8,6,1}; image.mipLevels = 3; image.arrayLayers = 4;
    image.samples = VK_SAMPLE_COUNT_1_BIT; image.tiling = VK_IMAGE_TILING_OPTIMAL; image.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO}; usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; view.image = image_handle; view.format = image.format;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY; view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,1,1,2,2}; view.pNext = &usage;
    const auto image_before = image; const auto view_before = view; const auto usage_before = usage;
    for (uint32_t i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = handle<VkDevice>(0xfd3001 + i); p.physical = handle<VkPhysicalDevice>(0xfd4001 + i);
        p.logical_image = &image; p.logical_view = &view; p.native_m2 = i != 0;
        allocators[i].pUserData = &p; p.allocator = &allocators[i];
        auto& context = contexts[i]; context.device = p.device; context.physical = p.physical;
        context.native = &native[i]; context.resolve = resolve; context.resolver_context = &p; context.observer = &observer;
        context.shader_routes = i ? vkfix::NativeMaintenance1 | vkfix::NativeInputAttachmentAspects | vkfix::NativeDeviceGroup : 0;
        // Exercise a populated table and an explicit resolver-only backend.
        if (!i) { native[i].CreateImage = create_image; native[i].DestroyImage = destroy_image;
            native[i].CreateImageView = create_view; native[i].DestroyImageView = destroy_view; }
        vkfix::runtime::ImageResources resources(context);
        VkImage created{}; VkImageView created_view{};
        check(resources.create_image(&image,p.allocator,&created) == VK_SUCCESS && created == image_handle &&
            resources.create_view(&view,p.allocator,&created_view) == VK_SUCCESS && created_view == view_handle && p.valid,
            "image runtime: explicit device/backend preserves logical callbacks while lowering only unavailable native flags/usage nodes");
    }
    check(!std::memcmp(&image,&image_before,sizeof image) && !std::memcmp(&view,&view_before,sizeof view) &&
        !std::memcmp(&usage,&usage_before,sizeof usage),"image runtime: image/view lowering leaves application structures and pNext nodes unchanged");
    vkfix::runtime::ImageResources first(contexts[0]), second(contexts[1]);
    const auto retained = vkfix::MultiviewAttachments::get().acquire_view(contexts[0].device,view_handle);
    first.destroy_view(view_handle,providers[0].allocator); first.destroy_image(image_handle,providers[0].allocator);
    check(retained && !retained->alive() && vkfix::MultiviewAttachments::get().acquire_view(contexts[1].device,view_handle) &&
        vkfix::MultiviewAttachments::get().acquire_image(contexts[1].device,image_handle),
        "image runtime: retiring one device's equal handles invalidates its retained views and preserves the other device");
    second.destroy_view(view_handle,providers[1].allocator); second.destroy_image(image_handle,providers[1].allocator);
    const std::vector<std::string> expected{"native:image:create","observer:image:create","native:view:create","observer:view:create",
        "observer:view:destroy","native:view:destroy","observer:image:destroy","native:image:destroy"};
    check(providers[0].valid && providers[1].valid && providers[0].events == expected && providers[1].events == expected && providers[1].resolutions >= 4,
        "image runtime: registry retirement and module notifications precede native destruction on both table and resolver routes");
    providers[0].events.clear(); providers[0].fail_image = true;
    VkImage failed{};
    check(first.create_image(&image,providers[0].allocator,&failed) == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
        providers[0].events == std::vector<std::string>{"native:image:create"} && !vkfix::MultiviewAttachments::get().acquire_image(contexts[0].device,failed),
        "image runtime: failed native image output is never registered, notified or destroyed as a live resource");
    providers[0].fail_image = false; providers[0].fail_view = true;
    VkImage live{}; first.create_image(&image,providers[0].allocator,&live); providers[0].events.clear();
    VkImageView failed_view{};
    check(first.create_view(&view,providers[0].allocator,&failed_view) == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
        providers[0].events == std::vector<std::string>{"native:view:create"} && !vkfix::MultiviewAttachments::get().acquire_view(contexts[0].device,failed_view),
        "image runtime: failed view creation retains its parent without publishing an undefined output handle");
    first.destroy_image(live,providers[0].allocator);
    for (const auto& context : contexts) vkfix::MultiviewAttachments::get().forget_device(context.device);
}
