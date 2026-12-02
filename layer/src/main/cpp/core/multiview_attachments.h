#pragma once
#include "multiview_render_pass.h"
#include "linear_image_aliases.h"
#include <atomic>
#include <tuple>

namespace vkfix {
class VolumeAttachment;
inline bool is_multisample_depth_array(const VkImageCreateInfo& info) {
    return info.imageType == VK_IMAGE_TYPE_2D && info.arrayLayers > 1 &&
        info.samples != VK_SAMPLE_COUNT_1_BIT && info.tiling == VK_IMAGE_TILING_OPTIMAL &&
        (info.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
        !info.pNext &&
        !(info.flags & (VK_IMAGE_CREATE_PROTECTED_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                       VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT));
}
struct MultiviewImage {
    VkImage handle{};
    VkImageType type = VK_IMAGE_TYPE_2D;
    uint32_t mip_levels = 1, layers = 1, depth = 1;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags native_usage = 0;
    uint32_t width = 1, height = 1;
    bool emulated_attachment = false;
    std::shared_ptr<LinearImageAliases> linear_aliases;
    bool depth_staging_transfer = false;
    bool persistent_transient_depth = false;
};
struct MultiviewConversion {
    VkSamplerYcbcrConversionCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO};
    bool core_only = true;
};

// Records are identities, independent of reusable native handle values.
// Only internal slices are owned; the application owns the original view.
class MultiviewViewResources {
public:
    MultiviewViewResources(VkDevice, const VkImageViewCreateInfo&,
        std::shared_ptr<MultiviewImage>, std::shared_ptr<const MultiviewConversion>,
        std::shared_ptr<VolumeAttachment> placeholder = {}, bool native_view_usage = true, VkImage native_image = VK_NULL_HANDLE,
        VkFormat native_format = VK_FORMAT_UNDEFINED);
    ~MultiviewViewResources();
    VkResult slice(uint32_t view, VkImageAspectFlags aspects, VkImageView& result, uint32_t count = 1);
    VkResult whole(VkImageAspectFlags aspects, VkImageView& result);
    const std::shared_ptr<MultiviewImage>& image() const { return image_; }
    const VkImageViewCreateInfo& info() const { return info_; }
    bool storage_swap_rb() const { return native_format_ != info_.format; }
    VkResult prepare_descriptor_views();
    VkImageView descriptor_view(VkDescriptorType, VkImageView original) const;
    bool transfer_subresource(uint32_t view, VkImageSubresourceLayers& result) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!device_ || !core_only_ || !image_ || image_->type != VK_IMAGE_TYPE_2D ||
            view >= info_.subresourceRange.layerCount || info_.format != image_->format ||
            info_.subresourceRange.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) return false;
        result = {VK_IMAGE_ASPECT_COLOR_BIT, info_.subresourceRange.baseMipLevel,
            info_.subresourceRange.baseArrayLayer + view, 1};
        return true;
    }
    bool has_slices() const { return slice_count_.load(std::memory_order_relaxed) != 0; }
    bool alive() { std::lock_guard<std::mutex> lock(mutex_); return device_ != VK_NULL_HANDLE; }
    bool covers_view(uint32_t view) {
        std::lock_guard<std::mutex> lock(mutex_);
        return device_ && view < 32 && view < info_.subresourceRange.layerCount &&
            (info_.viewType == VK_IMAGE_VIEW_TYPE_2D || info_.viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    }
    // Automatic render-pass transitions include active views even when a
    // particular attachment is never referenced by those views. For 3D images
    // the Core 1.1 range is the entire mip, not the sliced depth layers.
    VkResult layout_barriers(uint32_t unused_views, bool used_elsewhere,
        VkImageLayout initial, VkImageLayout final, std::vector<VkImageMemoryBarrier>& result,
        uint32_t ordinary_layers = 0, VkImageAspectFlags aspects = 0);
    void release();
private:
    VkResult make_view(std::optional<uint32_t>, VkImageAspectFlags, VkImageView&, uint32_t count = 1);
    std::mutex mutex_;
    VkDevice device_;
    VkImageViewCreateInfo info_;
    std::shared_ptr<MultiviewImage> image_;
    std::shared_ptr<const MultiviewConversion> conversion_;
    std::shared_ptr<VolumeAttachment> placeholder_;
    std::optional<VkImageUsageFlags> usage_;
    bool core_only_ = true;
    bool native_view_usage_ = true;
    VkImage native_image_{};
    VkFormat native_format_ = VK_FORMAT_UNDEFINED;
    VkImageView sampled_view_{}, input_view_{};
    PFN_vkCreateImageView create_{};
    PFN_vkDestroyImageView destroy_{};
    std::map<std::tuple<uint32_t, uint32_t, VkImageAspectFlags>, VkImageView> slices_;
    std::atomic<uint32_t> slice_count_{0};
};

class MultiviewFramebufferResources {
public:
    using Views = std::vector<std::shared_ptr<MultiviewViewResources>>;
    MultiviewFramebufferResources(VkDevice, const VkFramebufferCreateInfo&, Views);
    ~MultiviewFramebufferResources();
    bool imageless() const { return imageless_; }
    uint32_t attachment_count() const { return count_; }
    VkExtent2D extent() const { return {width_,height_}; }
    uint32_t layers() const { return layers_; }
    const Views& attachments() const { return attachments_; }
    // active_pass may differ from the compatible pass used to create the FB.
    VkResult native_framebuffer(const std::shared_ptr<MultiviewPassResources>& active_pass,
        uint32_t subpass, uint32_t view, bool first, bool last, bool native_aspects,
        const Views& bound, VkFramebuffer& result, const std::vector<uint32_t>& manual_layouts = {},
        const std::vector<uint32_t>& general_attachments = {}, const std::vector<uint32_t>& linear_attachments = {},
        const std::vector<uint32_t>& staged_attachments = {}, bool force_single_layer = false);
    void invalidate(const std::shared_ptr<MultiviewViewResources>& view);
    void release();
private:
    struct Native {
        std::shared_ptr<MultiviewPassResources> pass;
        uint32_t subpass, view;
        std::vector<uint32_t> staged_attachments;
        bool first, last, aspects, single_layer;
        std::vector<uint32_t> manual_layouts;
        std::vector<uint32_t> general_attachments;
        std::vector<uint32_t> linear_attachments;
        Views attachments;
        VkFramebuffer handle;
    };
    std::mutex mutex_;
    VkDevice device_;
    uint32_t width_, height_, count_, layers_;
    bool imageless_, core_only_;
    Views attachments_;
    PFN_vkCreateFramebuffer create_{};
    PFN_vkDestroyFramebuffer destroy_{};
    std::vector<Native> native_;
};

class MultiviewAttachments {
public:
    static MultiviewAttachments& get();
    // Call only for devices without an enabled native multiview route.
    void remember_image(VkDevice, VkImage, const VkImageCreateInfo&, bool emulated_attachment = false,
                        std::shared_ptr<LinearImageAliases> linear_aliases = {}, bool persistent_transient_depth = false);
    void remember_conversion(VkDevice, VkSamplerYcbcrConversion, const VkSamplerYcbcrConversionCreateInfo&);
    VkResult remember_view(VkDevice, VkImageView, const VkImageViewCreateInfo&, std::shared_ptr<VolumeAttachment> placeholder = {},
                       bool native_view_usage = true, VkImage native_image = VK_NULL_HANDLE, VkFormat native_format = VK_FORMAT_UNDEFINED);
    void remember_framebuffer(VkDevice, VkFramebuffer, const VkFramebufferCreateInfo&);
    VkResult lower_single_layer_depth_views(VkDevice, const VkFramebufferCreateInfo&, std::vector<VkImageView>&);
    void remember_swapchain(VkDevice, VkSwapchainKHR, const VkSwapchainCreateInfoKHR&);
    void remember_swapchain_images(VkDevice, VkSwapchainKHR, uint32_t, const VkImage*);
    std::shared_ptr<MultiviewViewResources> acquire_view(VkDevice, VkImageView);
    std::shared_ptr<const MultiviewImage> acquire_image(VkDevice, VkImage);
    std::shared_ptr<MultiviewFramebufferResources> acquire_framebuffer(VkDevice, VkFramebuffer);
    VkResult capture_framebuffer(VkDevice, const VkRenderPassBeginInfo&,
        std::shared_ptr<MultiviewFramebufferResources>&, MultiviewFramebufferResources::Views&);
    VkResult native_framebuffer(VkDevice, const VkRenderPassBeginInfo&, uint32_t subpass,
        uint32_t view, bool first, bool last, bool native_aspects, VkFramebuffer&);
    void forget_image(VkDevice, VkImage);
    void forget_conversion(VkDevice, VkSamplerYcbcrConversion);
    void forget_view(VkDevice, VkImageView);
    void forget_framebuffer(VkDevice, VkFramebuffer);
    void forget_swapchain(VkDevice, VkSwapchainKHR);
    void forget_device(VkDevice);
    bool has_storage_swizzles() const { return storage_swizzles_.load(std::memory_order_acquire) != 0; }
private:
    struct Swapchain {
        uint32_t layers;
        std::vector<std::shared_ptr<MultiviewImage>> images;
        VkFormat format;
        VkExtent2D extent;
    };
    void invalidate_view_locked(VkDevice, const std::shared_ptr<MultiviewViewResources>&);
    void invalidate_image_locked(VkDevice, const std::shared_ptr<MultiviewImage>&);
    std::mutex mutex_;
    std::unordered_map<DeviceObjectKey, std::shared_ptr<MultiviewImage>, DeviceObjectKeyHash> images_;
    std::unordered_map<DeviceObjectKey, std::shared_ptr<MultiviewConversion>, DeviceObjectKeyHash> conversions_;
    std::unordered_map<DeviceObjectKey, std::shared_ptr<MultiviewViewResources>, DeviceObjectKeyHash> views_;
    std::unordered_map<DeviceObjectKey, std::shared_ptr<MultiviewFramebufferResources>, DeviceObjectKeyHash> framebuffers_;
    std::unordered_map<DeviceObjectKey, Swapchain, DeviceObjectKeyHash> swapchains_;
    std::map<VkDevice, std::vector<std::weak_ptr<MultiviewViewResources>>> live_views_;
    std::map<VkDevice, std::vector<std::weak_ptr<MultiviewFramebufferResources>>> live_framebuffers_;
    std::atomic<uint32_t> storage_swizzles_{0};
};
// A private pass may replace logical 3D views with recording-owned 2D arrays.
// Descriptor selections use the same mapping, including distinct public view
// handles selecting the same subresource. The scope also keys arena snapshots.
class AttachmentReplayScope {
public:
    using Binding = std::pair<std::shared_ptr<MultiviewViewResources>,std::shared_ptr<MultiviewViewResources>>;
    using Bindings = std::vector<Binding>;
    explicit AttachmentReplayScope(const Bindings*);
    ~AttachmentReplayScope();
    static const Bindings* current();
    static MultiviewViewResources* lookup(const MultiviewViewResources*);
private:
    const Bindings* previous_;
};
VkImageLayout attachment_descriptor_layout(VkDevice, VkImageView, VkImageLayout);
VkImageLayout attachment_image_layout(VkDevice, VkImage, VkImageLayout);
VkResult lower_attachment_barriers(VkDevice, uint32_t, const VkImageMemoryBarrier*,
                                   std::vector<VkImageMemoryBarrier>&, VkMemoryBarrier& alias_dependency);
}
