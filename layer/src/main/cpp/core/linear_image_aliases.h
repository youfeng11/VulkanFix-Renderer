#pragma once
#include <vulkan/vulkan.h>
#include <memory>
#include <optional>
#include <vector>

namespace vkfix {
// A maintenance2 backing for formats whose required operations are available
// with LINEAR tiling. Different optimal images cannot substitute for this:
// Vulkan1.0 only specifies a common byte interpretation for host-accessible
// aliases (PREINITIALIZED/GENERAL linear images).
//
// This owns images, never the application's allocation. Command lowering
// must keep EVERY alias in GENERAL, expand ownership/layout barriers,
// and supply an alias-wide memory dependency when changing the selected image.
// Resource creation alone does not authorize advertising EXTENDED_USAGE.
class LinearImageAliases {
public:
    struct Native {
        PFN_vkGetPhysicalDeviceFormatProperties format_properties{};
        PFN_vkGetPhysicalDeviceImageFormatProperties image_properties{};
        PFN_vkCreateImage create{};
        PFN_vkDestroyImage destroy{};
        PFN_vkGetImageMemoryRequirements requirements{};
        PFN_vkGetImageSubresourceLayout subresource_layout{};
        PFN_vkBindImageMemory bind{};
        // Supply only an actually authorized Core/KHR route. A pure native1.0
        // provider needs no memory2 command to use this backing.
        PFN_vkGetImageMemoryRequirements2 requirements2{};
    };
    static VkResult create(VkDevice, VkPhysicalDevice, const VkImageCreateInfo& logical,
                           const Native&, const VkAllocationCallbacks*,
                           std::unique_ptr<LinearImageAliases>&);
    static VkResult query(VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2&,
                          const Native&, VkImageFormatProperties&);
    ~LinearImageAliases();
    void release();
    LinearImageAliases(const LinearImageAliases&) = delete;
    LinearImageAliases& operator=(const LinearImageAliases&) = delete;
    VkImage image() const { return aliases_.front().handle; }
    const VkMemoryRequirements& requirements() const { return requirements_; }
    size_t image_count() const { return aliases_.size(); }
    VkImage native_image(size_t index) const { return aliases_.at(index).handle; }
    // Native1.0 views inherit their image's usage. Select a parent whose entire
    // inherited usage is supported by the requested view format, even if the
    // logical view explicitly restricts usage with VkImageViewUsageCreateInfo.
    VkResult view_image(VkFormat, VkImageUsageFlags effective_usage, VkImage&) const;
    struct View { VkImage image{}; VkFormat format = VK_FORMAT_UNDEFINED; bool swap_rb = false; };
    VkResult select_view(VkFormat, VkImageUsageFlags effective_usage, View&, bool allow_storage_swizzle = false) const;
    VkResult bind(VkDeviceMemory, VkDeviceSize offset);
    static VkImageLayout native_layout(VkImageLayout layout) {
        return layout == VK_IMAGE_LAYOUT_UNDEFINED || layout == VK_IMAGE_LAYOUT_PREINITIALIZED ? layout : VK_IMAGE_LAYOUT_GENERAL;
    }
    // Append layout/ownership transitions for every alias. An image-specific
    // memory dependency is not sufficient to make another image's alias writes
    // visible; merge the access scopes into the supplied global dependency too.
    VkResult lower_barrier(const VkImageMemoryBarrier&, std::vector<VkImageMemoryBarrier>&,
                           VkMemoryBarrier& alias_dependency) const;
private:
    struct Alias { VkFormat format; VkImageUsageFlags usage; VkImage handle{}; };
    LinearImageAliases(VkDevice, VkPhysicalDevice, const VkImageCreateInfo&,
                       const Native&, const VkAllocationCallbacks*);
    VkResult prepare();
    static bool supported_info(const VkImageCreateInfo&);
    static VkResult plan(VkPhysicalDevice, const VkImageCreateInfo&, const Native&, bool check_shape,
                         std::vector<Alias>&, VkImageFormatProperties&);
    VkResult create_alias(Alias&, bool retry);
    VkResult validate_layouts(VkImage) const;
    VkResult image_requirements(VkImage, VkMemoryRequirements&) const;
    void discard_private_images();
    const VkAllocationCallbacks* allocator() const { return allocator_ ? &*allocator_ : nullptr; }
    VkDevice device_;
    VkPhysicalDevice physical_;
    Native native_;
    VkImageCreateInfo info_;
    VkFormat logical_format_;
    VkImageUsageFlags logical_usage_;
    VkImageTiling logical_tiling_;
    std::vector<uint32_t> families_;
    std::optional<VkAllocationCallbacks> allocator_;
    std::vector<Alias> aliases_;
    std::vector<VkSubresourceLayout> layouts_;
    VkMemoryRequirements requirements_{};
    bool bound_ = false;
};
}
