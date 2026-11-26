#include "linear_image_aliases.h"
#include "image_usage.h"
#include <vulkan/vulkan_format_traits.hpp>
#include <algorithm>
#include <cstring>
#include <new>

namespace vkfix {
namespace {
constexpr VkImageUsageFlags transfers = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags view_usages = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
bool compatible(VkFormat a, VkFormat b) {
    if (a <= VK_FORMAT_UNDEFINED || a > VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ||
        b <= VK_FORMAT_UNDEFINED || b > VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) return false;
    return std::strcmp(vk::compatibilityClass(vk::Format(a)),vk::compatibilityClass(vk::Format(b))) == 0;
}
VkImageUsageFlags supported_usage(VkFormatFeatureFlags features, VkImageUsageFlags requested) {
    VkImageUsageFlags result = 0;
    for (auto bit : {VK_IMAGE_USAGE_SAMPLED_BIT,VK_IMAGE_USAGE_STORAGE_BIT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT})
        if ((requested & bit) && native_image_usage_supported(features,bit)) result |= bit;
    return result;
}
}
LinearImageAliases::LinearImageAliases(VkDevice device, VkPhysicalDevice physical,
    const VkImageCreateInfo& info, const Native& native, const VkAllocationCallbacks* allocator)
    : device_(device), physical_(physical), native_(native), info_(info),
      logical_format_(info.format), logical_usage_(info.usage), logical_tiling_(info.tiling) {
    if (allocator) allocator_ = *allocator;
    if (info.sharingMode == VK_SHARING_MODE_CONCURRENT && info.queueFamilyIndexCount)
        families_.assign(info.pQueueFamilyIndices,info.pQueueFamilyIndices + info.queueFamilyIndexCount);
    info_.pQueueFamilyIndices = families_.data(); info_.queueFamilyIndexCount = uint32_t(families_.size());
    info_.flags &= ~(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT);
    info_.tiling = VK_IMAGE_TILING_LINEAR;
}
LinearImageAliases::~LinearImageAliases() { release(); }
void LinearImageAliases::release() {
    for (auto it = aliases_.rbegin(); it != aliases_.rend(); ++it)
        if (it->handle) { native_.destroy(device_,it->handle,allocator()); it->handle = VK_NULL_HANDLE; }
    bound_ = false;
}
VkResult LinearImageAliases::create(VkDevice device, VkPhysicalDevice physical,
    const VkImageCreateInfo& info, const Native& native, const VkAllocationCallbacks* allocator,
    std::unique_ptr<LinearImageAliases>& output) {
    if (!supported_info(info)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    if (!native.format_properties || !native.image_properties || !native.create || !native.destroy ||
        !native.requirements || !native.subresource_layout || !native.bind) return VK_ERROR_INITIALIZATION_FAILED;
    try {
        auto result = std::unique_ptr<LinearImageAliases>(new LinearImageAliases(device,physical,info,native,allocator));
        const auto status = result->prepare(); if (status != VK_SUCCESS) return status;
        output = std::move(result); return VK_SUCCESS;
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
}
bool LinearImageAliases::supported_info(const VkImageCreateInfo& info) {
    // Sparse/external images, compressed blocks, 3D and multisampling require
    // different backing routes; their capability must not come from this one.
    constexpr VkImageCreateFlags flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
        VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT;
    return !info.pNext && info.imageType == VK_IMAGE_TYPE_2D && info.samples == VK_SAMPLE_COUNT_1_BIT &&
        compatible(info.format,info.format) && !(info.flags & ~flags) && (info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
        (info.tiling == VK_IMAGE_TILING_OPTIMAL || info.tiling == VK_IMAGE_TILING_LINEAR) &&
        !(info.usage & ~(view_usages | transfers)) && (info.usage & view_usages);
}
VkResult LinearImageAliases::query(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2& source,
    const Native& native, VkImageFormatProperties& output) {
    output = {};
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; info.pNext = source.pNext;
    info.flags = source.flags; info.format = source.format; info.imageType = source.type;
    info.tiling = source.tiling; info.usage = source.usage; info.samples = VK_SAMPLE_COUNT_1_BIT;
    if (!supported_info(info)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    if (!native.format_properties || !native.image_properties) return VK_ERROR_INITIALIZATION_FAILED;
    info.flags &= ~(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT);
    info.tiling = VK_IMAGE_TILING_LINEAR;
    try {
        std::vector<Alias> aliases; VkImageFormatProperties limits{};
        const auto status = plan(physical,info,native,false,aliases,limits);
        if (status == VK_SUCCESS) output = limits;
        return status;
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
}
VkResult LinearImageAliases::plan(VkPhysicalDevice physical, const VkImageCreateInfo& info, const Native& native,
    bool check_shape, std::vector<Alias>& aliases, VkImageFormatProperties& combined) {
    const auto add = [&](VkFormat format, bool root) -> VkResult {
        VkFormatProperties properties{}; native.format_properties(physical,format,&properties);
        const auto usage = supported_usage(properties.linearTilingFeatures,info.usage) | transfers;
        if (!root && (usage == transfers || std::any_of(aliases.begin(),aliases.end(),
            [&](const auto& alias) { return alias.usage == usage; }))) return VK_SUCCESS;
        VkImageFormatProperties limits{};
        const auto status = native.image_properties(physical,format,info.imageType,info.tiling,usage,info.flags,&limits);
        if (status != VK_SUCCESS) return !root && status == VK_ERROR_FORMAT_NOT_SUPPORTED ? VK_SUCCESS : status;
        if (check_shape && (info.extent.width > limits.maxExtent.width || info.extent.height > limits.maxExtent.height ||
            info.extent.depth > limits.maxExtent.depth || info.mipLevels > limits.maxMipLevels ||
            info.arrayLayers > limits.maxArrayLayers || !(limits.sampleCounts & info.samples)))
            return root ? VK_ERROR_FORMAT_NOT_SUPPORTED : VK_SUCCESS;
        if (aliases.empty()) combined = limits;
        else {
            combined.maxExtent.width = std::min(combined.maxExtent.width,limits.maxExtent.width);
            combined.maxExtent.height = std::min(combined.maxExtent.height,limits.maxExtent.height);
            combined.maxExtent.depth = std::min(combined.maxExtent.depth,limits.maxExtent.depth);
            combined.maxMipLevels = std::min(combined.maxMipLevels,limits.maxMipLevels);
            combined.maxArrayLayers = std::min(combined.maxArrayLayers,limits.maxArrayLayers);
            combined.sampleCounts &= limits.sampleCounts;
            combined.maxResourceSize = std::min(combined.maxResourceSize,limits.maxResourceSize);
        }
        aliases.push_back({format,usage}); return VK_SUCCESS;
    };
    auto status = add(info.format,true); if (status != VK_SUCCESS) return status;
    for (int value = VK_FORMAT_R4G4_UNORM_PACK8; value <= VK_FORMAT_E5B9G9R9_UFLOAT_PACK32; ++value) {
        const auto format = static_cast<VkFormat>(value);
        if (!compatible(info.format,format)) continue;
        status = add(format,false); if (status != VK_SUCCESS) return status;
    }
    VkImageUsageFlags covered = 0; for (const auto& alias : aliases) covered |= alias.usage;
    combined.sampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    return (info.usage & ~covered) || !combined.sampleCounts ? VK_ERROR_FORMAT_NOT_SUPPORTED : VK_SUCCESS;
}
VkResult LinearImageAliases::prepare() {
    VkImageFormatProperties limits{};
    auto status = plan(physical_,info_,native_,true,aliases_,limits); if (status != VK_SUCCESS) return status;
    // Every usage group is fixed before publishing memory requirements. No
    // view creation may add an image whose allocation no longer fits them.
    for (auto& alias : aliases_) {
        status = create_alias(alias,false); if (status != VK_SUCCESS) return status;
        VkMemoryRequirements memory{}; status = image_requirements(alias.handle,memory); if (status != VK_SUCCESS) return status;
        if (!memory.size || !memory.alignment || !memory.memoryTypeBits) return VK_ERROR_FORMAT_NOT_SUPPORTED;
        if (!requirements_.alignment) requirements_ = memory;
        else {
            requirements_.size = std::max(requirements_.size,memory.size);
            // Vulkan image alignments are powers of two.
            requirements_.alignment = std::max(requirements_.alignment,memory.alignment);
            requirements_.memoryTypeBits &= memory.memoryTypeBits;
        }
    }
    return requirements_.memoryTypeBits ? VK_SUCCESS : VK_ERROR_FORMAT_NOT_SUPPORTED;
}
VkResult LinearImageAliases::create_alias(Alias& alias, bool retry) {
    auto info = info_; info.format = alias.format; info.usage = alias.usage;
    VkImage created{};
    auto status = native_.create(device_,&info,allocator(),&created); if (status != VK_SUCCESS) return status;
    alias.handle = created;
    if (layouts_.empty()) {
        layouts_.resize(size_t(info_.mipLevels) * info_.arrayLayers);
        for (uint32_t mip = 0; mip < info_.mipLevels; ++mip) for (uint32_t layer = 0; layer < info_.arrayLayers; ++layer) {
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT,mip,layer};
            native_.subresource_layout(device_,alias.handle,&sub,&layouts_[size_t(mip)*info_.arrayLayers + layer]);
        }
    } else {
        status = validate_layouts(alias.handle); if (status != VK_SUCCESS) return status;
    }
    if (retry) {
        VkMemoryRequirements memory{}; status = image_requirements(alias.handle,memory); if (status != VK_SUCCESS) return status;
        if (memory.size > requirements_.size || !memory.alignment || requirements_.alignment % memory.alignment ||
            (requirements_.memoryTypeBits & ~memory.memoryTypeBits)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    return VK_SUCCESS;
}
VkResult LinearImageAliases::image_requirements(VkImage image, VkMemoryRequirements& memory) const {
    if (!native_.requirements2) { native_.requirements(device_,image,&memory); return VK_SUCCESS; }
    VkImageMemoryRequirementsInfo2 info{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2}; info.image = image;
    VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2}; result.pNext = &dedicated;
    native_.requirements2(device_,&info,&result);
    if (dedicated.requiresDedicatedAllocation) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    memory = result.memoryRequirements; return VK_SUCCESS;
}
VkResult LinearImageAliases::validate_layouts(VkImage image) const {
    for (uint32_t mip = 0; mip < info_.mipLevels; ++mip) for (uint32_t layer = 0; layer < info_.arrayLayers; ++layer) {
        VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT,mip,layer}; VkSubresourceLayout layout{};
        native_.subresource_layout(device_,image,&sub,&layout);
        const auto& root = layouts_[size_t(mip)*info_.arrayLayers + layer];
        if (layout.offset != root.offset || layout.rowPitch != root.rowPitch ||
            (info_.arrayLayers > 1 && layout.arrayPitch != root.arrayPitch)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    return VK_SUCCESS;
}
VkResult LinearImageAliases::view_image(VkFormat format, VkImageUsageFlags usage, VkImage& image) const {
    image = VK_NULL_HANDLE;
    if (!bound_ || !compatible(logical_format_,format) || !usage || (usage & ~logical_usage_))
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    VkFormatProperties properties{}; native_.format_properties(physical_,format,&properties);
    if (!native_image_usage_supported(properties.linearTilingFeatures,usage)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    for (const auto& alias : aliases_) if (!(usage & ~alias.usage) &&
        native_image_usage_supported(properties.linearTilingFeatures,alias.usage)) {
        image = alias.handle; return VK_SUCCESS;
    }
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
}
VkResult LinearImageAliases::select_view(VkFormat format, VkImageUsageFlags usage, View& result, bool allow_swizzle) const {
    result = {};
    VkImage parent{};
    auto status = view_image(format,usage,parent);
    if (status == VK_SUCCESS) { result = {parent,format,false}; return status; }
    if (!allow_swizzle || !(usage & VK_IMAGE_USAGE_STORAGE_BIT) || format != VK_FORMAT_R8G8B8_SRGB)
        return status;
    // Preserve the logical image tiling's format contract. This route repairs
    // an optimal RGB storage view, not a linear format the API never exposed.
    VkFormatProperties properties{}; native_.format_properties(physical_,format,&properties);
    const auto features = logical_tiling_ == VK_IMAGE_TILING_LINEAR ? properties.linearTilingFeatures : properties.optimalTilingFeatures;
    if (!native_image_usage_supported(features,usage)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    status = view_image(VK_FORMAT_B8G8R8_SRGB,usage,parent);
    if (status == VK_SUCCESS) result = {parent,VK_FORMAT_B8G8R8_SRGB,true};
    return status;
}
void LinearImageAliases::discard_private_images() {
    for (size_t i = 1; i < aliases_.size(); ++i) if (aliases_[i].handle) {
        native_.destroy(device_,aliases_[i].handle,allocator()); aliases_[i].handle = VK_NULL_HANDLE;
    }
}
VkResult LinearImageAliases::lower_barrier(const VkImageMemoryBarrier& logical,
    std::vector<VkImageMemoryBarrier>& barriers, VkMemoryBarrier& dependency) const {
    if (!bound_ || logical.image != image()) return VK_ERROR_INITIALIZATION_FAILED;
    try { barriers.reserve(barriers.size() + aliases_.size()); }
    catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    for (const auto& alias : aliases_) {
        auto native = logical; native.image = alias.handle;
        native.oldLayout = native_layout(logical.oldLayout); native.newLayout = native_layout(logical.newLayout);
        barriers.push_back(native);
    }
    dependency.srcAccessMask |= logical.srcAccessMask;
    dependency.dstAccessMask |= logical.dstAccessMask;
    return VK_SUCCESS;
}
VkResult LinearImageAliases::bind(VkDeviceMemory memory, VkDeviceSize offset) {
    if (!image() || bound_ || offset % requirements_.alignment) return VK_ERROR_INITIALIZATION_FAILED;
    // Bind the public root last. If a private binding fails, no public image
    // has been bound; discard the private images so a retry can use a different
    // allocation without illegally binding an image twice.
    for (size_t i = 1; i < aliases_.size(); ++i) {
        auto& alias = aliases_[i];
        auto status = alias.handle ? VK_SUCCESS : create_alias(alias,true);
        if (status == VK_SUCCESS) status = native_.bind(device_,alias.handle,memory,offset);
        if (status != VK_SUCCESS) { discard_private_images(); return status; }
    }
    const auto status = native_.bind(device_,image(),memory,offset);
    if (status != VK_SUCCESS) { discard_private_images(); return status; }
    bound_ = true; return VK_SUCCESS;
}
}
