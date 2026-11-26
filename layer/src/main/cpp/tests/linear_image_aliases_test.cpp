#include "core/linear_image_aliases.h"
#include <algorithm>
#include <cstdio>
#include <map>

using vkfix::LinearImageAliases;
namespace {
struct Image { VkFormat format; VkImageUsageFlags usage; bool bound = false; };
std::map<VkImage,Image> images;
uint64_t next_handle = 1;
unsigned failures = 0, created = 0, destroyed = 0, binding = 0;
unsigned fail_create = 0, fail_bind = 0;
bool mismatch = false, disjoint_memory = false, bad_native_input = false;
bool dedicated_required = false;
bool narrow_limits = false, hide_compatible_storage = false;
const void* allocator_cookie = nullptr;
VkImage last_bound{};
void check(bool ok, const char* text) { printf("%s: %s\n",ok ? "PASS" : "FAIL",text); failures += !ok; }
VKAPI_ATTR void VKAPI_CALL format_properties(VkPhysicalDevice, VkFormat format, VkFormatProperties* output) {
    *output = {};
    if (format == VK_FORMAT_B8G8R8A8_SINT) output->linearTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if (format == VK_FORMAT_R8G8B8A8_UINT) output->linearTilingFeatures = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (format == VK_FORMAT_A2B10G10R10_UNORM_PACK32) output->linearTilingFeatures = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    if (format == VK_FORMAT_R8G8B8A8_UNORM) output->linearTilingFeatures =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    if (hide_compatible_storage) output->linearTilingFeatures &= ~VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
}
VKAPI_ATTR VkResult VKAPI_CALL image_properties(VkPhysicalDevice physical, VkFormat format, VkImageType,
    VkImageTiling tiling, VkImageUsageFlags, VkImageCreateFlags flags, VkImageFormatProperties* output) {
    bad_native_input |= tiling != VK_IMAGE_TILING_LINEAR || bool(flags & (VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT));
    VkFormatProperties properties{}; format_properties(physical,format,&properties);
    *output = {{64,64,1},7,8,VK_SAMPLE_COUNT_1_BIT,1024*1024};
    if (narrow_limits && format == VK_FORMAT_R8G8B8A8_UNORM) *output = {{32,16,1},5,4,VK_SAMPLE_COUNT_1_BIT,16384};
    return properties.linearTilingFeatures ? VK_SUCCESS : VK_ERROR_FORMAT_NOT_SUPPORTED;
}
void allocation(const VkAllocationCallbacks* allocator) {
    bad_native_input |= allocator_cookie ? !allocator || allocator->pUserData != allocator_cookie : allocator != nullptr;
}
VKAPI_ATTR VkResult VKAPI_CALL create_image(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks* allocator, VkImage* output) {
    allocation(allocator); ++created;
    bad_native_input |= info->pNext || info->tiling != VK_IMAGE_TILING_LINEAR ||
        bool(info->flags & (VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT));
    if (created == fail_create) { *output = reinterpret_cast<VkImage>(0xbad); return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
    *output = reinterpret_cast<VkImage>(next_handle++); images.emplace(*output,Image{info->format,info->usage}); return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_image(VkDevice, VkImage image, const VkAllocationCallbacks* allocator) {
    allocation(allocator); ++destroyed; bad_native_input |= images.erase(image) != 1;
}
VKAPI_ATTR void VKAPI_CALL requirements(VkDevice, VkImage image, VkMemoryRequirements* output) {
    const auto storage = images.at(image).usage & VK_IMAGE_USAGE_STORAGE_BIT;
    *output = {storage ? 4096u : 2048u,storage ? 512u : 256u,
        images.at(image).format == VK_FORMAT_B8G8R8A8_SINT ? 6u : disjoint_memory ? 1u : 3u};
}
VKAPI_ATTR void VKAPI_CALL requirements2(VkDevice device, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* output) {
    requirements(device,info->image,&output->memoryRequirements);
    auto* dedicated = static_cast<VkMemoryDedicatedRequirements*>(output->pNext);
    bad_native_input |= !dedicated || dedicated->sType != VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    dedicated->prefersDedicatedAllocation = VK_TRUE;
    dedicated->requiresDedicatedAllocation = dedicated_required;
}
VKAPI_ATTR void VKAPI_CALL layout(VkDevice, VkImage image, const VkImageSubresource* sub, VkSubresourceLayout* output) {
    *output = {sub->mipLevel * 1024u + sub->arrayLayer * 128u,128,32,128,0};
    if (mismatch && images.at(image).format != VK_FORMAT_B8G8R8A8_SINT && sub->mipLevel == 2 && sub->arrayLayer == 2) ++output->offset;
}
VKAPI_ATTR VkResult VKAPI_CALL bind(VkDevice, VkImage image, VkDeviceMemory, VkDeviceSize offset) {
    ++binding; bad_native_input |= images.at(image).bound || offset % 512;
    if (binding == fail_bind) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    images.at(image).bound = true; last_bound = image; return VK_SUCCESS;
}
LinearImageAliases::Native native{format_properties,image_properties,create_image,destroy_image,requirements,layout,bind};
VkImageCreateInfo info() {
    VkImageCreateInfo result{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; result.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
        VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT;
    result.imageType = VK_IMAGE_TYPE_2D; result.format = VK_FORMAT_B8G8R8A8_SINT; result.extent = {8,6,1};
    result.mipLevels = result.arrayLayers = 3; result.samples = VK_SAMPLE_COUNT_1_BIT; result.tiling = VK_IMAGE_TILING_OPTIMAL;
    result.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    return result;
}
VkResult create(const VkImageCreateInfo& logical, std::unique_ptr<LinearImageAliases>& result, const VkAllocationCallbacks* allocator = nullptr) {
    return LinearImageAliases::create(reinterpret_cast<VkDevice>(1),reinterpret_cast<VkPhysicalDevice>(2),logical,native,allocator,result);
}
}
int main() {
    const auto logical = info(); std::unique_ptr<LinearImageAliases> aliases;
    VkPhysicalDeviceImageFormatInfo2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
    query.flags = logical.flags; query.format = logical.format; query.type = logical.imageType; query.tiling = logical.tiling; query.usage = logical.usage;
    VkImageFormatProperties limits{}; narrow_limits = true;
    check(LinearImageAliases::query(reinterpret_cast<VkPhysicalDevice>(2),query,native,limits) == VK_SUCCESS &&
        limits.maxExtent.width == 32 && limits.maxExtent.height == 16 && limits.maxMipLevels == 5 && limits.maxArrayLayers == 4 &&
        limits.sampleCounts == VK_SAMPLE_COUNT_1_BIT && limits.maxResourceSize == 16384 && created == 0,
        "physical queries intersect the actual backing groups' limits without allocating images or claiming multisampling");
    narrow_limits = false; hide_compatible_storage = true;
    check(LinearImageAliases::query(reinterpret_cast<VkPhysicalDevice>(2),query,native,limits) == VK_ERROR_FORMAT_NOT_SUPPORTED &&
        !limits.maxExtent.width && !limits.maxResourceSize && created == 0,
        "a missing compatible backing usage returns FORMAT_NOT_SUPPORTED and zero capabilities");
    hide_compatible_storage = false;
    check(create(logical,aliases) == VK_SUCCESS && aliases && aliases->image_count() == 4,
        "four inherited-usage groups cover sampled, storage, color/input and combined views without one image per format");
    check(aliases && aliases->requirements().size == 4096 && aliases->requirements().alignment == 512 && aliases->requirements().memoryTypeBits == 2,
        "published requirements cover every native image, including the common memory type intersection");
    auto memory = reinterpret_cast<VkDeviceMemory>(3);
    check(aliases && aliases->bind(memory,512) == VK_SUCCESS && last_bound == aliases->image(),
        "all aliases bind the caller's allocation and the public root binds last");
    VkImage selected{};
    check(aliases && aliases->view_image(logical.format,VK_IMAGE_USAGE_SAMPLED_BIT,selected) == VK_SUCCESS && selected == aliases->image(),
        "a sampled-only integer format never inherits unsupported color/storage usage");
    check(aliases && aliases->view_image(VK_FORMAT_R8G8B8A8_UNORM,VK_IMAGE_USAGE_STORAGE_BIT,selected) == VK_SUCCESS && selected != aliases->image(),
        "a compatible storage view selects real shared backing instead of only dropping its usage node");
    check(aliases && aliases->view_image(VK_FORMAT_A2B10G10R10_UNORM_PACK32,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,selected) == VK_SUCCESS &&
        images.at(selected).usage == (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT),
        "restricted color views inherit only operations supported by that view format");
    check(aliases && aliases->view_image(logical.format,VK_IMAGE_USAGE_STORAGE_BIT,selected) == VK_ERROR_FORMAT_NOT_SUPPORTED && !selected &&
        aliases->view_image(VK_FORMAT_R8_UNORM,VK_IMAGE_USAGE_SAMPLED_BIT,selected) == VK_ERROR_FORMAT_NOT_SUPPORTED,
        "unsupported view usages and different compatibility classes are rejected");
    VkImageMemoryBarrier logical_barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; logical_barrier.image = aliases->image();
    logical_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; logical_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    logical_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; logical_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    logical_barrier.srcQueueFamilyIndex = 2; logical_barrier.dstQueueFamilyIndex = 5;
    logical_barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,1,2,1,2};
    std::vector<VkImageMemoryBarrier> barriers; VkMemoryBarrier dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    dependency.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    check(aliases->lower_barrier(logical_barrier,barriers,dependency) == VK_SUCCESS && barriers.size() == aliases->image_count() &&
        std::all_of(barriers.begin(),barriers.end(),[](const auto& barrier) {
            return barrier.oldLayout == VK_IMAGE_LAYOUT_GENERAL && barrier.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
                barrier.srcQueueFamilyIndex == 2 && barrier.dstQueueFamilyIndex == 5 &&
                barrier.subresourceRange.baseMipLevel == 1 && barrier.subresourceRange.levelCount == 2 &&
                barrier.subresourceRange.baseArrayLayer == 1 && barrier.subresourceRange.layerCount == 2;
        }) && dependency.srcAccessMask == (VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT) && dependency.dstAccessMask == VK_ACCESS_SHADER_READ_BIT,
        "ownership and subresource transitions expand to every GENERAL alias with an alias-wide memory dependency");
    barriers.clear(); logical_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(aliases->lower_barrier(logical_barrier,barriers,dependency) == VK_SUCCESS &&
        std::all_of(barriers.begin(),barriers.end(),[](const auto& barrier) { return barrier.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED; }),
        "an explicit content discard remains UNDEFINED for every native alias");
    aliases.reset(); check(images.empty(),"all native images retire before the caller frees its allocation");
    mismatch = true;
    check(create(logical,aliases) == VK_ERROR_FORMAT_NOT_SUPPORTED && !aliases && images.empty(),
        "a mismatch in the last mip/layer rejects sharing and unwinds every created image");
    mismatch = false; disjoint_memory = true;
    check(create(logical,aliases) == VK_ERROR_FORMAT_NOT_SUPPORTED && !aliases && images.empty(),
        "disjoint memory types cannot be advertised as one bindable image");
    disjoint_memory = false; fail_create = created + 2;
    check(create(logical,aliases) == VK_ERROR_OUT_OF_DEVICE_MEMORY && !aliases && images.empty(),
        "native allocation failure propagates and unwinds partially created groups");
    fail_create = 0;
    check(create(logical,aliases) == VK_SUCCESS,"a failed creation does not poison the next resource");
    const auto root = aliases->image(); fail_bind = binding + 2;
    check(aliases->bind(memory,512) == VK_ERROR_OUT_OF_DEVICE_MEMORY && images.size() == 1 && !images.at(root).bound,
        "a partial private bind failure leaves the public root unbound and discards bound aliases");
    fail_bind = 0;
    check(aliases->bind(reinterpret_cast<VkDeviceMemory>(4),1024) == VK_SUCCESS && aliases->image() == root,
        "binding can retry another allocation without rebinding a previously bound image");
    aliases.reset();
    native.requirements2 = requirements2;
    check(create(logical,aliases) == VK_SUCCESS,"preferred dedicated allocation does not prohibit legal shared backing");
    aliases.reset(); dedicated_required = true;
    check(create(logical,aliases) == VK_ERROR_FORMAT_NOT_SUPPORTED && !aliases && images.empty(),
        "an authorized native memory2 route rejects mandatory dedicated allocations that cannot be aliased");
    dedicated_required = false; native.requirements2 = nullptr;
    auto unsupported = logical; unsupported.samples = VK_SAMPLE_COUNT_4_BIT;
    const auto before = created;
    check(create(unsupported,aliases) == VK_ERROR_FORMAT_NOT_SUPPORTED && created == before,
        "multisampling is rejected before creating an invalid linear backing");
    unsupported = logical; unsupported.extent.width = 65;
    check(create(unsupported,aliases) == VK_ERROR_FORMAT_NOT_SUPPORTED && created == before,
        "native linear shape limits are checked before resource creation");
    VkAllocationCallbacks allocator{}; allocator.pUserData = &allocator; allocator_cookie = allocator.pUserData;
    check(create(logical,aliases,&allocator) == VK_SUCCESS,"caller allocation callbacks reach each native image");
    aliases.reset(); allocator_cookie = nullptr;
    check(images.empty() && !bad_native_input,"destruction preserves callbacks and never forwards maintenance2 flags to native1.0");
    printf("Linear image alias failures: %u\n",failures); return failures ? 1 : 0;
}
