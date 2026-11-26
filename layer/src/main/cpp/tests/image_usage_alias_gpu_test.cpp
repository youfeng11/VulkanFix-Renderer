// Test a potential maintenance2 fallback using only legal Vulkan1.0 resources.
// LINEAR+GENERAL aliases have a specified shared byte interpretation; optimal
// image aliases with different formats/usages do not have that guarantee.
#include "core/native_probe_resources.h"
#include "core/linear_image_aliases.h"
#include <spirv-tools/libspirv.hpp>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vulkan/vulkan_format_traits.hpp>

using vkfix::nativeprobe::check;
namespace {
struct Context {
    VkInstance instance{}; VkDevice device{};
    PFN_vkGetInstanceProcAddr gipa{}; PFN_vkGetDeviceProcAddr gdpa{};
    bool pending = false, retain_device = false;
    template<class T> T get(const char* name) {
        auto function = reinterpret_cast<T>(gipa(instance,name));
        if (!function) throw std::runtime_error(std::string("missing ") + name); return function;
    }
    template<class T> T dev(const char* name) {
        auto function = reinterpret_cast<T>(gdpa(device,name));
        if (!function) throw std::runtime_error(std::string("missing ") + name); return function;
    }
};
using Resources = vkfix::nativeprobe::Resources<Context>;
enum class InitialDependency { Disabled, Explicit, Implicit };
struct PassDependencies { InitialDependency initial; bool implicit_final = false; };
const char* writer = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %global
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %global BuiltIn GlobalInvocationId
OpDecorate %image DescriptorSet 0
OpDecorate %image Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%float = OpTypeFloat 32
%u3 = OpTypeVector %uint 3
%i3 = OpTypeVector %int 3
%f4 = OpTypeVector %float 4
%input = OpTypePointer Input %u3
%global = OpVariable %input Input
%type = OpTypeImage %float 2D 0 1 0 2 Rgba8
%pointer = OpTypePointer UniformConstant %type
%image = OpVariable %pointer UniformConstant
%zero = OpConstant %float 0
%one = OpConstant %float 1
%write_color = OpConstantComposite %f4 %one %zero %zero %one
%main = OpFunction %void None %fn
%entry = OpLabel
%id = OpLoad %u3 %global
%at = OpBitcast %i3 %id
%target = OpLoad %type %image
OpImageWrite %target %at %write_color
OpReturn
OpFunctionEnd
)";
const char* reader = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %global
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %global BuiltIn GlobalInvocationId
OpDecorate %image DescriptorSet 0
OpDecorate %image Binding 0
OpDecorate %words ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block BufferBlock
OpDecorate %output DescriptorSet 0
OpDecorate %output Binding 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%float = OpTypeFloat 32
%bool = OpTypeBool
%b4 = OpTypeVector %bool 4
%u3 = OpTypeVector %uint 3
%i3 = OpTypeVector %int 3
%f4 = OpTypeVector %float 4
%input = OpTypePointer Input %u3
%global = OpVariable %input Input
%type = OpTypeImage %float 2D 0 1 0 1 Unknown
%sampled = OpTypeSampledImage %type
%pointer = OpTypePointer UniformConstant %sampled
%image = OpVariable %pointer UniformConstant
%words = OpTypeRuntimeArray %uint
%block = OpTypeStruct %words
%buffer = OpTypePointer Uniform %block
%word = OpTypePointer Uniform %uint
%output = OpVariable %buffer Uniform
%zero = OpConstant %float 0
%one = OpConstant %float 1
%expected = OpConstantComposite %f4 %one %zero %zero %one
%u0 = OpConstant %uint 0
%i0 = OpConstant %int 0
%u4 = OpConstant %uint 4
%u12 = OpConstant %uint 12
%marker = OpConstant %uint 1515847680
%main = OpFunction %void None %fn
%entry = OpLabel
%id = OpLoad %u3 %global
%at = OpBitcast %i3 %id
%sampler = OpLoad %sampled %image
%source = OpImage %type %sampler
%color = OpImageFetch %f4 %source %at Lod %i0
%components = OpFOrdEqual %b4 %color %expected
%good = OpAll %bool %components
%value = OpSelect %uint %good %marker %u0
%x = OpCompositeExtract %uint %id 0
%y = OpCompositeExtract %uint %id 1
%z = OpCompositeExtract %uint %id 2
%row = OpIMul %uint %y %u4
%layer = OpIMul %uint %z %u12
%xy = OpIAdd %uint %x %row
%index = OpIAdd %uint %xy %layer
%destination = OpAccessChain %word %output %u0 %index
OpStore %destination %value
OpReturn
OpFunctionEnd
)";
VkPipeline pipeline(Resources& gpu, VkPipelineLayout layout, const char* assembly) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_0); std::vector<uint32_t> words;
    tools.SetMessageConsumer([](spv_message_level_t,const char*,const spv_position_t&,const char* message) { fprintf(stderr,"SPIR-V: %s\n",message); });
    if (!tools.Assemble(assembly,&words) || !tools.Validate(words)) throw std::runtime_error("invalid alias probe shader");
    const auto stage = gpu.shader_stage(VK_SHADER_STAGE_COMPUTE_BIT,words.data(),words.size()*4);
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; info.layout = layout; info.stage = stage;
    VkPipeline result{}; auto& p = gpu.p;
    check(p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(p.device,{},1,&info,nullptr,&result),"alias compute pipeline");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline")(p.device,result,nullptr); }); return result;
}
void matrix(Context& p, VkPhysicalDevice physical) {
    const VkFormat formats[] = {VK_FORMAT_R4G4_UNORM_PACK8,VK_FORMAT_R8_UNORM,VK_FORMAT_R8_SRGB,VK_FORMAT_R8G8_UNORM,VK_FORMAT_R8G8_SRGB,
        VK_FORMAT_R8G8B8_UNORM,VK_FORMAT_R8G8B8_SRGB,VK_FORMAT_R8G8B8_UINT,VK_FORMAT_B8G8R8_SINT,VK_FORMAT_R8G8B8A8_UNORM,VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_B8G8R8A8_SINT,VK_FORMAT_R8G8B8A8_SINT,VK_FORMAT_A2B10G10R10_SINT_PACK32,VK_FORMAT_R32_UINT,
        VK_FORMAT_R16G16B16_SNORM,VK_FORMAT_R16G16B16_SINT,VK_FORMAT_R16G16B16_SFLOAT};
    for (auto format : formats) {
        VkFormatProperties properties{}; p.get<PFN_vkGetPhysicalDeviceFormatProperties>("vkGetPhysicalDeviceFormatProperties")(physical,format,&properties);
        VkImageFormatProperties image{};
        const auto query = p.get<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties");
        const auto sample = query(physical,format,VK_IMAGE_TYPE_2D,VK_IMAGE_TILING_LINEAR,VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,&image);
        const auto mips = image.maxMipLevels, layers = image.maxArrayLayers;
        const auto storage = query(physical,format,VK_IMAGE_TYPE_2D,VK_IMAGE_TILING_LINEAR,VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,&image);
        printf("LINEAR format=%u class=%s features=0x%x optimalFeatures=0x%x sampled=%d storage=%d sampledMips=%u sampledLayers=%u\n",
            format,vk::compatibilityClass(vk::Format(format)),properties.linearTilingFeatures,properties.optimalTilingFeatures,sample,storage,mips,layers);
    }
}
void submit_with_color_wait(Resources& gpu, VkCommandBuffer cmd) {
    auto& p = gpu.p;
    check(p.dev<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(cmd),"end implicit-init commands");
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; VkSemaphore semaphore{};
    check(p.dev<PFN_vkCreateSemaphore>("vkCreateSemaphore")(p.device,&si,nullptr,&semaphore),"implicit-init semaphore");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroySemaphore>("vkDestroySemaphore")(p.device,semaphore,nullptr); });
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence{};
    check(p.dev<PFN_vkCreateFence>("vkCreateFence")(p.device,&fi,nullptr,&fence),"implicit-init fence");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyFence>("vkDestroyFence")(p.device,fence,nullptr); });
    VkSubmitInfo submits[2] = {{VK_STRUCTURE_TYPE_SUBMIT_INFO},{VK_STRUCTURE_TYPE_SUBMIT_INFO}};
    submits[0].signalSemaphoreCount = 1; submits[0].pSignalSemaphores = &semaphore;
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    submits[1].waitSemaphoreCount = 1; submits[1].pWaitSemaphores = &semaphore; submits[1].pWaitDstStageMask = &wait_stage;
    submits[1].commandBufferCount = 1; submits[1].pCommandBuffers = &cmd;
    VkQueue queue{}; p.dev<PFN_vkGetDeviceQueue>("vkGetDeviceQueue")(p.device,gpu.family,0,&queue);
    check(p.dev<PFN_vkQueueSubmit>("vkQueueSubmit")(queue,2,submits,fence),"submit implicit init with COLOR_OUTPUT wait");
    p.pending = true;
    check(p.dev<PFN_vkWaitForFences>("vkWaitForFences")(p.device,1,&fence,VK_TRUE,3000000000ull),"implicit-init fence (3 seconds)");
    p.pending = false;
}
void verify_initial_scope() {
    if (!std::getenv("VULKAN_FIX_TEST_EXPECT_ALIAS_INIT_SRC")) return;
    const auto path = std::getenv("VULKAN_FIX_DRIVER_PATH");
    auto driver = path ? dlopen(path,RTLD_NOW | RTLD_LOCAL) : nullptr;
    if (!driver) throw std::runtime_error("scope verification requires the strict test provider");
    auto errors = reinterpret_cast<unsigned(*)()>(dlsym(driver,"vkfix_alias_scope_failures"));
    auto checks = reinterpret_cast<unsigned(*)()>(dlsym(driver,"vkfix_alias_scope_checks"));
    auto dependencies = reinterpret_cast<unsigned(*)()>(dlsym(driver,"vkfix_alias_dependency_checks"));
    const bool valid = errors && checks && !errors() && checks() >= 2 &&
        (!std::getenv("VULKAN_FIX_TEST_EXPECT_ALIAS_EXIT_DEP") || (dependencies && dependencies()));
    dlclose(driver);
    if (!valid) throw std::runtime_error("native alias initialization did not preserve the declared source scope for every backing");
}
void run(Context& p, VkPhysicalDevice physical, uint32_t family, bool separate, bool restricted, bool color, bool managed,
    bool renderer, bool bind2, bool dedicated, PassDependencies pass_dependencies) {
    const auto initial_dependency = pass_dependencies.initial;
    const bool implicit = initial_dependency != InitialDependency::Disabled;
    if (implicit && (!renderer || !color)) throw std::runtime_error("implicit init requires a public color attachment path");
    Resources gpu(p,physical,family);
    constexpr uint32_t pixels = 186;
    const auto upload = gpu.buffer(pixels*4,VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    const auto output = gpu.buffer(pixels*4,VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const auto samples = gpu.buffer(36*4,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    auto* data = static_cast<uint32_t*>(upload.mapped);
    for (uint32_t i = 0; i < pixels; ++i) data[i] = 0xff000001u + i;
    VkMappedMemoryRange flush{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; flush.memory = upload.memory; flush.size = VK_WHOLE_SIZE;
    check(p.dev<PFN_vkFlushMappedMemoryRanges>("vkFlushMappedMemoryRanges")(p.device,1,&flush),"alias upload flush");
    const VkFormat formats[] = {restricted ? VK_FORMAT_B8G8R8A8_SINT : VK_FORMAT_R8G8B8A8_SRGB,VK_FORMAT_R8G8B8A8_UNORM};
    const VkImageUsageFlags usages[] = {VK_IMAGE_USAGE_SAMPLED_BIT,color ?
        VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) : VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT)};
    VkImage images[2]{}; VkMemoryRequirements memory[2]{};
    uint32_t native_image_count = 2;
    vkfix::LinearImageAliases* aliases = nullptr;
    if (renderer) {
        if (managed || separate) throw std::runtime_error("renderer mode owns its alias resources");
        VkImageCreateInfo logical{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; logical.imageType = VK_IMAGE_TYPE_2D;
        logical.format = formats[0]; logical.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        logical.extent = {8,6,1}; logical.mipLevels = logical.arrayLayers = 3; logical.samples = VK_SAMPLE_COUNT_1_BIT;
        logical.tiling = VK_IMAGE_TILING_OPTIMAL; logical.usage = usages[0] | usages[1] | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageFormatProperties caps{};
        check(p.get<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties")(
            physical,logical.format,logical.imageType,logical.tiling,logical.usage,logical.flags,&caps),"public alias image format query");
        VkPhysicalDeviceImageFormatInfo2 format_query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
        format_query.format = logical.format; format_query.type = logical.imageType; format_query.tiling = logical.tiling;
        format_query.usage = logical.usage; format_query.flags = logical.flags;
        VkSamplerYcbcrConversionImageFormatProperties ycbcr{VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES};
        VkImageFormatProperties2 caps2{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2}; caps2.pNext = &ycbcr;
        check(p.get<PFN_vkGetPhysicalDeviceImageFormatProperties2>("vkGetPhysicalDeviceImageFormatProperties2")(physical,&format_query,&caps2),"public alias image format query2");
        const auto& other = caps2.imageFormatProperties;
        if (caps.maxExtent.width != other.maxExtent.width || caps.maxExtent.height != other.maxExtent.height || caps.maxExtent.depth != other.maxExtent.depth ||
            caps.maxMipLevels != other.maxMipLevels || caps.maxArrayLayers != other.maxArrayLayers || caps.sampleCounts != other.sampleCounts ||
            caps.maxResourceSize != other.maxResourceSize || ycbcr.combinedImageSamplerDescriptorCount != 1 || caps2.pNext != &ycbcr ||
            caps.maxExtent.width < 8 || caps.maxExtent.height < 6 || caps.maxMipLevels < 3 || caps.maxArrayLayers < 3 || !(caps.sampleCounts & VK_SAMPLE_COUNT_1_BIT))
            throw std::runtime_error("public image queries do not cover the same supported alias image shape");
        check(p.dev<PFN_vkCreateImage>("vkCreateImage")(p.device,&logical,nullptr,&images[0]),"public extended-usage image");
        const auto image = images[0]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyImage>("vkDestroyImage")(p.device,image,nullptr); });
        images[1] = image; native_image_count = 1;
        p.dev<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements")(p.device,image,&memory[0]);
        VkImageMemoryRequirementsInfo2 query{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2}; query.image = image;
        VkMemoryDedicatedRequirements dedication{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 memory2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2}; memory2.pNext = &dedication;
        p.dev<PFN_vkGetImageMemoryRequirements2>("vkGetImageMemoryRequirements2")(p.device,&query,&memory2);
        if (memory2.memoryRequirements.size != memory[0].size || memory2.memoryRequirements.alignment != memory[0].alignment ||
            memory2.memoryRequirements.memoryTypeBits != memory[0].memoryTypeBits || dedication.requiresDedicatedAllocation)
            throw std::runtime_error("public memory requirements do not describe the same alias group");
        VkMemoryDedicatedAllocateInfo dedicate{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO}; dedicate.image = image;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.pNext = dedicated ? &dedicate : nullptr;
        ai.allocationSize = memory[0].size; ai.memoryTypeIndex = gpu.memory_type(memory[0].memoryTypeBits,0);
        VkDeviceMemory allocation{};
        check(p.dev<PFN_vkAllocateMemory>("vkAllocateMemory")(p.device,&ai,nullptr,&allocation),"public alias allocation");
        gpu.allocations.push_back([=,&p] { p.dev<PFN_vkFreeMemory>("vkFreeMemory")(p.device,allocation,nullptr); });
        if (bind2) {
            VkBindImageMemoryInfo binding{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO}; binding.image = image; binding.memory = allocation;
            const uint32_t index = 0;
            VkBindImageMemoryDeviceGroupInfo group{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO};
            group.deviceIndexCount = 1; group.pDeviceIndices = &index; binding.pNext = &group;
            check(p.dev<PFN_vkBindImageMemory2>("vkBindImageMemory2")(p.device,1,&binding),"public alias bind2");
        } else check(p.dev<PFN_vkBindImageMemory>("vkBindImageMemory")(p.device,image,allocation,0),"public alias bind");
        printf("Public renderer resource: %llu bytes, %s binding, %s allocation\n",static_cast<unsigned long long>(memory[0].size),
            bind2 ? "Core1.1" : "Core1.0",dedicated ? "logical dedicated" : "ordinary");
    } else if (managed) {
        if (separate) throw std::runtime_error("the separate-memory control uses the raw resource path");
        vkfix::LinearImageAliases::Native native{
            p.get<PFN_vkGetPhysicalDeviceFormatProperties>("vkGetPhysicalDeviceFormatProperties"),
            p.get<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties"),
            p.dev<PFN_vkCreateImage>("vkCreateImage"),p.dev<PFN_vkDestroyImage>("vkDestroyImage"),
            p.dev<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements"),
            p.dev<PFN_vkGetImageSubresourceLayout>("vkGetImageSubresourceLayout"),p.dev<PFN_vkBindImageMemory>("vkBindImageMemory")};
        VkImageCreateInfo logical{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; logical.imageType = VK_IMAGE_TYPE_2D;
        logical.format = formats[0]; logical.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        logical.extent = {8,6,1}; logical.mipLevels = logical.arrayLayers = 3; logical.samples = VK_SAMPLE_COUNT_1_BIT;
        logical.tiling = VK_IMAGE_TILING_OPTIMAL; logical.usage = usages[0] | usages[1] | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        logical.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        std::unique_ptr<vkfix::LinearImageAliases> owned;
        check(vkfix::LinearImageAliases::create(p.device,physical,logical,native,nullptr,owned),"managed linear alias creation");
        aliases = owned.get(); gpu.objects.push_back([aliases] { delete aliases; }); owned.release();
        const auto allocation = gpu.allocate(aliases->requirements(),0);
        check(aliases->bind(allocation,0),"managed shared alias binding");
        images[0] = aliases->image();
        check(aliases->view_image(formats[1],usages[1],images[1]),"managed alias view selection");
        native_image_count = uint32_t(aliases->image_count());
        printf("Managed alias resource: %u native images, %llu bytes, alignment %llu, memory types 0x%x\n",
            native_image_count,static_cast<unsigned long long>(aliases->requirements().size),
            static_cast<unsigned long long>(aliases->requirements().alignment),aliases->requirements().memoryTypeBits);
    } else {
    for (unsigned i = 0; i < 2; ++i) {
        VkImageFormatProperties properties{};
        const auto usage = usages[i] | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const auto supported = p.get<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties")(
            physical,formats[i],VK_IMAGE_TYPE_2D,VK_IMAGE_TILING_LINEAR,usage,VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,&properties);
        if (supported != VK_SUCCESS || properties.maxMipLevels < 3 || properties.maxArrayLayers < 3)
            throw std::runtime_error("linear shared image route cannot represent required format/usages/mips/layers");
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; info.imageType = VK_IMAGE_TYPE_2D; info.format = formats[i];
        info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; info.extent = {8,6,1}; info.mipLevels = info.arrayLayers = 3;
        info.samples = VK_SAMPLE_COUNT_1_BIT; info.tiling = VK_IMAGE_TILING_LINEAR; info.usage = usage; info.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
        check(p.dev<PFN_vkCreateImage>("vkCreateImage")(p.device,&info,nullptr,&images[i]),"linear alias image");
        const auto image = images[i]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyImage>("vkDestroyImage")(p.device,image,nullptr); });
        p.dev<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements")(p.device,image,&memory[i]);
    }
    for (uint32_t mip = 0; mip < 3; ++mip) for (uint32_t layer = 0; layer < 3; ++layer) {
        VkImageSubresource subresource{VK_IMAGE_ASPECT_COLOR_BIT,mip,layer}; VkSubresourceLayout layouts[2]{};
        for (unsigned i = 0; i < 2; ++i) p.dev<PFN_vkGetImageSubresourceLayout>("vkGetImageSubresourceLayout")(p.device,images[i],&subresource,&layouts[i]);
        if (layouts[0].offset != layouts[1].offset || layouts[0].rowPitch != layouts[1].rowPitch || layouts[0].arrayPitch != layouts[1].arrayPitch)
            throw std::runtime_error("linear alias byte addresses differ for equal texel coordinates");
    }
    VkMemoryRequirements combined{}; combined.size = std::max(memory[0].size,memory[1].size);
    combined.memoryTypeBits = memory[0].memoryTypeBits & memory[1].memoryTypeBits; combined.alignment = std::max(memory[0].alignment,memory[1].alignment);
    const auto allocation = gpu.allocate(combined,0);
    for (unsigned i = 0; i < 2; ++i) {
        const auto backing = separate && i ? gpu.allocate(memory[i],0) : allocation;
        check(p.dev<PFN_vkBindImageMemory>("vkBindImageMemory")(p.device,images[i],backing,0),"bind linear aliases");
    }
    }
    VkImageView views[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; info.image = images[i]; info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO}; usage.usage = usages[i];
        if (renderer) info.pNext = &usage;
        info.format = formats[i]; info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,1,1,0,3};
        check(p.dev<PFN_vkCreateImageView>("vkCreateImageView")(p.device,&info,nullptr,&views[i]),"linear alias view");
        const auto view = views[i]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyImageView>("vkDestroyImageView")(p.device,view,nullptr); });
    }
    VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; sampler_info.minFilter = sampler_info.magFilter = VK_FILTER_NEAREST;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST; sampler_info.addressModeU = sampler_info.addressModeV = sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler{}; check(p.dev<PFN_vkCreateSampler>("vkCreateSampler")(p.device,&sampler_info,nullptr,&sampler),"alias sampler");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroySampler>("vkDestroySampler")(p.device,sampler,nullptr); });
    VkDescriptorSetLayoutBinding bindings[] = {{0,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
        {0,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}};
    VkDescriptorSetLayout layouts[2]{}; VkPipelineLayout pipeline_layouts[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; info.bindingCount = i ? 2 : 1; info.pBindings = bindings + i;
        check(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(p.device,&info,nullptr,&layouts[i]),"alias set layout");
        const auto layout = layouts[i]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout")(p.device,layout,nullptr); });
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pi.setLayoutCount = 1; pi.pSetLayouts = &layouts[i];
        check(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(p.device,&pi,nullptr,&pipeline_layouts[i]),"alias pipeline layout");
        const auto pipeline_layout = pipeline_layouts[i]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(p.device,pipeline_layout,nullptr); });
    }
    auto reader_code = std::string(reader);
    if (restricted) {
        auto replace = [&](const char* before, const char* after) {
            const auto at = reader_code.find(before); if (at == std::string::npos) throw std::runtime_error("missing typed alias fixture token");
            reader_code.replace(at,std::strlen(before),after);
        };
        replace("%f4 = OpTypeVector %float 4","%f4 = OpTypeVector %int 4");
        replace("%type = OpTypeImage %float 2D","%type = OpTypeImage %int 2D");
        replace("%zero = OpConstant %float 0","%zero = OpConstant %int 0");
        replace("%one = OpConstant %float 1","%one = OpConstant %int -1");
        replace("%expected = OpConstantComposite %f4 %one %zero %zero %one",
            "%expected = OpConstantComposite %f4 %zero %zero %one %one");
        replace("OpFOrdEqual","OpIEqual");
    }
    const VkPipeline pipelines[] = {color ? VK_NULL_HANDLE : pipeline(gpu,pipeline_layouts[0],writer),pipeline(gpu,pipeline_layouts[1],reader_code.c_str())};
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1},{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1},{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; pool_info.maxSets = 2; pool_info.poolSizeCount = 3; pool_info.pPoolSizes = sizes;
    VkDescriptorPool pool{}; check(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(p.device,&pool_info,nullptr,&pool),"alias pool");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool")(p.device,pool,nullptr); });
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; ai.descriptorPool = pool; ai.descriptorSetCount = 2; ai.pSetLayouts = layouts; VkDescriptorSet sets[2]{};
    check(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(p.device,&ai,sets),"alias sets");
    VkDescriptorImageInfo image_info[] = {{VK_NULL_HANDLE,views[1],VK_IMAGE_LAYOUT_GENERAL},{sampler,views[0],VK_IMAGE_LAYOUT_GENERAL}};
    if (renderer) image_info[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorBufferInfo buffer_info{samples.handle,0,VK_WHOLE_SIZE}; VkWriteDescriptorSet writes[3]{};
    for (auto& write : writes) { write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; write.descriptorCount = 1; }
    writes[0].dstSet = sets[0]; writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[0].pImageInfo = &image_info[0];
    writes[1].dstSet = sets[1]; writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[1].pImageInfo = &image_info[1];
    writes[2].dstSet = sets[1]; writes[2].dstBinding = 1; writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo = &buffer_info;
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device,color ? 2 : 3,writes + (color ? 1 : 0),0,nullptr);
    VkRenderPass pass{}; VkFramebuffer framebuffer{};
    if (color) {
        VkAttachmentDescription attachment{}; attachment.format = formats[1]; attachment.samples = VK_SAMPLE_COUNT_1_BIT;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachment.initialLayout = attachment.finalLayout = renderer ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        if (implicit) attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (implicit) attachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkAttachmentReference ref{0,renderer ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription subpass{}; subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1; subpass.pColorAttachments = &ref;
        VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO}; info.attachmentCount = info.subpassCount = 1;
        info.pAttachments = &attachment; info.pSubpasses = &subpass;
        VkSubpassDependency dependencies[] = {
            {VK_SUBPASS_EXTERNAL,0,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0},
            {0,VK_SUBPASS_EXTERNAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,0}};
        if (implicit) {
            const bool default_initial = initial_dependency == InitialDependency::Implicit;
            info.dependencyCount = 2 - unsigned(default_initial) - unsigned(pass_dependencies.implicit_final);
            info.pDependencies = dependencies + (default_initial ? 1 : 0);
        }
        check(p.dev<PFN_vkCreateRenderPass>("vkCreateRenderPass")(p.device,&info,nullptr,&pass),"linear alias render pass");
        gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyRenderPass>("vkDestroyRenderPass")(p.device,pass,nullptr); });
        VkFramebufferCreateInfo frame{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO}; frame.renderPass = pass;
        frame.attachmentCount = 1; frame.pAttachments = &views[1]; frame.width = 4; frame.height = 3; frame.layers = 3;
        check(p.dev<PFN_vkCreateFramebuffer>("vkCreateFramebuffer")(p.device,&frame,nullptr,&framebuffer),"linear alias framebuffer");
        gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyFramebuffer>("vkDestroyFramebuffer")(p.device,framebuffer,nullptr); });
    }
    const auto cmd = gpu.begin(); std::vector<VkImageMemoryBarrier> barriers;
    VkMemoryBarrier alias_dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    VkImageMemoryBarrier logical_barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; logical_barrier.image = images[0];
    logical_barrier.oldLayout = managed || renderer ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PREINITIALIZED;
    logical_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    logical_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT; logical_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    logical_barrier.srcQueueFamilyIndex = logical_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    logical_barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,3,0,3};
    if (managed) check(aliases->lower_barrier(logical_barrier,barriers,alias_dependency),"managed initial alias transitions");
    else for (unsigned i = 0; i < native_image_count; ++i) {
        auto native = logical_barrier; native.image = images[i];
        if (!renderer) native.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barriers.push_back(native);
    }
    if (implicit) {
        // Initialize/upload only the guard mips. Mip1's aliases must first
        // become GENERAL through the render pass's implicit transition.
        auto guard = logical_barrier; guard.subresourceRange.levelCount = 1;
        barriers = {guard}; guard.subresourceRange.baseMipLevel = 2; barriers.push_back(guard);
    }
    auto barrier = p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    barrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,managed ? 1 : 0,&alias_dependency,0,nullptr,uint32_t(barriers.size()),barriers.data());
    VkBufferImageCopy regions[3]{};
    const VkDeviceSize offsets[] = {0,144*4,180*4};
    for (uint32_t mip = 0; mip < 3; ++mip) {
        regions[mip].bufferOffset = offsets[mip]; regions[mip].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,mip,0,3};
        regions[mip].imageExtent = {8u >> mip,6u >> mip,1};
    }
    VkBufferImageCopy guarded[] = {regions[0],regions[2]};
    p.dev<PFN_vkCmdCopyBufferToImage>("vkCmdCopyBufferToImage")(cmd,upload.handle,images[0],renderer ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL,
        implicit ? 2 : 3,implicit ? guarded : regions);
    auto logical_layout = implicit ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    auto dependency = [&](VkImageLayout next) {
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; memory.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barriers.clear();
        if (managed) {
            auto logical = logical_barrier; logical.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            logical.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; logical.srcAccessMask = memory.srcAccessMask;
            logical.dstAccessMask = memory.dstAccessMask;
            check(aliases->lower_barrier(logical,barriers,memory),"managed alias dependency");
        } else if (renderer) {
            auto logical = logical_barrier; logical.oldLayout = logical_layout; logical.newLayout = next;
            logical.srcAccessMask = memory.srcAccessMask; logical.dstAccessMask = memory.dstAccessMask;
            if (implicit) logical.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,1,1,0,3};
            barriers.push_back(logical); logical_layout = next;
        }
        barrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&memory,0,nullptr,uint32_t(barriers.size()),barriers.data());
    };
    if (!implicit) dependency(color ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
    for (unsigned i = 0; i < 2; ++i) {
        if (!i && color) {
            VkClearValue clear{}; clear.color.float32[0] = clear.color.float32[3] = 1;
            VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO}; info.renderPass = pass; info.framebuffer = framebuffer;
            info.renderArea.extent = {4,3}; info.clearValueCount = 1; info.pClearValues = &clear;
            p.dev<PFN_vkCmdBeginRenderPass>("vkCmdBeginRenderPass")(cmd,&info,VK_SUBPASS_CONTENTS_INLINE);
            p.dev<PFN_vkCmdEndRenderPass>("vkCmdEndRenderPass")(cmd);
            if (implicit) {
                logical_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                if (pass_dependencies.implicit_final) {
                    // Join the default outgoing dependency's BOTTOM scope.
                    // This barrier supplies visibility only, not availability
                    // of the color writes which that dependency must retain.
                    VkMemoryBarrier visible{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; visible.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    barrier(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&visible,0,nullptr,0,nullptr);
                }
            }
            else dependency(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            continue;
        }
        p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipelines[i]);
        p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline_layouts[i],0,1,&sets[i],0,nullptr);
        p.dev<PFN_vkCmdDispatch>("vkCmdDispatch")(cmd,4,3,3);
        dependency(i ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (implicit) {
        barriers = {logical_barrier,logical_barrier};
        for (unsigned i = 0; i < 2; ++i) {
            auto& guard = barriers[i]; guard.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; guard.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            guard.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; guard.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            guard.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,i ? 2u : 0u,1,0,3};
        }
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,0,nullptr,2,barriers.data());
    }
    p.dev<PFN_vkCmdCopyImageToBuffer>("vkCmdCopyImageToBuffer")(cmd,images[0],renderer ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL,output.handle,3,regions);
    gpu.host_barrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT);
    if (implicit) submit_with_color_wait(gpu,cmd); else gpu.submit(cmd);
    gpu.invalidate(samples); gpu.invalidate(output);
    const auto* sampled = static_cast<const uint32_t*>(samples.mapped);
    for (unsigned i = 0; i < 36; ++i) if (sampled[i] != 1515847680u) throw std::runtime_error("alias writes were not visible to the original sampled view");
    const auto* copied = static_cast<const uint32_t*>(output.mapped);
    for (uint32_t i = 0; i < pixels; ++i) if (copied[i] != (i >= 144 && i < 180 ? 0xff0000ffu : data[i]))
        throw std::runtime_error("shared alias backing changed a guarded mip or lost the storage write");
    if (implicit) verify_initial_scope();
    printf("PASS: %s %s aliases share %s writes, sampled reads, all3 layers/mips and surrounding bytes%s\n",
        renderer ? "public VulkanFix" : "legal native1.0 LINEAR+GENERAL",
        restricted ? "B8G8R8A8_SINT(sampled-only)/RGBA8_UNORM" : "SRGB/UNORM",color ? "color attachment" : "storage",
        implicit ? "; implicit mip1 initialization and COLOR_OUTPUT semaphore wait" : "");
}
}
int main(int argc, char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0); Context p;
    try {
        const char* renderer = nullptr;
        for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i],"--renderer")) renderer = argv[++i];
        auto library = dlopen(renderer ? renderer : "libvulkan.so",RTLD_NOW | RTLD_LOCAL); if (!library) throw std::runtime_error(dlerror());
        p.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library,"vkGetInstanceProcAddr")); if (!p.gipa) throw std::runtime_error("missing Vulkan resolver");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = renderer ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0;
        VkInstanceCreateInfo instance{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; instance.pApplicationInfo = &app;
        check(p.get<PFN_vkCreateInstance>("vkCreateInstance")(&instance,nullptr,&p.instance),"alias instance");
        auto enumerate = p.get<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices"); uint32_t count = 0;
        check(enumerate(p.instance,&count,nullptr),"alias physical count"); std::vector<VkPhysicalDevice> physicals(count);
        check(enumerate(p.instance,&count,physicals.data()),"alias physical devices"); if (physicals.empty()) throw std::runtime_error("no GPU");
        const auto physical = physicals[0]; matrix(p,physical);
        auto queues = p.get<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        queues(physical,&count,nullptr); std::vector<VkQueueFamilyProperties> families(count); queues(physical,&count,families.data());
        uint32_t family = count; for (uint32_t i = 0; i < count; ++i)
            if ((families[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) == (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) { family = i; break; }
        if (family == count) throw std::runtime_error("no graphics/compute queue");
        float priority = 1; VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue.queueFamilyIndex = family; queue.queueCount = 1; queue.pQueuePriorities = &priority;
        VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; device.queueCreateInfoCount = 1; device.pQueueCreateInfos = &queue;
        check(p.get<PFN_vkCreateDevice>("vkCreateDevice")(physical,&device,nullptr,&p.device),"alias device");
        p.gdpa = p.get<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        const auto flag = [&](const char* name) { return std::any_of(argv + 1,argv + argc,[&](const char* arg) { return !std::strcmp(arg,name); }); };
        const bool separate = flag("--separate-memory-negative-control");
        const bool color = flag("--restricted-color");
        const bool restricted = color || flag("--restricted-view");
        const auto initial_dependency = flag("--implicit-default-initial") ? InitialDependency::Implicit :
            flag("--implicit-color-init") || flag("--implicit-default-final") ? InitialDependency::Explicit : InitialDependency::Disabled;
        run(p,physical,family,separate,restricted,color,flag("--managed-aliases"),renderer,flag("--bind2"),flag("--dedicated"),
            PassDependencies{initial_dependency,flag("--implicit-default-final")});
        p.dev<PFN_vkDestroyDevice>("vkDestroyDevice")(p.device,nullptr); p.device = {};
        p.get<PFN_vkDestroyInstance>("vkDestroyInstance")(p.instance,nullptr); return 0;
    } catch (const std::exception& error) {
        printf("FAIL: %s\n",error.what()); if (p.pending) std::_Exit(1);
        if (p.device) p.dev<PFN_vkDestroyDevice>("vkDestroyDevice")(p.device,nullptr);
        if (p.instance) p.get<PFN_vkDestroyInstance>("vkDestroyInstance")(p.instance,nullptr); return 1;
    }
}
