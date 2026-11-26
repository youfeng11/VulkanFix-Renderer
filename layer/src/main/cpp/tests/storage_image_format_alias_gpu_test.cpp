#include "core/native_probe_resources.h"
#include "core/linear_image_aliases.h"
#include "shader/storage_image_swizzle.h"
#include <spirv-tools/libspirv.hpp>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

using vkfix::nativeprobe::check;
namespace {
struct Context {
    VkInstance instance{}; VkDevice device{};
    PFN_vkGetInstanceProcAddr gipa{}; PFN_vkGetDeviceProcAddr gdpa{};
    bool pending = false, retain_device = false;
    template<class T> T get(const char* name) {
        auto fn = reinterpret_cast<T>(gipa(instance,name)); if (!fn) throw std::runtime_error(std::string("missing ") + name); return fn;
    }
    template<class T> T dev(const char* name) {
        auto fn = reinterpret_cast<T>(gdpa(device,name)); if (!fn) throw std::runtime_error(std::string("missing ") + name); return fn;
    }
};
using Resources = vkfix::nativeprobe::Resources<Context>;
const char* writer = R"(
OpCapability Shader
OpCapability StorageImageWriteWithoutFormat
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
%i2 = OpTypeVector %int 2
%f4 = OpTypeVector %float 4
%input = OpTypePointer Input %u3
%global = OpVariable %input Input
%type = OpTypeImage %float 2D 0 0 0 2 Unknown
%pointer = OpTypePointer UniformConstant %type
%image = OpVariable %pointer UniformConstant
%zero = OpConstant %float 0
%one = OpConstant %float 1
%red = OpConstantComposite %f4 %one %zero %zero %one
%main = OpFunction %void None %fn
%entry = OpLabel
%id = OpLoad %u3 %global
%xyz = OpBitcast %i3 %id
%at = OpVectorShuffle %i2 %xyz %xyz 0 1
%target = OpLoad %type %image
OpImageWrite %target %at %red
OpReturn
OpFunctionEnd
)";
const char* reader = R"(
OpCapability Shader
OpCapability StorageImageReadWithoutFormat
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
OpDecorate %storage DescriptorSet 0
OpDecorate %storage Binding 2
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%float = OpTypeFloat 32
%bool = OpTypeBool
%b4 = OpTypeVector %bool 4
%u3 = OpTypeVector %uint 3
%i3 = OpTypeVector %int 3
%i2 = OpTypeVector %int 2
%f4 = OpTypeVector %float 4
%input = OpTypePointer Input %u3
%global = OpVariable %input Input
%type = OpTypeImage %float 2D 0 0 0 1 Unknown
%sampled = OpTypeSampledImage %type
%pointer = OpTypePointer UniformConstant %sampled
%image = OpVariable %pointer UniformConstant
%storage_type = OpTypeImage %float 2D 0 0 0 2 Unknown
%storage_pointer = OpTypePointer UniformConstant %storage_type
%storage = OpVariable %storage_pointer UniformConstant
%words = OpTypeRuntimeArray %uint
%block = OpTypeStruct %words
%buffer = OpTypePointer Uniform %block
%word = OpTypePointer Uniform %uint
%output = OpVariable %buffer Uniform
%zero = OpConstant %float 0
%one = OpConstant %float 1
%red = OpConstantComposite %f4 %one %zero %zero %one
%u0 = OpConstant %uint 0
%i0 = OpConstant %int 0
%u8 = OpConstant %uint 8
%marker = OpConstant %uint 1515847680
%main = OpFunction %void None %fn
%entry = OpLabel
%id = OpLoad %u3 %global
%xyz = OpBitcast %i3 %id
%at = OpVectorShuffle %i2 %xyz %xyz 0 1
%sampler = OpLoad %sampled %image
%source = OpImage %type %sampler
%color = OpImageFetch %f4 %source %at Lod %i0
%components = OpFOrdEqual %b4 %color %red
%sample_good = OpAll %bool %components
%stored_image = OpLoad %storage_type %storage
%stored = OpImageRead %f4 %stored_image %at
%storage_components = OpFOrdEqual %b4 %stored %red
%storage_good = OpAll %bool %storage_components
%good = OpLogicalAnd %bool %sample_good %storage_good
%value = OpSelect %uint %good %marker %u0
%x = OpCompositeExtract %uint %id 0
%y = OpCompositeExtract %uint %id 1
%row = OpIMul %uint %y %u8
%index = OpIAdd %uint %x %row
%destination = OpAccessChain %word %output %u0 %index
OpStore %destination %value
OpReturn
OpFunctionEnd
)";
VkPipeline pipeline(Resources& gpu, VkPipelineLayout layout, const char* assembly, const std::vector<vkfix::StorageImageSwizzle>& mappings) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_0); std::vector<uint32_t> code;
    if (!tools.Assemble(assembly,&code) || !tools.Validate(code)) throw std::runtime_error("invalid RGB24 probe shader");
    if (!mappings.empty()) {
        std::string error;
        if (vkfix::swizzle_storage_images(code,mappings,error) != vkfix::StorageImageSwizzleResult::Changed)
            throw std::runtime_error("RGB24 writer transformation: " + error);
    }
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = gpu.shader_stage(VK_SHADER_STAGE_COMPUTE_BIT,code.data(),code.size()*4); info.layout = layout;
    VkPipeline result{}; auto& p = gpu.p;
    check(p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(p.device,{},1,&info,nullptr,&result),"RGB24 pipeline");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline")(p.device,result,nullptr); }); return result;
}
void run(Context& p, VkPhysicalDevice physical, uint32_t family, bool swizzle, bool public_view, bool mixed) {
    if (mixed && public_view) throw std::runtime_error("mixed mapping uses the native canonical-view probe");
    Resources gpu(p,physical,family);
    VkImageCreateInfo logical{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; logical.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    logical.imageType = VK_IMAGE_TYPE_2D; logical.format = VK_FORMAT_R8G8B8_SRGB; logical.extent = {8,6,1};
    logical.arrayLayers = logical.mipLevels = 1; logical.samples = VK_SAMPLE_COUNT_1_BIT; logical.tiling = VK_IMAGE_TILING_OPTIMAL;
    logical.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImage images[2]{};
    vkfix::LinearImageAliases* aliases = nullptr;
    if (public_view) {
        images[0] = gpu.create_image(logical); images[1] = images[0];
    } else {
        vkfix::LinearImageAliases::Native native{
            p.get<PFN_vkGetPhysicalDeviceFormatProperties>("vkGetPhysicalDeviceFormatProperties"),
            p.get<PFN_vkGetPhysicalDeviceImageFormatProperties>("vkGetPhysicalDeviceImageFormatProperties"),
            p.dev<PFN_vkCreateImage>("vkCreateImage"),p.dev<PFN_vkDestroyImage>("vkDestroyImage"),
            p.dev<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements"),p.dev<PFN_vkGetImageSubresourceLayout>("vkGetImageSubresourceLayout"),
            p.dev<PFN_vkBindImageMemory>("vkBindImageMemory")};
        std::unique_ptr<vkfix::LinearImageAliases> owned;
        check(vkfix::LinearImageAliases::create(p.device,physical,logical,native,nullptr,owned),"RGB24 alias resources");
        aliases = owned.get(); gpu.objects.push_back([aliases] { delete aliases; }); owned.release();
        const auto memory = gpu.allocate(aliases->requirements(),0); check(aliases->bind(memory,0),"RGB24 shared binding");
        check(aliases->view_image(VK_FORMAT_R8G8B8_SRGB,VK_IMAGE_USAGE_SAMPLED_BIT,images[0]),"RGB24 sampled parent");
        VkImage unsupported{};
        const auto direct = aliases->view_image(VK_FORMAT_R8G8B8_SRGB,VK_IMAGE_USAGE_STORAGE_BIT,unsupported);
        printf("RGB24 direct linear storage view result=%d\n",direct);
        check(aliases->view_image(VK_FORMAT_B8G8R8_SRGB,VK_IMAGE_USAGE_STORAGE_BIT,images[1]),"BGR24 storage parent");
    }
    VkImageView views[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; vi.image = images[i]; vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = i && !public_view ? VK_FORMAT_B8G8R8_SRGB : VK_FORMAT_R8G8B8_SRGB; vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO}; usage.usage = i ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
        if (public_view) vi.pNext = &usage;
        check(p.dev<PFN_vkCreateImageView>("vkCreateImageView")(p.device,&vi,nullptr,&views[i]),i ? "RGB24 requested storage view" : "RGB24 sampled view");
        const auto view = views[i]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyImageView>("vkDestroyImageView")(p.device,view,nullptr); });
    }
    const auto output = gpu.buffer(48*4,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; sci.minFilter = sci.magFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST; sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler{}; check(p.dev<PFN_vkCreateSampler>("vkCreateSampler")(p.device,&sci,nullptr,&sampler),"RGB24 sampler");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroySampler>("vkDestroySampler")(p.device,sampler,nullptr); });
    VkDescriptorSetLayoutBinding bindings[] = {{0,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
        {0,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
        {2,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}};
    if (mixed) bindings[0].descriptorCount = 2;
    VkDescriptorSetLayout layouts[2]{}; VkPipelineLayout pl[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; ci.bindingCount = i ? 3 : 1; ci.pBindings = bindings + i;
        check(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(p.device,&ci,nullptr,&layouts[i]),"RGB24 set layout");
        const auto layout = layouts[i]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout")(p.device,layout,nullptr); });
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pi.setLayoutCount = 1; pi.pSetLayouts = &layouts[i];
        VkPushConstantRange select{VK_SHADER_STAGE_COMPUTE_BIT,0,4};
        if (mixed && !i) { pi.pushConstantRangeCount = 1; pi.pPushConstantRanges = &select; }
        check(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(p.device,&pi,nullptr,&pl[i]),"RGB24 pipeline layout");
        const auto pipeline_layout = pl[i]; gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(p.device,pipeline_layout,nullptr); });
    }
    auto write_code = std::string(writer);
    if (mixed) {
        auto replace = [&](const char* from, const char* to) {
            const auto at = write_code.find(from); if (at == std::string::npos) throw std::runtime_error("missing mixed shader fixture token");
            write_code.replace(at,std::strlen(from),to);
        };
        replace("OpCapability Shader\n","OpCapability Shader\nOpCapability StorageImageArrayDynamicIndexing\n");
        replace("OpDecorate %image Binding 0","OpDecorate %image Binding 0\nOpDecorate %pc_block Block\nOpMemberDecorate %pc_block 0 Offset 0");
        replace("%pointer = OpTypePointer UniformConstant %type\n%image = OpVariable %pointer UniformConstant",
            "%u0 = OpConstant %uint 0\n%two = OpConstant %uint 2\n%array = OpTypeArray %type %two\n"
            "%pointer = OpTypePointer UniformConstant %array\n%element = OpTypePointer UniformConstant %type\n%image = OpVariable %pointer UniformConstant\n"
            "%bool = OpTypeBool\n%b4 = OpTypeVector %bool 4\n%pc_block = OpTypeStruct %uint\n%pc_ptr = OpTypePointer PushConstant %pc_block\n"
            "%index_ptr = OpTypePointer PushConstant %uint\n%indices = OpVariable %pc_ptr PushConstant");
        replace("%red = OpConstantComposite %f4 %one %zero %zero %one",
            "%red = OpConstantComposite %f4 %one %zero %zero %one\n%blue = OpConstantComposite %f4 %zero %zero %one %one");
        replace("%entry = OpLabel","%entry = OpLabel\n%index_address = OpAccessChain %index_ptr %indices %u0\n%index = OpLoad %uint %index_address\n"
            "%rgb = OpINotEqual %bool %index %u0\n%rgb4 = OpCompositeConstruct %b4 %rgb %rgb %rgb %rgb\n%logical_color = OpSelect %f4 %rgb4 %red %blue");
        replace("%target = OpLoad %type %image","%image_address = OpAccessChain %element %image %index\n%target = OpLoad %type %image_address");
        replace("OpImageWrite %target %at %red","OpImageWrite %target %at %logical_color");
    }
    std::vector<vkfix::StorageImageSwizzle> write_mapping, read_mapping;
    if (swizzle) {
        write_mapping.push_back({0,0,mixed ? std::vector<bool>{false,true} : std::vector<bool>{true}});
        read_mapping.push_back({0,2,{true}});
    }
    const VkPipeline pipelines[] = {pipeline(gpu,pl[0],write_code.c_str(),write_mapping),pipeline(gpu,pl[1],reader,read_mapping)};
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,mixed ? 3u : 2u},{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1},{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; pci.maxSets = 2; pci.poolSizeCount = 3; pci.pPoolSizes = sizes;
    VkDescriptorPool pool{}; check(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(p.device,&pci,nullptr,&pool),"RGB24 pool");
    gpu.objects.push_back([=,&p] { p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool")(p.device,pool,nullptr); });
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; ai.descriptorPool = pool; ai.descriptorSetCount = 2; ai.pSetLayouts = layouts;
    VkDescriptorSet sets[2]{}; check(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(p.device,&ai,sets),"RGB24 sets");
    VkDescriptorImageInfo ii[] = {{VK_NULL_HANDLE,views[1],VK_IMAGE_LAYOUT_GENERAL},{sampler,views[0],VK_IMAGE_LAYOUT_GENERAL}};
    VkDescriptorBufferInfo bi{output.handle,0,VK_WHOLE_SIZE}; VkWriteDescriptorSet writes[4]{};
    for (auto& w : writes) { w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w.descriptorCount = 1; }
    writes[0].dstSet = sets[0]; writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[0].pImageInfo = &ii[0];
    VkDescriptorImageInfo mixed_images[] = {ii[0],ii[0]};
    if (mixed) { writes[0].descriptorCount = 2; writes[0].pImageInfo = mixed_images; }
    writes[1].dstSet = sets[1]; writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[1].pImageInfo = &ii[1];
    writes[2].dstSet = sets[1]; writes[2].dstBinding = 1; writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo = &bi;
    writes[3].dstSet = sets[1]; writes[3].dstBinding = 2; writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[3].pImageInfo = &ii[0];
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device,4,writes,0,nullptr);
    for (uint32_t iteration = 0; iteration < (mixed ? 2u : 1u); ++iteration) {
    std::memset(output.mapped,0xa5,48*4);
    VkMappedMemoryRange flush{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; flush.memory = output.memory; flush.size = VK_WHOLE_SIZE;
    check(p.dev<PFN_vkFlushMappedMemoryRanges>("vkFlushMappedMemoryRanges")(p.device,1,&flush),"RGB24 marker reset");
    const auto cmd = gpu.begin(); VkImageMemoryBarrier init{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; init.image = images[0];
    init.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; init.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    init.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT; init.srcQueueFamilyIndex = init.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    init.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    std::vector<VkImageMemoryBarrier> transitions; VkMemoryBarrier global{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    if (aliases) check(aliases->lower_barrier(init,transitions,global),"RGB24 initialization"); else transitions.push_back(init);
    auto barrier = p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    barrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,0,nullptr,uint32_t(transitions.size()),transitions.data());
    for (unsigned i = 0; i < 2; ++i) {
        p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipelines[i]);
        p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl[i],0,1,&sets[i],0,nullptr);
        if (mixed && !i) p.dev<PFN_vkCmdPushConstants>("vkCmdPushConstants")(cmd,pl[0],VK_SHADER_STAGE_COMPUTE_BIT,0,4,&iteration);
        p.dev<PFN_vkCmdDispatch>("vkCmdDispatch")(cmd,8,6,1);
        VkMemoryBarrier available{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; available.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; available.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&available,0,nullptr,0,nullptr);
    }
    gpu.host_barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT); gpu.submit(cmd); gpu.invalidate(output);
    const auto* values = static_cast<const uint32_t*>(output.mapped);
    for (unsigned i = 0; i < 48; ++i) if (values[i] != 1515847680u) throw std::runtime_error("RGB24 storage channel order did not match sampled RGB interpretation");
    }
    printf("PASS: RGB24 sampled bytes and BGR24 storage reads/writes agree through shader RB mapping (%s%s)\n",
        swizzle ? "rewritten" : "unmodified",mixed ? "; dynamic array slots false/true" : "");
}
}
int main(int argc, char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0); Context p;
    try {
        const char* renderer = nullptr; bool rewrite = true, mixed = false;
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i],"--renderer") && i + 1 < argc) renderer = argv[++i];
            else if (!std::strcmp(argv[i],"--no-rewrite")) rewrite = false;
            else if (!std::strcmp(argv[i],"--mixed-array")) mixed = true;
        }
        auto library = dlopen(renderer ? renderer : "libvulkan.so",RTLD_NOW | RTLD_LOCAL); if (!library) throw std::runtime_error(dlerror());
        p.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library,"vkGetInstanceProcAddr"));
        if (!p.gipa) throw std::runtime_error("missing Vulkan resolver");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = renderer ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        check(p.get<PFN_vkCreateInstance>("vkCreateInstance")(&ici,nullptr,&p.instance),"RGB24 instance");
        uint32_t count = 1; VkPhysicalDevice physical{};
        check(p.get<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices")(p.instance,&count,&physical),"RGB24 physical");
        VkPhysicalDeviceFeatures available{}; p.get<PFN_vkGetPhysicalDeviceFeatures>("vkGetPhysicalDeviceFeatures")(physical,&available);
        printf("Storage without format: write=%u read=%u dynamicImageArray=%u\n",available.shaderStorageImageWriteWithoutFormat,
            available.shaderStorageImageReadWithoutFormat,available.shaderStorageImageArrayDynamicIndexing);
        if (!available.shaderStorageImageWriteWithoutFormat || !available.shaderStorageImageReadWithoutFormat)
            throw std::runtime_error("native read/write-without-format features are unavailable");
        if (mixed && !available.shaderStorageImageArrayDynamicIndexing) throw std::runtime_error("native dynamic storage image arrays are unavailable");
        auto queues = p.get<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        queues(physical,&count,nullptr); std::vector<VkQueueFamilyProperties> families(count); queues(physical,&count,families.data());
        uint32_t family = count; for (uint32_t i = 0; i < count; ++i) if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }
        if (family == count) throw std::runtime_error("no compute queue");
        const float priority = 1; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueFamilyIndex = family; qi.queueCount = 1; qi.pQueuePriorities = &priority;
        VkPhysicalDeviceFeatures enabled{}; enabled.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        enabled.shaderStorageImageReadWithoutFormat = VK_TRUE;
        enabled.shaderStorageImageArrayDynamicIndexing = mixed;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qi; dci.pEnabledFeatures = &enabled;
        check(p.get<PFN_vkCreateDevice>("vkCreateDevice")(physical,&dci,nullptr,&p.device),"RGB24 device"); p.gdpa = p.get<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        run(p,physical,family,rewrite,renderer != nullptr,mixed);
        p.dev<PFN_vkDestroyDevice>("vkDestroyDevice")(p.device,nullptr); p.device = {};
        p.get<PFN_vkDestroyInstance>("vkDestroyInstance")(p.instance,nullptr); return 0;
    } catch (const std::exception& error) {
        printf("FAIL: %s\n",error.what()); if (p.pending) std::_Exit(1);
        if (p.device) p.dev<PFN_vkDestroyDevice>("vkDestroyDevice")(p.device,nullptr);
        if (p.instance) p.get<PFN_vkDestroyInstance>("vkDestroyInstance")(p.instance,nullptr); return 1;
    }
}
