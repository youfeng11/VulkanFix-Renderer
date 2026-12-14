// Included inside the POST implementation's private namespace.
// Resource lifetime is scoped to a disposable probe process and bounded fence.
#include "driver_post_shaders.h"
#include "variable_pointers_shader.h"
#include "variable_pointers_storage_shader.h"
#include "storage_arrays_shader.h"
#include "storage_arrays_static_shader.h"
#include "subgroup_basic_shader.h"
#include "relaxed_layout_shader.h"
using GpuProbe = vkfix::nativeprobe::Resources<Probe>;

void image_type_copy_smoke(Probe& p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p,physical,family);
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D; info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.extent = {8,6,1}; info.arrayLayers = 5; info.mipLevels = 2; info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL; info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const auto source = gpu.create_image(info);
    info.imageType = VK_IMAGE_TYPE_3D; info.extent = {9,8,8}; info.arrayLayers = 1; info.mipLevels = 1;
    const auto volume = gpu.create_image(info);
    info.imageType = VK_IMAGE_TYPE_2D; info.extent = {8,6,1}; info.arrayLayers = 6; info.mipLevels = 2;
    const auto target = gpu.create_image(info);
    constexpr uint32_t copied_words = 4 * 3 * 3, volume_words = 9 * 8 * 8, target_words = 4 * 3 * 6;
    const auto upload = gpu.buffer(copied_words * 4,VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    const auto output = gpu.buffer((volume_words + target_words) * 4,VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto pattern = [](uint32_t index) { return 0x31415926u ^ (index * 0x01020304u); };
    for (uint32_t i = 0; i < copied_words; ++i) static_cast<uint32_t*>(upload.mapped)[i] = pattern(i);
    VkMappedMemoryRange flush{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; flush.memory = upload.memory; flush.size = VK_WHOLE_SIZE;
    require(p.dev<PFN_vkFlushMappedMemoryRanges>("vkFlushMappedMemoryRanges")(p.device,1,&flush),"flush array/volume source");
    const auto cb = gpu.begin();
    auto barrier = p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    auto transition = [&](VkImage image, uint32_t mips, uint32_t layers, VkImageLayout from, VkImageLayout to, VkAccessFlags access) {
        VkImageMemoryBarrier memory{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        memory.srcAccessMask = from == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_TRANSFER_WRITE_BIT;
        memory.dstAccessMask = access; memory.oldLayout = from; memory.newLayout = to;
        memory.srcQueueFamilyIndex = memory.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        memory.image = image; memory.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,mips,0,layers};
        barrier(cb,from == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,0,nullptr,1,&memory);
    };
    constexpr auto dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, src = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    transition(source,2,5,VK_IMAGE_LAYOUT_UNDEFINED,dst,VK_ACCESS_TRANSFER_WRITE_BIT);
    transition(volume,1,1,VK_IMAGE_LAYOUT_UNDEFINED,dst,VK_ACCESS_TRANSFER_WRITE_BIT);
    transition(target,2,6,VK_IMAGE_LAYOUT_UNDEFINED,dst,VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearColorValue zero{};
    VkImageSubresourceRange volume_range{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}, target_range{VK_IMAGE_ASPECT_COLOR_BIT,0,2,0,6};
    auto clear = p.dev<PFN_vkCmdClearColorImage>("vkCmdClearColorImage");
    clear(cb,volume,dst,&zero,1,&volume_range); clear(cb,target,dst,&zero,1,&target_range);
    VkBufferImageCopy input{}; input.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,1,1,3}; input.imageExtent = {4,3,1};
    p.dev<PFN_vkCmdCopyBufferToImage>("vkCmdCopyBufferToImage")(cb,upload.handle,source,dst,1,&input);
    transition(source,2,5,dst,src,VK_ACCESS_TRANSFER_READ_BIT);
    transition(volume,1,1,dst,dst,VK_ACCESS_TRANSFER_WRITE_BIT);
    transition(target,2,6,dst,dst,VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy into{}; into.srcSubresource = input.imageSubresource;
    into.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,0,0,1}; into.dstOffset = {2,3,2}; into.extent = {4,3,3};
    auto copy = p.dev<PFN_vkCmdCopyImage>("vkCmdCopyImage");
    copy(cb,source,src,volume,dst,1,&into);
    transition(volume,1,1,dst,src,VK_ACCESS_TRANSFER_READ_BIT);
    VkImageCopy back{}; back.srcSubresource = into.dstSubresource; back.srcOffset = into.dstOffset;
    back.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,1,2,3}; back.extent = into.extent;
    copy(cb,volume,src,target,dst,1,&back);
    transition(target,2,6,dst,src,VK_ACCESS_TRANSFER_READ_BIT);
    auto read = p.dev<PFN_vkCmdCopyImageToBuffer>("vkCmdCopyImageToBuffer");
    VkBufferImageCopy read_volume{}; read_volume.imageSubresource = into.dstSubresource; read_volume.imageExtent = {9,8,8};
    read(cb,volume,src,output.handle,1,&read_volume);
    VkBufferImageCopy read_array{}; read_array.bufferOffset = volume_words * 4;
    read_array.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,1,0,6}; read_array.imageExtent = {4,3,1};
    read(cb,target,src,output.handle,1,&read_array);
    gpu.host_barrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT); gpu.submit(cb); gpu.invalidate(output);
    const auto* words = static_cast<const uint32_t*>(output.mapped);
    for (uint32_t z = 0; z < 8; ++z) for (uint32_t y = 0; y < 8; ++y) for (uint32_t x = 0; x < 9; ++x) {
        const bool inside = z >= 2 && z < 5 && y >= 3 && y < 6 && x >= 2 && x < 6;
        const auto expected = inside ? pattern(((z - 2) * 3 + y - 3) * 4 + x - 2) : 0;
        if (words[(z * 8 + y) * 9 + x] != expected) throw ProbeMismatch("array-to-volume copy lost a slice or changed a surrounding texel");
    }
    for (uint32_t layer = 0; layer < 6; ++layer) for (uint32_t pixel = 0; pixel < 12; ++pixel) {
        const auto expected = layer >= 2 && layer < 5 ? pattern((layer - 2) * 12 + pixel) : 0;
        if (words[volume_words + layer * 12 + pixel] != expected) throw ProbeMismatch("volume-to-array copy changed mip/layer mapping or an untouched layer");
    }
    row("core11.imageTypeCopy","PASS","array/3D round trip matched all texels, nonzero mip/layer/xyz offsets and untouched surrounding regions","functional");
}

void relaxed_layout_smoke(Probe& p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p, physical, family);
    auto input = gpu.buffer(32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    auto output = gpu.buffer(32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    const uint32_t initial[]{0x11223344, 7, 19, 31, 0x55667788, 0xabcdef01, 0xabcdef02, 0xabcdef03};
    std::memcpy(input.mapped, initial, sizeof initial);
    VkMappedMemoryRange flush{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; flush.memory = input.memory; flush.size = VK_WHOLE_SIZE;
    require(p.dev<PFN_vkFlushMappedMemoryRanges>("vkFlushMappedMemoryRanges")(p.device, 1, &flush), "flush relaxed-layout input");
    VkDescriptorSetLayoutBinding bindings[2]{{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
                                            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo set_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_ci.bindingCount = 2; set_ci.pBindings = bindings;
    VkDescriptorSetLayout set_layout{};
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(p.device, &set_ci, nullptr, &set_layout), "create relaxed-layout descriptors");
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set_layout, nullptr); });
    VkPipelineLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; layout_ci.setLayoutCount = 1; layout_ci.pSetLayouts = &set_layout;
    VkPipelineLayout layout{};
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(p.device, &layout_ci, nullptr, &layout), "create relaxed-layout pipeline layout");
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, layout, nullptr); });
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_relaxed_layout_comp; shader_ci.pCode = post_relaxed_layout_comp;
    VkShaderModule shader{};
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(p.device, &shader_ci, nullptr, &shader), "create relaxed-layout shader");
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; pipeline_ci.layout = layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pipeline_ci.stage.module = shader; pipeline_ci.stage.pName = "main";
    VkPipeline pipeline{};
    require(p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(p.device, {}, 1, &pipeline_ci, nullptr, &pipeline), "create relaxed-layout pipeline");
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; pool_ci.maxSets = 1; pool_ci.poolSizeCount = 1; pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool pool{};
    require(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(p.device, &pool_ci, nullptr, &pool), "create relaxed-layout pool");
    auto destroy_pool = p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    gpu.objects.push_back([=, &p] { destroy_pool(p.device, pool, nullptr); });
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; allocate.descriptorPool = pool; allocate.descriptorSetCount = 1; allocate.pSetLayouts = &set_layout;
    VkDescriptorSet set{};
    require(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(p.device, &allocate, &set), "allocate relaxed-layout set");
    VkDescriptorBufferInfo buffers[]{{input.handle, 0, 32}, {output.handle, 0, 32}};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; writes[i].dstSet = set; writes[i].dstBinding = i;
        writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &buffers[i];
    }
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device, 2, writes, 0, nullptr);
    auto cb = gpu.begin();
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    p.dev<PFN_vkCmdDispatch>("vkCmdDispatch")(cb, 1, 1, 1);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT); gpu.submit(cb);
    gpu.invalidate(input); gpu.invalidate(output);
    const uint32_t expected[]{0xa5a5a5a5, 8, 20, 32, 31, 0xa5a5a5a5, 0xa5a5a5a5, 0xa5a5a5a5};
    if (std::memcmp(input.mapped, initial, sizeof initial) || std::memcmp(output.mapped, expected, sizeof expected))
        throw ProbeMismatch("relaxed vector offset/dynamic component/atomic readback mismatch or neighboring word overwritten");
    row("core11.relaxedBlockLayout", "PASS", "vec3 at offset 4: vector loads, dynamic component stores/atomics and all guard words matched", "functional");
}

void subgroup_basic_smoke(Probe& p,VkPhysicalDevice physical,uint32_t family) {
    VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&subgroup};
    p.get<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2")(physical,&properties);
    if (!(subgroup.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT) ||
        !(subgroup.supportedOperations&VK_SUBGROUP_FEATURE_BASIC_BIT) || !subgroup.subgroupSize)
        throw ProbeMismatch("mandatory compute subgroup BASIC properties unavailable");
    const auto error=vkfix::nativeprobe::subgroup_basic(p,physical,family,
        post_subgroup_basic_comp,sizeof post_subgroup_basic_comp/sizeof(uint32_t),subgroup,false);
    if (!error.empty()) throw ProbeMismatch(error);
    row("core11.subgroupBasic","PASS",
        "two 3D workgroups matched subgroup properties, unique IDs, lowest-active-lane election, scoped barriers and atomics",
        "functional");
}

void storage_buffer_array_smoke(Probe& p,VkPhysicalDevice physical,uint32_t family,bool static_indexing=false) {
    const auto result=vkfix::nativeprobe::storage_buffer_array(p,physical,family,
        static_indexing?post_storage_arrays_static_comp:post_storage_arrays_comp,
        static_indexing?sizeof post_storage_arrays_static_comp/sizeof(uint32_t):sizeof post_storage_arrays_comp/sizeof(uint32_t),true);
    if (!result.error.empty()) throw ProbeMismatch(result.error);
    row(static_indexing?"core11.storageBufferArraysStatic":"core11.storageBufferArrays","PASS",
        static_indexing?"array length specialized from 2 to 3 without dynamic-indexing capability; third-buffer restore matched":
            "array length specialized from 2 to 3; shared UBO, SSBO copies, atomics and third-buffer restore matched",
        "functional");
}

void synchronization_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p, physical, family);
    auto source = gpu.buffer(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    auto target = gpu.buffer(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto cb = gpu.begin();
    p.dev<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(cb, source.handle, 0, 256, 0x24681357);
    auto barrier = p.dev<PFN_vkCmdPipelineBarrier2KHR>("vkCmdPipelineBarrier2KHR");
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    memory.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT; memory.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &memory;
    barrier(cb, &dep);
    VkBufferCopy copy{0, 0, 256};
    p.dev<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer")(cb, source.handle, target.handle, 1, &copy);
    memory.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT; memory.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    barrier(cb, &dep);
    gpu.submit(cb, true);
    gpu.invalidate(target);
    for (unsigned i = 0; i < 64; ++i)
        if (static_cast<uint32_t *>(target.mapped)[i] != 0x24681357)
            throw ProbeMismatch("synchronization2 transfer readback mismatch");
    row("synchronization2.transfer", "PASS", "fill/barrier2/copy/barrier2/submit2: 64 words matched", "functional");
}

void query_reset_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family, bool core, bool timestamps) {
    if (!timestamps) {
        row("hostQueryReset.reset", "SKIP", "selected queue has no timestamp support", "functional");
        return;
    }
    GpuProbe gpu(p,physical,family);
    const auto error = vkfix::nativeprobe::probe_host_query_reset(
        p, gpu, core ? "vkResetQueryPool" : "vkResetQueryPoolEXT", [] {});
    if (!error.empty()) throw ProbeMismatch(error);
    row("hostQueryReset.reset", "PASS", "two partial resets and rewrites preserved neighboring timestamp queries", "functional");
}

void dynamic_rendering_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p, physical, family);
    auto image = gpu.image();
    auto output = gpu.buffer(16 * 16 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto cb = gpu.begin();
    auto barrier = p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = image.handle; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ib.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
            0, nullptr, 0, nullptr, 1, &ib);
    VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    attachment.imageView = image.view; attachment.imageLayout = ib.newLayout;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.clearValue.color = {{1.f, 0.f, 1.f, 1.f}};
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea.extent = {16,16}; rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1; rendering.pColorAttachments = &attachment;
    p.dev<PFN_vkCmdBeginRenderingKHR>("vkCmdBeginRenderingKHR")(cb, &rendering);
    p.dev<PFN_vkCmdEndRenderingKHR>("vkCmdEndRenderingKHR")(cb);
    ib.oldLayout = ib.newLayout; ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    ib.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; ib.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
            0, nullptr, 0, nullptr, 1, &ib);
    VkBufferImageCopy copy{}; copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; copy.imageExtent = {16,16,1};
    p.dev<PFN_vkCmdCopyImageToBuffer>("vkCmdCopyImageToBuffer")(cb, image.handle, ib.newLayout, output.handle, 1, &copy);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    const auto pixels = static_cast<unsigned char *>(output.mapped);
    for (unsigned i = 0; i < 256; ++i)
        if (pixels[i*4] != 255 || pixels[i*4+1] != 0 || pixels[i*4+2] != 255 || pixels[i*4+3] != 255)
            throw ProbeMismatch("dynamic rendering clear/readback mismatch");
    row("dynamicRendering.clear", "PASS", "16x16 dynamic rendering clear/store and 256 RGBA pixel readbacks matched", "functional");
}

void negative_viewport_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family,
                             bool dynamic, bool indirect, bool indexed, bool positive,
                             bool mixed, bool constant_viewport, const char *row_name,
                             unsigned final_stage = 0, int domain_origin = -1, bool counted = false) {
    GpuProbe gpu(p, physical, family);
    VkAttachmentDescription attachment{};
    attachment.format = VK_FORMAT_R8G8B8A8_UNORM;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;
    VkRenderPassCreateInfo render_pass_ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    render_pass_ci.attachmentCount = 1;
    render_pass_ci.pAttachments = &attachment;
    render_pass_ci.subpassCount = 1;
    render_pass_ci.pSubpasses = &subpass;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    auto destroy_render_pass = p.dev<PFN_vkDestroyRenderPass>("vkDestroyRenderPass");
    require(p.dev<PFN_vkCreateRenderPass>("vkCreateRenderPass")(
                p.device, &render_pass_ci, nullptr, &render_pass), "create negative-viewport render pass");

    VkPushConstantRange push_range{VK_SHADER_STAGE_VERTEX_BIT, 0, 4};
    VkPipelineLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_ci.pushConstantRangeCount = 1;
    layout_ci.pPushConstantRanges = &push_range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    VkResult result = p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
        p.device, &layout_ci, nullptr, &layout);
    if (result != VK_SUCCESS) {
        destroy_render_pass(p.device, render_pass, nullptr);
        throw ProbeMismatch("could not create negative-viewport pipeline layout");
    }

    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    VkShaderModule vertex = VK_NULL_HANDLE;
    VkShaderModule fragment = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_draw_vert;
    shader_ci.pCode = post_draw_vert;
    if (final_stage == 1) {
        shader_ci.codeSize = sizeof post_viewport_stage_vert;
        shader_ci.pCode = post_viewport_stage_vert;
    }
    result = p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
        p.device, &shader_ci, nullptr, &vertex);
    if (result == VK_SUCCESS) {
        shader_ci.codeSize = sizeof post_draw_frag;
        shader_ci.pCode = post_draw_frag;
        result = p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
            p.device, &shader_ci, nullptr, &fragment);
    }
    if (result != VK_SUCCESS) {
        if (vertex) destroy_shader(p.device, vertex, nullptr);
        destroy_layout(p.device, layout, nullptr);
        destroy_render_pass(p.device, render_pass, nullptr);
        throw ProbeMismatch("could not create negative-viewport shader modules");
    }

    VkPipelineShaderStageCreateInfo stages[4]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    stages[1].pName = "main";
    uint32_t stage_count = 2;
    auto add_stage = [&](VkShaderStageFlagBits stage, const uint32_t* words, size_t size) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = size; ci.pCode = words;
        VkShaderModule module{};
        require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
            p.device, &ci, nullptr, &module), "create final viewport stage");
        gpu.objects.push_back([=, &p] { destroy_shader(p.device, module, nullptr); });
        auto& out = stages[stage_count++];
        out = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        out.stage = stage; out.module = module; out.pName = "main";
    };
    if (final_stage == 2) add_stage(VK_SHADER_STAGE_GEOMETRY_BIT,
        post_viewport_stage_geom, sizeof post_viewport_stage_geom);
    if (constant_viewport) add_stage(VK_SHADER_STAGE_GEOMETRY_BIT,
        post_viewport_index_geom, sizeof post_viewport_index_geom);
    if (final_stage == 3) {
        add_stage(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            post_viewport_stage_tesc, sizeof post_viewport_stage_tesc);
        add_stage(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            post_viewport_stage_tese, sizeof post_viewport_stage_tese);
    }
    VkVertexInputBindingDescription vertex_binding{0, 4, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vertex_attribute{0, 0, VK_FORMAT_R32_SFLOAT, 0};
    VkPipelineVertexInputStateCreateInfo vertex_input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &vertex_binding;
    vertex_input.vertexAttributeDescriptionCount = 1;
    vertex_input.pVertexAttributeDescriptions = &vertex_attribute;
    VkPipelineInputAssemblyStateCreateInfo input_assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    if (final_stage == 3) input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    VkPipelineTessellationStateCreateInfo tessellation{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    VkPipelineTessellationDomainOriginStateCreateInfo origin{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO};
    if (domain_origin >= 0) {
        origin.domainOrigin = static_cast<VkTessellationDomainOrigin>(domain_origin);
        tessellation.pNext = &origin;
    }
    tessellation.patchControlPoints = 3;
    VkViewport viewports[2] = {
        {0, positive ? 0.0f : 16.0f, 16, positive ? 16.0f : -16.0f, 0, 1},
        {0, positive ? 16.0f : 0.0f, 16, positive ? -16.0f : 16.0f, 0, 1}};
    VkRect2D scissors[2] = {{{0, 0}, {16, 16}}, {{0, 0}, {16, 16}}};
    const uint32_t viewport_count = mixed ? 2u : 1u;
    VkPipelineViewportStateCreateInfo viewport_state{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport_state.viewportCount = counted ? 0 : viewport_count;
    viewport_state.pViewports = dynamic ? nullptr : viewports;
    viewport_state.scissorCount = viewport_count;
    viewport_state.pScissors = scissors;
    VkDynamicState dynamic_viewport = counted ? VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT_EXT : VK_DYNAMIC_STATE_VIEWPORT;
    VkPipelineDynamicStateCreateInfo dynamic_state{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic_state.dynamicStateCount = 1;
    dynamic_state.pDynamicStates = &dynamic_viewport;
    VkPipelineRasterizationStateCreateInfo rasterization{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.lineWidth = 1.0f;
    if (domain_origin >= 0) {
        rasterization.cullMode = VK_CULL_MODE_BACK_BIT;
        rasterization.frontFace = domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT ?
            VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    }
    VkPipelineMultisampleStateCreateInfo multisample{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState blend_attachment{};
    blend_attachment.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &blend_attachment;
    VkGraphicsPipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline_ci.stageCount = stage_count;
    pipeline_ci.pTessellationState = final_stage == 3 ? &tessellation : nullptr;
    pipeline_ci.pStages = stages;
    pipeline_ci.pVertexInputState = &vertex_input;
    pipeline_ci.pInputAssemblyState = &input_assembly;
    pipeline_ci.pViewportState = &viewport_state;
    pipeline_ci.pRasterizationState = &rasterization;
    pipeline_ci.pMultisampleState = &multisample;
    pipeline_ci.pColorBlendState = &blend;
    pipeline_ci.layout = layout;
    pipeline_ci.renderPass = render_pass;
    pipeline_ci.pDynamicState = dynamic ? &dynamic_state : nullptr;
    VkPipeline pipeline = VK_NULL_HANDLE;
    result = p.dev<PFN_vkCreateGraphicsPipelines>("vkCreateGraphicsPipelines")(
        p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline);
    if (result != VK_SUCCESS) {
        if (pipeline) p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline")(p.device, pipeline, nullptr);
        destroy_shader(p.device, fragment, nullptr);
        destroy_shader(p.device, vertex, nullptr);
        destroy_layout(p.device, layout, nullptr);
        destroy_render_pass(p.device, render_pass, nullptr);
        throw ProbeMismatch(domain_origin >= 0 ? "tessellation domain origin was rejected" :
            "negative viewport height was rejected (maintenance1 is not usable)");
    }

    auto image = gpu.image();
    VkFramebufferCreateInfo framebuffer_ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    framebuffer_ci.renderPass = render_pass;
    framebuffer_ci.attachmentCount = 1;
    framebuffer_ci.pAttachments = &image.view;
    framebuffer_ci.width = framebuffer_ci.height = 16;
    framebuffer_ci.layers = 1;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    auto destroy_framebuffer = p.dev<PFN_vkDestroyFramebuffer>("vkDestroyFramebuffer");
    require(p.dev<PFN_vkCreateFramebuffer>("vkCreateFramebuffer")(
                p.device, &framebuffer_ci, nullptr, &framebuffer), "create negative-viewport framebuffer");
    const float vertex_values[3]{};
    const auto vertex_input_buffer = gpu.buffer(sizeof vertex_values, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    std::memcpy(vertex_input_buffer.mapped, vertex_values, sizeof vertex_values);
    VkMappedMemoryRange uploads[3]{};
    uint32_t upload_count = 0;
    const auto written = [&](const auto& buffer) {
        uploads[upload_count++] = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, buffer.memory, 0, VK_WHOLE_SIZE};
    };
    written(vertex_input_buffer);
    GpuProbe::Buffer index_buffer{};
    if (indexed) {
        const uint16_t indices[]{0, 1, 2};
        index_buffer = gpu.buffer(sizeof indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        std::memcpy(index_buffer.mapped, indices, sizeof indices);
        written(index_buffer);
    }
    GpuProbe::Buffer indirect_buffer{};
    if (indirect) {
        const auto upload_command = [&](const auto& command) {
            indirect_buffer = gpu.buffer(sizeof command, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
            std::memcpy(indirect_buffer.mapped, &command, sizeof command);
            written(indirect_buffer);
        };
        if (indexed) upload_command(VkDrawIndexedIndirectCommand{3, 1, 0, 0, 0});
        else upload_command(VkDrawIndirectCommand{3, 1, 0, 0});
    }
    require(p.dev<PFN_vkFlushMappedMemoryRanges>("vkFlushMappedMemoryRanges")(p.device, upload_count, uploads),
            "flush negative-viewport input buffers");
    auto output = gpu.buffer(16 * 16 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkClearValue clear{};
    clear.color.float32[0] = 0.0f;
    clear.color.float32[1] = 0.0f;
    clear.color.float32[2] = 0.0f;
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = render_pass;
    begin.framebuffer = framebuffer;
    begin.renderArea = {{0, 0}, {16, 16}};
    begin.clearValueCount = 1;
    begin.pClearValues = &clear;
    auto cb = gpu.begin();
    VkImageMemoryBarrier image_barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    image_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    image_barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    image_barrier.image = image.handle;
    image_barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    image_barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")(
        cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0, 0, nullptr, 0, nullptr, 1, &image_barrier);
    p.dev<PFN_vkCmdBeginRenderPass>("vkCmdBeginRenderPass")(cb, &begin, VK_SUBPASS_CONTENTS_INLINE);
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    if (counted)
        p.dev<PFN_vkCmdSetViewportWithCountEXT>("vkCmdSetViewportWithCountEXT")(cb, viewport_count, viewports);
    else if (dynamic)
        p.dev<PFN_vkCmdSetViewport>("vkCmdSetViewport")(
            cb, 0, viewport_count, viewports);
    VkDeviceSize vertex_offset = 0;
    p.dev<PFN_vkCmdBindVertexBuffers>("vkCmdBindVertexBuffers")(
        cb, 0, 1, &vertex_input_buffer.handle, &vertex_offset);
    uint32_t mode = 4;
    p.dev<PFN_vkCmdPushConstants>("vkCmdPushConstants")(
        cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof mode, &mode);
    if (indexed)
        p.dev<PFN_vkCmdBindIndexBuffer>("vkCmdBindIndexBuffer")(
            cb, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);
    if (indirect) {
        if (indexed)
            p.dev<PFN_vkCmdDrawIndexedIndirect>("vkCmdDrawIndexedIndirect")(
                cb, indirect_buffer.handle, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
        else
            p.dev<PFN_vkCmdDrawIndirect>("vkCmdDrawIndirect")(
                cb, indirect_buffer.handle, 0, 1, sizeof(VkDrawIndirectCommand));
    } else if (indexed) {
        p.dev<PFN_vkCmdDrawIndexed>("vkCmdDrawIndexed")(cb, 3, 1, 0, 0, 0);
    } else {
        p.dev<PFN_vkCmdDraw>("vkCmdDraw")(cb, 3, 1, 0, 0);
    }
    p.dev<PFN_vkCmdEndRenderPass>("vkCmdEndRenderPass")(cb);
    image_barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    image_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    image_barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    image_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")(
        cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &image_barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {16, 16, 1};
    p.dev<PFN_vkCmdCopyImageToBuffer>("vkCmdCopyImageToBuffer")(
        cb, image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output.handle, 1, &copy);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    const auto *pixels = static_cast<const uint8_t *>(output.mapped);
    unsigned top_green = 0, bottom_green = 0;
    for (unsigned y = 0; y < 16; ++y) {
        for (unsigned x = 0; x < 16; ++x) {
            const bool green = pixels[(y * 16 + x) * 4 + 1] > 100;
            if (green) (y < 8 ? top_green : bottom_green)++;
        }
    }
    destroy_framebuffer(p.device, framebuffer, nullptr);
    p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline")(p.device, pipeline, nullptr);
    destroy_shader(p.device, fragment, nullptr);
    destroy_shader(p.device, vertex, nullptr);
    destroy_layout(p.device, layout, nullptr);
    destroy_render_pass(p.device, render_pass, nullptr);
    const bool expected_positive = constant_viewport && mixed ? !positive : positive;
    const bool orientation_wrong =
        expected_positive ? top_green <= bottom_green + 20 : bottom_green <= top_green + 20;
    if (orientation_wrong) {
        char detail[160];
        std::snprintf(detail, sizeof detail,
                      "viewport pixel counts top=%u bottom=%u first=%u,%u,%u,%u",
                      top_green, bottom_green, pixels[0], pixels[1], pixels[2], pixels[3]);
        throw ProbeMismatch(detail);
    }
    row(row_name, "PASS",
        domain_origin >= 0 ? "tessellation domain winding and back-face culling preserved the expected triangle pixels" : expected_positive
            ? "positive viewport kept the triangle unflipped (top/bottom pixel counts)"
            : "negative viewport height inverted the rendered triangle (top/bottom pixel counts)",
        "functional");
}

void storage16_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p, physical, family);
    auto output = gpu.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 1;
    layout_ci.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(
                p.device, &layout_ci, nullptr, &set_layout), "create storage16 layout");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set_layout, nullptr); });
    VkPipelineLayoutCreateInfo pipeline_layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_ci.setLayoutCount = 1;
    pipeline_layout_ci.pSetLayouts = &set_layout;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
                p.device, &pipeline_layout_ci, nullptr, &pipeline_layout), "create storage16 pipeline layout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, pipeline_layout, nullptr); });
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_storage16_comp;
    shader_ci.pCode = post_storage16_comp;
    VkShaderModule shader = VK_NULL_HANDLE;
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
                p.device, &shader_ci, nullptr, &shader), "create storage16 shader");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_ci.layout = pipeline_layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader;
    pipeline_ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    auto pipeline_result = p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
        p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline);
    if (pipeline) gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });
    require(pipeline_result, "create storage16 pipeline");
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    auto destroy_pool = p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    require(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(p.device, &pool_ci, nullptr, &pool),
            "create storage16 pool");
    gpu.objects.push_back([=, &p] { destroy_pool(p.device, pool, nullptr); });
    VkDescriptorSetAllocateInfo set_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_ci.descriptorPool = pool;
    set_ci.descriptorSetCount = 1;
    set_ci.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    require(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(p.device, &set_ci, &set),
            "allocate storage16 set");
    VkDescriptorBufferInfo buffer_info{output.handle, 0, 16};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device, 1, &write, 0, nullptr);
    auto cb = gpu.begin();
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
    p.dev<PFN_vkCmdDispatch>("vkCmdDispatch")(cb, 1, 1, 1);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    const auto value = *static_cast<const uint16_t *>(output.mapped);
    if (value != 0x1234u)
        throw ProbeMismatch("16-bit storage buffer write did not return 0x1234");
    row("core11.storage16", "PASS",
        "a StorageBuffer16BitAccess shader wrote and read back 0x1234", "functional");
}

void dispatch_base_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family,
                         uint32_t base_x, uint32_t base_y, uint32_t base_z,
                         uint32_t groups, const char *row_name) {
    auto set_mask = reinterpret_cast<PFN_vkCmdSetDeviceMask>(
        p.gdpa(p.device, "vkCmdSetDeviceMask"));
    if (!set_mask) set_mask = reinterpret_cast<PFN_vkCmdSetDeviceMask>(
        p.gdpa(p.device, "vkCmdSetDeviceMaskKHR"));
    auto dispatch_base = reinterpret_cast<PFN_vkCmdDispatchBase>(
        p.gdpa(p.device, "vkCmdDispatchBase"));
    if (!dispatch_base) dispatch_base = reinterpret_cast<PFN_vkCmdDispatchBase>(
        p.gdpa(p.device, "vkCmdDispatchBaseKHR"));
    if (!set_mask || !dispatch_base)
        throw ProbeMismatch("Vulkan 1.1 device-group command entry points are unavailable");

    GpuProbe gpu(p, physical, family);
    auto output = gpu.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 1;
    layout_ci.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(
                p.device, &layout_ci, nullptr, &set_layout), "create dispatch-base layout");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set_layout, nullptr); });
    VkPipelineLayoutCreateInfo pipeline_layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_ci.setLayoutCount = 1;
    pipeline_layout_ci.pSetLayouts = &set_layout;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
                p.device, &pipeline_layout_ci, nullptr, &pipeline_layout), "create dispatch-base pipeline layout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, pipeline_layout, nullptr); });
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_push_comp;
    shader_ci.pCode = post_push_comp;
    VkShaderModule shader = VK_NULL_HANDLE;
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(p.device, &shader_ci, nullptr, &shader),
            "create dispatch-base shader");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    // VUID-vkCmdDispatchBase-baseGroupX-00427: non-zero bases require this flag.
    pipeline_ci.flags = (base_x | base_y | base_z) != 0
                            ? VK_PIPELINE_CREATE_DISPATCH_BASE
                            : 0;
    pipeline_ci.layout = pipeline_layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader;
    pipeline_ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    auto pipeline_result = p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
        p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline);
    if (pipeline) gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });
    require(pipeline_result, "create dispatch-base pipeline");
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    auto destroy_pool = p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    require(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(p.device, &pool_ci, nullptr, &pool),
            "create dispatch-base pool");
    gpu.objects.push_back([=, &p] { destroy_pool(p.device, pool, nullptr); });
    VkDescriptorSetAllocateInfo set_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_ci.descriptorPool = pool;
    set_ci.descriptorSetCount = 1;
    set_ci.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    require(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(p.device, &set_ci, &set),
            "allocate dispatch-base set");
    VkDescriptorBufferInfo buffer_info{output.handle, 0, 16};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device, 1, &write, 0, nullptr);
    auto cb = gpu.begin();
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
    set_mask(cb, 1);
    dispatch_base(cb, base_x, base_y, base_z, groups, 1, 1);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    const auto *values = static_cast<const uint32_t *>(output.mapped);
    const bool nonzero = (base_x | base_y | base_z) != 0;
    if (nonzero) {
        for (unsigned i = 0; i < base_x; ++i)
            if (values[i] != 0xa5a5a5a5u)
                throw ProbeMismatch("dispatch-base wrote outside the base range");
    }
    for (unsigned i = 0; i < groups; ++i) {
        const uint32_t index = base_x + i;
        const uint32_t expected = 0x56465800u + index +
                                  (base_y << 8) + (base_z << 16);
        if (values[index] != expected) {
            char detail[192];
            std::snprintf(detail, sizeof detail,
                          "dispatch-base value mismatch at %u (got 0x%x, expected 0x%x)",
                          index, values[index], expected);
            throw ProbeMismatch(detail);
        }
    }
    row(row_name, "PASS",
        nonzero
            ? "vkCmdDispatchBase(non-zero base) preserved all global invocation ID components"
            : "vkCmdSetDeviceMask(1) and vkCmdDispatchBase(base=0) produced the expected compute output",
        "functional");
}

void dispatch_base_image_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p, physical, family);
    VkImageCreateInfo image_ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image_ci.imageType = VK_IMAGE_TYPE_2D;
    image_ci.format = VK_FORMAT_R32G32B32A32_UINT;
    image_ci.extent = {4, 1, 1};
    image_ci.mipLevels = 1;
    image_ci.arrayLayers = 1;
    image_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    image_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    image_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage image = VK_NULL_HANDLE;
    auto destroy_image = p.dev<PFN_vkDestroyImage>("vkDestroyImage");
    require(p.dev<PFN_vkCreateImage>("vkCreateImage")(p.device, &image_ci, nullptr, &image),
            "create dispatch-base image");
    gpu.objects.push_back([=, &p] { destroy_image(p.device, image, nullptr); });
    VkMemoryRequirements image_requirements{};
    p.dev<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements")(
        p.device, image, &image_requirements);
    VkDeviceMemory image_memory = gpu.allocate(image_requirements, 0);
    require(p.dev<PFN_vkBindImageMemory>("vkBindImageMemory")(
                p.device, image, image_memory, 0), "bind dispatch-base image");
    VkImageViewCreateInfo view_ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_ci.image = image;
    view_ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_ci.format = image_ci.format;
    view_ci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    auto destroy_view = p.dev<PFN_vkDestroyImageView>("vkDestroyImageView");
    require(p.dev<PFN_vkCreateImageView>("vkCreateImageView")(
                p.device, &view_ci, nullptr, &view), "create dispatch-base image view");
    gpu.objects.push_back([=, &p] { destroy_view(p.device, view, nullptr); });
    auto readback = gpu.buffer(4 * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_ci.bindingCount = 1;
    set_ci.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(
                p.device, &set_ci, nullptr, &set_layout), "create image dispatch-base set");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set_layout, nullptr); });
    VkPipelineLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_ci.setLayoutCount = 1;
    layout_ci.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
                p.device, &layout_ci, nullptr, &layout), "create image dispatch-base layout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, layout, nullptr); });
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_dispatch_image_comp;
    shader_ci.pCode = post_dispatch_image_comp;
    VkShaderModule shader = VK_NULL_HANDLE;
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
                p.device, &shader_ci, nullptr, &shader), "create image dispatch-base shader");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_ci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE;
    pipeline_ci.layout = layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader;
    pipeline_ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    require(p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
                p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline),
            "create image dispatch-base pipeline");
    gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    auto destroy_pool = p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    require(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(
                p.device, &pool_ci, nullptr, &pool), "create image dispatch-base pool");
    gpu.objects.push_back([=, &p] { destroy_pool(p.device, pool, nullptr); });
    VkDescriptorSetAllocateInfo set_allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_allocate.descriptorPool = pool;
    set_allocate.descriptorSetCount = 1;
    set_allocate.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    require(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(
                p.device, &set_allocate, &set), "allocate image dispatch-base set");
    VkDescriptorImageInfo image_info{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &image_info;
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device, 1, &write, 0, nullptr);

    auto cb = gpu.begin();
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")(
        cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &barrier);
    VkClearColorValue clear{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    p.dev<PFN_vkCmdClearColorImage>("vkCmdClearColorImage")(
        cb, image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &range);
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")(
        cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &barrier);
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    auto dispatch_base = reinterpret_cast<PFN_vkCmdDispatchBase>(
        p.gdpa(p.device, "vkCmdDispatchBase"));
    if (!dispatch_base) dispatch_base = reinterpret_cast<PFN_vkCmdDispatchBase>(
        p.gdpa(p.device, "vkCmdDispatchBaseKHR"));
    if (!dispatch_base) throw ProbeMismatch("vkCmdDispatchBase is unavailable");
    dispatch_base(cb, 1, 0, 0, 2, 1, 1);
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    p.dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")(
        cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {4, 1, 1};
    p.dev<PFN_vkCmdCopyImageToBuffer>("vkCmdCopyImageToBuffer")(
        cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle, 1, &copy);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(readback);
    const auto *pixels = static_cast<const uint32_t *>(readback.mapped);
    const auto red = [&](uint32_t x) { return pixels[x * 4]; };
    if (red(0) != 0 || red(1) != 1 || red(2) != 1)
        throw ProbeMismatch("image dispatch-base wrote the wrong coordinates");
    row("core11.dispatchBaseImage", "PASS",
        "vkCmdDispatchBase offset imageStore coordinates through the compute variant",
        "functional");
}

void dispatch_base_atomic_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p, physical, family);
    auto output = gpu.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_ci.bindingCount = 1;
    set_ci.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(
                p.device, &set_ci, nullptr, &set_layout), "create atomic dispatch-base set");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set_layout, nullptr); });
    VkPipelineLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_ci.setLayoutCount = 1;
    layout_ci.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
                p.device, &layout_ci, nullptr, &layout), "create atomic dispatch-base layout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, layout, nullptr); });
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_dispatch_atomic_comp;
    shader_ci.pCode = post_dispatch_atomic_comp;
    VkShaderModule shader = VK_NULL_HANDLE;
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
                p.device, &shader_ci, nullptr, &shader), "create atomic dispatch-base shader");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_ci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE;
    pipeline_ci.layout = layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader;
    pipeline_ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    require(p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
                p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline),
            "create atomic dispatch-base pipeline");
    gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    auto destroy_pool = p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    require(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(
                p.device, &pool_ci, nullptr, &pool), "create atomic dispatch-base pool");
    gpu.objects.push_back([=, &p] { destroy_pool(p.device, pool, nullptr); });
    VkDescriptorSetAllocateInfo set_allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_allocate.descriptorPool = pool;
    set_allocate.descriptorSetCount = 1;
    set_allocate.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    require(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(
                p.device, &set_allocate, &set), "allocate atomic dispatch-base set");
    VkDescriptorBufferInfo buffer_info{output.handle, 0, 16};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device, 1, &write, 0, nullptr);

    auto cb = gpu.begin();
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    auto dispatch_base = reinterpret_cast<PFN_vkCmdDispatchBase>(
        p.gdpa(p.device, "vkCmdDispatchBase"));
    if (!dispatch_base) dispatch_base = reinterpret_cast<PFN_vkCmdDispatchBase>(
        p.gdpa(p.device, "vkCmdDispatchBaseKHR"));
    if (!dispatch_base) throw ProbeMismatch("vkCmdDispatchBase is unavailable");
    dispatch_base(cb, 1, 0, 0, 2, 1, 1);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    const auto *values = static_cast<const uint32_t *>(output.mapped);
    if (values[0] != 0xa5a5a5a5u || values[1] != 0xa5a5a5a6u ||
        values[2] != 0xa5a5a5a6u)
        throw ProbeMismatch("atomic dispatch-base wrote the wrong indices");
    row("core11.dispatchBaseAtomic", "PASS",
        "vkCmdDispatchBase offset atomicAdd indices through the compute variant",
        "functional");
}

void variable_pointers_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    auto get2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        p.gipa(p.instance, "vkGetPhysicalDeviceFeatures2"));
    if (!get2) get2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        p.gipa(p.instance, "vkGetPhysicalDeviceFeatures2KHR"));
    if (!get2) {
        row("core11.variablePointers", "SKIP", "feature query unavailable", "functional");
        return;
    }
    VkPhysicalDeviceVariablePointersFeatures features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES};
    VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features};
    get2(physical, &query);
    if (!features.variablePointers) {
        row("core11.variablePointers", "SKIP", "feature unavailable", "functional");
        return;
    }

    GpuProbe gpu(p, physical, family);
    auto output = gpu.buffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_ci.bindingCount = 1;
    set_ci.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(
                p.device, &set_ci, nullptr, &set_layout), "create variable-pointers set layout");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set_layout, nullptr); });
    VkPipelineLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_ci.setLayoutCount = 1;
    layout_ci.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
                p.device, &layout_ci, nullptr, &layout), "create variable-pointers layout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, layout, nullptr); });
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_variable_pointers_comp;
    shader_ci.pCode = post_variable_pointers_comp;
    VkShaderModule shader = VK_NULL_HANDLE;
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
                p.device, &shader_ci, nullptr, &shader), "create variable-pointers shader");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_ci.layout = layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader;
    pipeline_ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    require(p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
                p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline),
            "create variable-pointers pipeline");
    gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    auto destroy_pool = p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    require(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(
                p.device, &pool_ci, nullptr, &pool), "create variable-pointers pool");
    gpu.objects.push_back([=, &p] { destroy_pool(p.device, pool, nullptr); });
    VkDescriptorSetAllocateInfo set_allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_allocate.descriptorPool = pool;
    set_allocate.descriptorSetCount = 1;
    set_allocate.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    require(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(
                p.device, &set_allocate, &set), "allocate variable-pointers set");
    VkDescriptorBufferInfo buffer_info{output.handle, 0, 4};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device, 1, &write, 0, nullptr);
    auto cb = gpu.begin();
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    p.dev<PFN_vkCmdDispatch>("vkCmdDispatch")(cb, 1, 1, 1);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    const uint32_t value = *static_cast<const uint32_t *>(output.mapped);
    if (value != 4)
        throw ProbeMismatch("variable-pointers compute output mismatch");
    row("core11.variablePointers", "PASS",
        "a compute shader wrote Workgroup memory through a pointer loaded from a Function pointer-to-pointer",
        "functional");
}

void variable_pointers_storage_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    auto get2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        p.gipa(p.instance, "vkGetPhysicalDeviceFeatures2"));
    if (!get2) get2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        p.gipa(p.instance, "vkGetPhysicalDeviceFeatures2KHR"));
    if (!get2) {
        row("core11.variablePointersStorageBuffer", "SKIP", "feature query unavailable",
            "functional");
        return;
    }
    VkPhysicalDeviceVariablePointersFeatures features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES};
    VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features};
    get2(physical, &query);
    if (!features.variablePointersStorageBuffer) {
        row("core11.variablePointersStorageBuffer", "SKIP", "feature unavailable",
            "functional");
        return;
    }

    GpuProbe gpu(p, physical, family);
    auto output = gpu.buffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_ci.bindingCount = 1;
    set_ci.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(
                p.device, &set_ci, nullptr, &set_layout),
            "create storage variable-pointers set layout");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set_layout, nullptr); });
    VkPipelineLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_ci.setLayoutCount = 1;
    layout_ci.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
                p.device, &layout_ci, nullptr, &layout),
            "create storage variable-pointers layout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, layout, nullptr); });
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_variable_pointers_storage_comp;
    shader_ci.pCode = post_variable_pointers_storage_comp;
    VkShaderModule shader = VK_NULL_HANDLE;
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
                p.device, &shader_ci, nullptr, &shader),
            "create storage variable-pointers shader");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_ci.layout = layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader;
    pipeline_ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    require(p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
                p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline),
            "create storage variable-pointers pipeline");
    gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    auto destroy_pool = p.dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    require(p.dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")(
                p.device, &pool_ci, nullptr, &pool), "create storage variable-pointers pool");
    gpu.objects.push_back([=, &p] { destroy_pool(p.device, pool, nullptr); });
    VkDescriptorSetAllocateInfo set_allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_allocate.descriptorPool = pool;
    set_allocate.descriptorSetCount = 1;
    set_allocate.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    require(p.dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")(
                p.device, &set_allocate, &set), "allocate storage variable-pointers set");
    VkDescriptorBufferInfo buffer_info{output.handle, 0, 4};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    p.dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets")(p.device, 1, &write, 0, nullptr);
    auto cb = gpu.begin();
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    p.dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")(
        cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    p.dev<PFN_vkCmdDispatch>("vkCmdDispatch")(cb, 1, 1, 1);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    const uint32_t value = *static_cast<const uint32_t *>(output.mapped);
    if (value != 4)
        throw ProbeMismatch("VariablePointersStorageBuffer compute output mismatch");
    row("core11.variablePointersStorageBuffer", "PASS",
        "a compute shader stored through a StorageBuffer pointer loaded from Function storage",
        "functional");
}

void spirv13_downgrade_smoke(Probe &p, VkPhysicalDevice, uint32_t) {
    VkShaderModuleCreateInfo shader_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_ci.codeSize = sizeof post_spirv14_comp;
    shader_ci.pCode = post_spirv14_comp;
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    VkShaderModule shader = VK_NULL_HANDLE;
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(
                p.device, &shader_ci, nullptr, &shader), "create SPIR-V 1.4 shader");
    VkPipelineLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(
                p.device, &layout_ci, nullptr, &layout), "create downgrade layout");
    VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_ci.layout = layout;
    pipeline_ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader;
    pipeline_ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    const VkResult result = p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
        p.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline);
    if (pipeline) destroy_pipeline(p.device, pipeline, nullptr);
    destroy_layout(p.device, layout, nullptr);
    destroy_shader(p.device, shader, nullptr);
    if (result != VK_SUCCESS)
        throw ProbeMismatch("SPIR-V 1.4 module was not lowered for the 1.1 device");
    row("core11.spirv13Downgrade", "PASS",
        "a SPIR-V 1.4 compute module was lowered to SPIR-V 1.3 and accepted", "functional");
}

void push_descriptor_smoke(Probe &p, VkPhysicalDevice physical, uint32_t family) {
    GpuProbe gpu(p, physical, family);
    auto output = gpu.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    auto destroy_set = p.dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR; sci.bindingCount = 1; sci.pBindings = &binding;
    VkDescriptorSetLayout set{};
    require(p.dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(p.device, &sci, nullptr, &set), "create push descriptor layout");
    gpu.objects.push_back([=, &p] { destroy_set(p.device, set, nullptr); });
    auto destroy_layout = p.dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; lci.setLayoutCount = 1; lci.pSetLayouts = &set;
    VkPipelineLayout layout{};
    require(p.dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(p.device, &lci, nullptr, &layout), "create push pipeline layout");
    gpu.objects.push_back([=, &p] { destroy_layout(p.device, layout, nullptr); });
    auto destroy_shader = p.dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mci.codeSize = sizeof post_push_comp; mci.pCode = post_push_comp;
    VkShaderModule shader{};
    require(p.dev<PFN_vkCreateShaderModule>("vkCreateShaderModule")(p.device, &mci, nullptr, &shader), "create push shader");
    gpu.objects.push_back([=, &p] { destroy_shader(p.device, shader, nullptr); });
    auto destroy_pipeline = p.dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.layout = layout; pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pci.stage.module = shader; pci.stage.pName = "main";
    VkPipeline pipeline{};
    VkResult result = p.dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(p.device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline);
    // A driver may return a non-null partial result on pipeline creation error.
    if (pipeline) gpu.objects.push_back([=, &p] { destroy_pipeline(p.device, pipeline, nullptr); });
    require(result, "create push compute pipeline");
    auto cb = gpu.begin();
    p.dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    VkDescriptorBufferInfo buffer{output.handle, 0, 16};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstBinding = 0; write.descriptorCount = 1; write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo = &buffer;
    p.dev<PFN_vkCmdPushDescriptorSetKHR>("vkCmdPushDescriptorSetKHR")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &write);
    p.dev<PFN_vkCmdDispatch>("vkCmdDispatch")(cb, 4, 1, 1);
    gpu.host_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    gpu.submit(cb);
    gpu.invalidate(output);
    for (unsigned i = 0; i < 4; ++i)
        if (static_cast<uint32_t *>(output.mapped)[i] != 0x56465800u + i)
            throw ProbeMismatch("push descriptor compute readback mismatch");
    row("pushDescriptor.compute", "PASS", "pushed SSBO descriptor; four compute invocations wrote expected distinct values", "functional");
}
