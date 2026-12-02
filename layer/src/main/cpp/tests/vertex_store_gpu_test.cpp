#include "core/vertex_store_emulator.h"
#include "shader/vertex_store_lowering.h"
#include "vertex_store_fixture.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <optional>
#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <vulkan/vulkan.h>

static void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
static void success(VkResult result, const char *message) {
    if (result != VK_SUCCESS) {
        std::printf("%s: VkResult %d\n", message, result);
        throw std::runtime_error(message);
    }
}
static VertexStoreEmulator::MemoryStats vertex_stats(VkDevice device) {
    VertexStoreEmulator::MemoryStats stats;
    require(vulkanfixGetVertexStoreMemoryStats(device, &stats) == VK_TRUE,
            "query active vertex emulation memory statistics");
    return stats;
}
struct Test {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkSemaphore timeline{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkDescriptorSetLayout set_layout{}, empty_layout{};
    std::vector<VkDescriptorSetLayout> extra_set_layouts;
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkQueryPool occlusion{};
    VkPipeline input_producer_pipeline{};
    VkPipeline atlas_verify_pipeline{};
    VkPipeline vertex_stream_pipeline{};
    VkPipeline geometry_replay_pipeline{};
    VkPipeline tess_capture_pipeline{};
    VkDescriptorUpdateTemplate push_template{};
    VkRenderPass render_pass{};
    VkFramebuffer framebuffer{};
    VkDescriptorPool descriptors{};
    struct Buffer {
        VkBuffer handle{};
        VkDeviceMemory memory{};
        void *mapped{};
    };
    struct Image {
        VkImage handle{};
        VkDeviceMemory memory{};
        VkImageView view{};
        uint32_t width, height, layers = 1;
        bool lazily_allocated = false;
    };
    std::vector<Buffer> buffers;
    std::vector<Image> images;
    std::vector<VkShaderModule> shaders;
    uint32_t memory(uint32_t allowed, VkMemoryPropertyFlags flags) {
        VkPhysicalDeviceMemoryProperties p{};
        vkGetPhysicalDeviceMemoryProperties(physical, &p);
        for (uint32_t i = 0; i < p.memoryTypeCount; ++i)
            if ((allowed & (1u << i)) && (p.memoryTypes[i].propertyFlags & flags) == flags)
                return i;
        throw std::runtime_error("memory type unavailable");
    }
    Buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage, const void *data = nullptr) {
        Buffer b;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = size;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        success(vkCreateBuffer(device, &ci, nullptr, &b.handle), "create buffer");
        VkMemoryRequirements r{};
        vkGetBufferMemoryRequirements(device, b.handle, &r);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        const VkMemoryAllocateFlagsInfo address_flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                                       VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
        if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ai.pNext = &address_flags;
        ai.allocationSize = r.size;
        ai.memoryTypeIndex = memory(r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        success(vkAllocateMemory(device, &ai, nullptr, &b.memory), "allocate buffer");
        success(vkBindBufferMemory(device, b.handle, b.memory, 0), "bind buffer");
        success(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "map buffer");
        memset(b.mapped, 0, size);
        if (data)
            memcpy(b.mapped, data, size);
        buffers.push_back(b);
        return b;
    }
    Image image(VkFormat format, uint32_t width, uint32_t height, VkImageUsageFlags usage,
                VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT, uint32_t layers = 1,
                VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT, uint32_t base_layer = 0) {
        Image im{};
        im.width = width;
        im.height = height;
        im.layers = layers;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {width, height, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = layers;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        success(vkCreateImage(device, &ci, nullptr, &im.handle), "create image");
        VkMemoryRequirements r{};
        vkGetImageMemoryRequirements(device, im.handle, &r);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = r.size;
        ai.memoryTypeIndex = memory(r.memoryTypeBits, 0);
        if (usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) {
            VkPhysicalDeviceMemoryProperties properties{};
            vkGetPhysicalDeviceMemoryProperties(physical, &properties);
            for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
                if ((r.memoryTypeBits & (1u << i)) &&
                    (properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)) {
                    ai.memoryTypeIndex = i;
                    im.lazily_allocated = true;
                    break;
                }
            }
        }
        success(vkAllocateMemory(device, &ai, nullptr, &im.memory), "allocate image");
        success(vkBindImageMemory(device, im.handle, im.memory, 0), "bind image");
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = im.handle;
        vi.viewType = layers - base_layer == 1 ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = format;
        vi.subresourceRange = {aspects, 0, 1, base_layer, layers - base_layer};
        const VkImageViewUsageCreateInfo view_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr, usage};
        if (usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) vi.pNext = &view_usage;
        success(vkCreateImageView(device, &vi, nullptr, &im.view), "create image view");
        images.push_back(im);
        return im;
    }
    static std::vector<uint32_t> assemble_shader(const char *text) {
        spvtools::SpirvTools compiler(SPV_ENV_VULKAN_1_0);
        compiler.SetMessageConsumer([](spv_message_level_t, const char *, const spv_position_t &,
                                       const char *m) { std::printf("SPIR-V: %s\n", m); });
        std::vector<uint32_t> words;
        require(compiler.Assemble(text, &words) && compiler.Validate(words),
                "assemble/validate fixture");
        return words;
    }
    VkShaderModule shader(const std::vector<uint32_t>& words) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = words.size() * 4;
        ci.pCode = words.data();
        VkShaderModule result{};
        success(vkCreateShaderModule(device, &ci, nullptr, &result), "create shader");
        shaders.push_back(result);
        return result;
    }
    VkShaderModule shader(const char *text) { return shader(assemble_shader(text)); }
    void transition(VkCommandBuffer cmd, const Image &image, VkImageLayout old_layout,
                    VkImageLayout new_layout, VkAccessFlags src, VkAccessFlags dst,
                    VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = old_layout;
        b.newLayout = new_layout;
        b.srcAccessMask = src;
        b.dstAccessMask = dst;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image.handle;
        b.subresourceRange = {aspects, 0, 1, 0, image.layers};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
    void run_vertex_format_kernel() {
        enum class Shape { Vector, Blue, Matrix, Array };
        struct Case {
            const char* name;
            VkFormat format;
            std::array<uint32_t, 4> data;
            std::array<float, 4> expected;
            Shape shape = Shape::Vector;
        };
        const Case cases[]{
            {"binary16 normal, subnormal and signed zero", VK_FORMAT_R16G16B16A16_SFLOAT,
                {0xc0003c00, 0x80000001}, {1, -2, 0x1p-24f, -0.0f}},
            {"BGRA ordering", VK_FORMAT_B8G8R8A8_UNORM, {0xcc1122ff, 0},
                {17.f/255, 34.f/255, 1, .8f}},
            {"BGRA sRGB conversion and linear alpha", VK_FORMAT_B8G8R8A8_SRGB, {0x20057fff, 0},
                {5.f/(255*12.92f), std::pow((127.f/255 + .055f)/1.055f, 2.4f), 1, 32.f/255}},
            {"signed scaled bytes", VK_FORMAT_R8G8B8A8_SSCALED, {0x7f8005ff, 0}, {-1, 5, -128, 127}},
            {"unsigned scaled bytes", VK_FORMAT_R8G8B8A8_USCALED, {0xff8005ff, 0}, {255, 5, 128, 255}},
            {"10:10:10:2 signed normalized and clamp", VK_FORMAT_A2R10G10B10_SNORM_PACK32,
                {(2u << 30) | (512u << 20) | (256u << 10) | 511u, 0}, {-1, 256.f/511, 1, -1}},
            {"R11G11B10 unsigned float", VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                {(14u << 27) | (16u << 17) | (32u << 11) | (15u << 6), 0}, {1, 3, .5f, 1}},
            {"R9G9B9 shared exponent", VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
                {(17u << 27) | (128u << 18) | (64u << 9) | 32u, 0}, {.25f, .5f, 1, 1}},
            {"two padded 16-bit words", VK_FORMAT_R10X6G10X6_UNORM_2PACK16,
                {(1023u << 22) | (512u << 6) | 63u, 0}, {512.f/1023, 1, 0, 1}},
            {"Component 2 selects logical blue", VK_FORMAT_B8G8R8A8_UNORM,
                {0xff112280, 0}, {128.f/255, 0, 0, 0}, Shape::Blue},
            {"mat2 columns use consecutive locations and different formats", VK_FORMAT_R16G16_SFLOAT,
                {0xc0003c00, 0x49f1}, {1, -2, 241, 73}, Shape::Matrix},
            {"nested input arrays keep Component 2 at every location", VK_FORMAT_B8G8R8A8_UNORM,
                {0xff123401, 0xffadcafe, 0xffcb987f, 0xff00003f},
                {1.f/255, 254.f/255, 127.f/255, 63.f/255}, Shape::Array},
        };
        const VkDescriptorSetLayoutBinding bindings[]{{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                     {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 2;
        sl.pBindings = bindings;
        success(vkCreateDescriptorSetLayout(device, &sl, nullptr, &set_layout), "create format decoder set layout");
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1;
        li.pSetLayouts = &set_layout;
        success(vkCreatePipelineLayout(device, &li, nullptr, &layout), "create format decoder pipeline layout");
        const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &pool_size;
        success(vkCreateDescriptorPool(device, &pi, nullptr, &descriptors), "create format decoder pool");
        VkDescriptorSetAllocateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        si.descriptorPool = descriptors;
        si.descriptorSetCount = 1;
        si.pSetLayouts = &set_layout;
        VkDescriptorSet set{};
        success(vkAllocateDescriptorSets(device, &si, &set), "allocate format decoder descriptors");
        const auto input = buffer((vkfix::kVertexStoreHeaderWords + 4) * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const auto output = buffer(4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const VkDescriptorBufferInfo infos[]{{output.handle, 0, VK_WHOLE_SIZE}, {input.handle, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i)
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, i, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        success(vkAllocateCommandBuffers(device, &ai, &cmd), "allocate format decoder command");
        auto* words = static_cast<uint32_t*>(input.mapped);
        std::fill_n(words, vkfix::kVertexStoreHeaderWords, 0);
        words[0] = words[1] = 1;
        words[8] = vkfix::kVertexStoreHeaderWords * sizeof(uint32_t);
        words[vkfix::kVertexStoreBindingLengths] = 16;
        spvtools::SpirvTools compiler(SPV_ENV_VULKAN_1_0);
        for (const auto& test : cases) {
            const bool matrix = test.shape == Shape::Matrix;
            const bool array = test.shape == Shape::Array;
            const bool blue = test.shape == Shape::Blue;
            const uint32_t location = matrix ? 3 : array ? 2 : 0;
            const std::string type = matrix ? "%matrix" : array ? "%array" : blue ? "%float" : "%vec4";
            const std::string output_type = blue ? "%float" : "%vec4";
            std::string extra_types, extract;
            if (matrix)
                extra_types = "%vec2 = OpTypeVector %float 2\n%matrix = OpTypeMatrix %vec2 2\n";
            if (array)
                extra_types = "%uint = OpTypeInt 32 0\n%two = OpConstant %uint 2\n"
                    "%inner = OpTypeArray %float %two\n%array = OpTypeArray %inner %two\n";
            if (matrix || array)
                extract = "%x = OpCompositeExtract %float %value 0 0\n%y = OpCompositeExtract %float %value 0 1\n"
                    "%z = OpCompositeExtract %float %value 1 0\n%w = OpCompositeExtract %float %value 1 1\n"
                    "%flat = OpCompositeConstruct %vec4 %x %y %z %w\n";
            const std::string source = "OpCapability Shader\nOpMemoryModel Logical GLSL450\n"
                "OpEntryPoint Vertex %main \"main\" %attr %out\n"
                "OpDecorate %attr Location " + std::to_string(location) + "\nOpDecorate %out Location 0\n" +
                std::string(blue || array ? "OpDecorate %attr Component 2\n" : "") +
                "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n%float = OpTypeFloat 32\n"
                "%vec4 = OpTypeVector %float 4\n" + extra_types + "%pin = OpTypePointer Input " + type +
                "\n%pout = OpTypePointer Output " + output_type +
                "\n%attr = OpVariable %pin Input\n%out = OpVariable %pout Output\n"
                "%main = OpFunction %void None %fn\n%entry = OpLabel\n%value = OpLoad " + type +
                " %attr\n" + extract + "OpStore %out " + (matrix || array ? "%flat" : "%value") +
                "\nOpReturn\nOpFunctionEnd\n";
            std::vector<uint32_t> code;
            require(compiler.Assemble(source, &code) && compiler.Validate(code), "assemble vertex format fixture");
            std::vector<vkfix::VertexStoreAttribute> attrs{{location, 0, 0, test.format, VK_VERTEX_INPUT_RATE_VERTEX}};
            if (matrix) attrs.push_back({4, 0, 4, VK_FORMAT_R8G8_USCALED, VK_VERTEX_INPUT_RATE_VERTEX});
            if (array)
                for (uint32_t i = 1; i < 4; ++i)
                    attrs.push_back({location + i, 0, i * 4, test.format, VK_VERTEX_INPUT_RATE_VERTEX});
            if (array) {
                vkfix::VertexStoreProgram replay;
                require(vkfix::lower_vertex_stores(code, "main", 0, {}, replay, 0, {},
                            vkfix::VertexStoreRestart::Disabled, vkfix::VertexStoreLowering::ReplayOnly) &&
                        replay.input_locations == std::vector<uint32_t>{2, 3, 4, 5},
                        "dynamic vertex input reflection retains every aggregate location");
            }
            vkfix::VertexStoreProgram lowered;
            if (!vkfix::lower_vertex_stores(code, "main", 0, attrs, lowered, 0, {},
                    vkfix::VertexStoreRestart::Disabled, array ? vkfix::VertexStoreLowering::DynamicCompute :
                                                               vkfix::VertexStoreLowering::ComputeAndReplay))
                throw std::runtime_error(std::string(test.name) + ": " + lowered.error);
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = lowered.compute.size() * 4;
            mi.pCode = lowered.compute.data();
            VkShaderModule module{};
            success(vkCreateShaderModule(device, &mi, nullptr, &module), "create format decode shader");
            shaders.push_back(module);
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.layout = layout;
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                        VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
            success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline), "create format decode pipeline");
            std::copy(test.data.begin(), test.data.end(), words + vkfix::kVertexStoreHeaderWords);
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            success(vkBeginCommandBuffer(cmd, &begin), "begin vertex format dispatch");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
            vkCmdDispatch(cmd, 1, 1, 1);
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &host, 0, nullptr, 0, nullptr);
            success(vkEndCommandBuffer(cmd), "end vertex format dispatch");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit vertex format dispatch");
            success(vkQueueWaitIdle(queue), "wait vertex format dispatch");
            const auto* actual = static_cast<const float*>(output.mapped);
            for (uint32_t i = 0; i < lowered.output_words; ++i) {
                const auto expected = test.expected[i];
                const bool same = expected == 0 ? actual[i] == 0 && std::signbit(expected) == std::signbit(actual[i]) :
                    std::abs(actual[i] - expected) <= std::abs(expected) * 0.00001f;
                if (!same)
                    std::printf("FAIL %s component %u: expected %.9g, got %.9g\n", test.name, i, expected, actual[i]);
                require(same, "vertex format GPU readback");
            }
            std::printf("PASS: %s\n", test.name);
            success(vkResetCommandBuffer(cmd, 0), "reset vertex format command");
            vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
    }
    void run_geometry_kernel(bool linked, bool strip_adjacency) {
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_0);
        std::vector<uint32_t> source;
        require(tools.Assemble(vertex_store_geometry, &source), "assemble geometry interface blocks");
        vkfix::GeometryStoreProgram passthrough;
        if (!vkfix::lower_geometry_stores(source, "main", 1, passthrough))
            throw std::runtime_error("geometry interface lowering: " + passthrough.error);
        require(passthrough.input_vertices == 3 && passthrough.input_words == 24 &&
                    passthrough.max_output_vertices == 3 && passthrough.output_words == 8 &&
                    passthrough.output_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                "geometry interface block metadata");
        if (linked) {
            std::vector<uint32_t> vertex_source;
            require(tools.Assemble(vertex_store_source, &vertex_source), "assemble triangle vertex producer");
            const std::vector<vkfix::VertexStoreAttribute> attributes{
                {0, 0, 0, VK_FORMAT_R32G32_SFLOAT, VK_VERTEX_INPUT_RATE_VERTEX},
                {1, 1, 0, VK_FORMAT_R8G8B8A8_UNORM, VK_VERTEX_INPUT_RATE_INSTANCE},
            };
            vkfix::VertexStoreProgram triangle_vertices;
            if (!vkfix::lower_vertex_stores(vertex_source, "main", 1, attributes, triangle_vertices))
                throw std::runtime_error("triangle stream lowering: " + triangle_vertices.error);
            const vkfix::GeometryStoreVertexStream triangle_stream{
                triangle_vertices, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            if (!vkfix::lower_geometry_stores(source, "main", 1, passthrough, &triangle_stream))
                throw std::runtime_error("linked triangle interface lowering: " + passthrough.error);
        }
        std::string fixture = geometry_store_kernel_source;
        if (strip_adjacency) {
            const auto replace = [&](const std::string& from, const std::string& to) {
                const auto where = fixture.find(from);
                require(where != std::string::npos, "geometry adjacency fixture substitution");
                fixture.replace(where, from.size(), to);
            };
            replace("InputPoints", "InputTrianglesAdjacency");
            std::string constants = "%six = OpConstant %uint 6\n";
            std::string fetch;
            for (uint32_t i = 0; i < 6; ++i) {
                const auto id = std::to_string(i);
                constants += "%slot" + id + " = OpConstant %uint " + id + "\n";
                constants += "%weight" + id + " = OpConstant %uint " + std::to_string(1u << (i * 3)) + "\n";
                fetch += "%adj_ptr" + id + " = OpAccessChain %ptr_input_u %input %slot" + id + "\n";
                fetch += "%adj_value" + id + " = OpLoad %uint %adj_ptr" + id + "\n";
                fetch += "%adj_term" + id + " = OpIMul %uint %adj_value" + id + " %weight" + id + "\n";
                const auto subtotal = i == 0 ? "%zero" : "%subtotal" + std::to_string(i - 1);
                fetch += (i == 5 ? "%value" : "%subtotal" + id) +
                    " = OpIAdd %uint " + subtotal + " %adj_term" + id + "\n";
            }
            replace("%Inputs = OpTypeArray %uint %one", constants + "%Inputs = OpTypeArray %uint %six");
            replace("%point = OpAccessChain %ptr_input_u %input %zero\n%value = OpLoad %uint %point\n", fetch);
        }
        require(tools.Assemble(fixture, &source) && tools.Validate(source),
                "assemble and validate geometry kernel fixture");
        const auto topology = strip_adjacency ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY
                                              : VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        vkfix::VertexStoreProgram vertex_program;
        if (linked) {
            std::vector<uint32_t> vertex_source;
            require(tools.Assemble(geometry_store_vertex_stream_source, &vertex_source),
                "assemble vertex producer");
            if (!vkfix::lower_vertex_stores(vertex_source, "main", 1, {}, vertex_program))
                throw std::runtime_error("vertex stream lowering: " + vertex_program.error);
            auto incompatible = vertex_program;
            incompatible.output_interface.back().component = 1;
            const vkfix::GeometryStoreVertexStream wrong{incompatible, topology};
            vkfix::GeometryStoreProgram rejected;
            require(!vkfix::lower_geometry_stores(source, "main", 1, rejected, &wrong),
                "geometry interface rejects a missing component");
        }
        const vkfix::GeometryStoreVertexStream stream{vertex_program, topology};
        vkfix::GeometryStoreProgram program;
        const auto input_kind = linked ? vkfix::GeometryStoreInput::PackedPrimitives :
                                         vkfix::GeometryStoreInput::TessellatedPrimitives;
        if (!vkfix::lower_geometry_stores(source, "main", 1, program, linked ? &stream : nullptr,
                                         false, {}, input_kind))
            throw std::runtime_error("geometry lowering: " + program.error);
        const uint32_t fields = strip_adjacency ? 6 : 1;
        require(program.input_vertices == fields && program.input_words == fields &&
                    program.invocation_count == 2 && program.max_output_vertices == 2 &&
                    program.output_words == 1 && program.output_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
                "geometry kernel metadata");
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = program.compute.size() * sizeof(uint32_t);
        mi.pCode = program.compute.data();
        VkShaderModule module{};
        success(vkCreateShaderModule(device, &mi, nullptr, &module), "create geometry compute module");
        shaders.push_back(module);

        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 1;
        sl.pBindings = bindings;
        success(vkCreateDescriptorSetLayout(device, &sl, nullptr, &set_layout), "create geometry resource layout");
        sl.bindingCount = linked ? 3 : 2;
        success(vkCreateDescriptorSetLayout(device, &sl, nullptr, &empty_layout), "create geometry scratch layout");
        const VkDescriptorSetLayout layouts[] = {set_layout, empty_layout};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 2;
        li.pSetLayouts = layouts;
        success(vkCreatePipelineLayout(device, &li, nullptr, &layout), "create geometry compute layout");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = layout;
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                    VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
        success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline),
            "create geometry compute pipeline");
        const auto& prepare = linked ? vertex_program.compute : program.capture_order;
        mi.codeSize = prepare.size() * sizeof(uint32_t);
        mi.pCode = prepare.data();
        VkShaderModule producer{};
        success(vkCreateShaderModule(device, &mi, nullptr, &producer), "create geometry input preparation module");
        shaders.push_back(producer);
        ci.stage.module = producer;
        success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &vertex_stream_pipeline),
            "create geometry input preparation pipeline");

        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, linked ? 7u : 3u};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = linked ? 3 : 2;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &size;
        success(vkCreateDescriptorPool(device, &pi, nullptr, &descriptors), "create geometry descriptor pool");
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptors;
        const VkDescriptorSetLayout allocation_layouts[] = {set_layout, empty_layout, empty_layout};
        ai.descriptorSetCount = pi.maxSets;
        ai.pSetLayouts = allocation_layouts;
        VkDescriptorSet sets[3]{};
        success(vkAllocateDescriptorSets(device, &ai, sets), "allocate geometry descriptors");
        constexpr uint32_t words_per_record = 5;
        const uint32_t vertex_count = strip_adjacency ? 12 : 2;
        const uint32_t primitive_count = vkfix::geometry_store_primitive_layout(topology).count(vertex_count);
        require(primitive_count == (strip_adjacency ? 4u : 2u), "geometry primitive count");
        const uint32_t instances = linked ? 2 : 1;
        const uint32_t invocation_total = primitive_count * 2 * instances;
        std::vector<uint32_t> input_words{primitive_count, 7, vertex_count, instances};
        if (!linked) {
            const vkfix::GeometryStoreCaptureHeader header{primitive_count, 7, primitive_count, 3};
            input_words.resize(sizeof(header) / sizeof(uint32_t));
            memcpy(input_words.data(), &header, sizeof(header));
            // Two records in reverse order, with an empty bucket between them.
            input_words.insert(input_words.end(), {1, 0, 1, 3, 2, 0, 20, 3, 0, 0, 10});
            require(program.captured_stride == 16 && !program.capture_geometry.empty() && !program.capture_fragment.empty(),
                    "tessellated primitive record layout");
        }
        const auto input_bytes = input_words.size() * sizeof(uint32_t);
        const uint32_t zero = 0;
        std::vector<uint32_t> pristine(invocation_total * words_per_record);
        const auto input = buffer(input_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, input_words.data());
        const auto output_bytes = pristine.size() * sizeof(uint32_t);
        const auto output = buffer(output_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, pristine.data());
        const auto atomic = buffer(sizeof(zero), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &zero);
        VkDescriptorBufferInfo infos[6] = {
            {atomic.handle, 0, sizeof(zero)}, {output.handle, 0, output_bytes},
            {input.handle, 0, input_bytes}, {}, {}, {}
        };
        VkWriteDescriptorSet writes[6]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[i == 0 ? 0 : 1],
                i == 2 ? 1u : 0u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        }
        if (linked) {
            uint32_t vertex_input[vkfix::kVertexStoreHeaderWords]{};
            vertex_input[0] = vertex_count;
            vertex_input[1] = instances;
            vertex_input[2] = 10;
            vertex_input[3] = 2;
            const auto vertex_header = buffer(sizeof(vertex_input), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                vertex_input);
            const VkDeviceSize stream_bytes = VkDeviceSize(vertex_count) * instances *
                vertex_program.output_words * sizeof(uint32_t);
            const auto vertex_output = buffer(stream_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            infos[3] = {vertex_output.handle, 0, stream_bytes};
            infos[4] = infos[3];
            infos[5] = {vertex_header.handle, 0, sizeof(vertex_input)};
            writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[1], 2, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[3], nullptr};
            for (uint32_t i = 4; i < 6; ++i)
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[2], i - 4, 0, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        }
        vkUpdateDescriptorSets(device, linked ? 6 : 3, writes, 0, nullptr);

        VkCommandBufferAllocateInfo command_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        command_info.commandPool = pool;
        command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command_info.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        success(vkAllocateCommandBuffers(device, &command_info, &cmd), "allocate geometry compute command");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        success(vkBeginCommandBuffer(cmd, &begin), "begin geometry compute command");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vertex_stream_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 1, 1, &sets[linked ? 2 : 1], 0, nullptr);
        vkCmdDispatch(cmd, 1, instances, 1);
        VkMemoryBarrier stream_ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        stream_ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        stream_ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &stream_ready, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
        vkCmdDispatch(cmd, 1, 2, instances);
        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &host, 0, nullptr, 0, nullptr);
        success(vkEndCommandBuffer(cmd), "end geometry compute command");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit geometry work");
        success(vkQueueWaitIdle(queue), "wait for geometry compute");
        require(*static_cast<const uint32_t*>(atomic.mapped) == invocation_total,
            "geometry side effect occurs once per invocation");
        const auto* actual = static_cast<const uint32_t*>(output.mapped);
        const uint32_t expected[] = {20, 21, 30, 31};
        const uint32_t expected_linked[] = {217, 218, 219, 220, 317, 318, 319, 320};
        const uint32_t adjacent[4][6]{
            {0, 1, 2, 6, 4, 3}, {2, 5, 6, 8, 4, 0}, {4, 2, 6, 10, 8, 7}, {6, 9, 10, 11, 8, 4},
        };
        std::vector<uint32_t> atomic_returns;
        for (uint32_t i = 0; i < invocation_total; ++i) {
            const auto* record = actual + i * words_per_record;
            uint32_t value = 0;
            if (strip_adjacency) {
                const auto primitive = i / 2 % primitive_count;
                const auto instance = i / (2 * primitive_count) + 2;
                value = primitive + 7 + i % 2;
                for (uint32_t j = 0; j < 6; ++j)
                    value += (10 + 100 * instance + adjacent[primitive][j]) << (j * 3);
            } else {
                value = linked ? expected_linked[i] : expected[i];
            }
            require(record[0] == 2 && record[1] == 1 &&
                record[2] == value && record[3] == 1,
                "geometry emission values, primitive breaks and invocation IDs");
            atomic_returns.push_back(record[4]);
        }
        std::sort(atomic_returns.begin(), atomic_returns.end());
        for (uint32_t i = 0; i < invocation_total; ++i)
            require(atomic_returns[i] == i, "preserved atomic return values");
        if (!linked) {
            const auto* offsets = static_cast<const uint32_t*>(input.mapped) + sizeof(vkfix::GeometryStoreCaptureHeader) / sizeof(uint32_t);
            require(offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 1,
                    "exclusive offsets preserve an empty bucket");
            std::puts("PASS: unordered capture records replay in bucket order, skipping an empty bucket");
        }
        std::printf("PASS: %s geometry kernel preserves %u invocations, atomic results and emission records\n",
            linked ? "linked vertex and" : "captured tessellation input and", invocation_total);
        if (strip_adjacency)
            std::printf("PASS: triangle strip adjacency supplies ordered inputs at both ends and both interior windings\n");
    }
    std::string geometry_with_atomic(bool split, bool record_primitive_id = false, uint32_t ticket_limit = 0,
                                     bool count_complete = false) {
        std::string source = vertex_store_geometry;
        const auto replace = [&](const char* before, const std::string& after) {
            const auto pos = source.find(before);
            require(pos != std::string::npos, "geometry raster fixture substitution");
            source.replace(pos, strlen(before), after);
        };
        replace("%position_out %color_out\n", "%position_out %color_out %primitive\n");
        const std::string decorations = "OpDecorate %primitive BuiltIn PrimitiveId\n"
            "OpDecorate %counter DescriptorSet 0\nOpDecorate %counter Binding 0\n"
            "OpDecorate %Counter BufferBlock\nOpMemberDecorate %Counter 0 Offset ";
        replace("%void = OpTypeVoid", decorations + (split ? "0\n" : "8\n"
            "OpDecorate %AtomicPush Block\nOpMemberDecorate %AtomicPush 0 Offset 4\n") +
            "%void = OpTypeVoid");
        const std::string declarations = "%in_uint = OpTypePointer Input %uint\n"
            "%Counter = OpTypeStruct %uint\n%counter_type = OpTypePointer Uniform %Counter\n"
            "%counter_cell = OpTypePointer Uniform %uint\n"
            "%primitive = OpVariable %in_uint Input\n%counter = OpVariable %counter_type Uniform\n";
        replace("%positions_in = OpVariable", declarations + (split ? "" :
            "%AtomicPush = OpTypeStruct %uint\n"
            "%atomic_push_type = OpTypePointer PushConstant %AtomicPush\n"
            "%atomic_value_type = OpTypePointer PushConstant %uint\n"
            "%atomic_push = OpVariable %atomic_push_type PushConstant\n") +
            "%positions_in = OpVariable");
        if (ticket_limit) {
            replace("%position_out %color_out %primitive\n", "%position_out %color_out %primitive %tickets\n");
            replace("%void = OpTypeVoid", "OpDecorate %tickets Location 2\n%void = OpTypeVoid");
            replace("%colors_in = OpVariable", "%ticket_array = OpTypeArray %uint %three\n"
                "%in_tickets = OpTypePointer Input %ticket_array\n%tickets = OpVariable %in_tickets Input\n"
                "%ticket_low = OpConstant %uint 300\n%ticket_limit = OpConstant %uint " + std::to_string(ticket_limit) + "\n"
                "%weight_zero = OpConstant %float 0\n%weight_one = OpConstant %float 1\n%colors_in = OpVariable");
            replace("%color = OpLoad %v4 %c\n", "%color = OpLoad %v4 %c\n"
                "%ticket_ptr = OpAccessChain %in_uint %tickets %index\n%ticket = OpLoad %uint %ticket_ptr\n"
                "%ticket_ready = OpUGreaterThanEqual %bool %ticket %ticket_low\n"
                "%ticket_expected = OpULessThan %bool %ticket %ticket_limit\n"
                "%ticket_valid = OpLogicalAnd %bool %ticket_ready %ticket_expected\n"
                "%ticket_weight = OpSelect %float %ticket_valid %weight_one %weight_zero\n"
                "%verified_color = OpVectorTimesScalar %v4 %color %ticket_weight\n");
            replace("OpStore %color_out %color", "OpStore %color_out %verified_color");
        }
        const std::string entry = "%entry = OpLabel\n"
            "%counter_value = OpAccessChain %counter_cell %counter %zero\n";
        if (!split) {
            replace("OpMemberDecorate %InputVertex 0 BuiltIn Position\n",
                    "OpMemberDecorate %InputVertex 0 BuiltIn Position\n"
                    "OpMemberDecorate %InputVertex 1 BuiltIn PointSize\n");
            replace("%InputVertex = OpTypeStruct %v4\n", "%InputVertex = OpTypeStruct %v4 %float\n");
            replace("%entry = OpLabel\n", entry +
                "%value_ptr = OpAccessChain %atomic_value_type %atomic_push %zero\n"
                "%value = OpLoad %uint %value_ptr\n"
                "%old = OpAtomicIAdd %uint %counter_value %one %zero %value\n");
            if (record_primitive_id) {
                replace("OpMemberDecorate %Counter 0 Offset 8\n",
                        "OpMemberDecorate %Counter 0 Offset 8\nOpMemberDecorate %Counter 1 Offset 16\n");
                replace("%Counter = OpTypeStruct %uint\n", "%Counter = OpTypeStruct %uint %uint\n");
                replace("%old = OpAtomicIAdd %uint %counter_value %one %zero %value\n",
                        "%old = OpAtomicIAdd %uint %counter_value %one %zero %value\n"
                        "%id = OpLoad %uint %primitive\n"
                        "%id_counter = OpAccessChain %counter_cell %counter %one\n"
                        "%id_sum = OpAtomicIAdd %uint %id_counter %one %zero %id\n");
            }
            return source;
        }
        replace("%entry = OpLabel\n", entry + "%old = OpAtomicIAdd %uint %counter_value %one %zero %one\n"
            "%primitive_id = OpLoad %uint %primitive\n");
        if (count_complete) {
            replace("OpMemberDecorate %Counter 0 Offset 0\n",
                "OpMemberDecorate %Counter 0 Offset 0\nOpMemberDecorate %Counter 1 Offset 16\n");
            replace("%Counter = OpTypeStruct %uint\n", "%Counter = OpTypeStruct %uint %uint\n");
            replace("%primitive_id = OpLoad %uint %primitive\n",
                "%primitive_id = OpLoad %uint %primitive\n"
                "%incomplete = OpIEqual %bool %primitive_id %one\n"
                "%complete = OpSelect %uint %incomplete %zero %one\n"
                "%complete_cell = OpAccessChain %counter_cell %counter %one\n"
                "%previous_complete = OpAtomicIAdd %uint %complete_cell %one %zero %complete\n");
        }
        replace("%index = OpPhi %uint %zero %entry %next %emit_block",
                "%index = OpPhi %uint %zero %entry %next %after_cut");
        replace("%emit_block = OpLabel\n", "%emit_block = OpLabel\n"
            "%split_primitive = OpIEqual %bool %primitive_id %one\n"
            "%split_vertex = OpIEqual %bool %index %one\n"
            "%split = OpLogicalAnd %bool %split_primitive %split_vertex\n"
            "OpSelectionMerge %after_cut None\nOpBranchConditional %split %cut %after_cut\n"
            "%cut = OpLabel\nOpEndPrimitive\nOpBranch %after_cut\n%after_cut = OpLabel\n");
        return source;
    }
    void run_geometry_raster() {
        const bool feedback = std::getenv("VKFIX_TEST_REPLAY_FEEDBACK");
        auto source = geometry_with_atomic(true);
        if (feedback) {
            source.insert(source.find("OpMemoryModel"), "OpCapability TransformFeedback\n");
            source.insert(source.find('\n', source.find("OpEntryPoint")) + 1, "OpExecutionMode %main Xfb\n");
            source.insert(source.find("OpDecorate %color_out"),
                "OpDecorate %color_out XfbBuffer 0\nOpDecorate %color_out XfbStride 32\nOpDecorate %color_out Offset 16\n");
        }
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_0);
        std::vector<uint32_t> words;
        require(tools.Assemble(source, &words) && tools.Validate(words), "validate geometry raster source");
        vkfix::GeometryStoreProgram program;
        if (!vkfix::lower_geometry_stores(words, "main", 1, program, nullptr, true))
            throw std::runtime_error("geometry raster lowering: " + program.error);
        require(program.input_words == 24 && program.output_words == 8 &&
            program.input_vertices == 3 && program.max_output_vertices == 3, "geometry raster ABI");
        require(feedback ? (program.replay_vertices_per_record == 1 && !program.replay_geometry.empty()) :
                           (program.replay_vertices_per_record == 3 && program.replay_geometry.empty()),
            "only capture-free triangle records can use clipped vertex replay");
        const auto module = [&](const auto& code) {
            VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            info.codeSize = code.size() * sizeof(uint32_t);
            info.pCode = code.data();
            VkShaderModule result{};
            success(vkCreateShaderModule(device, &info, nullptr, &result), "create raster test module");
            shaders.push_back(result);
            return result;
        };
        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT |
                    (feedback ? VK_SHADER_STAGE_GEOMETRY_BIT : VK_SHADER_STAGE_VERTEX_BIT)), nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 1;
        sl.pBindings = bindings;
        success(vkCreateDescriptorSetLayout(device, &sl, nullptr, &set_layout), "create geometry effects layout");
        sl.bindingCount = 2;
        sl.pBindings = bindings + 1;
        success(vkCreateDescriptorSetLayout(device, &sl, nullptr, &empty_layout), "create geometry records layout");
        const VkDescriptorSetLayout layouts[] = {set_layout, empty_layout};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 2;
        li.pSetLayouts = layouts;
        success(vkCreatePipelineLayout(device, &li, nullptr, &layout), "create geometry raster layout");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = layout;
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                    VK_SHADER_STAGE_COMPUTE_BIT, module(program.compute), "main", nullptr};
        success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline), "create geometry kernel");
        constexpr VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        std::vector<VkPipelineShaderStageCreateInfo> stages{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
                module(program.replay_vertex), "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
                shader(geometry_color_fragment), "main", nullptr},
        };
        if (feedback)
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_GEOMETRY_BIT,
                              module(program.replay_geometry), "main", nullptr});
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &format;
        const VkViewport viewport{0, 0, 2, 1, 0, 1};
        const VkRect2D scissor{{0, 0}, {2, 1}};
        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = vs.scissorCount = 1;
        vs.pViewports = &viewport;
        vs.pScissors = &scissor;
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = feedback ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState color_blend{};
        color_blend.colorWriteMask = 15;
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = 1;
        blend.pAttachments = &color_blend;
        VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
        gi.stageCount = uint32_t(std::size(stages));
        gi.pStages = stages.data();
        gi.pVertexInputState = &vi;
        gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vs;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pColorBlendState = &blend;
        gi.layout = layout;
        success(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gi, nullptr, &geometry_replay_pipeline),
            "create geometry graphics replay");

        const float triangles[] = {
            -1, -1, 0, 1,  0, -1, 0, 1, -0.5f, 1, 0, 1, // left positions
             0, 1, 0, 1,   0, 1, 0, 1,   0, 1, 0, 1,     // left colors
             0, -1, 0, 1,  1, -1, 0, 1,  0.5f, 1, 0, 1, // right positions
             1, 0, 0, 1,   1, 0, 0, 1,   1, 0, 0, 1,     // right colors
        };
        uint32_t payload[2 + sizeof(triangles) / sizeof(float)]{2, 0};
        memcpy(payload + 2, triangles, sizeof(triangles));
        const uint32_t zero = 0;
        const auto counter = buffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &zero);
        const auto input = buffer(sizeof(payload), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, payload);
        const auto record_size = 2 * (1 + 3 * 9) * sizeof(uint32_t);
        const auto records = buffer(record_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const auto pixels = buffer(8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        constexpr VkDeviceSize feedback_offset = 16, feedback_size = 6 * 32;
        const auto feedback_output = feedback ?
            buffer(feedback_offset + feedback_size, VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT) : Buffer{};
        const auto target = image(format, 2, 1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 2;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &size;
        success(vkCreateDescriptorPool(device, &pi, nullptr, &descriptors), "create geometry descriptor pool");
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptors;
        ai.descriptorSetCount = 2;
        ai.pSetLayouts = layouts;
        VkDescriptorSet sets[2]{};
        success(vkAllocateDescriptorSets(device, &ai, sets), "allocate geometry raster descriptors");
        const VkDescriptorBufferInfo infos[] = {
            {counter.handle, 0, 4}, {records.handle, 0, record_size}, {input.handle, 0, sizeof(payload)}};
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i)
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[i ? 1 : 0],
                i == 2 ? 1u : 0u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

        VkCommandBufferAllocateInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cmd_info.commandPool = pool;
        cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmd_info.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        success(vkAllocateCommandBuffers(device, &cmd_info, &cmd), "allocate geometry raster command");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        success(vkBeginCommandBuffer(cmd, &begin), "begin geometry raster command");
        transition(cmd, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            feedback ? VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT : VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
            0, 1, &ready, 0, nullptr, 0, nullptr);
        VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = target.view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color.float32[2] = color.clearValue.color.float32[3] = 1;
        VkRenderingInfo render{VK_STRUCTURE_TYPE_RENDERING_INFO};
        render.renderArea = scissor;
        render.layerCount = render.colorAttachmentCount = 1;
        render.pColorAttachments = &color;
        vkCmdBeginRendering(cmd, &render);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, geometry_replay_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &sets[1], 0, nullptr);
        const auto bind_feedback = reinterpret_cast<PFN_vkCmdBindTransformFeedbackBuffersEXT>(
            vkGetDeviceProcAddr(device, "vkCmdBindTransformFeedbackBuffersEXT"));
        const auto begin_feedback = reinterpret_cast<PFN_vkCmdBeginTransformFeedbackEXT>(
            vkGetDeviceProcAddr(device, "vkCmdBeginTransformFeedbackEXT"));
        const auto end_feedback = reinterpret_cast<PFN_vkCmdEndTransformFeedbackEXT>(
            vkGetDeviceProcAddr(device, "vkCmdEndTransformFeedbackEXT"));
        if (feedback) {
            require(bind_feedback && begin_feedback && end_feedback, "look up native replay capture commands");
            bind_feedback(cmd, 0, 1, &feedback_output.handle, &feedback_offset, &feedback_size);
            begin_feedback(cmd, 0, 0, nullptr, nullptr);
        }
        vkCmdDraw(cmd, 2 * program.replay_vertices_per_record, 1, 0, 0);
        if (feedback) end_feedback(cmd, 0, 0, nullptr, nullptr);
        vkCmdEndRendering(cmd);
        transition(cmd, target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {2, 1, 1};
        vkCmdCopyImageToBuffer(cmd, target.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, pixels.handle, 1, &copy);
        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        if (feedback) host.srcAccessMask |= VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
            (feedback ? VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT : 0u),
            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        success(vkEndCommandBuffer(cmd), "end geometry raster command");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit geometry raster");
        success(vkQueueWaitIdle(queue), "wait for geometry raster");
        const uint8_t expected[] = {0, 255, 0, 255, 0, 0, 255, 255};
        const auto* actual = static_cast<const uint8_t*>(pixels.mapped);
        std::printf("Geometry replay pixels: %u,%u,%u,%u | %u,%u,%u,%u\n",
            actual[0], actual[1], actual[2], actual[3], actual[4], actual[5], actual[6], actual[7]);
        require(!memcmp(actual, expected, sizeof(expected)), "geometry replay preserves primitive breaks");
        require(*static_cast<const uint32_t*>(counter.mapped) == 2, "geometry replay must not repeat atomics");
        if (feedback) {
            float expected_feedback[(feedback_offset + feedback_size) / sizeof(float)]{};
            for (uint32_t i = 0; i < 3; ++i) {
                const auto offset = (feedback_offset + 32 * i + 16) / sizeof(float);
                expected_feedback[offset + 1] = expected_feedback[offset + 3] = 1.0f;
            }
            require(!memcmp(feedback_output.mapped, expected_feedback, sizeof(expected_feedback)),
                "capture preserves the application layout and records only the complete triangle");
            std::puts("PASS: geometry replay captures the three emitted vertices at the original offsets and stride");
        }
        std::printf("PASS: geometry replay rasterizes one triangle, skips the split primitive and executes two atomics\n");
    }
    std::string evaluation_with_atomic(uint32_t counter_offset, bool use_push = false) {
        std::string source = vertex_store_tess_evaluation;
        const auto replace = [&](const std::string& from, const std::string& to) {
            const auto where = source.find(from);
            require(where != std::string::npos, "substitute tessellation evaluation fixture");
            source.replace(where, from.size(), to);
        };
        replace("%position_out %color_out\n", "%position_out %color_out %ticket %primitive %patch_size\n");
        replace("%void = OpTypeVoid", "OpDecorate %ticket Location 2\n"
            "OpDecorate %primitive BuiltIn PrimitiveId\nOpDecorate %patch_size BuiltIn PatchVertices\n"
            "OpDecorate %Atomic BufferBlock\nOpMemberDecorate %Atomic 0 Offset " +
            std::to_string(counter_offset) +
            "\nOpDecorate %atomics DescriptorSet 0\nOpDecorate %atomics Binding 0\n%void = OpTypeVoid");
        replace("%tess_coord = OpVariable", "%Atomic = OpTypeStruct %uint\n"
            "%atomic_block = OpTypePointer Uniform %Atomic\n%atomic_field = OpTypePointer Uniform %uint\n"
            "%input_uint = OpTypePointer Input %uint\n%output_uint = OpTypePointer Output %uint\n"
            "%hundred = OpConstant %uint 100\n"
            "%atomics = OpVariable %atomic_block Uniform\n%ticket = OpVariable %output_uint Output\n"
            "%primitive = OpVariable %input_uint Input\n%patch_size = OpVariable %input_uint Input\n"
            "%tess_coord = OpVariable");
        std::string atomic_body = "%previous_ptr = OpAccessChain %atomic_field %atomics %zero\n";
        if (use_push) {
            replace("%void = OpTypeVoid", "OpDecorate %EvalPush Block\n"
                "OpMemberDecorate %EvalPush 0 Offset 8\n%void = OpTypeVoid");
            replace("%Atomic = OpTypeStruct", "%bool = OpTypeBool\n%v4bool = OpTypeVector %bool 4\n"
                "%fzero = OpConstant %float 0\n"
                "%black = OpConstantComposite %v4 %fzero %fzero %fzero %fzero\n"
                "%EvalPush = OpTypeStruct %uint\n%eval_block = OpTypePointer PushConstant %EvalPush\n"
                "%eval_field = OpTypePointer PushConstant %uint\n"
                "%eval_push = OpVariable %eval_block PushConstant\n%Atomic = OpTypeStruct");
            atomic_body += "%delta_ptr = OpAccessChain %eval_field %eval_push %zero\n"
                "%delta = OpLoad %uint %delta_ptr\n"
                "%previous = OpAtomicIAdd %uint %previous_ptr %one %zero %delta\n"
                "%remaining = OpUMod %uint %previous %delta\n%valid = OpIEqual %bool %remaining %zero\n"
                "%mask = OpCompositeConstruct %v4bool %valid %valid %valid %valid\n"
                "%checked = OpSelect %v4 %mask %result %black\nOpStore %color_out %checked\n";
        } else {
            atomic_body += "%previous = OpAtomicIAdd %uint %previous_ptr %one %zero %one\n"
                "OpStore %color_out %result\n";
        }
        replace("OpStore %color_out %result\n", atomic_body +
            "%id = OpLoad %uint %primitive\n%size = OpLoad %uint %patch_size\n"
            "%sized = OpIMul %uint %size %hundred\n"
            "%identified = OpIAdd %uint %id %previous\n"
            "%value = OpIAdd %uint %sized %identified\nOpStore %ticket %value\n");
        return source;
    }

    static void add_shader_feedback(std::string& source, const char* emit) {
        source.insert(source.find("OpMemoryModel"), "OpCapability TransformFeedback\n");
        source.insert(source.find('\n', source.find("OpEntryPoint")), " %feedback_value\nOpExecutionMode %main Xfb");
        source.insert(source.find("OpDecorate"),
            "OpDecorate %feedback_value Location 3\nOpDecorate %feedback_value Flat\n"
            "OpDecorate %feedback_value XfbBuffer 0\nOpDecorate %feedback_value XfbStride 8\n"
            "OpDecorate %feedback_value Offset 4\n");
        source.insert(source.find("%main = OpFunction"),
            "%feedback_ptr = OpTypePointer Output %uint\n"
            "%feedback_constant = OpConstant %uint 79225\n"
            "%feedback_value = OpVariable %feedback_ptr Output\n");
        source.insert(source.find(emit), "OpStore %feedback_value %feedback_constant\n");
    }

    void run_tess_evaluation(bool capture_geometry, bool runtime_geometry, bool composed_geometry, bool evaluation_geometry,
                             bool multiview_geometry, bool multisample, VkFormat depth_format, bool legacy_rendering,
                             bool write_depth, bool resolve_depth) {
        constexpr uint32_t control_set = 1, evaluation_set = 2, instance_location = 2;
        const bool color_capture = std::getenv("VKFIX_TEST_TESS_COLOR_ATLAS");
        const bool incomplete_color_capture = color_capture && std::getenv("VKFIX_TEST_TESS_COLOR_UNFINISHED");
        const bool ambiguous_color_capture = color_capture && std::getenv("VKFIX_TEST_TESS_COLOR_AMBIGUOUS");
        const bool geometry_color = std::getenv("VKFIX_TEST_GEOMETRY_COLOR_ATLAS");
        const bool geometry_collection = geometry_color && std::getenv("VKFIX_TEST_GEOMETRY_COLOR_RECOVER");
        const bool incomplete_geometry_collection = geometry_collection &&
            std::getenv("VKFIX_TEST_GEOMETRY_COLOR_UNFINISHED");
        const auto* dense_geometry = runtime_geometry ? std::getenv("VKFIX_TEST_DENSE_TESS_GEOMETRY") : nullptr;
        const uint32_t dense_level = !dense_geometry ? 2u : !strcmp(dense_geometry, "maximum") ? 64u :
            !strcmp(dense_geometry, "burst") ? 32u :
            !strcmp(dense_geometry, "heavy") ? 12u : 4u;
        require(!dense_geometry || !evaluation_geometry, "dense geometry fixture uses a native evaluation shader");
        constexpr VkFormat atlas_format = VK_FORMAT_R32G32B32A32_UINT;
        require(!color_capture || (!capture_geometry && !runtime_geometry && !multisample && !legacy_rendering),
            "color atlas fixture uses a one-texel capture and simple tessellation replay");
        require(!geometry_color || (capture_geometry && !runtime_geometry && !multisample && !legacy_rendering),
            "geometry atlas fixture uses a single tile and native tessellation capture");
        constexpr uint32_t capacity = 64, first_patch = 7;
        const uint32_t patch_count = capture_geometry ? 2 : 1;
        const uint32_t instances = capture_geometry && !runtime_geometry ? 1 : 2;
        const uint32_t first_instance = runtime_geometry ? 1 : 0;
        const uint32_t layer_count = multiview_geometry ? 3 : 1;
        const uint32_t view_mask = multiview_geometry ? 0b101 : 0;
        const uint32_t active_views = multiview_geometry ? 2 : 1;
        const bool address_byte_draw = runtime_geometry && std::getenv("VKFIX_TEST_ADDRESS_BYTE_COUNT_DRAW");
        const bool byte_count_draw = address_byte_draw || (runtime_geometry && std::getenv("VKFIX_TEST_BYTE_COUNT_DRAW"));
        const bool shader_feedback = runtime_geometry && std::getenv("VKFIX_TEST_SHADER_FEEDBACK");
        require(!shader_feedback || (!byte_count_draw && !multiview_geometry),
            "combined application feedback fixture uses single-view geometry draws");
        const uint32_t active_draws = 5 + uint32_t(byte_count_draw);
        const auto raster_samples = multisample ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
        const bool multisample_depth = depth_format != VK_FORMAT_UNDEFINED;
        require(!resolve_depth || (multiview_geometry && multisample_depth && write_depth),
                "the tessellation depth-resolve fixture requires multiview MSAA depth writes");
        require(!legacy_rendering || (runtime_geometry && multisample_depth && !multiview_geometry),
                "legacy tessellation fixture uses single-view multisample color and depth");
        constexpr uint32_t draw_slots = 3;
        const auto rows_per_view = first_instance + draw_slots * instances;
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_0);
        tools.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char* msg) {
            std::printf("SPIR-V: %s\n", msg);
        });
        auto assemble = [&](const std::string& source) {
            std::vector<uint32_t> words;
            require(tools.Assemble(source, &words) && tools.Validate(words), "validate tessellation fixture SPIR-V");
            return words;
        };
        const auto with_counter = [&](const std::vector<uint32_t>& source, uint32_t byte_offset) {
            std::string text;
            require(tools.Disassemble(source, &text, SPV_BINARY_TO_TEXT_OPTION_NO_HEADER), "disassemble stage counter fixture");
            const auto line = [&](size_t at) {
                require(at != std::string::npos, "locate stage counter fixture instruction");
                const auto start = text.rfind('\n', at);
                return start == std::string::npos ? 0 : start + 1;
            };
            const auto uint_decl = text.find(" = OpTypeInt 32 0");
            require(uint_decl != std::string::npos, "find the stage fixture uint type");
            const auto uint_name = text.substr(text.rfind('%', uint_decl), uint_decl - text.rfind('%', uint_decl));
            const auto cell_decl = text.find(" = OpTypePointer Uniform " + uint_name + "\n");
            const auto cell_name = cell_decl == std::string::npos ? std::string("%fixtureCell") :
                text.substr(text.rfind('%', cell_decl), cell_decl - text.rfind('%', cell_decl));
            text.insert(line(text.find(" = OpType")),
                "OpDecorate %fixtureCounter DescriptorSet 0\nOpDecorate %fixtureCounter Binding 0\n"
                "OpDecorate %fixtureStats BufferBlock\nOpMemberDecorate %fixtureStats 0 Offset " + std::to_string(byte_offset) + "\n");
            text.insert(line(text.find(" = OpFunction ")), (cell_decl == std::string::npos ?
                "%fixtureCell = OpTypePointer Uniform " + uint_name + "\n" : "") +
                "%fixtureStats = OpTypeStruct " + uint_name + "\n"
                "%fixtureBlock = OpTypePointer Uniform %fixtureStats\n"
                "%fixtureZero = OpConstant " + uint_name + " 0\n%fixtureOne = OpConstant " + uint_name + " 1\n"
                "%fixtureCounter = OpVariable %fixtureBlock Uniform\n");
            text.insert(text.find('\n', text.find(" = OpLabel")) + 1,
                "%fixtureWord = OpAccessChain " + cell_name + " %fixtureCounter %fixtureZero\n"
                "%fixturePrev = OpAtomicIAdd " + uint_name + " %fixtureWord %fixtureOne %fixtureZero %fixtureOne\n");
            return assemble(text);
        };
        auto module = [&](const std::vector<uint32_t>& words) {
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = words.size() * sizeof(uint32_t);
            mi.pCode = words.data();
            VkShaderModule out{};
            success(vkCreateShaderModule(device, &mi, nullptr, &out), "create tessellation fixture shader");
            shaders.push_back(out);
            return out;
        };
        const std::vector<vkfix::VertexStoreAttribute> attributes{
            {0, 0, 0, VK_FORMAT_R32G32_SFLOAT, VK_VERTEX_INPUT_RATE_VERTEX},
            {1, 1, 0, VK_FORMAT_R8G8B8A8_UNORM, VK_VERTEX_INPUT_RATE_INSTANCE},
        };
        vkfix::VertexStoreProgram vertices;
        if (!vkfix::lower_vertex_stores(assemble(vertex_store_source), "main", control_set, attributes, vertices))
            throw std::runtime_error(vertices.error);
        vkfix::TessControlStoreProgram control;
        if (!vkfix::lower_tess_control_stores(assemble(vertex_store_tess_control), "main", control_set, 3,
                                              vertices, control, 0, capture_geometry ? UINT32_MAX : instance_location))
            throw std::runtime_error(control.error);

        vkfix::TessEvalStoreProgram evaluation;
        size_t ticket_word = 0;
        if (!capture_geometry) {
            auto evaluation_source = evaluation_with_atomic(0);
            if (ambiguous_color_capture) {
                const std::string spacing = "SpacingEqual";
                evaluation_source.replace(evaluation_source.find(spacing), spacing.size(), "SpacingFractionalOdd");
            }
            if (!vkfix::lower_tess_evaluation_stores(assemble(evaluation_source), "main", evaluation_set,
                                                      instance_location, control, evaluation, 0, 2, false, {},
                                                      UINT32_MAX, false, color_capture ? VkExtent2D{1, 1} : VkExtent2D{}))
                throw std::runtime_error(evaluation.error);
            require(evaluation.output_words == 9 && evaluation.resource_sets == std::vector<uint32_t>{0},
                    "tessellation evaluation output and storage reflection");
            const auto ticket = std::find_if(evaluation.output_interface.begin(), evaluation.output_interface.end(),
                [](const auto& word) { return word.location == 2 && word.component == 0; });
            require(ticket != evaluation.output_interface.end(), "evaluation atomic return output exists");
            ticket_word = size_t(ticket - evaluation.output_interface.begin());
        }

        const auto make_set = [&](uint32_t bindings, const VkShaderStageFlags* flags) {
            std::vector<VkDescriptorSetLayoutBinding> entries(bindings);
            for (uint32_t i = 0; i < bindings; ++i)
                entries[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, flags[i], nullptr};
            VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            di.bindingCount = bindings;
            di.pBindings = entries.data();
            VkDescriptorSetLayout out{};
            success(vkCreateDescriptorSetLayout(device, &di, nullptr, &out), "create tessellation descriptor layout");
            return out;
        };
        const VkShaderStageFlags compute = VK_SHADER_STAGE_COMPUTE_BIT;
        const VkShaderStageFlags control_flags[]{VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                                                  VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT};
        const auto evaluate = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | compute;
        const VkShaderStageFlags eval_flags[]{evaluate | (capture_geometry ? VK_SHADER_STAGE_VERTEX_BIT : 0u),
            evaluate | VK_SHADER_STAGE_FRAGMENT_BIT | (geometry_collection ? VK_SHADER_STAGE_GEOMETRY_BIT : 0u),
            compute, compute};
        const VkShaderStageFlags application_effects = compute | (runtime_geometry ? VK_SHADER_STAGE_GEOMETRY_BIT : 0u) |
            (composed_geometry ? (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) : 0u) |
            (evaluation_geometry ? VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT : 0u);
        set_layout = make_set(1, &application_effects);
        empty_layout = make_set(2, control_flags);
        const auto eval_layout = make_set(color_capture || geometry_collection ? 4 : 3, eval_flags);
        extra_set_layouts.push_back(eval_layout);
        const VkDescriptorSetLayout layouts[]{set_layout, empty_layout, eval_layout};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = uint32_t(std::size(layouts));
        li.pSetLayouts = layouts;
        success(vkCreatePipelineLayout(device, &li, nullptr, &layout), "create tessellation fixture pipeline layout");

        const auto stage = [&](VkShaderStageFlagBits flag, VkShaderModule shader_module) {
            return VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                    nullptr, 0, flag, shader_module, "main", nullptr};
        };
        vkfix::GeometryStoreProgram geometry;
        std::vector<uint32_t> color_evaluation;
        if (capture_geometry && !runtime_geometry) {
            vkfix::GeometryStoreBufferBindings bindings;
            const auto geometry_source = assemble(geometry_with_atomic(true));
            if (geometry_color) bindings.color_tiles = {1, 1};
            if (geometry_collection) {
                bindings.color_texel_binding = 3;
                const auto control_source = assemble(vertex_store_tess_control);
                const auto evaluation_source = assemble(vertex_store_tess_evaluation);
                VkPhysicalDeviceProperties properties{};
                vkGetPhysicalDeviceProperties(physical, &properties);
                std::string error;
                if (!vkfix::build_tess_geometry_color_coordinates({control_source, "main"},
                    {evaluation_source, "main"}, {geometry_source, "main"},
                    properties.limits, color_evaluation, bindings.color_coordinate_location, error))
                    throw std::runtime_error(error);
            }
            if (!vkfix::lower_geometry_stores(geometry_source, "main", evaluation_set,
                    geometry, nullptr, true, {}, vkfix::GeometryStoreInput::TessellatedPrimitives,
                    false, UINT32_MAX, bindings))
                throw std::runtime_error(geometry.error);
            require(geometry.input_words == 24 && geometry.captured_stride == (geometry_collection ? 144u : 112u),
                    "capture uses whole geometry interface words");
        }
        if (!runtime_geometry) {
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = stage(VK_SHADER_STAGE_COMPUTE_BIT, module(capture_geometry ? geometry.compute : evaluation.compute));
            ci.layout = layout;
            success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline), "create evaluation compute");
            if (capture_geometry) {
                ci.stage.module = module(geometry.capture_order);
                success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &vertex_stream_pipeline),
                        "create tessellation capture ordering pipeline");
                if (geometry_collection) {
                    ci.stage.module = module(geometry.compact_color);
                    success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &input_producer_pipeline),
                            "create geometry color collection pipeline");
                    ci.stage.module = module(geometry.verify_color);
                    success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &atlas_verify_pipeline),
                            "create geometry color completion pipeline");
                }
            } else if (color_capture) {
                ci.stage.module = module(evaluation.compact_color);
                success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &vertex_stream_pipeline),
                        "create tessellation atlas compaction pipeline");
                ci.stage.module = module(evaluation.verify_color);
                success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &input_producer_pipeline),
                        "create tessellation atlas completion check");
            }
        }
        constexpr VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        const uint32_t capture_width = geometry_color ? geometry.captured_stride / 16 : 1u;
        const VkRect2D capture_window{{0, 0}, {capture_width, 1}};
        const VkViewport capture_view{0, 0, float(capture_width), 1, 0, 1};
        const VkViewport view{0, 0, 2, 1, 0, 1};
        const VkRect2D window{{0, 0}, {2, 1}};
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = viewport.scissorCount = 1;
        viewport.pViewports = &capture_view;
        viewport.pScissors = geometry_color ? &capture_window : &window;
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        VkPipelineTessellationStateCreateInfo ti{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        ti.patchControlPoints = 3;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = raster_samples;
        VkPipelineColorBlendAttachmentState col{};
        col.colorWriteMask = 15;
        VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        bs.attachmentCount = 1;
        bs.pAttachments = &col;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &format;
        ri.viewMask = view_mask;
        ri.depthAttachmentFormat = depth_format;
        VkPipelineDepthStencilStateCreateInfo depth_state{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth_state.depthTestEnable = depth_state.depthWriteEnable = write_depth;
        depth_state.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineShaderStageCreateInfo stages[]{
            stage(VK_SHADER_STAGE_VERTEX_BIT, module(control.replay_vertex)),
            stage(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, module(control.replay_control)),
            {}, {}, {},
        };
        VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        gi.stageCount = uint32_t(std::size(stages)) - 1;
        gi.pStages = stages;
        gi.pVertexInputState = &vi;
        gi.pInputAssemblyState = &ia;
        gi.pTessellationState = &ti;
        gi.pViewportState = &viewport;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pDepthStencilState = multisample_depth ? &depth_state : nullptr;
        gi.pColorBlendState = &bs;
        gi.layout = layout;
        const VkDynamicState dynamic_states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        if (runtime_geometry) {
            std::string vertex_source = R"(
OpCapability Shader
OpCapability DrawParameters
OpExtension "SPV_KHR_shader_draw_parameters"
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %instance %draw %position %patch_instance
OpDecorate %instance BuiltIn InstanceIndex
OpDecorate %draw BuiltIn DrawIndex
OpDecorate %position BuiltIn Position
OpDecorate %patch_instance Location 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%vec4 = OpTypeVector %float 4
%input_uint = OpTypePointer Input %uint
%output_uint = OpTypePointer Output %uint
%output_vec4 = OpTypePointer Output %vec4
%zero = OpConstant %float 0
%one = OpConstant %float 1
%two = OpConstant %uint 2
%center = OpConstantComposite %vec4 %zero %zero %zero %one
%instance = OpVariable %input_uint Input
%draw = OpVariable %input_uint Input
%position = OpVariable %output_vec4 Output
%patch_instance = OpVariable %output_uint Output
%main = OpFunction %void None %function
%entry = OpLabel
%i = OpLoad %uint %instance
%d = OpLoad %uint %draw
%base = OpIMul %uint %d %two
%row = OpIAdd %uint %i %base
OpStore %position %center
OpStore %patch_instance %row
OpReturn
OpFunctionEnd
)";
            if (multiview_geometry) {
                const auto replace = [&](const std::string& from, const std::string& to) {
                    const auto offset = vertex_source.find(from);
                    require(offset != std::string::npos, "multiview tessellation fixture substitution");
                    vertex_source.replace(offset, from.size(), to);
                };
                replace("OpCapability DrawParameters", "OpCapability DrawParameters\nOpCapability MultiView");
                replace("OpExtension \"SPV_KHR_shader_draw_parameters\"",
                    "OpExtension \"SPV_KHR_shader_draw_parameters\"\nOpExtension \"SPV_KHR_multiview\"");
                replace("%position %patch_instance\n", "%position %patch_instance %view\n");
                replace("OpDecorate %instance", "OpDecorate %view BuiltIn ViewIndex\nOpDecorate %instance");
                replace("%instance = OpVariable", "%rows = OpConstant %uint " + std::to_string(rows_per_view) +
                    "\n%view = OpVariable %input_uint Input\n%instance = OpVariable");
                replace("%row = OpIAdd %uint %i %base", "%local_row = OpIAdd %uint %i %base\n"
                    "%native_view = OpLoad %uint %view\n%view_base = OpIMul %uint %native_view %rows\n"
                    "%row = OpIAdd %uint %local_row %view_base");
            }
            const auto vertex = assemble(vertex_source);
            stages[0] = stage(VK_SHADER_STAGE_VERTEX_BIT, module(composed_geometry ? with_counter(vertex, 4) : vertex));
            if (composed_geometry)
                stages[1] = stage(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, module(with_counter(control.replay_control, 8)));
            stages[2] = stage(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, evaluation_geometry ?
                module(assemble(evaluation_with_atomic(12))) : shader(vertex_store_tess_evaluation));
            const auto ticket_limit = evaluation_geometry ? 301 + 20 * active_draws * active_views : 0;
            auto geometry_shader = geometry_with_atomic(true, false, ticket_limit, shader_feedback);
            if (shader_feedback) add_shader_feedback(geometry_shader, "OpEmitVertex");
            stages[3] = stage(VK_SHADER_STAGE_GEOMETRY_BIT, module(assemble(geometry_shader)));
            stages[4] = stage(VK_SHADER_STAGE_FRAGMENT_BIT, shader(geometry_color_fragment));
            gi.stageCount = uint32_t(std::size(stages));
            dynamic.dynamicStateCount = uint32_t(std::size(dynamic_states));
            dynamic.pDynamicStates = dynamic_states;
            gi.pDynamicState = &dynamic;
        } else if (capture_geometry) {
            stages[2] = stage(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                geometry_collection ? module(color_evaluation) : shader(vertex_store_tess_evaluation));
            stages[3] = stage(VK_SHADER_STAGE_GEOMETRY_BIT, module(geometry.capture_geometry));
            stages[4] = stage(VK_SHADER_STAGE_FRAGMENT_BIT, module(geometry.capture_fragment));
            gi.stageCount = uint32_t(std::size(stages));
            if (!geometry_color) {
                bs.attachmentCount = 0;
                VkSubpassDescription subpass{};
                subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
                VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
                pass.subpassCount = 1;
                pass.pSubpasses = &subpass;
                success(vkCreateRenderPass(device, &pass, nullptr, &render_pass), "create capture render pass");
                VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
                fb.renderPass = render_pass;
                fb.width = fb.height = fb.layers = 1;
                success(vkCreateFramebuffer(device, &fb, nullptr, &framebuffer), "create capture framebuffer");
                gi.pNext = nullptr;
                gi.renderPass = render_pass;
            }
        } else {
            stages[2] = stage(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, module(evaluation.capture));
            stages[3] = stage(VK_SHADER_STAGE_FRAGMENT_BIT, module(evaluation.capture_fragment));
        }
        VkPipelineRenderingCreateInfo capture_rendering = ri;
        if (color_capture || geometry_color) {
            capture_rendering.pColorAttachmentFormats = &atlas_format;
            gi.pNext = &capture_rendering;
        }
        if (!runtime_geometry)
            success(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gi, nullptr, &tess_capture_pipeline),
                "create tessellator capture pipeline");
        if (color_capture || geometry_color) gi.pNext = &ri;
        if (capture_geometry && !runtime_geometry) {
            require(geometry.replay_vertices_per_record == 3 && geometry.replay_geometry.empty(),
                    "fixture uses triangle-list geometry replay");
            stages[0] = stage(VK_SHADER_STAGE_VERTEX_BIT, module(geometry.replay_vertex));
            stages[1] = stage(VK_SHADER_STAGE_FRAGMENT_BIT, shader(geometry_color_fragment));
            gi.stageCount = 2;
            gi.renderPass = VK_NULL_HANDLE;
            gi.pNext = &ri;
            gi.pTessellationState = nullptr;
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            bs.attachmentCount = 1;
        } else if (!runtime_geometry) {
            stages[2] = stage(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, module(evaluation.replay));
            stages[3] = stage(VK_SHADER_STAGE_FRAGMENT_BIT, shader(geometry_color_fragment));
        }
        viewport.pViewports = &view;
        viewport.pScissors = &window;
        if (legacy_rendering) {
            const VkAttachmentDescription attachments[]{
                {0, format, raster_samples, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                {0, depth_format, raster_samples, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
                {0, format, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            };
            const VkAttachmentReference color{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            const VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            const VkAttachmentReference resolve{2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription subpass{};
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1;
            subpass.pColorAttachments = &color;
            subpass.pDepthStencilAttachment = &depth;
            subpass.pResolveAttachments = &resolve;
            VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            pass.attachmentCount = uint32_t(std::size(attachments));
            pass.pAttachments = attachments;
            pass.subpassCount = 1;
            pass.pSubpasses = &subpass;
            success(vkCreateRenderPass(device, &pass, nullptr, &render_pass), "create legacy tessellation application pass");
            gi.renderPass = render_pass;
            gi.pNext = nullptr;
        }
        success(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gi, nullptr, &geometry_replay_pipeline),
            "create tessellation replay pipeline");

        const bool application_feedback = runtime_geometry && std::getenv("VKFIX_TEST_APPLICATION_FEEDBACK");
        constexpr VkDeviceSize feedback_offset = 16, feedback_size = 3 * sizeof(uint32_t);
        Buffer feedback_output{};
        if (application_feedback) {
            require(!multiview_geometry && !legacy_rendering, "application feedback fixture needs single-view dynamic rendering");
            const auto feedback_vertex = stage(VK_SHADER_STAGE_VERTEX_BIT, module(assemble(R"(
OpCapability Shader
OpCapability TransformFeedback
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %index %value %point_size
OpExecutionMode %main Xfb
OpDecorate %index BuiltIn VertexIndex
OpDecorate %point_size BuiltIn PointSize
OpDecorate %value Location 0
OpDecorate %value XfbBuffer 0
OpDecorate %value XfbStride 4
OpDecorate %value Offset 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%input = OpTypePointer Input %uint
%output = OpTypePointer Output %uint
%float_output = OpTypePointer Output %float
%index = OpVariable %input Input
%value = OpVariable %output Output
%point_size = OpVariable %float_output Output
%base = OpConstant %uint 100
%one = OpConstant %float 1
%main = OpFunction %void None %function
%entry = OpLabel
%id = OpLoad %uint %index
%out = OpIAdd %uint %base %id
OpStore %value %out
OpStore %point_size %one
OpReturn
OpFunctionEnd
)")));
            VkPipelineVertexInputStateCreateInfo feedback_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            auto points = ia;
            points.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            auto discard = rs;
            discard.rasterizerDiscardEnable = VK_TRUE;
            auto feedback_ci = gi;
            feedback_ci.stageCount = 1;
            feedback_ci.pStages = &feedback_vertex;
            feedback_ci.pVertexInputState = &feedback_input;
            feedback_ci.pInputAssemblyState = &points;
            feedback_ci.pTessellationState = nullptr;
            feedback_ci.pDynamicState = nullptr;
            feedback_ci.pRasterizationState = &discard;
            success(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &feedback_ci, nullptr, &tess_capture_pipeline),
                "create application transform feedback pipeline");
            feedback_output = buffer(feedback_offset + feedback_size + sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT);
        }

        require(control.patch_interface.size() == 7 && control.vertex_interface.size() == 8,
            "fixture patch stream channels");
        // Per patch: gain and six levels, then three {position, color} records.
        const float patches[]{
            1, 1,1,1,1, 1,1,
            -1,-1,0,1, 0,1,0,1,   0,-1,0,1, 0,1,0,1,   -.5f,1,0,1, 0,1,0,1,
            1, 2,2,2,2, 2,2,
             0,-1,0,1, 1,0,0,1,   1,-1,0,1, 1,0,0,1,    .5f,1,0,1, 1,0,0,1,
        };
        const uint32_t control_header[]{patch_count, 0, 3 * patch_count, instances};
        const uint32_t initial_atomic[5]{};
        const auto atomic = buffer(sizeof(initial_atomic), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, initial_atomic);
        std::vector<float> patch_words(std::begin(patches), std::end(patches));
        if (dense_geometry) {
            constexpr size_t patch_stride = 7 + 3 * 8;
            std::fill_n(patch_words.begin() + patch_stride + 1, 6, float(dense_level));
        }
        if (ambiguous_color_capture) {
            for (size_t i = 0; i < control.patch_interface.size(); ++i)
                if (control.patch_interface[i].builtin == spv::BuiltInTessLevelOuter)
                    patch_words[i] = 3.0f;
        }
        if (geometry_color && !geometry_collection) {
            // One triangle per patch makes the winner's full payload known.
            constexpr size_t patch_stride = 7 + 3 * 8;
            std::fill_n(patch_words.begin() + patch_stride + 1, 6, 1.0f);
        } else if (geometry_collection) {
            // The second patch's triangles have identical application outputs.
            // Their native tessellation coordinates still identify each one.
            constexpr size_t patch_stride = 7 + 3 * 8;
            const float position[]{0, -1, 0, 1};
            for (uint32_t vertex = 0; vertex < 3; ++vertex)
                memcpy(patch_words.data() + patch_stride + 7 + vertex * 8, position, sizeof(position));
        }
        if (runtime_geometry) {
            auto layout_patches = patch_words;
            if (resolve_depth) {
                // Cover every sample of the left pixel, including sample zero.
                const float triangle[][2]{{-4, -4}, {0, -4}, {0, 8}};
                for (uint32_t vertex = 0; vertex < 3; ++vertex)
                    memcpy(layout_patches.data() + 7 + vertex * 8, triangle[vertex], sizeof(triangle[vertex]));
                patch_words = layout_patches;
            }
            for (uint32_t i = 1; i < rows_per_view * layer_count; ++i)
                patch_words.insert(patch_words.end(), layout_patches.begin(), layout_patches.end());
            const float instance_colors[draw_slots][3]{{1,1,0}, {0,1,1}, {1,0,1}};
            for (uint32_t layer = 0; layer < layer_count; ++layer) for (uint32_t draw = 0; draw < draw_slots; ++draw) {
                const auto row = layer * rows_per_view + first_instance + (draw + 1) * instances - 1;
                const auto last = row * std::size(patches);
                const auto* palette = instance_colors[(draw + layer / 2) % draw_slots];
                for (uint32_t vertex = 0; vertex < 3; ++vertex)
                    memcpy(patch_words.data() + last + 7 + vertex * 8 + 4, palette, sizeof(instance_colors[draw]));
            }
            if (write_depth && multiview_geometry) {
                const auto first_view_two = (2 * rows_per_view + first_instance) * std::size(patches);
                for (uint32_t vertex = 0; vertex < 3; ++vertex)
                    memcpy(patch_words.data() + first_view_two + 7 + vertex * 8 + 4, instance_colors[2], sizeof(instance_colors[2]));
            }
        }
        const auto patch_size = patch_words.size() * sizeof(float);
        const auto patch_data = buffer(patch_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, patch_words.data());
        const auto patch_header = buffer(sizeof(control_header), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, control_header);
        const VkDeviceSize sample_header = capture_geometry ? sizeof(vkfix::GeometryStoreCaptureHeader) + patch_count * sizeof(uint32_t) :
                                                             sizeof(vkfix::TessEvalCaptureHeader);
        const VkDeviceSize sample_bytes = capacity * (capture_geometry ? geometry.captured_stride :
                                                                        sizeof(vkfix::TessEvalCaptureSample));
        const auto samples = buffer(sample_header + sample_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            (capture_geometry || color_capture ? VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT : 0u));
        const auto atlas_pixels = color_capture || geometry_color ?
            buffer(16 * capture_width, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) : Buffer{};
        const auto atlas = color_capture || geometry_color ?
            image(atlas_format, capture_width, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) : Image{};
        if (capture_geometry) {
            const vkfix::GeometryStoreCaptureHeader header{0, 0, capacity, patch_count, patch_count};
            memset(samples.mapped, 0, sample_header);
            memcpy(samples.mapped, &header, sizeof(header));
        } else {
            const vkfix::TessEvalCaptureHeader header{0, capacity, patch_count, instances, first_patch};
            memcpy(samples.mapped, &header, sizeof(header));
        }
        const auto geometry_record_words = 1 + geometry.max_output_vertices * (1 + geometry.output_words);
        const auto evaluated_size = capacity * (capture_geometry ? geometry_record_words : evaluation.output_words) * sizeof(uint32_t);
        const auto evaluated = buffer(evaluated_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const auto pixels = buffer(8 * layer_count, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        const auto target = image(format, 2, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            (multiview_geometry && !multisample ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0u), raster_samples, layer_count);
        const auto resolved = multisample ? image(format, 2, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SAMPLE_COUNT_1_BIT, layer_count) : target;
        const auto depth = multisample_depth ? image(depth_format, 2, 1, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            raster_samples, layer_count, VK_IMAGE_ASPECT_DEPTH_BIT) : Image{};
        const auto resolved_depth = resolve_depth ? image(depth_format, 2, 1, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SAMPLE_COUNT_1_BIT, layer_count,
            VK_IMAGE_ASPECT_DEPTH_BIT) : Image{};
        const auto depth_texel_bytes = depth_format == VK_FORMAT_D16_UNORM ? sizeof(uint16_t) : sizeof(float);
        const auto depth_pixels = resolve_depth ? buffer(2 * layer_count * depth_texel_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT) : Buffer{};
        if (legacy_rendering) {
            const VkImageView views[]{target.view, depth.view, resolved.view};
            VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fb.renderPass = render_pass;
            fb.attachmentCount = uint32_t(std::size(views));
            fb.pAttachments = views;
            fb.width = 2;
            fb.height = fb.layers = 1;
            success(vkCreateFramebuffer(device, &fb, nullptr, &framebuffer), "create legacy tessellation application framebuffer");
        }

        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, color_capture || geometry_collection ? 7u : 6u};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 3;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &pool_size;
        success(vkCreateDescriptorPool(device, &pi, nullptr, &descriptors), "allocate tessellation descriptor pool");
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptors;
        ai.descriptorSetCount = 3;
        ai.pSetLayouts = layouts;
        VkDescriptorSet sets[3]{};
        success(vkAllocateDescriptorSets(device, &ai, sets), "allocate tessellation fixture descriptors");
        const VkDescriptorBufferInfo infos[]{
            {atomic.handle, 0, sizeof(initial_atomic)}, {patch_data.handle, 0, patch_size},
            {patch_header.handle, 0, sizeof(control_header)}, {evaluated.handle, 0, evaluated_size},
            {samples.handle, 0, sample_header + sample_bytes}, {patch_data.handle, 0, patch_size},
        };
        VkWriteDescriptorSet writes[std::size(infos)]{};
        for (uint32_t i = 0; i < std::size(writes); ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                sets[i == 0 ? 0 : i < 3 ? control_set : evaluation_set],
                i == 0 ? 0 : i < 3 ? i - 1 : i - 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                nullptr, &infos[i], nullptr};
        }
        vkUpdateDescriptorSets(device, uint32_t(std::size(writes)), writes, 0, nullptr);
        if (color_capture || geometry_collection) {
            const VkDescriptorBufferInfo atlas_info{atlas_pixels.handle, 0, 16 * capture_width};
            const VkWriteDescriptorSet atlas_write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[evaluation_set],
                3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atlas_info, nullptr};
            vkUpdateDescriptorSets(device, 1, &atlas_write, 0, nullptr);
        }
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = pool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        success(vkAllocateCommandBuffers(device, &ca, &cmd), "allocate evaluation command buffer");
        VkCommandBufferBeginInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        success(vkBeginCommandBuffer(cmd, &cb), "begin evaluation command buffer");
        if (multisample)
            transition(cmd, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        if (multisample_depth)
            transition(cmd, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        if (resolve_depth) {
            transition(cmd, resolved_depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
            const VkClearDepthStencilValue sentinel{0.0f, 0};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layer_count};
            vkCmdClearDepthStencilImage(cmd, resolved_depth.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &sentinel, 1, &range);
            transition(cmd, resolved_depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT);
        }
        if (multiview_geometry) {
            transition(cmd, resolved, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            const VkClearColorValue red{{1.0f, 0.0f, 0.0f, 1.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layer_count};
            vkCmdClearColorImage(cmd, resolved.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &red, 1, &range);
            transition(cmd, resolved, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        } else {
            transition(cmd, resolved, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        }
        VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = target.view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color.float32[2] = color.clearValue.color.float32[3] = 1;
        if (multisample) {
            color.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            color.resolveImageView = resolved.view;
            color.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkRenderingAttachmentInfo depth_attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth_attachment.imageView = depth.view;
        depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_attachment.clearValue.depthStencil.depth = 1.0f;
        if (resolve_depth) {
            depth_attachment.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            depth_attachment.resolveImageView = resolved_depth.view;
            depth_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        VkRenderingInfo render{VK_STRUCTURE_TYPE_RENDERING_INFO};
        render.renderArea = window;
        render.layerCount = 1;
        render.colorAttachmentCount = 1;
        render.pColorAttachments = &color;
        render.viewMask = view_mask;
        render.pDepthAttachment = multisample_depth ? &depth_attachment : nullptr;
        const auto barrier = [&](VkPipelineStageFlags src, VkPipelineStageFlags dst,
                                 VkAccessFlags src_access, VkAccessFlags dst_access) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = src_access;
            b.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
        };
        const auto read_pixels = [&] {
            transition(cmd, resolved, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layer_count};
            copy.imageExtent = {2, 1, 1};
            vkCmdCopyImageToBuffer(cmd, resolved.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, pixels.handle, 1, &copy);
        };
        if (runtime_geometry) {
            const auto draw_bytes = reinterpret_cast<PFN_vkCmdDrawIndirectByteCountEXT>(
                vkGetDeviceProcAddr(device, "vkCmdDrawIndirectByteCountEXT"));
            const auto draw_bytes_address = reinterpret_cast<PFN_vkCmdDrawIndirectByteCount2EXT>(
                vkGetDeviceProcAddr(device, "vkCmdDrawIndirectByteCount2EXT"));
            Buffer byte_counter{};
            VkDeviceAddress counter_address = 0;
            if (byte_count_draw) {
                require((address_byte_draw ? draw_bytes_address != nullptr : draw_bytes != nullptr) &&
                    !write_depth && !multiview_geometry, "byte-count fixture needs a single-view color pass");
                const uint32_t bytes[]{UINT32_MAX, 56, 0};
                byte_counter = buffer(sizeof(bytes), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    (address_byte_draw ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u));
                vkCmdUpdateBuffer(cmd, byte_counter.handle, 0, sizeof(bytes), bytes);
                if (address_byte_draw) {
                    const auto get_address = reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(
                        vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddressKHR"));
                    const VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, byte_counter.handle};
                    require(get_address && (counter_address = get_address(device, &info)), "obtain real byte counter device address");
                }
            }
            const auto bind_feedback = reinterpret_cast<PFN_vkCmdBindTransformFeedbackBuffersEXT>(
                vkGetDeviceProcAddr(device, "vkCmdBindTransformFeedbackBuffersEXT"));
            const auto begin_feedback = reinterpret_cast<PFN_vkCmdBeginTransformFeedbackEXT>(
                vkGetDeviceProcAddr(device, "vkCmdBeginTransformFeedbackEXT"));
            const auto end_feedback = reinterpret_cast<PFN_vkCmdEndTransformFeedbackEXT>(
                vkGetDeviceProcAddr(device, "vkCmdEndTransformFeedbackEXT"));
            if (application_feedback) {
                require(bind_feedback && begin_feedback && end_feedback, "look up application transform feedback commands");
                bind_feedback(cmd, 0, 1, &feedback_output.handle, &feedback_offset, &feedback_size);
            }
            const uint16_t indices[]{0, 1, 2, 3, 4, 5};
            const auto index = buffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices);
            const VkDrawIndirectCommand indirect_args[]{
                {6, instances, 0, first_instance}, {0, instances, 0, first_instance}, {6, instances, 0, first_instance},
            };
            const VkDrawIndexedIndirectCommand indexed_args[]{
                {0, instances, 0, 0, first_instance}, {6, instances, 0, 0, first_instance}, {6, instances, 0, 0, first_instance},
            };
            const uint32_t count = 2;
            const auto indirect = buffer(sizeof(indirect_args), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            const auto indexed_indirect = buffer(sizeof(indexed_args), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            const auto counter = buffer(sizeof(count), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            vkCmdUpdateBuffer(cmd, indirect.handle, 0, sizeof(indirect_args), indirect_args);
            vkCmdUpdateBuffer(cmd, indexed_indirect.handle, 0, sizeof(indexed_args), indexed_args);
            vkCmdUpdateBuffer(cmd, counter.handle, 0, sizeof(count), &count);
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            const auto baseline = vertex_stats(device);
            constexpr uint32_t start_feedback = 8;
            constexpr VkDeviceSize output_base = 16, counter_offset = 0;
            const auto maximum_vertices = 5 * instances * 7 * 3;
            const VkDeviceSize output_bytes = start_feedback + maximum_vertices * 8 + 16;
            const auto stage_feedback_output = shader_feedback ?
                buffer(output_base + output_bytes, VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT) : Buffer{};
            const auto stage_feedback_initial = shader_feedback ?
                buffer(sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT, &start_feedback) : Buffer{};
            const auto stage_feedback_final = shader_feedback ?
                buffer(sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT) : Buffer{};
            if (occlusion) {
                require(!multiview_geometry && !multisample && !write_depth,
                    "geometry occlusion fixture uses one sample and one view without depth tests");
                vkCmdResetQueryPool(cmd, occlusion, 0, 2);
                vkCmdBeginQuery(cmd, occlusion, 0, VK_QUERY_CONTROL_PRECISE_BIT);
            }
            if (legacy_rendering) {
                const VkClearValue clears[]{color.clearValue, depth_attachment.clearValue, {}};
                VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                begin.renderPass = render_pass;
                begin.framebuffer = framebuffer;
                begin.renderArea = window;
                begin.clearValueCount = uint32_t(std::size(clears));
                begin.pClearValues = clears;
                vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
            } else {
                vkCmdBeginRendering(cmd, &render);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, geometry_replay_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets, 0, nullptr);
            vkCmdSetViewport(cmd, 0, 1, &view);
            vkCmdSetScissor(cmd, 0, 1, &window);
            if (shader_feedback) {
                require(bind_feedback && begin_feedback && end_feedback && !application_feedback,
                    "look up the application capture commands for combined stages");
                bind_feedback(cmd, 0, 1, &stage_feedback_output.handle, &output_base, &output_bytes);
                begin_feedback(cmd, 0, 1, &stage_feedback_initial.handle, &counter_offset);
            }
            vkCmdDraw(cmd, 6, instances, 0, first_instance);
            vkCmdBindIndexBuffer(cmd, index.handle, 0, VK_INDEX_TYPE_UINT16);
            vkCmdDrawIndexed(cmd, 6, instances, 0, 0, first_instance);
            vkCmdDrawIndirect(cmd, indirect.handle, 0, uint32_t(std::size(indirect_args)), sizeof(VkDrawIndirectCommand));
            vkCmdDrawIndexedIndirectCountKHR(cmd, indexed_indirect.handle, 0, counter.handle, 0,
                uint32_t(std::size(indexed_args)), sizeof(VkDrawIndexedIndirectCommand));
            if (byte_count_draw) {
                // (56 - 4) / 8 rounds down to six vertices. The second draw
                // has fewer bytes than the subtraction and must produce none.
                if (address_byte_draw) {
                    VkBindTransformFeedbackBuffer2InfoEXT info{VK_STRUCTURE_TYPE_BIND_TRANSFORM_FEEDBACK_BUFFER_2_INFO_EXT,
                        nullptr, {counter_address + 4, 4}, VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR};
                    draw_bytes_address(cmd, instances, first_instance + instances, &info, 4, 8);
                    info.addressRange.address += 4;
                    draw_bytes_address(cmd, instances, first_instance, &info, 4, 8);
                } else {
                    draw_bytes(cmd, instances, first_instance + instances, byte_counter.handle, 4, 4, 8);
                    draw_bytes(cmd, instances, first_instance, byte_counter.handle, 8, 4, 8);
                }
            }
            if (application_feedback) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tess_capture_pipeline);
                begin_feedback(cmd, 0, 0, nullptr, nullptr);
                vkCmdDraw(cmd, 4, 1, 0, 0);
                end_feedback(cmd, 0, 0, nullptr, nullptr);
            }
            if (shader_feedback) end_feedback(cmd, 0, 1, &stage_feedback_final.handle, &counter_offset);
            if (legacy_rendering) vkCmdEndRenderPass(cmd);
            else vkCmdEndRendering(cmd);
            if (occlusion) {
                vkCmdEndQuery(cmd, occlusion, 0);
                vkCmdBeginQuery(cmd, occlusion, 1, VK_QUERY_CONTROL_PRECISE_BIT);
                vkCmdEndQuery(cmd, occlusion, 1);
            }
            read_pixels();
            if (resolve_depth) {
                transition(cmd, resolved_depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, layer_count};
                copy.imageExtent = {2, 1, 1};
                vkCmdCopyImageToBuffer(cmd, resolved_depth.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depth_pixels.handle, 1, &copy);
            }
            barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
            success(vkEndCommandBuffer(cmd), "end tessellated geometry application commands");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit tessellated geometry application commands");
            success(vkQueueWaitIdle(queue), "wait for tessellated geometry application replay");
            if (occlusion) {
                uint64_t counts[2][2]{};
                success(vkGetQueryPoolResults(device, occlusion, 0, 2, sizeof(counts), counts, sizeof(counts[0]),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT),
                        "read tessellated geometry occlusion samples");
                // The geometry shader cuts every primitive from patch one.
                // Patch zero contributes a triangle covering one pixel per instance.
                const auto expected = uint64_t(active_draws) * instances;
                std::printf("Geometry occlusion samples: %llu expected %llu, empty query: %llu\n",
                    (unsigned long long)counts[0][0], (unsigned long long)expected, (unsigned long long)counts[1][0]);
                require(counts[0][0] == expected && counts[0][1] && counts[1][0] == 0 && counts[1][1],
                        "only replayed application triangles contribute to occlusion queries");
            }
            const auto* atomics = static_cast<const uint32_t*>(atomic.mapped);
            if (shader_feedback) {
                const auto captured_vertices = 3 * atomics[4];
                require(captured_vertices > 0 && captured_vertices <= maximum_vertices, "geometry emitted complete application primitives");
                const auto captured_bytes = *static_cast<const uint32_t*>(stage_feedback_final.mapped);
                const auto* payload = static_cast<const uint32_t*>(stage_feedback_output.mapped);
                std::vector<uint32_t> expected((output_base + output_bytes) / sizeof(uint32_t));
                for (uint32_t i = 0; i < captured_vertices; ++i)
                    expected[(output_base + start_feedback + i * 8 + 4) / sizeof(uint32_t)] = 79225;
                std::printf("Combined stage feedback bytes: %u expected %u\n", captured_bytes, start_feedback + captured_vertices * 8);
                require(captured_bytes == start_feedback + captured_vertices * 8 &&
                        !memcmp(payload, expected.data(), expected.size() * sizeof(uint32_t)),
                    "combined application capture preserves counter and data through both private passes");
                std::puts("PASS: application capture survives private tessellation and geometry capture");
            }
            if (application_feedback) {
                const uint32_t expected_feedback[]{0, 0, 0, 0, 100, 101, 102, 0};
                require(!memcmp(feedback_output.mapped, expected_feedback, sizeof(expected_feedback)),
                    "private tessellation capture restores the application transform feedback buffer, offset and range");
                std::puts("PASS: native application transform feedback binding survives both private captures");
            }
            std::printf("Application atomics: vertex %u, tessellation control %u, tessellation evaluation %u, geometry %u\n",
                        atomics[1], atomics[2], atomics[3], atomics[0]);
            // The first patch has one triangle; the second uses uniform even tessellation levels.
            const auto triangles = 1 + 3 * dense_level * dense_level / 2;
            require(atomics[0] == active_draws * triangles * instances * active_views,
                "only active direct and indirect draws execute geometry effects");
            if (composed_geometry)
                require(atomics[1] == active_draws * 6 * instances * active_views &&
                        atomics[2] == active_draws * 6 * instances * active_views,
                        "vertex and tessellation control execute once before geometry replay");
            if (evaluation_geometry)
                require(atomics[3] == active_draws * 10 * instances * active_views, "tessellation evaluation runs once per captured coordinate and view");
            // With LESS and depth writes enabled, the first instance's green
            // triangle wins. Subsequent instances are at the same depth.
            const uint8_t expected[]{0, 255, uint8_t(write_depth ? 0 : 255), 255, 0, 0, 255, 255};
            const auto* actual = static_cast<const uint8_t*>(pixels.mapped);
            std::printf("Application replay pixels: %u,%u,%u,%u / %u,%u,%u,%u\n", actual[0], actual[1], actual[2], actual[3],
                        actual[4], actual[5], actual[6], actual[7]);
            const auto matching = [&](const uint8_t* layer, const uint8_t* colors) {
                if (!multisample) return !memcmp(layer, colors, 8);
                return (layer[0] != 0) == (colors[0] != 0) && (layer[1] != 0) == (colors[1] != 0) &&
                    (layer[2] == 255) == (colors[2] == 255) && layer[3] == 255 && !memcmp(layer + 4, colors + 4, 4);
            };
            if (multiview_geometry) {
                const uint8_t red[]{255, 0, 0, 255, 255, 0, 0, 255};
                const uint8_t magenta[]{255, 0, 255, 255, 0, 0, 255, 255};
                require(matching(actual, expected), "view zero rasterizes its own triangle");
                require(!memcmp(actual + 8, red, sizeof(red)), "inactive view keeps both sentinel pixels");
                require(matching(actual + 16, magenta), "view two rasterizes its magenta triangle");
                std::puts("PASS: sparse multiview writes distinct layers and preserves the inactive layer");
            } else {
                require(matching(actual, expected), "runtime replay preserves ordered color and depth across capture passes");
            }
            if (resolve_depth) {
                const auto depth_at = [&](uint32_t pixel) {
                    return depth_format == VK_FORMAT_D16_UNORM ?
                        static_cast<const uint16_t*>(depth_pixels.mapped)[pixel] / 65535.0f :
                        static_cast<const float*>(depth_pixels.mapped)[pixel];
                };
                for (uint32_t layer = 0; layer < layer_count; ++layer)
                    require(depth_at(2 * layer) == 0.0f && depth_at(2 * layer + 1) == (layer == 1 ? 0.0f : 1.0f),
                            "sample-zero depth resolves into the correct array layer");
                std::puts("PASS: sparse views resolve sample-zero depth and leave inactive depth untouched");
            }
            const auto recorded = vertex_stats(device);
            require(recorded.total_draws == baseline.total_draws + active_views *
                    (2 + std::size(indirect_args) + std::size(indexed_args) + (byte_count_draw ? 2 : 0)),
                    "all application draw records use the emulation entry points");
            if (!composed_geometry)
                require(recorded.live_draws == baseline.live_draws + 2, "direct and indirect draws each reuse their capture allocation");
            success(vkResetCommandBuffer(cmd, 0), "reset tessellated geometry application commands");
            require(vertex_stats(device).scratch_bytes == baseline.scratch_bytes, "command reset retires tessellated geometry scratch");
            if (byte_count_draw)
                std::puts("PASS: GPU byte counters round down, clamp underflow and preserve firstInstance");
            std::puts("PASS: application direct and indexed draws, including counted indirect, replay tessellated geometry atomics and pixels");
            return;
        }
        if (geometry_color && !geometry_collection) {
            transition(cmd, atlas, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            color.imageView = atlas.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo capture{VK_STRUCTURE_TYPE_RENDERING_INFO};
            capture.renderArea = capture_window;
            capture.layerCount = capture.colorAttachmentCount = 1;
            capture.pColorAttachments = &color;
            vkCmdBeginRendering(cmd, &capture);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tess_capture_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, control_set, 1, &sets[control_set], 0, nullptr);
            vkCmdDraw(cmd, 3 * patch_count, 1, 0, 0);
            vkCmdEndRendering(cmd);
            transition(cmd, atlas, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {capture_width, 1, 1};
            vkCmdCopyImageToBuffer(cmd, atlas.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, atlas_pixels.handle, 1, &copy);
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
            success(vkEndCommandBuffer(cmd), "end geometry color atlas capture");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit geometry color atlas capture");
            success(vkQueueWaitIdle(queue), "wait for geometry color atlas capture");

            const auto* words = static_cast<const uint32_t*>(atlas_pixels.mapped);
            std::vector<std::array<float, 4>> positions;
            const float red[]{1, 0, 0, 1};
            for (uint32_t vertex = 0; vertex < 3; ++vertex) {
                std::array<float, 4> position{};
                memcpy(position.data(), words + 3 + vertex * 4, sizeof(position));
                positions.push_back(position);
                require(!memcmp(words + 15 + vertex * 4, red, sizeof(red)),
                    "every color packet belongs to the same winning primitive");
            }
            std::vector<std::array<float, 4>> expected{{0,-1,0,1}, {1,-1,0,1}, {.5f,1,0,1}};
            std::sort(positions.begin(), positions.end());
            std::sort(expected.begin(), expected.end());
            require(words[0] == 2 && words[1] == 0 && positions == expected,
                "geometry color atlas preserves the winning patch and the exact three vertices");
            std::printf("PASS: %u color packets retain both metadata and every vertex of the winning primitive\n", capture_width);
            return;
        }
        if (geometry_collection) {
            VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            color.imageView = atlas.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo capture{VK_STRUCTURE_TYPE_RENDERING_INFO};
            capture.renderArea = capture_window;
            capture.layerCount = capture.colorAttachmentCount = 1;
            capture.pColorAttachments = &color;
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {capture_width, 1, 1};
            const uint32_t collection_passes = incomplete_geometry_collection ? 1u : 7u;
            for (uint32_t pass = 0; pass <= collection_passes; ++pass) {
                transition(cmd, atlas, pass ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pass ? VK_ACCESS_TRANSFER_READ_BIT : 0u,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                vkCmdBeginRendering(cmd, &capture);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tess_capture_pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, control_set, 2,
                    &sets[control_set], 0, nullptr);
                vkCmdDraw(cmd, 3 * patch_count, instances, 0, 0);
                vkCmdEndRendering(cmd);
                transition(cmd, atlas, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdCopyImageToBuffer(cmd, atlas.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, atlas_pixels.handle, 1, &copy);
                barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                    pass == collection_passes ? atlas_verify_pipeline : input_producer_pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, evaluation_set, 1,
                    &sets[evaluation_set], 0, nullptr);
                vkCmdDispatch(cmd, 1, 1, 1);
                barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
        }
        if (capture_geometry) {
            if (!geometry_collection) {
                VkRenderPassBeginInfo capture{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                capture.renderPass = render_pass;
                capture.framebuffer = framebuffer;
                capture.renderArea.extent = {1, 1};
                vkCmdBeginRenderPass(cmd, &capture, VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tess_capture_pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, control_set, 2, &sets[control_set], 0, nullptr);
                vkCmdDraw(cmd, 3 * patch_count, instances, 0, 0);
                vkCmdEndRenderPass(cmd);
                barrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vertex_stream_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 3, sets, 0, nullptr);
            vkCmdDispatch(cmd, 1, 1, 1);
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdDispatchIndirect(cmd, samples.handle, offsetof(vkfix::GeometryStoreCaptureHeader, dispatch));
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            vkCmdBeginRendering(cmd, &render);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, geometry_replay_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, evaluation_set, 1, &sets[evaluation_set], 0, nullptr);
            vkCmdDrawIndirect(cmd, samples.handle, offsetof(vkfix::GeometryStoreCaptureHeader, draw), 1, sizeof(VkDrawIndirectCommand));
            vkCmdEndRendering(cmd);
            read_pixels();
            barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
            success(vkEndCommandBuffer(cmd), "end tessellated geometry capture");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit tessellated geometry capture");
            success(vkQueueWaitIdle(queue), "wait for tessellated geometry capture");
            const auto& header = *static_cast<const vkfix::GeometryStoreCaptureHeader*>(samples.mapped);
            const uint32_t captured = header.primitive_count;
            if (incomplete_geometry_collection) {
                require(captured == 1 && header.overflow && header.dispatch.x == 0 && header.draw.vertexCount == 0 &&
                    *static_cast<const uint32_t*>(atomic.mapped) == 0,
                    "unfinished geometry capture disables both compute and raster replay");
                std::puts("PASS: unfinished geometry color collection runs no replay side effects");
                return;
            }
            std::printf("Tessellation capture: %u primitives, geometry atomics: %u\n", captured,
                        *static_cast<const uint32_t*>(atomic.mapped));
            require(captured > 2 && captured <= capacity, "native tessellator produced complete primitive records");
            if (geometry_collection) {
                require(captured == 7 && !header.overflow && *static_cast<const uint32_t*>(atlas_pixels.mapped) == 0,
                    "geometry color collection converges with every equal-payload primitive present");
                std::puts("PASS: geometry color collection recovers every colliding primitive with identical payloads");
            }
            require(*static_cast<const uint32_t*>(atomic.mapped) == captured, "one geometry effect per captured primitive");
            require(header.dispatch.x == (captured + vkfix::kVertexStoreWorkGroupSize - 1) / vkfix::kVertexStoreWorkGroupSize &&
                        header.dispatch.y == geometry.invocation_count && header.dispatch.z == 1 &&
                        header.draw.vertexCount == 3 * captured && header.draw.instanceCount == 1,
                    "indirect commands cover the captured primitives exactly");
            const auto* offsets = static_cast<const uint32_t*>(samples.mapped) + sizeof(header) / sizeof(uint32_t);
            require(offsets[0] == 0 && offsets[1] == 1, "prefix offsets place the first patch before the second");
            const auto* words = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(samples.mapped) + sample_header);
            const auto* records = static_cast<const uint32_t*>(evaluated.mapped);
            uint32_t first_patch_primitives = 0;
            for (uint32_t i = 0; i < captured; ++i) {
                const auto* record = words + i * (geometry.captured_stride / sizeof(uint32_t));
                const auto patch = record[0];
                require(patch < patch_count, "capture preserves patch identity");
                first_patch_primitives += patch == 0;
                const auto* payload = record + sizeof(vkfix::GeometryStoreCaptureRecord) / sizeof(uint32_t);
                for (uint32_t vertex = 0; vertex < 3; ++vertex) {
                    const auto* vertex_color = payload + 12 + 4 * vertex;
                    require(vertex_color[0] == (patch ? 0x3f800000u : 0u) &&
                            vertex_color[1] == (patch ? 0u : 0x3f800000u),
                            "capture preserves tessellation output for all geometry inputs");
                }
                const auto* emitted = records + i * geometry_record_words;
                require(emitted[0] == 3 && emitted[2 + geometry.output_words] == (i ? 1u : 0u),
                        "geometry emit records preserve patch order and primitive breaks");
            }
            require(first_patch_primitives == 1, "capture preserves the differently subdivided patches");
            const uint8_t expected[]{0, 255, 0, 255, 0, 0, 255, 255};
            require(!memcmp(pixels.mapped, expected, sizeof(expected)), "indirect replay preserves the intact triangle and primitive breaks");
            std::printf("PASS: captured %u native tessellation primitives, ran geometry atomics and replayed in patch order\n", captured);
            return;
        }
        const auto capture_samples = [&](const VkRenderingInfo& destination) {
            vkCmdBeginRendering(cmd, &destination);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tess_capture_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, control_set, 2, &sets[control_set],
                0, nullptr);
            vkCmdDraw(cmd, 3, instances, 0, 0);
            vkCmdEndRendering(cmd);
        };
        if (color_capture) {
            VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            attachment.imageView = atlas.view;
            attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            auto capture = render;
            capture.renderArea.extent = {1, 1};
            capture.pColorAttachments = &attachment;
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {1, 1, 1};
            // The fixture has two patches' worth of points and deliberately
            // puts them all in one texel. A final empty pass proves convergence.
            const uint32_t collection_passes = incomplete_color_capture ? 2u : 11u;
            for (uint32_t pass = 0; pass <= collection_passes; ++pass) {
                transition(cmd, atlas, pass ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pass ? VK_ACCESS_TRANSFER_READ_BIT : 0u,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                capture_samples(capture);
                transition(cmd, atlas, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdCopyImageToBuffer(cmd, atlas.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, atlas_pixels.handle, 1, &copy);
                barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                    pass == collection_passes ? input_producer_pipeline : vertex_stream_pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, evaluation_set, 1, &sets[evaluation_set], 0, nullptr);
                vkCmdDispatch(cmd, 1, 1, 1);
                barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                    VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            }
        } else {
            capture_samples(render);
            barrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 3, sets, 0, nullptr);
        if (color_capture)
            vkCmdDispatchIndirect(cmd, samples.handle, offsetof(vkfix::TessEvalCaptureHeader, dispatch));
        else
            vkCmdDispatch(cmd, 1, 1, 1);
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        barrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        vkCmdBeginRendering(cmd, &render);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, geometry_replay_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, control_set, 2, &sets[control_set],
            0, nullptr);
        vkCmdDraw(cmd, 3, instances, 0, 0);
        vkCmdEndRendering(cmd);
        read_pixels();
        barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        success(vkEndCommandBuffer(cmd), "end evaluation command buffer");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit evaluation capture and replay");
        success(vkQueueWaitIdle(queue), "wait for evaluation capture and replay");
        const auto& written = *static_cast<const vkfix::TessEvalCaptureHeader*>(samples.mapped);
        const auto count = written.count;
        const auto atomic_count = *static_cast<const uint32_t*>(atomic.mapped);
        if (incomplete_color_capture || ambiguous_color_capture) {
            require(count == capacity + 1 && written.dispatch.x == 0 && atomic_count == 0,
                "rejected atlas capture runs no incomplete evaluation");
            if (incomplete_color_capture)
                require(*static_cast<const uint32_t*>(atlas_pixels.mapped) != 0, "unfinished collection leaves a live texel");
            std::puts(ambiguous_color_capture ?
                "PASS: ambiguous fractional-odd tessellation runs no incomplete evaluation" :
                "PASS: unfinished color capture runs no evaluation side effects");
            return;
        }
        std::printf("Tessellator generated %u coordinates, TES atomics=%u\n", count, atomic_count);
        require(count > 6 && count <= capacity, "captured coordinates include both tessellation levels");
        if (color_capture)
            require(*static_cast<const uint32_t*>(atlas_pixels.mapped) == 0, "the final color pass has no uncaptured coordinates");
        require(atomic_count == count, "TES atomics execute once per captured coordinate");
        const auto* records = reinterpret_cast<const vkfix::TessEvalCaptureSample*>(
            static_cast<const uint8_t*>(samples.mapped) + sample_header);
        uint32_t per_instance[2]{};
        std::vector<uint32_t> tickets;
        for (size_t i = 0; i < count; ++i) {
            const auto& sample = records[i];
            require(sample.instance < instances && sample.patch == 0, "capture preserves the patch and instance");
            const auto sum = sample.coordinate[0] + sample.coordinate[1] + sample.coordinate[2];
            require(sum > 0.9999f && sum < 1.0001f, "native triangle tessellation coordinates");
            for (size_t previous = 0; previous < i; ++previous)
                require(sample.instance != records[previous].instance ||
                    !std::equal(std::begin(sample.coordinate), std::end(sample.coordinate),
                                std::begin(records[previous].coordinate)),
                    "native capture emits each tessellation coordinate once per instance");
            ++per_instance[sample.instance];
            tickets.push_back(static_cast<const uint32_t*>(evaluated.mapped)[i * evaluation.output_words + ticket_word]);
        }
        require(per_instance[0] == 3 && per_instance[1] > per_instance[0],
            "capture keeps separate coordinates for two instance tessellation levels");
        std::sort(tickets.begin(), tickets.end());
        for (size_t i = 0; i < count; ++i)
            require(tickets[i] == 300 + first_patch + i, "TES preserves atomic return, primitive ID and output patch size");
        const uint8_t expected[]{0, 255, 0, 255, 255, 0, 0, 255};
        const auto* actual = static_cast<const uint8_t*>(pixels.mapped);
        std::printf("TES replay pixels: %u,%u,%u,%u / %u,%u,%u,%u\n", actual[0], actual[1], actual[2], actual[3],
                     actual[4], actual[5], actual[6], actual[7]);
        require(!memcmp(actual, expected, sizeof(expected)), "TES replay reconstructs both instances' raster output");
        std::puts("PASS: native tessellator capture, evaluation atomics and read-only raster replay");
        if (color_capture)
            std::puts("PASS: one color texel collects all colliding tessellation samples before replay");
    }

    void verify_occlusion_segment_sum() {
        struct Resources {
            VkDevice device;
            VkDescriptorSetLayout set{};
            VkDescriptorPool pool{};
            VkPipelineLayout layout{};
            VkPipeline pipeline{};
            ~Resources() {
                if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
                if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
                if (pool) vkDestroyDescriptorPool(device, pool, nullptr);
                if (set) vkDestroyDescriptorSetLayout(device, set, nullptr);
            }
        } resources{device};
        const uint32_t initial[]{7, 8, UINT32_MAX - 5, 1};
        const uint32_t segment_words[]{0, 0, 1};
        const auto totals = buffer(sizeof(initial), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, initial);
        const auto segment = buffer(sizeof(segment_words), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, segment_words);
        const VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        const VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            nullptr, 0, 2, bindings};
        success(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &resources.set), "create query sum set layout");
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        const VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &size};
        success(vkCreateDescriptorPool(device, &pool_info, nullptr, &resources.pool), "create query sum descriptor pool");
        const VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            nullptr, resources.pool, 1, &resources.set};
        VkDescriptorSet set{};
        success(vkAllocateDescriptorSets(device, &alloc, &set), "allocate query sum descriptors");
        const VkDescriptorBufferInfo infos[]{{totals.handle, 0, sizeof(initial)}, {segment.handle, 0, sizeof(segment_words)}};
        const VkWriteDescriptorSet writes[]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[0]},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[1]},
        };
        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        const VkPipelineLayoutCreateInfo pipeline_layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &resources.set};
        success(vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &resources.layout), "create query sum pipeline layout");
        std::vector<uint32_t> code;
        std::string error;
        if (!vkfix::build_occlusion_query_sum_shader(code, error)) throw std::runtime_error(error);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
            shader(code), "main", nullptr};
        ci.layout = resources.layout;
        success(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &resources.pipeline), "create query sum pipeline");

        VkCommandBuffer command{};
        const VkCommandBufferAllocateInfo commands{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        success(vkAllocateCommandBuffers(device, &commands, &command), "allocate query sum command buffer");
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        success(vkBeginCommandBuffer(command, &begin), "begin query sum commands");
        const auto barrier = [&](VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags write, VkAccessFlags read) {
            const VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, write, read};
            vkCmdPipelineBarrier(command, src, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
        };
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, resources.pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, resources.layout, 0, 1, &set, 0, nullptr);
        for (uint32_t index : {0u, 1u, 0u}) {
            vkCmdCopyQueryPoolResults(command, occlusion, index, 1, segment.handle, 0, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            vkCmdDispatch(command, 1, 1, 1);
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        }
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        success(vkEndCommandBuffer(command), "end query sum commands");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit query sum");
        success(vkQueueWaitIdle(queue), "wait for query sum");
        vkFreeCommandBuffers(device, pool, 1, &command);
        const uint32_t expected[]{7, 8, 2, 2};
        require(!memcmp(totals.mapped, expected, sizeof(expected)), "query sum retains all 64 sample-count bits in the selected slot");
        std::puts("PASS: GPU occlusion query accumulation preserves the 64-bit carry and adjacent query slots");
    }

    ~Test() {
        if (device) {
            vkDeviceWaitIdle(device);
            if (timeline)
                vkDestroySemaphore(device, timeline, nullptr);
            if (pool)
                vkDestroyCommandPool(device, pool, nullptr);
            if (occlusion)
                vkDestroyQueryPool(device, occlusion, nullptr);
            if (pipeline)
                vkDestroyPipeline(device, pipeline, nullptr);
            if (vertex_stream_pipeline)
                vkDestroyPipeline(device, vertex_stream_pipeline, nullptr);
            if (input_producer_pipeline)
                vkDestroyPipeline(device, input_producer_pipeline, nullptr);
            if (atlas_verify_pipeline)
                vkDestroyPipeline(device, atlas_verify_pipeline, nullptr);
            if (geometry_replay_pipeline)
                vkDestroyPipeline(device, geometry_replay_pipeline, nullptr);
            if (tess_capture_pipeline)
                vkDestroyPipeline(device, tess_capture_pipeline, nullptr);
            if (push_template)
                vkDestroyDescriptorUpdateTemplate(device, push_template, nullptr);
            if (framebuffer)
                vkDestroyFramebuffer(device, framebuffer, nullptr);
            if (render_pass)
                vkDestroyRenderPass(device, render_pass, nullptr);
            if (descriptors)
                vkDestroyDescriptorPool(device, descriptors, nullptr);
            if (layout)
                vkDestroyPipelineLayout(device, layout, nullptr);
            if (set_layout)
                vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
            if (empty_layout)
                vkDestroyDescriptorSetLayout(device, empty_layout, nullptr);
            for (auto extra : extra_set_layouts)
                vkDestroyDescriptorSetLayout(device, extra, nullptr);
            for (auto shader : shaders)
                vkDestroyShaderModule(device, shader, nullptr);
            for (auto b : buffers) {
                if (b.mapped)
                    vkUnmapMemory(device, b.memory);
                vkDestroyBuffer(device, b.handle, nullptr);
                vkFreeMemory(device, b.memory, nullptr);
            }
            for (auto im : images) {
                vkDestroyImageView(device, im.view, nullptr);
                vkDestroyImage(device, im.handle, nullptr);
                vkFreeMemory(device, im.memory, nullptr);
            }
            vkDestroyDevice(device, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
    enum class Derivation { None, BatchIndex, Handle };
    void run(bool image_atomics = false, bool async_timeline = false, bool automatic = false,
             uint32_t frames = 1, bool optimized = false, bool bounded_inputs = false,
             bool aliased_inputs = false, bool bind_sizes = false,
             uint32_t input_bytes = 0, uint32_t expected_copies = 2, bool pipeline_cache = false,
             bool legacy = false, bool update_after_bind = false, bool render_pass2 = false,
             bool full_layout = false, bool pushed_sets = false,
             VkIndexType index_type = VK_INDEX_TYPE_UINT16, bool sized_index = false,
             bool equivalent_layouts = false, bool geometry = false, bool geometry_kernel = false,
             bool linked_geometry = false, bool geometry_raster = false,
             bool geometry_effects = false, bool indirect_draws = false, bool counted = false,
             bool strip_adjacency = false, bool tess_control = false, bool native_control = false,
             bool tess_evaluation = false, bool evaluation_draw = false,
             std::optional<uint32_t> instance_divisor = {}, bool primitive_restart = false,
             bool dynamic_restart = false, bool core_restart = false,
             bool dynamic_topology = false, bool core_topology = false, bool dynamic_input = false,
             bool vertex_format_kernel = false, bool packed_input_formats = false, bool narrow_interfaces = false,
             bool half_bit_patterns = false, bool multi_draws = false, bool shared_vertex_offset = false,
             bool inline_preraster = false, Derivation derivation = Derivation::None,
             bool color_resolve = false, bool input_attachment = false, bool multiple_subpasses = false,
             bool vulkan_1_0 = false, bool occlusion_query = false, bool in_pass_query = false,
             bool secondary_draws = false, bool multiview = false, bool depth_stencil_resolve = false,
             bool separate_depth_stencil = false, bool adjacent_multiview = false,
             bool offset_multiview = false, bool retain_offset_msaa = false, bool transient_msaa = false,
             bool imageless_transient = false, bool transient_depth_array = false,
             bool conditional_replay = false, bool conditional_outside = false, bool capture_tess_geometry = false,
             bool tess_geometry_runtime = false, bool tess_geometry_composed = false, bool tess_geometry_evaluation = false,
             bool tess_geometry_multiview = false, bool tess_geometry_msaa = false,
             VkFormat tess_geometry_msaa_depth = VK_FORMAT_UNDEFINED, bool tess_geometry_write_depth = false,
             bool tess_geometry_depth_resolve = false) {
        const bool address_feedback = std::getenv("VKFIX_TEST_FEEDBACK_ADDRESS");
        const bool shader_feedback = std::getenv("VKFIX_TEST_SHADER_FEEDBACK");
        const bool tess_feedback_points = shader_feedback && evaluation_draw && std::getenv("VKFIX_TEST_TESS_FEEDBACK_POINTS");
        const auto* tess_replay_mode = evaluation_draw ? std::getenv("VKFIX_TEST_TESS_REPLAY_MODE") : nullptr;
        const bool tess_replay_points = tess_replay_mode && !strcmp(tess_replay_mode, "points");
        const bool tess_replay_lines = tess_replay_mode && !strcmp(tess_replay_mode, "isolines");
        const bool dense_evaluation = evaluation_draw && std::getenv("VKFIX_TEST_DENSE_TESS_EVALUATION");
        const bool active_feedback = address_feedback || shader_feedback || std::getenv("VKFIX_TEST_ACTIVE_FEEDBACK");
        const bool empty_feedback = address_feedback || (active_feedback && std::getenv("VKFIX_TEST_EMPTY_FEEDBACK"));
        const bool segmented_queries = (occlusion_query && evaluation_draw) ||
            std::getenv("VKFIX_TEST_SEGMENTED_OCCLUSION") != nullptr;
        require(!active_feedback || ((shader_feedback ? evaluation_draw || geometry_effects || tess_geometry_runtime :
                                                      !geometry && !tess_control) &&
            !tess_evaluation && (!capture_tess_geometry || (shader_feedback && tess_geometry_runtime)) &&
            !indirect_draws && !multi_draws && !secondary_draws && !conditional_replay && !occlusion_query &&
            !multiple_subpasses && !multiview && !dynamic_input && !dynamic_topology && !primitive_restart && !instance_divisor),
            "active transform feedback fixture uses ordinary primary draws");
        require(!conditional_replay || (frames >= 3 && !multiple_subpasses &&
                    (!secondary_draws || conditional_outside) && (!occlusion_query || segmented_queries) &&
                    !depth_stencil_resolve && !vulkan_1_0),
                "conditional replay fixture requires three frames in one primary rendering scope");
        require(!depth_stencil_resolve || (color_resolve && (!legacy || render_pass2) && !evaluation_draw),
                "depth/stencil resolve fixture uses dynamic rendering or render pass 2");
        require(!separate_depth_stencil || depth_stencil_resolve,
                "separate layout fixture uses depth/stencil resolve");
        require(!input_bytes || (aliased_inputs && !bounded_inputs),
                "large input benchmark requires aliased, full-range bindings");
        require(!pushed_sets || !update_after_bind,
                "push descriptors cannot use an update-after-bind layout");
        require(!dynamic_topology || !primitive_restart,
                "the topology-switching fixture uses list draws with restart disabled");
        require(!narrow_interfaces || (!geometry && !tess_control && !dynamic_input),
                "the narrow vertex/fragment fixture uses static vertex input");
        require(!input_attachment || (legacy && !pushed_sets && !equivalent_layouts),
                "input attachment fixture uses a regular set in a legacy pass");
        const bool preserve_blend = (legacy || color_resolve) && !multiview;
        const bool depth_subpasses = multiple_subpasses && depth_stencil_resolve;
        const bool reads_transient_msaa = depth_subpasses && multiview && transient_msaa;
        require(!multiple_subpasses || (legacy && input_attachment && !geometry &&
                    (!tess_control || (segmented_queries && evaluation_draw && !depth_subpasses)) && !indirect_draws &&
                    (depth_subpasses ? render_pass2 : !render_pass2 && !color_resolve)),
                "multi-subpass fixture uses two direct graphics subpasses");
        require(!in_pass_query || (!multiple_subpasses && (!tess_control || (segmented_queries && evaluation_draw)) && !geometry &&
                    !indirect_draws && !multi_draws && !primitive_restart && !dynamic_topology &&
                    !input_attachment && !color_resolve && !instance_divisor),
                "in-pass query fixture brackets exactly one indexed draw");
        require(!secondary_draws || (!multiple_subpasses && !tess_control && !geometry &&
                    !indirect_draws && !input_attachment && !occlusion_query &&
                    !primitive_restart && !dynamic_topology && !dynamic_input && !instance_divisor && !image_atomics),
                "secondary fixture reuses one direct draw stream");
        require(!multiview || ((!multiple_subpasses || (reads_transient_msaa && offset_multiview)) && (!color_resolve ||
                    (depth_stencil_resolve && !secondary_draws)) && !narrow_interfaces &&
                    !packed_input_formats && !bounded_inputs && !bind_sizes && !occlusion_query &&
                    !geometry && !tess_control && !indirect_draws),
                "unsupported combination for the sparse multiview fixture");
        require(!adjacent_multiview || multiview, "adjacent view fixture requires multiview");
        require(!offset_multiview || (multiview && depth_stencil_resolve),
                "offset view fixture requires multisampled depth/stencil multiview");
        require(!retain_offset_msaa || (offset_multiview && frames >= 3 && !separate_depth_stencil),
                "MSAA LOAD/STORE fixture needs three offset multiview frames with combined layouts");
        require(!transient_msaa || (color_resolve && !vulkan_1_0),
                "transient MSAA fixture uses Vulkan 1.1 image-view usage");
        require((!imageless_transient && !transient_depth_array) || (transient_msaa && legacy && render_pass2 &&
                    depth_stencil_resolve && !multiview && !input_attachment),
                "imageless transient fixture uses a single-subpass render pass 2");
        const uint32_t base_layer = offset_multiview ? 1u : 0u;
        const uint32_t second_view = adjacent_multiview ? 1u : 2u;
        const uint32_t view_mask = multiview ? 1u | (1u << second_view) : 0;
        if (automatic) {
            unsetenv("VULKAN_FIX_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS_FEATURE");
            unsetenv("VULKAN_FIX_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS");
            unsetenv("FORCE_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS_FEATURE");
            unsetenv("FORCE_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS");
        } else {
            setenv("VULKAN_FIX_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS_FEATURE", "force", 1);
        }
        setenv("VULKAN_FIX_EMULATE_DYNAMIC_RENDERING", "force", 1);
        setenv("VULKAN_FIX_EMULATE_DYNAMIC_RENDERING_FEATURE", "force", 1);
        setenv("VULKAN_FIX_OPTIMIZE_BARRIER", optimized ? "1" : "0", 1);
        setenv("VULKAN_FIX_DISABLE_PIPELINE_CACHE", pipeline_cache ? "0" : "1", 1);
        if (async_timeline)
            setenv("VULKAN_FIX_EMULATE_TIMELINE_SEMAPHORE", "force", 1);
        setenv("VULKAN_FIX_LOG_PATH", "/data/local/tmp/vulkanfix-vertex-gpu.log", 1);
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        const bool address_byte_draw = tess_geometry_runtime && std::getenv("VKFIX_TEST_ADDRESS_BYTE_COUNT_DRAW");
        app.apiVersion = vulkan_1_0 ? VK_API_VERSION_1_0 :
            (core_restart || core_topology || address_byte_draw || address_feedback) ? VK_API_VERSION_1_3 : VK_API_VERSION_1_1;
        std::printf("Requested Vulkan API: %u.%u\n", VK_API_VERSION_MAJOR(app.apiVersion),
                    VK_API_VERSION_MINOR(app.apiVersion));
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        success(vkCreateInstance(&ici, nullptr, &instance), "create instance");
        uint32_t count = 0;
        success(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate GPUs");
        require(count > 0, "no GPU");
        std::vector<VkPhysicalDevice> gpus(count);
        success(vkEnumeratePhysicalDevices(instance, &count, gpus.data()), "enumerate GPUs");
        physical = gpus[0];
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical, &properties);
        std::printf("Device: %s\n", properties.deviceName);
        const auto raster_samples = color_resolve ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
        require(properties.limits.framebufferColorSampleCounts & raster_samples,
                "requested color sample count is unavailable");
        if (automatic) {
            auto driver = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
            require(driver != nullptr, "load native Vulkan feature provider");
            auto gipa = (PFN_vkGetInstanceProcAddr)dlsym(driver, "vkGetInstanceProcAddr");
            require(gipa != nullptr, "native instance proc lookup");
            auto query =
                (PFN_vkGetPhysicalDeviceFeatures)gipa(instance, "vkGetPhysicalDeviceFeatures");
            require(query != nullptr, "native vertex feature query");
            VkPhysicalDeviceFeatures native{};
            query(physical, &native);
            dlclose(driver);
            std::printf("Native vertexPipelineStoresAndAtomics: %u\n",
                        native.vertexPipelineStoresAndAtomics);
            if (native.vertexPipelineStoresAndAtomics) {
                std::printf("SKIP: automatic fallback GPU case requires missing native support\n");
                return;
            }
            VkPhysicalDeviceFeatures exposed{};
            vkGetPhysicalDeviceFeatures(physical, &exposed);
            require(exposed.vertexPipelineStoresAndAtomics == VK_TRUE,
                    "default feature query enables missing vertex atomics");
            VkPhysicalDeviceFeatures2 exposed2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            vkGetPhysicalDeviceFeatures2(physical, &exposed2);
            require(exposed2.features.vertexPipelineStoresAndAtomics == VK_TRUE,
                    "default features2 query enables missing vertex atomics");
            std::printf(
                "PASS: both feature queries automatically supply missing native vertex atomics\n");
        }
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues.data());
        uint32_t family = UINT32_MAX;
        for (uint32_t i = 0; i < count; ++i)
            if ((queues[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                family = i;
                break;
            }
        require(family != UINT32_MAX, "no graphics+compute queue");
        float priority = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        VkPhysicalDeviceFeatures features{};
        features.vertexPipelineStoresAndAtomics = VK_TRUE;
        if (occlusion_query) {
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(physical, &available);
            require(available.occlusionQueryPrecise, "precise occlusion queries are unavailable");
            features.occlusionQueryPrecise = VK_TRUE;
        }
        if (indirect_draws || tess_geometry_runtime) {
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(physical, &available);
            require(available.multiDrawIndirect && available.drawIndirectFirstInstance,
                    "indirect replay fixture requires multiple draws and firstInstance");
            features.multiDrawIndirect = VK_TRUE;
            features.drawIndirectFirstInstance = VK_TRUE;
        }
        if (empty_feedback) {
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(physical, &available);
            require(available.drawIndirectFirstInstance, "active feedback indirect draws require nonzero firstInstance");
            features.drawIndirectFirstInstance = VK_TRUE;
        }
        if (geometry || geometry_raster || capture_tess_geometry) {
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(physical, &available);
            require(available.geometryShader, "native geometry required for pass-through coverage");
            features.geometryShader = VK_TRUE;
        }
        if (tess_control || tess_evaluation || capture_tess_geometry) {
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(physical, &available);
            require(available.tessellationShader && !geometry, "tessellation replay fixture needs native tessellation");
            features.tessellationShader = VK_TRUE;
            if ((tess_evaluation || (capture_tess_geometry && !tess_geometry_runtime)) &&
                !std::getenv("VKFIX_TEST_TESS_COLOR_ATLAS") && !std::getenv("VKFIX_TEST_GEOMETRY_COLOR_ATLAS")) {
                require(available.fragmentStoresAndAtomics, "TES capture fixture requires native fragment stores");
                features.fragmentStoresAndAtomics = VK_TRUE;
            }
        }
        if (bounded_inputs || bind_sizes) {
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(physical, &available);
            require(available.robustBufferAccess, "bounded-input test requires robust buffer access");
            features.robustBufferAccess = VK_TRUE;
        }
        VkPhysicalDeviceDynamicRenderingFeatures dynamic{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
        dynamic.dynamicRendering = VK_TRUE;
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline_feature{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        timeline_feature.timelineSemaphore = VK_TRUE;
        if (async_timeline)
            dynamic.pNext = &timeline_feature;
        VkPhysicalDeviceShaderDrawParametersFeatures draw_parameters{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES};
        if (indirect_draws || multi_draws || tess_geometry_runtime) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                                &draw_parameters};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            require(draw_parameters.shaderDrawParameters, "multi-draw fixture requires shader draw IDs");
            draw_parameters.pNext = dynamic.pNext;
            dynamic.pNext = &draw_parameters;
        }
        std::vector<const char*> extensions{VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME};
        VkPhysicalDeviceBufferDeviceAddressFeatures address_feature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR address_commands{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR, &address_feature};
        if (address_byte_draw || address_feedback) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &address_commands};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            require(address_feature.bufferDeviceAddress && address_commands.deviceAddressCommands,
                "address byte-count fixture requires address commands and buffer device address");
            address_feature.bufferDeviceAddressCaptureReplay = address_feature.bufferDeviceAddressMultiDevice = VK_FALSE;
            address_feature.pNext = dynamic.pNext;
            dynamic.pNext = &address_commands;
            extensions.push_back(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
            extensions.push_back(VK_KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME);
        }
        VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback_features{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
        if ((tess_geometry_runtime &&
             (address_byte_draw || std::getenv("VKFIX_TEST_APPLICATION_FEEDBACK") || std::getenv("VKFIX_TEST_BYTE_COUNT_DRAW"))) ||
            (geometry_raster && std::getenv("VKFIX_TEST_REPLAY_FEEDBACK")) || active_feedback) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &feedback_features};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            require(feedback_features.transformFeedback, "application transform feedback fixture requires native support");
            feedback_features.geometryStreams = VK_FALSE;
            feedback_features.pNext = dynamic.pNext;
            dynamic.pNext = &feedback_features;
            extensions.push_back(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
        }
        VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional_feature{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
        if (conditional_replay) {
            uint32_t count = 0;
            success(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr),
                "count conditional-rendering extensions");
            std::vector<VkExtensionProperties> available(count);
            success(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, available.data()),
                "enumerate conditional-rendering extensions");
            const bool supported = std::any_of(available.begin(), available.end(), [](const auto& extension) {
                return !strcmp(extension.extensionName, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME);
            });
            if (supported) {
                VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &conditional_feature};
                vkGetPhysicalDeviceFeatures2(physical, &features);
            }
            if (!conditional_feature.conditionalRendering || (secondary_draws && !conditional_feature.inheritedConditionalRendering)) {
                std::puts("SKIP: native conditional rendering is unavailable");
                return;
            }
            conditional_feature.inheritedConditionalRendering = secondary_draws;
            conditional_feature.pNext = dynamic.pNext;
            dynamic.pNext = &conditional_feature;
            extensions.push_back(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME);
        }
        VkPhysicalDevice16BitStorageFeatures input_output_16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        if (narrow_interfaces) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &input_output_16};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            if (!input_output_16.storageInputOutput16) {
                std::printf("SKIP: device lacks storageInputOutput16\n");
                return;
            }
            input_output_16.storageBuffer16BitAccess = VK_FALSE;
            input_output_16.uniformAndStorageBuffer16BitAccess = VK_FALSE;
            input_output_16.storagePushConstant16 = VK_FALSE;
            input_output_16.pNext = dynamic.pNext;
            dynamic.pNext = &input_output_16;
        }
        VkPhysicalDeviceShaderFloat16Int8Features arithmetic16{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        if (half_bit_patterns) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &arithmetic16};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            if (!arithmetic16.shaderFloat16) {
                std::printf("SKIP: device lacks shaderFloat16\n");
                return;
            }
            arithmetic16.shaderInt8 = VK_FALSE;
            arithmetic16.pNext = dynamic.pNext;
            dynamic.pNext = &arithmetic16;
            extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        }
        VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vertex_input_feature{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
        if (dynamic_input) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &vertex_input_feature};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            if (!vertex_input_feature.vertexInputDynamicState) {
                std::printf("SKIP: device lacks vertexInputDynamicState\n");
                return;
            }
            vertex_input_feature.pNext = dynamic.pNext;
            dynamic.pNext = &vertex_input_feature;
            extensions.push_back(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
        }
        VkPhysicalDeviceExtendedDynamicState2FeaturesEXT restart_features{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
        if (dynamic_restart && !core_restart) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &restart_features};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            if (!restart_features.extendedDynamicState2) {
                std::printf("SKIP: device lacks extendedDynamicState2\n");
                return;
            }
            restart_features.extendedDynamicState2LogicOp = VK_FALSE;
            restart_features.extendedDynamicState2PatchControlPoints = VK_FALSE;
            restart_features.pNext = dynamic.pNext;
            dynamic.pNext = &restart_features;
            extensions.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME);
        }
        VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT patch_restart{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT};
        if (primitive_restart && tess_control) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &patch_restart};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            if (!patch_restart.primitiveTopologyPatchListRestart) {
                std::printf("SKIP: device lacks primitiveTopologyPatchListRestart\n");
                return;
            }
            patch_restart.primitiveTopologyListRestart = VK_FALSE;
            patch_restart.pNext = dynamic.pNext;
            dynamic.pNext = &patch_restart;
            extensions.push_back(VK_EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_EXTENSION_NAME);
        }
        VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT divisor_features{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
        if (instance_divisor || dynamic_input) {
            divisor_features.vertexAttributeInstanceRateDivisor = VK_TRUE;
            divisor_features.vertexAttributeInstanceRateZeroDivisor = dynamic_input || instance_divisor == 0;
            divisor_features.pNext = dynamic.pNext;
            dynamic.pNext = &divisor_features;
            extensions.push_back(VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
        }
        if (counted || tess_geometry_runtime) extensions.push_back(VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME);
        if (async_timeline) extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
        if (render_pass2) extensions.push_back(VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
        if (render_pass2 && depth_stencil_resolve)
            extensions.push_back(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
        VkPhysicalDeviceImagelessFramebufferFeatures imageless_feature{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES};
        if (imageless_transient) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &imageless_feature};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            require(imageless_feature.imagelessFramebuffer, "imageless framebuffer feature unavailable");
            imageless_feature.pNext = dynamic.pNext;
            dynamic.pNext = &imageless_feature;
            extensions.push_back(VK_KHR_IMAGELESS_FRAMEBUFFER_EXTENSION_NAME);
        }
        VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures separate_layouts{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES};
        if (separate_depth_stencil) {
            VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &separate_layouts};
            vkGetPhysicalDeviceFeatures2(physical, &supported);
            require(separate_layouts.separateDepthStencilLayouts, "separate depth/stencil layouts are unavailable");
            extensions.push_back(VK_KHR_SEPARATE_DEPTH_STENCIL_LAYOUTS_EXTENSION_NAME);
            separate_layouts.pNext = dynamic.pNext;
            dynamic.pNext = &separate_layouts;
        }
        if (pushed_sets) {
            setenv("VULKAN_FIX_EMULATE_PUSH_DESCRIPTOR", "force", 0);
            extensions.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        }
        VkPhysicalDeviceExtendedDynamicStateFeaturesEXT extended{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
        if (bind_sizes || dynamic_input || (dynamic_topology && !core_topology)) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &extended};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            if (!extended.extendedDynamicState) {
                std::printf("SKIP: device lacks extendedDynamicState\n");
                return;
            }
            extended.pNext = dynamic.pNext;
            dynamic.pNext = &extended;
            extensions.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
        }
        VkPhysicalDeviceDescriptorIndexingFeatures indexing{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
        if (update_after_bind) {
            VkPhysicalDeviceDescriptorIndexingFeatures available_indexing{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                                 &available_indexing};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            require(available_indexing.descriptorBindingStorageBufferUpdateAfterBind,
                    "storage buffer update-after-bind must be supported for this test");
            indexing.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
            indexing.pNext = dynamic.pNext;
            dynamic.pNext = &indexing;
            extensions.push_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
        }
        VkPhysicalDeviceIndexTypeUint8Features index8_feature{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES};
        VkPhysicalDeviceMaintenance5Features maintenance5{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES};
        if (index_type == VK_INDEX_TYPE_UINT8 || sized_index) {
            uint32_t extension_count = 0;
            success(vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, nullptr),
                "count index-test extensions");
            std::vector<VkExtensionProperties> available_extensions(extension_count);
            success(vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count,
                available_extensions.data()), "enumerate index-test extensions");
            const auto supported = [&](const char* name) {
                return std::any_of(available_extensions.begin(), available_extensions.end(),
                    [&](const VkExtensionProperties& ext) { return !strcmp(ext.extensionName, name); });
            };
            if (index_type == VK_INDEX_TYPE_UINT8) {
                const auto name = supported(VK_KHR_INDEX_TYPE_UINT8_EXTENSION_NAME)
                    ? VK_KHR_INDEX_TYPE_UINT8_EXTENSION_NAME : VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME;
                VkPhysicalDeviceFeatures2 queried{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                    &index8_feature};
                vkGetPhysicalDeviceFeatures2(physical, &queried);
                if (!supported(name) || !index8_feature.indexTypeUint8) {
                    std::printf("SKIP: uint8 index feature unavailable\n");
                    return;
                }
                index8_feature.pNext = dynamic.pNext;
                dynamic.pNext = &index8_feature;
                extensions.push_back(name);
            }
            if (sized_index) {
                VkPhysicalDeviceFeatures2 queried{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                    &maintenance5};
                vkGetPhysicalDeviceFeatures2(physical, &queried);
                if (!supported(VK_KHR_MAINTENANCE_5_EXTENSION_NAME) || !maintenance5.maintenance5) {
                    std::printf("SKIP: maintenance5 index range unavailable\n");
                    return;
                }
                maintenance5.pNext = dynamic.pNext;
                dynamic.pNext = &maintenance5;
                extensions.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
            }
        }
        VkPhysicalDeviceMultiviewFeatures multiview_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES};
        if (multiview) {
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &multiview_features};
            vkGetPhysicalDeviceFeatures2(physical, &available);
            require(multiview_features.multiview, "multiview is not exposed");
            if (tess_geometry_multiview)
                require(multiview_features.multiviewGeometryShader && multiview_features.multiviewTessellationShader,
                    "the multiview tessellation and geometry fixture requires both API features");
            else
                multiview_features.multiviewGeometryShader = multiview_features.multiviewTessellationShader = VK_FALSE;
            multiview_features.pNext = dynamic.pNext;
            dynamic.pNext = &multiview_features;
        }
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &dynamic;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qi;
        dci.pEnabledFeatures = &features;
        dci.enabledExtensionCount = uint32_t(extensions.size());
        dci.ppEnabledExtensionNames = extensions.data();
        success(vkCreateDevice(physical, &dci, nullptr, &device), "create emulated device");
        const auto query_results = reinterpret_cast<PFN_vkGetQueryPoolResults>(
            vkGetDeviceProcAddr(device, "vkGetQueryPoolResults"));
        const bool copy_occlusion = occlusion_query && std::getenv("VKFIX_TEST_NATIVE_QUERY_COPY");
        if (occlusion_query) {
            require(query_results && vkGetDeviceProcAddr(device, "vkCreateQueryPool") ==
                        reinterpret_cast<PFN_vkVoidFunction>(vkCreateQueryPool),
                    "occlusion query pool uses the layer entry point");
            require(query_results == vkGetQueryPoolResults, "occlusion result lookup uses the layer entry point");
            VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qi.queryType = VK_QUERY_TYPE_OCCLUSION;
            qi.queryCount = copy_occlusion ? 3 : 2;
            success(vkCreateQueryPool(device, &qi, nullptr, &occlusion), "create occlusion pool");
        }
        const auto set_restart = dynamic_restart ? reinterpret_cast<PFN_vkCmdSetPrimitiveRestartEnable>(
            vkGetDeviceProcAddr(device, core_restart ? "vkCmdSetPrimitiveRestartEnable" :
                                                       "vkCmdSetPrimitiveRestartEnableEXT")) : nullptr;
        require(!dynamic_restart || set_restart, "missing primitive restart dynamic command");
        const auto set_topology = dynamic_topology ? reinterpret_cast<PFN_vkCmdSetPrimitiveTopology>(
            vkGetDeviceProcAddr(device, core_topology ? "vkCmdSetPrimitiveTopology" : "vkCmdSetPrimitiveTopologyEXT")) : nullptr;
        require(!dynamic_topology || set_topology, "missing primitive topology dynamic command");
        const auto set_vertex_input = dynamic_input ? reinterpret_cast<PFN_vkCmdSetVertexInputEXT>(
            vkGetDeviceProcAddr(device, "vkCmdSetVertexInputEXT")) : nullptr;
        require(!dynamic_input || set_vertex_input, "missing dynamic vertex input command");
        const auto bind_index2 = sized_index ? reinterpret_cast<PFN_vkCmdBindIndexBuffer2KHR>(
            vkGetDeviceProcAddr(device, "vkCmdBindIndexBuffer2KHR")) : nullptr;
        require(!sized_index || bind_index2, "missing sized index bind entry point");
        if (async_timeline) {
            VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
            success(vkCreateSemaphore(device, &create, nullptr, &timeline), "create draw timeline");
        }
        vkGetDeviceQueue(device, family, 0, &queue);
        require(vkGetDeviceProcAddr(device, "vkCmdBindDescriptorSets") ==
                    reinterpret_cast<PFN_vkVoidFunction>(vkCmdBindDescriptorSets),
                "descriptor tracking via device proc lookup");
        require(vkGetDeviceProcAddr(device, "vkCmdDrawIndexed") ==
                    reinterpret_cast<PFN_vkVoidFunction>(vkCmdDrawIndexed),
                "draw tracking via device proc lookup");
        auto set_viewport = reinterpret_cast<PFN_vkCmdSetViewport>(
            vkGetDeviceProcAddr(device, "vkCmdSetViewport"));
        auto set_scissor = reinterpret_cast<PFN_vkCmdSetScissor>(
            vkGetDeviceProcAddr(device, "vkCmdSetScissor"));
        require(set_viewport && set_scissor, "native fixed-function state lookup");
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = family;
        success(vkCreateCommandPool(device, &pci, nullptr, &pool), "create command pool");
        if (tess_evaluation || capture_tess_geometry) {
            run_tess_evaluation(capture_tess_geometry, tess_geometry_runtime, tess_geometry_composed,
                                tess_geometry_evaluation, tess_geometry_multiview, tess_geometry_msaa, tess_geometry_msaa_depth,
                                legacy, tess_geometry_write_depth, tess_geometry_depth_resolve);
            return;
        }
        if (geometry_raster) {
            run_geometry_raster();
            return;
        }
        if (geometry_kernel) {
            run_geometry_kernel(linked_geometry, strip_adjacency);
            return;
        }
        if (vertex_format_kernel) {
            run_vertex_format_kernel();
            return;
        }
        const bool half_input = packed_input_formats || narrow_interfaces;
        const auto position_format = half_input ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_R32G32_SFLOAT;
        const auto color_format = half_bit_patterns ? VK_FORMAT_R16G16B16A16_SFLOAT :
            packed_input_formats ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
        if (half_input)
            for (auto format : {position_format, color_format}) {
                VkFormatProperties properties{};
                vkGetPhysicalDeviceFormatProperties(physical, format, &properties);
                if (!(properties.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) {
                    std::printf("SKIP: driver does not expose packed vertex format %u\n", unsigned(format));
                    return;
                }
            }
        const uint32_t initial[] = {0, 123, 0, 0, 0, 0};
        auto counters = buffer(sizeof(initial), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, initial);
        const uint32_t initial_predicate[]{1u, 0u};
        const auto predicate = conditional_replay ? buffer(sizeof(initial_predicate),
            VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT, initial_predicate) : Buffer{};
        struct IndexedDraw {
            VkDrawIndexedIndirectCommand args;
            uint32_t padding;
        };
        const uint32_t instance_count = dense_evaluation ? 24 : instance_divisor ? 3 : 2;
        const uint32_t indexed_count = primitive_restart ? 7 : dynamic_topology ? 5 : 3;
        const uint32_t indexed_vertices = primitive_restart ? indexed_count - 1 : indexed_count;
        const VkDrawIndirectCommand direct_args{counted ? 0u : 3u, instance_count, 1, 2};
        const IndexedDraw indexed_args[]{
            {{0, instance_count, 1, 1, 2}, 123}, {{indexed_count, instance_count, 1, 1, 2}, 456},
            {{0, instance_count, 1, 1, 2}, 789}, {{0, instance_count, 1, 1, 2}, 100},
            {{indexed_count, instance_count, 1, 1, 2}, 200}, {{indexed_count, instance_count, 1, 1, 2}, 300},
        };
        // A zero record starts the batch, one live draw follows it, and the
        // next live draw is beyond the four-record replay group. The sixth
        // record is valid data that the GPU count must exclude.
        const uint32_t visible_draw_count = counted ? 5u : 2u;
        Buffer direct_indirect{}, indexed_indirect{}, indirect_count{};
        if (indirect_draws) {
            constexpr VkBufferUsageFlags usage =
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            direct_indirect = buffer(sizeof(direct_args), usage);
            indexed_indirect = buffer(sizeof(indexed_args), usage);
            if (counted)
                indirect_count = buffer(sizeof(visible_draw_count), usage);
        }
        std::vector<float> positions{0, 99, 99, -1, -1, 3, -1, -1, 3};
        if (dynamic_input)
            for (size_t i = 3; i < positions.size(); ++i) positions[i] /= 3.0f;
        if (dynamic_restart) {
            // Index UINT8_MAX plus the draw's vertexOffset of 1 is vertex 256.
            positions.resize(1 + 257 * 2);
            positions[1 + 256 * 2] = -1;
            positions[2 + 256 * 2] = 3;
        }
        const uint16_t half_positions[]{0, 0x5640, 0x5640, 0xbc00, 0xbc00, 0x4200, 0xbc00, 0xbc00, 0x4200, 0};
        const auto positions_size = half_input ? sizeof(half_positions) : positions.size() * sizeof(float);
        const void* position_data = half_input ? static_cast<const void*>(half_positions) : positions.data();
        auto vertices = buffer(positions_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, position_data);
        // The alternate signed-normalized layout uses binding 2, an initial
        // two-byte offset and padding between elements for the stride override.
        const int16_t alternate_positions[]{0, 0, 0, 0, 0, -10922, -10922, 0, 0,
                                            32767, -10922, 0, 0, -10922, 32767, 0, 0, 0};
        Buffer alternate{};
        if (dynamic_input)
            alternate = buffer(sizeof(alternate_positions), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, alternate_positions);
        constexpr uint32_t packed_color = (2u << 30) | (766u << 20) | (513u << 10) | 102u;
        const auto green = packed_input_formats ? packed_color : 0xff00ff00u;
        const uint32_t colors[] = {0, 0, green, instance_divisor || dynamic_input ? 0xff0000ffu : green};
        const std::vector<uint32_t> dense_colors(dense_evaluation ? instance_count + 2 : 0, green);
        // Quiet NaN with a payload, negative zero, minimum subnormal and negative infinity.
        const uint32_t half_colors[] = {0, 0, 0, 0, 0x80007e31, 0xfc000001, 0x80007e31, 0xfc000001};
        const void* color_data = dense_evaluation ? dense_colors.data() : half_bit_patterns ? half_colors : colors;
        const auto color_bytes = dense_evaluation ? dense_colors.size() * sizeof(uint32_t) :
            half_bit_patterns ? sizeof(half_colors) : sizeof(colors);
        const uint32_t color_stride = half_bit_patterns ? 8 : 4;
        auto color = buffer(color_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, color_data);
        // Three strip triangles cover the pixel. With a fan, the second
        // and third triangles repeat the anchor and cover no pixels.
        // The non-word-aligned end forces a packed snapshot of the bound range.
        const uint8_t indices8[] = {127, 99, 2, 0, 1, 2, 0};
        const uint16_t indices16[] = {99, 2, 0, 1, 2, 0};
        const uint32_t indices32[] = {99, 2, 0, 1, 2, 0};
        // Joining these strips without the restart adds nondegenerate triangles.
        const uint8_t strip8[] = {127, 99, 0, 1, 2, UINT8_MAX, 0, 1, 2, 0, 1, UINT8_MAX};
        const uint16_t strip16[] = {99, 0, 1, 2, UINT16_MAX, 0, 1, 2};
        const uint32_t strip32[] = {99, 0, 1, 2, UINT32_MAX, 0, 1, 2};
        const void* indices = primitive_restart ? strip16 : indices16;
        VkDeviceSize indices_size = primitive_restart ? sizeof(strip16) : (1 + indexed_count) * sizeof(uint16_t);
        VkDeviceSize index_bias = 0;
        if (index_type == VK_INDEX_TYPE_UINT8) {
            indices = primitive_restart ? strip8 : indices8;
            indices_size = primitive_restart ? sizeof(strip8) : sizeof(indices8);
            index_bias = 1; // Deliberately start within a packed uint32_t.
        } else if (index_type == VK_INDEX_TYPE_UINT32) {
            indices = primitive_restart ? strip32 : indices32;
            indices_size = primitive_restart ? sizeof(strip32) : (1 + indexed_count) * sizeof(uint32_t);
        }
        auto index = buffer(indices_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices);
        Buffer limited_color{}, combined{}, limited_combined{};
        const VkDeviceSize combined_color_offset = positions_size + indices_size;
        const VkDeviceSize combined_size = combined_color_offset + color_bytes;
        const VkDeviceSize shared_bytes = input_bytes ? input_bytes : combined_size;
        require(shared_bytes >= combined_size, "shared input buffer is too small");
        if (bounded_inputs)
            limited_color = buffer(color_bytes - color_stride, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, color_data);
        if (aliased_inputs) {
            std::vector<uint8_t> bytes(shared_bytes);
            memcpy(bytes.data(), position_data, positions_size);
            memcpy(bytes.data() + positions_size, indices, indices_size);
            memcpy(bytes.data() + combined_color_offset, color_data, color_bytes);
            const auto usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
            combined = buffer(bytes.size(), usage, bytes.data());
            if (bounded_inputs) limited_combined = buffer(bytes.size() - 4, usage, bytes.data());
        }
        const auto target_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            (multiview ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0u);
        const uint32_t viewport_width = tess_replay_points ? 3 : 1;
        auto target = image(VK_FORMAT_R8G8B8A8_UNORM, viewport_width + uint32_t(evaluation_draw), 1,
                            target_usage, VK_SAMPLE_COUNT_1_BIT, multiview ? 3 + base_layer : 1,
                            VK_IMAGE_ASPECT_COLOR_BIT, base_layer);
        const auto transient_usage = transient_msaa ? VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT : 0u;
        const auto multisample_target = color_resolve ?
            image(VK_FORMAT_R8G8B8A8_UNORM, target.width, target.height,
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | transient_usage, raster_samples, target.layers,
                  VK_IMAGE_ASPECT_COLOR_BIT, base_layer) : Image{};
        if (transient_msaa)
            require(multisample_target.lazily_allocated, "transient color source keeps its lazy allocation");
        constexpr VkFormat depth_stencil_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        constexpr VkImageAspectFlags depth_stencil_aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        const auto depth_layout = separate_depth_stencil ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL :
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        const auto msaa_load = retain_offset_msaa ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        const auto msaa_store = retain_offset_msaa ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        Image multisample_depth_stencil{}, resolved_depth_stencil{};
        Buffer depth_stencil_pixels{};
        if (depth_stencil_resolve) {
            multisample_depth_stencil = image(depth_stencil_format, target.width, target.height,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | transient_usage |
                    (retain_offset_msaa && !transient_msaa ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0u) |
                    (reads_transient_msaa ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0u),
                raster_samples, imageless_transient || transient_depth_array ? 2u : target.layers,
                reads_transient_msaa ? VK_IMAGE_ASPECT_DEPTH_BIT : depth_stencil_aspects,
                base_layer);
            if (transient_msaa && (retain_offset_msaa || imageless_transient || transient_depth_array)) {
                require(!multisample_depth_stencil.lazily_allocated,
                    "offset transient depth array exposes persistent memory for writeback");
            }
            resolved_depth_stencil = image(depth_stencil_format, target.width, target.height,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    (depth_subpasses ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0u) |
                    (multiview ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0u),
                VK_SAMPLE_COUNT_1_BIT, target.layers, depth_subpasses ? VK_IMAGE_ASPECT_DEPTH_BIT : depth_stencil_aspects,
                base_layer);
            depth_stencil_pixels = buffer(8 * target.layers, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        }
        const auto input = input_attachment && !depth_subpasses ? image(VK_FORMAT_R8G8B8A8_UNORM, target.width, target.height,
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                (multiple_subpasses ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0u)) : Image{};
        auto storage = image(VK_FORMAT_R32_UINT, 3, instance_count,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        auto pixels = buffer(4 * viewport_width * target.layers, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        auto values = buffer(3 * instance_count * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkDescriptorSetLayoutBinding bindings[3]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       nullptr};
        if (geometry_effects)
            bindings[0].stageFlags |= VK_SHADER_STAGE_GEOMETRY_BIT;
        if (tess_control)
            bindings[0].stageFlags |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        if (evaluation_draw)
            bindings[0].stageFlags |= VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = input_attachment ? 3 : 2;
        sl.pBindings = bindings;
        if (pushed_sets) sl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        const VkDescriptorBindingFlags binding_flags[] = {VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, 0, 0};
        VkDescriptorSetLayoutBindingFlagsCreateInfo binding_info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        if (update_after_bind) {
            binding_info.bindingCount = sl.bindingCount;
            binding_info.pBindingFlags = binding_flags;
            sl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
            sl.pNext = &binding_info;
        }
        success(vkCreateDescriptorSetLayout(device, &sl, nullptr, &set_layout),
                "create set layout");
        VkDescriptorSetLayoutCreateInfo empty{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        success(vkCreateDescriptorSetLayout(device, &empty, nullptr, &empty_layout),
                "create unused empty layout");
        const uint32_t set_count = full_layout ? properties.limits.maxBoundDescriptorSets : 2;
        std::vector<VkDescriptorSetLayout> original_sets(set_count, empty_layout);
        original_sets.front() = set_layout;
        if (full_layout)
            std::printf("Using all %u descriptor set slots with a trailing empty set\n", set_count);
        const VkPushConstantRange push_ranges[]{
            {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float)},
            {tess_control ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT : VK_SHADER_STAGE_GEOMETRY_BIT,
             4, sizeof(uint32_t)},
            {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, 8, sizeof(uint32_t)},
        };
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = set_count;
        pl.pSetLayouts = original_sets.data();
        pl.pushConstantRangeCount = evaluation_draw ? 3u : geometry_effects || tess_control ? 2u : 1u;
        pl.pPushConstantRanges = push_ranges;
        success(vkCreatePipelineLayout(device, &pl, nullptr, &layout), "create pipeline layout");
        VkDescriptorSet set{};
        struct PushData {
            VkDescriptorBufferInfo buffer;
            VkDescriptorImageInfo image;
        };
        if (pushed_sets) {
            const VkDescriptorUpdateTemplateEntry entries[] = {
                {0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, offsetof(PushData, buffer),
                    sizeof(VkDescriptorBufferInfo)},
                {1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, offsetof(PushData, image),
                    sizeof(VkDescriptorImageInfo)},
            };
            VkDescriptorUpdateTemplateCreateInfo ti{VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO};
            ti.descriptorUpdateEntryCount = 2;
            ti.pDescriptorUpdateEntries = entries;
            ti.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
            ti.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            ti.pipelineLayout = layout;
            success(vkCreateDescriptorUpdateTemplate(device, &ti, nullptr, &push_template),
                    "create graphics push descriptor template");
        } else {
            VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
                                            {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1}};
            VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dp.maxSets = 1;
            if (update_after_bind) dp.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
            dp.poolSizeCount = sl.bindingCount;
            dp.pPoolSizes = sizes;
            success(vkCreateDescriptorPool(device, &dp, nullptr, &descriptors),
                    "create descriptor pool");
            VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            da.descriptorPool = descriptors;
            da.descriptorSetCount = 1;
            da.pSetLayouts = &set_layout;
            success(vkAllocateDescriptorSets(device, &da, &set), "allocate descriptors");
        }
        VkDescriptorBufferInfo db{counters.handle, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo di{};
        di.imageView = storage.view;
        di.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        const VkDescriptorImageInfo subpass_input{VK_NULL_HANDLE,
            reads_transient_msaa ? multisample_depth_stencil.view : depth_subpasses ? resolved_depth_stencil.view : input.view,
            depth_subpasses ?
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < sl.bindingCount; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = bindings[i].descriptorType;
        }
        writes[0].pBufferInfo = &db;
        writes[1].pImageInfo = &di;
        writes[2].pImageInfo = &subpass_input;
        if (!pushed_sets) vkUpdateDescriptorSets(device, sl.bindingCount, writes, 0, nullptr);

        VkPipelineShaderStageCreateInfo stages[4]{};
        for (auto &stage : stages) {
            stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.pName = "main";
        }
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        std::string vertex_text = vertex_store_source;
        if (active_feedback && !shader_feedback) {
            vertex_text.insert(vertex_text.find("OpMemoryModel"), "OpCapability TransformFeedback\n");
            vertex_text.insert(vertex_text.find('\n', vertex_text.find("OpEntryPoint")),
                " %capture_id\nOpExecutionMode %main Xfb");
            vertex_text.insert(vertex_text.find("OpDecorate %vertex"),
                "OpDecorate %capture_id Location 2\nOpDecorate %capture_id Flat\n"
                "OpDecorate %capture_id XfbBuffer 0\nOpDecorate %capture_id XfbStride 8\nOpDecorate %capture_id Offset 4\n");
            vertex_text.insert(vertex_text.find("%ptrout ="),
                "%capture_ptr = OpTypePointer Output %uint\n");
            vertex_text.insert(vertex_text.find("%main = OpFunction"),
                "%capture_id = OpVariable %capture_ptr Output\n");
            vertex_text.insert(vertex_text.find("%texel ="), "OpStore %capture_id %value\n");
        }
        std::string fragment_text = vertex_store_fragment;
        if (tess_replay_points) {
            const auto patch = [&](const char* from, const char* to) {
                const auto offset = fragment_text.find(from);
                require(offset != std::string::npos, "point fragment counter substitution");
                fragment_text.replace(offset, strlen(from), to);
            };
            patch("OpMemberDecorate %Buffer 1 Offset 4", "OpMemberDecorate %Buffer 1 Offset 4\n"
                "OpMemberDecorate %Buffer 2 Offset 20");
            patch("%Buffer = OpTypeStruct %uint %uint", "%Buffer = OpTypeStruct %uint %uint %uint");
            patch("%magic = OpConstant %uint 123", "%magic = OpConstant %uint 123\n%point_counter_index = OpConstant %uint 2");
            patch("%label = OpLabel", "%label = OpLabel\n"
                "%point_counter = OpAccessChain %ptruint %data %point_counter_index\n"
                "%point_previous = OpAtomicIAdd %uint %point_counter %one %zero %one\n");
        }
        const auto* fragment_primitive_mode = std::getenv("VKFIX_TEST_FRAGMENT_PRIMITIVE_ID");
        if (evaluation_draw && fragment_primitive_mode) {
            const bool whole_block = !strcmp(fragment_primitive_mode, "block");
            const bool member = whole_block || !strcmp(fragment_primitive_mode, "member");
            const auto patch = [&](const char* from, const std::string& to) {
                const auto offset = fragment_text.find(from);
                require(offset != std::string::npos, "fragment primitive ID fixture substitution");
                fragment_text.replace(offset, strlen(from), to);
            };
            patch("OpCapability Shader\n", "OpCapability Shader\nOpCapability Geometry\n");
            patch("%color %output\n", "%color %output %primitive_id\n");
            const std::string decorations = member ? "OpDecorate %PrimitiveInputs Block\n"
                "OpMemberDecorate %PrimitiveInputs 0 BuiltIn FragCoord\n"
                "OpMemberDecorate %PrimitiveInputs 1 BuiltIn PrimitiveId\n"
                "OpMemberDecorate %PrimitiveInputs 1 Flat\n" :
                "OpDecorate %primitive_id BuiltIn PrimitiveId\nOpDecorate %primitive_id Flat\n";
            patch("OpDecorate %color Location 0\n", "OpDecorate %color Location 0\n" + decorations);
            const std::string input = member ? "%PrimitiveInputs = OpTypeStruct %v4 %uint\n"
                "%ptr_primitive_block = OpTypePointer Input %PrimitiveInputs\n"
                "%half = OpConstant %float 0.5\n%primitive_id = OpVariable %ptr_primitive_block Input\n" :
                "%primitive_id = OpVariable %ptr_primitive_id Input\n";
            patch("%data = OpVariable", "%ptr_primitive_id = OpTypePointer Input %uint\n"
                "%bool4 = OpTypeVector %bool 4\n%black = OpConstantComposite %v4 %fzero %fzero %fzero %fzero\n" +
                input + "%data = OpVariable");
            const std::string load = whole_block ? "%inputs = OpLoad %PrimitiveInputs %primitive_id\n"
                "%coord = OpCompositeExtract %v4 %inputs 0\n%patch_id = OpCompositeExtract %uint %inputs 1\n" :
                member ? "%id_addr = OpAccessChain %ptr_primitive_id %primitive_id %one\n"
                "%patch_id = OpLoad %uint %id_addr\n%coord_addr = OpAccessChain %ptrin %primitive_id %zero\n"
                "%coord = OpLoad %v4 %coord_addr\n" : "%patch_id = OpLoad %uint %primitive_id\n";
            const std::string check = member ? "%id_ok = OpIEqual %bool %patch_id %zero\n"
                "%coord_y = OpCompositeExtract %float %coord 1\n%coord_ok = OpFOrdEqual %bool %coord_y %half\n"
                "%id_matches = OpLogicalAnd %bool %id_ok %coord_ok\n" : "%id_matches = OpIEqual %bool %patch_id %zero\n";
            // The two instances each have a single patch. Its ID must be zero
            // in both instances even though replay emits one triangle list.
            patch("OpStore %output %scaled", load + check +
                "%correct_id = OpCompositeConstruct %bool4 %id_matches %id_matches %id_matches %id_matches\n"
                "%result_color = OpSelect %v4 %correct_id %scaled %black\nOpStore %output %result_color");
        }
        if (input_attachment) {
            const auto patch_fragment = [&](const std::string& from, const std::string& to) {
                const auto offset = fragment_text.find(from);
                require(offset != std::string::npos, "input attachment fixture substitution");
                fragment_text.replace(offset, from.size(), to);
            };
            patch_fragment("OpCapability Shader", "OpCapability Shader\nOpCapability InputAttachment");
            patch_fragment("OpDecorate %output Location 0", "OpDecorate %output Location 0\n"
                "OpDecorate %src DescriptorSet 0\nOpDecorate %src Binding 2\nOpDecorate %src InputAttachmentIndex 0");
            patch_fragment("%data = OpVariable", "%ivec2 = OpTypeVector %uint 2\n"
                "%coord = OpConstantComposite %ivec2 %zero %zero\n"
                "%input_one = OpConstant %float 1\n"
                "%Subpass = OpTypeImage %float SubpassData 0 0 0 2 Unknown\n"
                "%ptrsrc = OpTypePointer UniformConstant %Subpass\n"
                "%src = OpVariable %ptrsrc UniformConstant\n%data = OpVariable");
            patch_fragment("OpStore %output %scaled", depth_subpasses ?
                "%image = OpLoad %Subpass %src\n"
                "%factor = OpImageRead %v4 %image %coord\n"
                "%depth_value = OpCompositeExtract %float %factor 0\n"
                "%resolved = OpCompositeConstruct %v4 %depth_value %fzero %fzero %input_one\n"
                "OpStore %output %resolved" :
                "%image = OpLoad %Subpass %src\n%factor = OpImageRead %v4 %image %coord\n"
                "%mixed = OpFMul %v4 %scaled %factor\nOpStore %output %mixed");
            if (reads_transient_msaa) {
                patch_fragment("OpTypeImage %float SubpassData 0 0 0 2 Unknown",
                    "OpTypeImage %float SubpassData 0 0 1 2 Unknown");
                patch_fragment("OpImageRead %v4 %image %coord", "OpImageRead %v4 %image %coord Sample %zero");
            }
        }
        auto replace = [&](const std::string &from, const std::string &to) {
            const auto where = vertex_text.find(from);
            require(where != std::string::npos, "vertex fixture substitution");
            vertex_text.replace(where, from.size(), to);
        };
        constexpr VkDeviceSize feedback_offset = 16, feedback_initial_count = 8;
        constexpr VkDeviceSize feedback_final_count = feedback_initial_count + 12 * 8;
        // On Mali-G610 a native instanced capture can lose its last word at
        // the exact bound limit. Leave room to exercise the replay counters.
        constexpr VkDeviceSize feedback_size = feedback_final_count + 16;
        const uint32_t start_counts[]{91, uint32_t(feedback_initial_count), 93};
        const uint32_t end_counts[]{92, 0, 94};
        const auto counter_usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
            (address_feedback ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
        const auto feedback_output = active_feedback ?
            buffer(feedback_offset + feedback_size + 8, VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT) : Buffer{};
        const auto feedback_start = active_feedback ?
            buffer(sizeof(start_counts), counter_usage, start_counts) : Buffer{};
        const auto feedback_final = active_feedback ?
            buffer(sizeof(end_counts), counter_usage, end_counts) : Buffer{};
        const auto feedback_empty_draw = empty_feedback ?
            buffer(sizeof(VkDrawIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) : Buffer{};
        const VkDrawIndirectCommand feedback_draw_args{3, 2, 1, 2};
        const VkDrawIndexedIndirectCommand feedback_index_args{3, 2, 1, 1, 2};
        const auto feedback_draw = empty_feedback && !legacy ?
            buffer(sizeof(feedback_draw_args), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &feedback_draw_args) : Buffer{};
        const auto feedback_indexed = empty_feedback && legacy ?
            buffer(sizeof(feedback_index_args), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &feedback_index_args) : Buffer{};
        const auto feedback_bind = reinterpret_cast<PFN_vkCmdBindTransformFeedbackBuffersEXT>(
            vkGetDeviceProcAddr(device, "vkCmdBindTransformFeedbackBuffersEXT"));
        const auto feedback_begin = reinterpret_cast<PFN_vkCmdBeginTransformFeedbackEXT>(
            vkGetDeviceProcAddr(device, "vkCmdBeginTransformFeedbackEXT"));
        const auto feedback_end = reinterpret_cast<PFN_vkCmdEndTransformFeedbackEXT>(
            vkGetDeviceProcAddr(device, "vkCmdEndTransformFeedbackEXT"));
        const auto feedback_begin_address = reinterpret_cast<PFN_vkCmdBeginTransformFeedback2EXT>(
            vkGetDeviceProcAddr(device, "vkCmdBeginTransformFeedback2EXT"));
        const auto feedback_end_address = reinterpret_cast<PFN_vkCmdEndTransformFeedback2EXT>(
            vkGetDeviceProcAddr(device, "vkCmdEndTransformFeedback2EXT"));
        VkDeviceAddress start_address = 0, end_address = 0;
        if (address_feedback) {
            const auto get_address = reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(
                vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddressKHR"));
            require(get_address, "look up feedback counter device address");
            const VkBufferDeviceAddressInfo start{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, feedback_start.handle};
            const VkBufferDeviceAddressInfo end{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, feedback_final.handle};
            start_address = get_address(device, &start);
            end_address = get_address(device, &end);
            require(start_address && end_address && feedback_begin_address && feedback_end_address, "look up address capture commands");
        }
        require(!active_feedback || (feedback_bind && feedback_begin && feedback_end), "look up active capture commands");
        if (multiview) {
            replace("OpCapability Shader", "OpCapability Shader\nOpCapability MultiView\n"
                    "OpExtension \"SPV_KHR_multiview\"");
            replace("%inpos %incolor\n", "%inpos %incolor %view\n");
            replace("OpDecorate %vertex BuiltIn VertexIndex",
                    "OpDecorate %vertex BuiltIn VertexIndex\nOpDecorate %view BuiltIn ViewIndex");
            replace("OpMemberDecorate %Block 1 Offset 4",
                    "OpMemberDecorate %Block 1 Offset 4\nOpMemberDecorate %Block 2 Offset 8\n"
                    "OpMemberDecorate %Block 3 Offset 12");
            replace("%Block = OpTypeStruct %uint %uint", "%Block = OpTypeStruct %uint %uint %uint %uint");
            replace("%vertex = OpVariable %ptrin Input", "%three = OpConstant %uint 3\n"
                    "%view = OpVariable %ptrin Input\n%vertex = OpVariable %ptrin Input");
            replace("OpStore %outcolor %finalcolor", "%view_id = OpLoad %int %view\n"
                    "%view_uint = OpBitcast %uint %view_id\n"
                    "%view_counter = OpAccessChain %ptruint %data %three\n"
                    "%view_sum = OpAtomicIAdd %uint %view_counter %one %zero %view_uint\n"
                    "%view_first = OpIEqual %bool %view_uint %zero\n"
                    "%view_mask = OpCompositeConstruct %b4 %view_first %view_first %view_first %view_first\n"
                    "%view_color = OpSelect %v4 %view_mask %finalcolor %red\nOpStore %outcolor %view_color");
            if (depth_stencil_resolve) {
                replace("%fone = OpConstant %float 1", "%fone = OpConstant %float 1\n"
                    "%view_far = OpConstant %float 0.25");
                replace("%clip = OpCompositeConstruct %v4 %x %y %fzero %fone",
                    "%view_depth = OpSelect %float %view_first %fzero %view_far\n"
                    "%clip = OpCompositeConstruct %v4 %x %y %view_depth %fone");
            }
        }
        if (narrow_interfaces) {
            const std::string storage = "OpCapability Shader\nOpCapability StorageInputOutput16\n"
                "OpExtension \"SPV_KHR_16bit_storage\"";
            const std::string narrow_types = "%half = OpTypeFloat 16\n%short = OpTypeInt 16 1\n"
                "%half4 = OpTypeVector %half 4\n";
            replace("OpCapability Shader", storage);
            replace("%outcolor %inpos %incolor\n", "%outcolor %inpos %incolor %outtag\n");
            replace("OpDecorate %outcolor Location 0\n", "OpDecorate %outcolor Location 0\n"
                "OpDecorate %outtag Location 2\nOpDecorate %outtag Flat\n");
            replace("%ptrin2 = OpTypePointer Input %v2", narrow_types +
                "%half2 = OpTypeVector %half 2\n%ptrin2 = OpTypePointer Input %half2\n"
                "%pnarrow = OpTypePointer Output %half4\n%ptag = OpTypePointer Output %short");
            replace("%outcolor = OpVariable %ptrout Output", "%tagvalue = OpConstant %int -1234\n"
                "%outcolor = OpVariable %pnarrow Output\n%outtag = OpVariable %ptag Output");
            replace("OpStore %outcolor %finalcolor\n%pos = OpLoad %v2 %inpos",
                "%narrowcolor = OpFConvert %half4 %finalcolor\nOpStore %outcolor %narrowcolor\n"
                "%narrowtag = OpSConvert %short %tagvalue\nOpStore %outtag %narrowtag\n"
                "%narrowpos = OpLoad %half2 %inpos\n%pos = OpFConvert %v2 %narrowpos");

            const auto replace_fragment = [&](const char* from, const std::string& to) {
                const auto offset = fragment_text.find(from);
                require(offset != std::string::npos, "fragment fixture substitution");
                fragment_text.replace(offset, strlen(from), to);
            };
            replace_fragment("OpCapability Shader", storage);
            replace_fragment("%color %output\n", "%color %output %tag\n");
            replace_fragment("OpDecorate %color Location 0\n", "OpDecorate %color Location 0\n"
                "OpDecorate %tag Location 2\nOpDecorate %tag Flat\n");
            replace_fragment("%ptrin = OpTypePointer Input %v4", narrow_types +
                "%int = OpTypeInt 32 1\n%ptrin = OpTypePointer Input %half4\n%ptag = OpTypePointer Input %short");
            replace_fragment("%color = OpVariable %ptrin Input", "%tagvalue = OpConstant %int -1234\n"
                "%tag = OpVariable %ptag Input\n%color = OpVariable %ptrin Input");
            replace_fragment("%scale = OpSelect %float %descriptor_ok %gain %fzero\n%value = OpLoad %v4 %color",
                "%narrowtag = OpLoad %short %tag\n%tag32 = OpSConvert %int %narrowtag\n"
                "%tag_ok = OpIEqual %bool %tag32 %tagvalue\n%valid = OpLogicalAnd %bool %descriptor_ok %tag_ok\n"
                "%scale = OpSelect %float %valid %gain %fzero\n"
                "%narrowcolor = OpLoad %half4 %color\n%value = OpFConvert %v4 %narrowcolor");
            if (half_bit_patterns) {
                replace("OpDecorate %outcolor Location 0", "OpDecorate %outcolor Location 0\nOpDecorate %outcolor Flat");
                replace("%ptrin4 = OpTypePointer Input %v4", "%ptrin4 = OpTypePointer Input %half4");
                replace("%color = OpLoad %v4 %incolor\n%ok4 = OpCompositeConstruct %b4 %ok %ok %ok %ok\n"
                    "%finalcolor = OpSelect %v4 %ok4 %color %red\n%narrowcolor = OpFConvert %half4 %finalcolor",
                    "%narrowcolor = OpLoad %half4 %incolor");
                replace_fragment("OpCapability Shader", "OpCapability Shader\nOpCapability Float16");
                replace_fragment("OpDecorate %color Location 0", "OpDecorate %color Location 0\nOpDecorate %color Flat");
                replace_fragment("%ptrin = OpTypePointer Input %half4", "%half2 = OpTypeVector %half 2\n"
                    "%bool4 = OpTypeVector %bool 4\n%ptrin = OpTypePointer Input %half4");
                replace_fragment("%data = OpVariable %ptrbuffer Uniform", "%fone = OpConstant %float 1\n"
                    "%lower_expected = OpConstant %uint 0x80007e31\n%upper_expected = OpConstant %uint 0xfc000001\n"
                    "%green = OpConstantComposite %v4 %fzero %fone %fzero %fone\n"
                    "%black = OpConstantComposite %v4 %fzero %fzero %fzero %fone\n%data = OpVariable %ptrbuffer Uniform");
                replace_fragment("%value = OpFConvert %v4 %narrowcolor", "%lower = OpVectorShuffle %half2 %narrowcolor %narrowcolor 0 1\n"
                    "%upper = OpVectorShuffle %half2 %narrowcolor %narrowcolor 2 3\n"
                    "%lower_bits = OpBitcast %uint %lower\n%upper_bits = OpBitcast %uint %upper\n"
                    "%lower_ok = OpIEqual %bool %lower_bits %lower_expected\n%upper_ok = OpIEqual %bool %upper_bits %upper_expected\n"
                    "%bits_ok = OpLogicalAnd %bool %lower_ok %upper_ok\n"
                    "%mask = OpCompositeConstruct %bool4 %bits_ok %bits_ok %bits_ok %bits_ok\n"
                    "%value = OpSelect %v4 %mask %green %black");
            }
        }
        float position_scale = 3.0f;
        const VkSpecializationMapEntry scale_entry{93, 0, sizeof(position_scale)};
        const VkSpecializationInfo scale_info{1, &scale_entry, sizeof(position_scale), &position_scale};
        if (dynamic_input) {
            replace("OpDecorate %vertex BuiltIn VertexIndex", "OpDecorate %vertex BuiltIn VertexIndex\n"
                "OpDecorate %position_scale SpecId 93");
            replace("%data = OpVariable", "%position_scale = OpSpecConstant %float 1\n%data = OpVariable");
            replace("%clip = OpCompositeConstruct %v4 %x %y %fzero %fone",
                "%sx = OpFMul %float %x %position_scale\n%sy = OpFMul %float %y %position_scale\n"
                "%clip = OpCompositeConstruct %v4 %sx %sy %fzero %fone");
            stages[0].pSpecializationInfo = &scale_info;
        }
        if (dynamic_restart) {
            replace("%data = OpVariable", "%vertex256 = OpConstant %int 256\n"
                "%vertex3 = OpConstant %int 3\n%data = OpVariable");
            replace("%v = OpLoad %int %vertex", "%actual_vertex = OpLoad %int %vertex\n"
                "%high_vertex = OpIEqual %bool %actual_vertex %vertex256\n"
                "%v = OpSelect %int %high_vertex %vertex3 %actual_vertex");
        }
        if (indirect_draws || multi_draws) {
            replace("OpCapability Shader", "OpCapability Shader\nOpCapability DrawParameters\n"
                    "OpExtension \"SPV_KHR_shader_draw_parameters\"");
            replace("%inpos %incolor\n", "%inpos %incolor %draw_index\n");
            replace("OpDecorate %vertex BuiltIn VertexIndex", "OpDecorate %vertex BuiltIn VertexIndex\n"
                    "OpDecorate %draw_index BuiltIn DrawIndex");
            replace("OpMemberDecorate %Block 1 Offset 4", "OpMemberDecorate %Block 1 Offset 4\n"
                    "OpMemberDecorate %Block 2 Offset 8\nOpMemberDecorate %Block 3 Offset 12");
            replace("%Block = OpTypeStruct %uint %uint", "%Block = OpTypeStruct %uint %uint %uint %uint");
            replace("%vertex = OpVariable %ptrin Input", "%three = OpConstant %uint 3\n"
                    "%draw_index = OpVariable %ptrin Input\n%vertex = OpVariable %ptrin Input");
            replace("%ok = OpIEqual", "%draw_counter = OpAccessChain %ptruint %data %three\n"
                    "%draw_id = OpLoad %int %draw_index\n"
                    "%draw_value = OpBitcast %uint %draw_id\n"
                    "%old_draw = OpAtomicIAdd %uint %draw_counter %one %zero %draw_value\n"
                    "%ok = OpIEqual");
            if (counted && !preserve_blend && !tess_control && !bounded_inputs && !bind_sizes) {
                replace("%three = OpConstant %uint 3", "%three = OpConstant %uint 3\n"
                        "%later_draw = OpConstant %uint 4");
                replace("OpStore %outcolor %finalcolor", "%before_later = OpULessThan %bool %draw_value %later_draw\n"
                        "%choose_red = OpCompositeConstruct %b4 %before_later %before_later %before_later %before_later\n"
                        "%draw_color = OpSelect %v4 %choose_red %red %finalcolor\n"
                        "OpStore %outcolor %draw_color");
            }
        }
        if (geometry || tess_control) {
            replace("OpDecorate %position BuiltIn Position",
                    "OpDecorate %PerVertex Block\nOpMemberDecorate %PerVertex 0 BuiltIn Position");
            replace("%position = OpVariable %ptrout Output",
                    "%PerVertex = OpTypeStruct %v4\n%ptrvertex = OpTypePointer Output %PerVertex\n"
                    "%position = OpVariable %ptrvertex Output");
            replace("OpStore %position %clip",
                    "%position_field = OpAccessChain %ptrout %position %zero\n"
                    "OpStore %position_field %clip");
        }
        if (image_atomics) {
            replace("OpDecorate %image NonReadable", "");
            replace("%ptrimage = OpTypePointer UniformConstant %Image",
                    "%ptrimage = OpTypePointer UniformConstant %Image\n%ptrimageuint = "
                    "OpTypePointer Image %uint");
            replace("OpImageWrite %img %coord %texel",
                    "%atomicptr = OpImageTexelPointer %ptrimageuint %image %coord %zero\n%imageold "
                    "= OpAtomicIAdd %uint %atomicptr %one %zero %value");
        }
        if (std::getenv("VKFIX_TEST_MULTIPLE_SHADER_ENTRIES")) {
            replace("OpEntryPoint Vertex %main \"main\"", "OpEntryPoint Vertex %main \"selected\"");
            replace("OpDecorate %vertex", "OpEntryPoint Vertex %alternate \"main\" %alternate_input %alternate_position\n"
                "OpDecorate %alternate_input Location 7\nOpDecorate %alternate_position BuiltIn Position\nOpDecorate %vertex");
            replace("%main = OpFunction", "%alternate_input = OpVariable %ptrin4 Input\n"
                "%alternate_position = OpVariable %ptrout Output\n%main = OpFunction");
            vertex_text += R"(
%alternate = OpFunction %void None %fn
%alternate_label = OpLabel
%alternate_value = OpLoad %v4 %alternate_input
OpStore %alternate_position %alternate_value
OpReturn
OpFunctionEnd
)";
            stages[0].pName = "selected";
        }
        const bool grouped_decorations = std::getenv("VKFIX_TEST_GROUPED_SHADER_DECORATIONS");
        if (grouped_decorations) {
            replace("OpDecorate %inpos Location 0",
                "OpDecorate %position_location Location 0\n"
                "%position_location = OpDecorationGroup\nOpGroupDecorate %position_location %inpos");
            replace("OpMemberDecorate %Block 0 Offset 0",
                "OpDecorate %first_counter_offset Offset 0\n"
                "%first_counter_offset = OpDecorationGroup\nOpGroupMemberDecorate %first_counter_offset %Block 0");
        }
        std::array<std::vector<uint32_t>, 4> inline_words;
        std::array<VkShaderModuleCreateInfo, 4> inline_modules{};
        const auto set_stage_code = [&](uint32_t index, const char* source, bool lowered) {
            if (!inline_preraster || !lowered) {
                stages[index].module = shader(source);
                return;
            }
            inline_words[index] = assemble_shader(source);
            auto& info = inline_modules[index];
            info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            info.codeSize = inline_words[index].size() * sizeof(uint32_t);
            info.pCode = inline_words[index].data();
            stages[index].pNext = &info;
        };
        set_stage_code(0, vertex_text.c_str(), true);
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = shader(fragment_text.c_str());
        if (geometry) {
            stages[2].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
            auto code = geometry_effects ? geometry_with_atomic(false, primitive_restart) :
                                           std::string(vertex_store_geometry);
            if (shader_feedback) add_shader_feedback(code, "OpEmitVertex");
            set_stage_code(2, code.c_str(), geometry_effects);
        }
        if (tess_control) {
            stages[2].stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
            std::string code = vertex_store_tess_control;
            std::string evaluation = evaluation_draw ? evaluation_with_atomic(16, true) :
                                                       vertex_store_tess_evaluation;
            if (dense_evaluation) {
                const std::string level = "%fone = OpConstant %float 1\n";
                code.replace(code.find(level), level.size(), "%fone = OpConstant %float 64\n");
            }
            if (shader_feedback) add_shader_feedback(evaluation, "OpReturn");
            if (native_control) {
                const std::string effect = "%cell = OpAccessChain %counter_value %counter %zero\n"
                    "%previous = OpAtomicIAdd %uint %cell %one %zero %delta\n";
                code.erase(code.find(effect), effect.size());
            }
            if (counted) {
                // The patch size can be declared by the evaluation stage.
                const std::string size = "OpExecutionMode %main OutputVertices 3";
                const std::string order = "OpExecutionMode %main VertexOrderCcw";
                code.replace(code.find(size), size.size(), order);
                evaluation.replace(evaluation.find(order), order.size(), size);
            }
            if (tess_feedback_points || tess_replay_points) {
                const std::string mode = "OpExecutionMode %main OutputVertices 3\n";
                code.insert(code.find(mode) + mode.size(), "OpExecutionMode %main PointMode\n");
                const std::string position = "OpStore %position_out %position";
                if (tess_replay_points) {
                    evaluation.insert(evaluation.find("%main = OpFunction"),
                        "%point_one = OpConstant %float 1\n%point_spacing = OpConstant %float 0.6666667\n");
                    evaluation.replace(evaluation.find(position), position.size(),
                        "%point_base = OpFSub %float %z %x\n"
                        "%point_x = OpFMul %float %point_base %point_spacing\n"
                        "%point_center = OpCompositeConstruct %v4 %point_x %fzero %fzero %point_one\n"
                        "OpStore %position_out %point_center");
                } else {
                    evaluation.insert(evaluation.find("%main = OpFunction"),
                        "%point_one = OpConstant %float 1\n"
                        "%point_center = OpConstantComposite %v4 %fzero %fzero %fzero %point_one\n");
                    evaluation.replace(evaluation.find(position), position.size(), "OpStore %position_out %point_center");
                }
            } else if (tess_replay_lines) {
                const std::string domain = "OpExecutionMode %main Triangles";
                evaluation.replace(evaluation.find(domain), domain.size(), "OpExecutionMode %main Isolines");
                evaluation.insert(evaluation.find("%main = OpFunction"),
                    "%line_one = OpConstant %float 1\n%line_two = OpConstant %float 2\n");
                const std::string position = "OpStore %position_out %position";
                evaluation.replace(evaluation.find(position), position.size(),
                    "%line_scaled = OpFMul %float %x %line_two\n"
                    "%line_x = OpFSub %float %line_scaled %line_one\n"
                    "%line_position = OpCompositeConstruct %v4 %line_x %fzero %fzero %line_one\n"
                    "OpStore %position_out %line_position");
            }
            if (grouped_decorations) {
                const std::string control_location = "OpDecorate %color_in Location 0";
                code.replace(code.find(control_location), control_location.size(),
                    "OpDecorate %color_location Location 0\n"
                    "%color_location = OpDecorationGroup\nOpGroupDecorate %color_location %color_in");
                const std::string evaluation_location = "OpDecorate %color_in Location 0";
                evaluation.replace(evaluation.find(evaluation_location), evaluation_location.size(),
                    "OpDecorate %color_location Location 0\n"
                    "%color_location = OpDecorationGroup\nOpGroupDecorate %color_location %color_in");
            }
            set_stage_code(2, code.c_str(), !native_control || evaluation_draw);
            stages[3].stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
            set_stage_code(3, evaluation.c_str(), evaluation_draw);
        }
        VkVertexInputBindingDescription vb[] = {{0, half_input ? 4u : 8u, VK_VERTEX_INPUT_RATE_VERTEX},
                                                {1, color_stride, VK_VERTEX_INPUT_RATE_INSTANCE}};
        VkVertexInputAttributeDescription va[] = {{0, 0, position_format, 0}, {1, 1, color_format, 0}};
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        const VkVertexInputBindingDivisorDescriptionEXT instance_binding{1, instance_divisor.value_or(1)};
        VkPipelineVertexInputDivisorStateCreateInfoEXT divisor_state{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
        divisor_state.vertexBindingDivisorCount = 1;
        divisor_state.pVertexBindingDivisors = &instance_binding;
        vi.pNext = instance_divisor ? &divisor_state : nullptr;
        vi.vertexBindingDescriptionCount = 2;
        vi.pVertexBindingDescriptions = vb;
        vi.vertexAttributeDescriptionCount = 2;
        vi.pVertexAttributeDescriptions = va;
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = tess_control ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        if (primitive_restart) {
            if (!tess_control) ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            ia.primitiveRestartEnable = !dynamic_restart;
        }
        VkPipelineTessellationStateCreateInfo tessellation{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        tessellation.patchControlPoints = 3;
        const int32_t pixel_x = evaluation_draw ? 1 : 0;
        VkViewport viewport{float(pixel_x), 0, float(viewport_width), 1, 0, 1};
        VkRect2D scissor{{pixel_x, 0}, {viewport_width, 1}};
        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = vs.scissorCount = 1;
        vs.pViewports = &viewport;
        vs.pScissors = &scissor;
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = raster_samples;
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 15;
        if (preserve_blend && !depth_subpasses) {
            // Each covering instance adds one eighth green. A second CLEAR
            // between draws would discard the previous green result.
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        }
        VkPipelineColorBlendStateCreateInfo bs{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        bs.attachmentCount = 1;
        bs.pAttachments = &ba;
        bs.blendConstants[1] = dynamic_restart || dynamic_topology ? 0.0625f : 0.125f;
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.viewMask = view_mask;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &format;
        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        VkPipelineDepthStencilStateCreateInfo depth_stencil{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        if (depth_stencil_resolve) {
            rendering.depthAttachmentFormat = rendering.stencilAttachmentFormat = depth_stencil_format;
            depth_stencil.depthTestEnable = depth_stencil.depthWriteEnable = depth_stencil.stencilTestEnable = VK_TRUE;
            if (retain_offset_msaa) depth_stencil.depthWriteEnable = VK_FALSE;
            depth_stencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
            depth_stencil.front.passOp = retain_offset_msaa ? VK_STENCIL_OP_KEEP : VK_STENCIL_OP_REPLACE;
            depth_stencil.front.compareOp = VK_COMPARE_OP_ALWAYS;
            depth_stencil.front.compareMask = depth_stencil.front.writeMask = 0xff;
            depth_stencil.front.reference = 37;
            depth_stencil.back = depth_stencil.front;
            ci.pDepthStencilState = &depth_stencil;
        }
        std::vector<VkDynamicState> graphics_states;
        if (evaluation_draw)
            graphics_states = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        if (dynamic_restart)
            graphics_states.push_back(VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE);
        if (dynamic_topology)
            graphics_states.push_back(VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY);
        if (dynamic_input) {
            graphics_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
            graphics_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE);
        }
        VkPipelineDynamicStateCreateInfo dynamic_bounds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic_bounds.dynamicStateCount = uint32_t(graphics_states.size());
        dynamic_bounds.pDynamicStates = graphics_states.data();
        ci.pDynamicState = graphics_states.empty() ? nullptr : &dynamic_bounds;
        ci.pNext = &rendering;
        ci.stageCount = tess_control ? 4u : geometry ? 3u : 2u;
        ci.pStages = stages;
        ci.pVertexInputState = dynamic_input ? nullptr : &vi;
        ci.pInputAssemblyState = &ia;
        ci.pTessellationState = tess_control ? &tessellation : nullptr;
        ci.pViewportState = &vs;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pColorBlendState = &bs;
        ci.layout = layout;
        std::array<VkImageView, 5> imageless_views{};
        uint32_t imageless_attachment_count = 0;
        const bool color_input = input_attachment && !depth_subpasses;
        const uint32_t depth_index = 2 + uint32_t(color_input);
        if (legacy) {
            VkAttachmentDescription color_info{};
            color_info.format = format;
            color_info.samples = raster_samples;
            color_info.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color_info.storeOp = color_resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
            color_info.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            color_info.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            color_info.initialLayout = color_info.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkAttachmentReference color_ref{0, color_info.initialLayout};
            const VkAttachmentReference resolve_ref{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            auto resolve_info = color_info;
            resolve_info.samples = VK_SAMPLE_COUNT_1_BIT;
            resolve_info.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            resolve_info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            resolve_info.finalLayout = multiview ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            auto input_info = resolve_info;
            input_info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            input_info.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            input_info.initialLayout = input_info.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            if (multiple_subpasses) {
                input_info.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                input_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            }
            const uint32_t input_index = color_resolve ? 2u : 1u;
            const VkAttachmentReference input_ref{input_index, subpass_input.imageLayout};
            const VkAttachmentDescription attachments[]{color_info,
                color_resolve ? resolve_info : input_info, input_info};
            VkSubpassDescription subpass{};
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1;
            subpass.pColorAttachments = &color_ref;
            subpass.pResolveAttachments = color_resolve ? &resolve_ref : nullptr;
            subpass.inputAttachmentCount = input_attachment ? 1 : 0;
            subpass.pInputAttachments = input_attachment ? &input_ref : nullptr;
            const VkAttachmentReference producer_ref{input_index, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription producer{};
            producer.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            producer.colorAttachmentCount = 1;
            producer.pColorAttachments = &producer_ref;
            const VkSubpassDescription passes[]{producer, subpass};
            const VkSubpassDependency earlier{0, 1, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_INPUT_ATTACHMENT_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT};
            VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            VkRenderPassMultiviewCreateInfo multiview_pass{VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO};
            if (view_mask) {
                multiview_pass.subpassCount = 1;
                multiview_pass.pViewMasks = &view_mask;
                rp.pNext = &multiview_pass;
            }
            rp.attachmentCount = 1 + uint32_t(color_resolve) + uint32_t(color_input);
            rp.pAttachments = attachments;
            rp.subpassCount = multiple_subpasses ? 2 : 1;
            rp.pSubpasses = multiple_subpasses ? passes : &subpass;
            rp.dependencyCount = multiple_subpasses ? 1 : 0;
            rp.pDependencies = multiple_subpasses ? &earlier : nullptr;
            const bool split_conditional_view = conditional_replay && multiview && !conditional_outside;
            const VkSubpassDependency conditional_self{0, 0,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0, 0, VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT};
            if (split_conditional_view) {
                rp.dependencyCount = 1;
                rp.pDependencies = &conditional_self;
            }
            if (render_pass2) {
                VkAttachmentDescription2 attachments2[5]{};
                for (uint32_t i = 0; i < rp.attachmentCount; ++i) {
                    const auto& a = attachments[i];
                    attachments2[i] = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, nullptr,
                        a.flags, a.format, a.samples, a.loadOp, a.storeOp, a.stencilLoadOp,
                        a.stencilStoreOp, a.initialLayout, a.finalLayout};
                }
                const VkAttachmentReference2 color_ref2{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
                    nullptr, 0, color_ref.layout, VK_IMAGE_ASPECT_COLOR_BIT};
                const VkAttachmentReference2 resolve_ref2{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
                    nullptr, 1, resolve_ref.layout, VK_IMAGE_ASPECT_COLOR_BIT};
                const VkAttachmentReference2 input_ref2{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
                    nullptr, reads_transient_msaa ? depth_index : depth_subpasses ? depth_index + 1 : input_index,
                    input_ref.layout,
                    depth_subpasses ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT};
                const VkAttachmentReferenceStencilLayout stencil_reference{
                    VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT, nullptr, VK_IMAGE_LAYOUT_GENERAL};
                const VkAttachmentReference2 depth_ref2{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
                    separate_depth_stencil ? &stencil_reference : nullptr, depth_index, depth_layout, depth_stencil_aspects};
                const VkAttachmentReference2 depth_resolve_ref2{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
                    separate_depth_stencil ? &stencil_reference : nullptr, depth_index + 1, depth_layout, depth_stencil_aspects};
                const VkAttachmentDescriptionStencilLayout stencil_source{
                    VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT, nullptr,
                    VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL};
                const VkAttachmentDescriptionStencilLayout stencil_resolved{
                    VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT, nullptr,
                    multiview ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL};
                const VkSubpassDescriptionDepthStencilResolve resolve_depth{
                    VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE, nullptr,
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, &depth_resolve_ref2};
                VkSubpassDescription2 subpass2{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2};
                subpass2.viewMask = view_mask;
                subpass2.pipelineBindPoint = subpass.pipelineBindPoint;
                subpass2.colorAttachmentCount = 1;
                subpass2.pColorAttachments = &color_ref2;
                subpass2.pResolveAttachments = color_resolve ? &resolve_ref2 : nullptr;
                subpass2.inputAttachmentCount = subpass.inputAttachmentCount;
                subpass2.pInputAttachments = input_attachment ? &input_ref2 : nullptr;
                if (depth_stencil_resolve) {
                    attachments2[depth_index] = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
                        separate_depth_stencil ? &stencil_source : nullptr,
                        0, depth_stencil_format, raster_samples, msaa_load,
                        msaa_store, msaa_load, msaa_store, depth_layout, depth_layout};
                    attachments2[depth_index + 1] = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
                        separate_depth_stencil ? &stencil_resolved : nullptr,
                        0, depth_stencil_format, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                        VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                        VK_ATTACHMENT_STORE_OP_STORE, depth_layout,
                        multiview ? depth_layout : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
                    subpass2.pDepthStencilAttachment = &depth_ref2;
                    subpass2.pNext = &resolve_depth;
                }
                VkRenderPassCreateInfo2 rp2{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2};
                rp2.attachmentCount = rp.attachmentCount + (depth_stencil_resolve ? 2 : 0);
                rp2.pAttachments = attachments2;
                rp2.subpassCount = 1;
                rp2.pSubpasses = &subpass2;
                const VkSubpassDependency2 conditional_self2{VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2, nullptr,
                    0, 0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0, 0, VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT, 0};
                if (split_conditional_view) {
                    rp2.dependencyCount = 1;
                    rp2.pDependencies = &conditional_self2;
                }
                VkSubpassDescription2 depth_passes[]{subpass2, subpass2};
                const VkSubpassDependency2 depth_dependency{VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2, nullptr,
                    0, 1, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        (reads_transient_msaa ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT : 0u),
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        (reads_transient_msaa ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0u),
                    VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
                        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_DEPENDENCY_BY_REGION_BIT, 0};
                const uint32_t preserved_resolve = depth_index + 1;
                if (depth_subpasses) {
                    // The second subpass reads the depth attachment or its
                    // resolve while continuing to write multisample color.
                    depth_passes[0].inputAttachmentCount = 0;
                    depth_passes[0].pInputAttachments = nullptr;
                    depth_passes[0].pResolveAttachments = nullptr;
                    depth_passes[1].pDepthStencilAttachment = nullptr;
                    depth_passes[1].pNext = nullptr;
                    if (reads_transient_msaa) {
                        depth_passes[1].preserveAttachmentCount = 1;
                        depth_passes[1].pPreserveAttachments = &preserved_resolve;
                    }
                    rp2.subpassCount = 2;
                    rp2.pSubpasses = depth_passes;
                    rp2.dependencyCount = 1;
                    rp2.pDependencies = &depth_dependency;
                }
                success(vkCreateRenderPass2KHR(device, &rp2, nullptr, &render_pass), "create render pass 2");
            } else {
                success(vkCreateRenderPass(device, &rp, nullptr, &render_pass), "create legacy render pass");
            }
            VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fb.renderPass = render_pass;
            VkImageView views[5]{color_resolve ? multisample_target.view : target.view,
                color_resolve ? target.view : input.view, input.view};
            fb.attachmentCount = rp.attachmentCount;
            if (depth_stencil_resolve) {
                views[depth_index] = multisample_depth_stencil.view;
                views[depth_index + 1] = resolved_depth_stencil.view;
                fb.attachmentCount += 2;
            }
            fb.pAttachments = views;
            fb.width = target.width;
            fb.height = fb.layers = 1;
            VkFramebufferAttachmentsCreateInfo declarations{VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO};
            std::array<VkFramebufferAttachmentImageInfo, 4> images_info{};
            if (imageless_transient) {
                require(fb.attachmentCount == images_info.size(), "imageless fixture attachment count");
                const VkImageUsageFlags usages[]{
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
                for (uint32_t i = 0; i < images_info.size(); ++i) {
                    images_info[i] = {VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO, nullptr,
                        0, usages[i], fb.width, fb.height, i == depth_index ? 2u : 1u,
                        1, i < depth_index ? &format : &depth_stencil_format};
                    imageless_views[i] = views[i];
                }
                imageless_attachment_count = fb.attachmentCount;
                declarations.attachmentImageInfoCount = fb.attachmentCount;
                declarations.pAttachmentImageInfos = images_info.data();
                fb.flags = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT;
                fb.pAttachments = nullptr;
                fb.pNext = &declarations;
            }
            success(vkCreateFramebuffer(device, &fb, nullptr, &framebuffer), "create legacy framebuffer");
            ci.pNext = nullptr;
            ci.renderPass = render_pass;
        }
        if (multiple_subpasses) {
            auto producer_info = ci;
            std::vector<VkPipelineShaderStageCreateInfo> producer_stages(ci.pStages, ci.pStages + ci.stageCount);
            producer_stages[1].module = shader(vertex_store_fragment);
            producer_info.pStages = producer_stages.data();
            auto producer_blend = bs;
            auto producer_attachment = ba;
            producer_attachment.blendEnable = VK_FALSE;
            producer_blend.pAttachments = &producer_attachment;
            producer_info.pColorBlendState = &producer_blend;
            success(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &producer_info, nullptr,
                        &input_producer_pipeline), "create input producer subpass pipeline");
            ci.subpass = 1;
            if (depth_subpasses) ci.pDepthStencilState = nullptr;
        }
        const auto compilation_start = std::chrono::steady_clock::now();
        if (derivation == Derivation::None) {
            success(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline),
                    "create compute/replay pipeline");
        } else {
            ci.flags |= VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT;
            ci.basePipelineIndex = -1;
            auto derived = ci;
            derived.flags = (derived.flags & ~VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT) |
                            VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            VkPipeline parent{};
            VkResult result;
            if (derivation == Derivation::BatchIndex) {
                derived.basePipelineIndex = 0;
                const VkGraphicsPipelineCreateInfo batch[]{ci, derived};
                VkPipeline handles[2]{};
                result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 2, batch, nullptr, handles);
                parent = handles[0];
                pipeline = handles[1];
            } else {
                result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &parent);
                if (result == VK_SUCCESS) {
                    derived.basePipelineHandle = parent;
                    result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &derived, nullptr, &pipeline);
                }
            }
            if (parent) vkDestroyPipeline(device, parent, nullptr);
            success(result, "create derived compute/replay pipeline");
        }
        for (auto& words : inline_words)
            std::vector<uint32_t>().swap(words);
        if (dynamic_input) {
            // The late compute variant may not read caller-owned create info or a dead module.
            position_scale = 0.0f;
            if (stages[0].module) {
                vkDestroyShaderModule(device, stages[0].module, nullptr);
                shaders.erase(std::find(shaders.begin(), shaders.end(), stages[0].module));
            }
        }
        std::printf("Compute/replay pipeline creation: elapsed_ms=%.3f persistent_cache=%s\n",
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compilation_start).count(),
            pipeline_cache ? "enabled" : "disabled");
        const auto baseline = vertex_stats(device);
        if (frames > 1) {
            for (unsigned i = 0; i < 1000; ++i) {
                VkDescriptorSetLayout temporary_set{};
                success(vkCreateDescriptorSetLayout(device, &empty, nullptr, &temporary_set),
                        "create churn set layout");
                VkPipelineLayoutCreateInfo temporary_info{
                    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
                temporary_info.setLayoutCount = 1;
                temporary_info.pSetLayouts = &temporary_set;
                VkPipelineLayout temporary_layout{};
                success(vkCreatePipelineLayout(device, &temporary_info, nullptr, &temporary_layout),
                        "create churn pipeline layout");
                vkDestroyDescriptorSetLayout(device, temporary_set, nullptr);
                vkDestroyPipelineLayout(device, temporary_layout, nullptr);
            }
            const auto after = vertex_stats(device);
            require(after.cloned_set_layouts == baseline.cloned_set_layouts &&
                        after.cloned_pipeline_layouts == baseline.cloned_pipeline_layouts,
                    "native clone count stays bounded after layout churn");
            std::printf("PASS: 1000 real layout create/destroy cycles return to baseline\n");
        }
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = pool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        success(vkAllocateCommandBuffers(device, &ca, &cmd), "allocate command buffer");
        VkCommandBuffer secondary{};
        if (secondary_draws) {
            ca.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            success(vkAllocateCommandBuffers(device, &ca, &secondary), "allocate secondary command buffer");
        }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        attachment.imageView = color_resolve ? multisample_target.view : target.view;
        attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = color_resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        if (color_resolve) {
            attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            attachment.resolveImageView = target.view;
            attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        attachment.clearValue.color.float32[2] = 1;
        attachment.clearValue.color.float32[3] = 1;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {target.width, target.height}};
        ri.layerCount = 1;
        ri.viewMask = view_mask;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &attachment;
        VkRenderingAttachmentInfo depth_stencil_attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingAttachmentInfo stencil_attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (depth_stencil_resolve) {
            depth_stencil_attachment.imageView = multisample_depth_stencil.view;
            depth_stencil_attachment.imageLayout = depth_layout;
            depth_stencil_attachment.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            depth_stencil_attachment.resolveImageView = resolved_depth_stencil.view;
            depth_stencil_attachment.resolveImageLayout = depth_layout;
            depth_stencil_attachment.loadOp = msaa_load;
            depth_stencil_attachment.storeOp = msaa_store;
            depth_stencil_attachment.clearValue.depthStencil = {1.0f, 0};
            ri.pDepthAttachment = ri.pStencilAttachment = &depth_stencil_attachment;
            if (separate_depth_stencil) {
                stencil_attachment = depth_stencil_attachment;
                stencil_attachment.imageLayout = VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;
                stencil_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
                ri.pStencilAttachment = &stencil_attachment;
            }
        }
        VkRenderPassBeginInfo legacy_begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        const VkRenderPassAttachmentBeginInfo concrete_views{VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO,
            nullptr, imageless_attachment_count, imageless_views.data()};
        legacy_begin.pNext = imageless_transient ? &concrete_views : nullptr;
        legacy_begin.renderPass = render_pass;
        legacy_begin.framebuffer = framebuffer;
        legacy_begin.renderArea = ri.renderArea;
        VkClearValue clears[4]{attachment.clearValue};
        if (depth_stencil_resolve)
            clears[depth_index] = depth_stencil_attachment.clearValue;
        legacy_begin.clearValueCount = depth_stencil_resolve ? depth_index + 1 : multiple_subpasses ? 2 : 1;
        legacy_begin.pClearValues = clears;
        const VkSubpassBeginInfo subpass_begin{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO, nullptr,
            VK_SUBPASS_CONTENTS_INLINE};
        const VkSubpassEndInfo subpass_end{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
        const auto begin_scope = [&](bool use_secondary = false) {
            const auto contents = use_secondary ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE;
            if (render_pass2) {
                auto info = subpass_begin;
                info.contents = contents;
                vkCmdBeginRenderPass2KHR(cmd, &legacy_begin, &info);
            } else if (legacy) {
                vkCmdBeginRenderPass(cmd, &legacy_begin, contents);
            } else {
                auto info = ri;
                if (use_secondary) info.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
                vkCmdBeginRendering(cmd, &info);
            }
        };
        const auto end_scope = [&] {
            if (render_pass2) vkCmdEndRenderPass2KHR(cmd, &subpass_end);
            else if (legacy) vkCmdEndRenderPass(cmd);
            else vkCmdEndRendering(cmd);
        };
        const auto next_subpass = [&] {
            if (render_pass2) vkCmdNextSubpass2KHR(cmd, &subpass_begin, &subpass_end);
            else vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
        };
        uint64_t scratch_peak = 0;
        uint64_t expected_copied_bytes = baseline.copied_input_bytes;
        const uint32_t warmup_frames = frames > 16 ? 8 : 0;
        std::chrono::steady_clock::time_point timed_start;
        const auto finish_frame = [&](uint32_t frame) {
            auto recorded = vertex_stats(device);
            if (aliased_inputs) {
                if (frame == 0 || frame + 1 == frames || recorded.copied_input_bytes != expected_copied_bytes)
                    std::printf("Copied input bytes: actual=%llu expected=%llu\n",
                                (unsigned long long)recorded.copied_input_bytes,
                                (unsigned long long)expected_copied_bytes);
                require(recorded.copied_input_bytes == expected_copied_bytes,
                        "aliased bindings preserve the expected input copy count");
            }
            if (!frame)
                scratch_peak = recorded.peak_scratch_bytes;
            const auto max_arenas = (indirect_draws ? 5u : 2u) + uint32_t(empty_feedback) +
                (dynamic_restart || dynamic_topology || multiple_subpasses || in_pass_query ||
                 (active_feedback && !shader_feedback) ? 1u : 0u);
            require(recorded.live_draws > 0 && recorded.live_draws <= max_arenas * (secondary_draws ? 2 : 1) *
                        (multiview ? 2 : 1) && recorded.scratch_bytes != 0 &&
                        recorded.peak_scratch_bytes == scratch_peak,
                    "recorded GPU scratch allocation remains bounded across repeated frames");
            success(vkResetCommandBuffer(cmd, 0), "reset command buffer and scratch resources");
            if (secondary_draws)
                success(vkResetCommandBuffer(secondary, 0), "reset inherited secondary and its recording layouts");
            auto reset = vertex_stats(device);
            require(reset.scratch_bytes == baseline.scratch_bytes && reset.live_draws == 0 &&
                        reset.cloned_pipeline_layouts == baseline.cloned_pipeline_layouts &&
                        reset.cloned_set_layouts == baseline.cloned_set_layouts,
                    "reset retires GPU scratch and destroyed recording-layout references");
            if (frames > 1 && ((frame + 1) % 1000 == 0 || frame + 1 == frames))
                std::printf(
                    "Stress frames=%u scratch=%llu peak=%llu clonedSets=%llu clonedLayouts=%llu\n",
                    frame + 1, (unsigned long long)reset.scratch_bytes,
                    (unsigned long long)reset.peak_scratch_bytes,
                    (unsigned long long)reset.cloned_set_layouts,
                    (unsigned long long)reset.cloned_pipeline_layouts);
        };
        std::array<uint32_t, 22> initial_query_copy{};
        initial_query_copy[10] = 71;
        initial_query_copy[16] = 72;
        const auto native_query_copy = copy_occlusion ? buffer(sizeof(initial_query_copy),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, initial_query_copy.data()) : Buffer{};
        for (uint32_t frame = 0; frame < frames; ++frame) {
            if (frame == warmup_frames) timed_start = std::chrono::steady_clock::now();
            const bool limited = (bounded_inputs || bind_sizes) && (frame & 1);
            memcpy(counters.mapped, initial, sizeof(initial));
            success(vkBeginCommandBuffer(cmd, &begin), "begin command buffer");
            if (indirect_draws) {
                vkCmdUpdateBuffer(cmd, direct_indirect.handle, 0, sizeof(direct_args), &direct_args);
                vkCmdUpdateBuffer(cmd, indexed_indirect.handle, 0, sizeof(indexed_args), indexed_args);
                if (counted)
                    vkCmdUpdateBuffer(cmd, indirect_count.handle, 0, sizeof(visible_draw_count),
                                      &visible_draw_count);
                VkMemoryBarrier upload{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                upload.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                upload.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &upload, 0, nullptr, 0, nullptr);
            }
            transition(cmd, target,
                       frame ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                       multiview ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       0, multiview ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            if (multiview) {
                const VkClearColorValue sentinel{{0, 0, 1, 1}};
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, target.layers};
                vkCmdClearColorImage(cmd, target.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &sentinel, 1, &range);
                transition(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }
            if (color_resolve)
                transition(cmd, multisample_target, VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0,
                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            if (depth_stencil_resolve) {
                const auto prepare = [&](const Image& attachment, VkAccessFlags access, VkImageLayout stencil_layout) {
                    if (separate_depth_stencil) {
                        transition(cmd, attachment, VK_IMAGE_LAYOUT_UNDEFINED, depth_layout, 0, access,
                            VK_IMAGE_ASPECT_DEPTH_BIT);
                        transition(cmd, attachment, VK_IMAGE_LAYOUT_UNDEFINED, stencil_layout,
                            0, access, VK_IMAGE_ASPECT_STENCIL_BIT);
                    } else {
                        transition(cmd, attachment, VK_IMAGE_LAYOUT_UNDEFINED, depth_layout, 0, access,
                            depth_stencil_aspects);
                    }
                };
                if (retain_offset_msaa) {
                    if (frame == 0) {
                        if (transient_msaa) {
                            prepare(multisample_depth_stencil, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL);
                        } else {
                            transition(cmd, multisample_depth_stencil, VK_IMAGE_LAYOUT_UNDEFINED,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, depth_stencil_aspects);
                            const VkClearDepthStencilValue seed{0.125f, 53};
                            const VkImageSubresourceRange range{depth_stencil_aspects, 0, 1, 0, target.layers};
                            vkCmdClearDepthStencilImage(cmd, multisample_depth_stencil.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &seed, 1, &range);
                            transition(cmd, multisample_depth_stencil, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                depth_layout, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                                depth_stencil_aspects);
                        }
                    }
                } else {
                    prepare(multisample_depth_stencil, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL);
                }
                if (multiview) {
                    transition(cmd, resolved_depth_stencil, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, depth_stencil_aspects);
                    const VkClearDepthStencilValue sentinel{0.75f, 93};
                    const VkImageSubresourceRange range{depth_stencil_aspects, 0, 1, 0, target.layers};
                    vkCmdClearDepthStencilImage(cmd, resolved_depth_stencil.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        &sentinel, 1, &range);
                    if (separate_depth_stencil) {
                        transition(cmd, resolved_depth_stencil, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, depth_layout,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
                        transition(cmd, resolved_depth_stencil, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_STENCIL_BIT);
                    } else {
                        transition(cmd, resolved_depth_stencil, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, depth_layout,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, depth_stencil_aspects);
                    }
                } else {
                    prepare(resolved_depth_stencil, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        legacy ? VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
                }
            }
            if (input_attachment && !multiple_subpasses) {
                transition(cmd, input, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           0, VK_ACCESS_TRANSFER_WRITE_BIT);
                const VkClearColorValue factor{{1.0f, 0.5f, 1.0f, 1.0f}};
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cmd, input.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &factor, 1, &range);
                transition(cmd, input, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, subpass_input.imageLayout,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_INPUT_ATTACHMENT_READ_BIT);
            }
            transition(cmd, storage,
                       frame ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            VkClearColorValue cleared{};
            VkImageSubresourceRange storage_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, storage.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &cleared, 1, &storage_range);
            transition(cmd, storage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                       VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            VkMemoryBarrier adjacent{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            adjacent.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            adjacent.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
            auto duplicate_barrier = [&] {
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &adjacent, 0, nullptr, 0, nullptr);
            };
            duplicate_barrier();
            set_viewport(cmd, 0, 1, &viewport);
            set_scissor(cmd, 0, 1, &scissor);
            duplicate_barrier();
            const bool query_in_condition = occlusion && conditional_outside && segmented_queries;
            if (occlusion) {
                vkCmdResetQueryPool(cmd, occlusion, 0, copy_occlusion ? 3 : 2);
                if (!in_pass_query && !query_in_condition)
                    vkCmdBeginQuery(cmd, occlusion, 0, VK_QUERY_CONTROL_PRECISE_BIT);
            }
            const auto predicate_case = frame % 3;
            const bool predicate_skips = conditional_replay && predicate_case == 0;
            VkConditionalRenderingBeginInfoEXT condition{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
            if (conditional_replay) {
                auto* words = static_cast<uint32_t*>(predicate.mapped);
                words[1] = predicate_case == 1 ? 1u : 0u;
                VkMemoryBarrier visible{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                visible.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                visible.dstAccessMask = VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT,
                    0, 1, &visible, 0, nullptr, 0, nullptr);
                condition.buffer = predicate.handle;
                condition.offset = sizeof(uint32_t);
                condition.flags = predicate_case == 2 ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0u;
                if (conditional_outside) {
                    vkCmdBeginConditionalRenderingEXT(cmd, &condition);
                    if (query_in_condition && !in_pass_query)
                        vkCmdBeginQuery(cmd, occlusion, 0, VK_QUERY_CONTROL_PRECISE_BIT);
                }
            }
            if (occlusion_query && evaluation_draw && !in_pass_query && !multiple_subpasses) {
                // The same outer query also covers a whole pass without an emulated draw.
                begin_scope();
                end_scope();
            }
            begin_scope(secondary_draws);
            if (conditional_replay && !conditional_outside) vkCmdBeginConditionalRenderingEXT(cmd, &condition);
            if (retain_offset_msaa && transient_msaa && frame == 0) {
                VkClearAttachment clear{depth_stencil_aspects, 0, {}};
                clear.clearValue.depthStencil = {0.125f, 53};
                const VkClearRect rect{ri.renderArea, 0, 1};
                vkCmdClearAttachments(cmd, 1, &clear, 1, &rect);
            }
            if (multiview && !secondary_draws) {
                set_viewport(cmd, 0, 1, &viewport);
                set_scissor(cmd, 0, 1, &scissor);
            }
            const auto primary = cmd;
            if (secondary_draws) {
                VkCommandBufferInheritanceInfo inheritance{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
                inheritance.renderPass = render_pass;
                inheritance.framebuffer = framebuffer;
                VkCommandBufferInheritanceRenderingInfo rendering_info{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO};
                const VkCommandBufferInheritanceConditionalRenderingInfoEXT inherited_condition{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT, nullptr, VK_TRUE};
                if (conditional_replay) inheritance.pNext = &inherited_condition;
                if (!legacy) {
                    rendering_info.colorAttachmentCount = 1;
                    rendering_info.pColorAttachmentFormats = &format;
                    rendering_info.rasterizationSamples = raster_samples;
                    rendering_info.viewMask = view_mask;
                    if (conditional_replay) rendering_info.pNext = &inherited_condition;
                    inheritance.pNext = &rendering_info;
                }
                VkCommandBufferBeginInfo inherited_begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                inherited_begin.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
                                        VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
                inherited_begin.pInheritanceInfo = &inheritance;
                success(vkBeginCommandBuffer(secondary, &inherited_begin), "begin inherited secondary");
                cmd = secondary;
                set_viewport(cmd, 0, 1, &viewport);
                set_scissor(cmd, 0, 1, &scissor);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              multiple_subpasses ? input_producer_pipeline : pipeline);
            VkPipelineLayout recording_layout = layout;
            if (frames > 1 || equivalent_layouts) {
                VkDescriptorSetLayout equivalent_set{};
                if (equivalent_layouts) {
                    const VkDescriptorSetLayoutBinding reversed[] = {bindings[1], bindings[0]};
                    const VkDescriptorBindingFlags reversed_flags[] = {binding_flags[1], binding_flags[0]};
                    auto equivalent_binding_info = binding_info;
                    equivalent_binding_info.pBindingFlags = reversed_flags;
                    auto equivalent_info = sl;
                    equivalent_info.pBindings = reversed;
                    equivalent_info.pNext = update_after_bind ? &equivalent_binding_info : nullptr;
                    success(vkCreateDescriptorSetLayout(device, &equivalent_info, nullptr, &equivalent_set),
                            "create distinct, identically defined set layout");
                    original_sets.front() = equivalent_set;
                }
                const auto status = vkCreatePipelineLayout(device, &pl, nullptr, &recording_layout);
                if (equivalent_set) {
                    original_sets.front() = set_layout;
                    vkDestroyDescriptorSetLayout(device, equivalent_set, nullptr);
                }
                success(status,
                        "create frame descriptor layout");
            }
            if (pushed_sets && frame % 2) {
                const PushData payload{db, di};
                vkCmdPushDescriptorSetWithTemplateKHR(cmd, push_template, recording_layout, 0,
                    &payload);
            } else if (pushed_sets) {
                vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, recording_layout, 0,
                    2, writes);
            } else {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, recording_layout, 0, 1,
                                        &set, 0, nullptr);
            }
            const float gain = multiple_subpasses ? 0.5f : 1.0f;
            vkCmdPushConstants(cmd, recording_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(gain), &gain);
            const uint32_t increment = frame + 2;
            const uint32_t evaluation_increment = frame + 5;
            if (geometry_effects || tess_control)
                vkCmdPushConstants(cmd, recording_layout, push_ranges[1].stageFlags, 4,
                                   sizeof(increment), &increment);
            if (evaluation_draw)
                vkCmdPushConstants(cmd, recording_layout, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                                   8, sizeof(evaluation_increment), &evaluation_increment);
            if (recording_layout != layout)
                vkDestroyPipelineLayout(device, recording_layout, nullptr);
            VkBuffer vertex_buffers[] = {vertices.handle, color.handle};
            VkDeviceSize offsets[] = {half_input ? 2u : 4u, 0};
            VkBuffer index_buffer = index.handle;
            VkDeviceSize index_offset = index_bias;
            if (bounded_inputs && limited) vertex_buffers[1] = limited_color.handle;
            if (aliased_inputs) {
                const auto shared = bounded_inputs && limited ? limited_combined.handle : combined.handle;
                vertex_buffers[0] = vertex_buffers[1] = index_buffer = shared;
                offsets[1] = combined_color_offset;
                index_offset += positions_size;
                expected_copied_bytes += uint64_t(expected_copies) *
                                         (shared_bytes - (bounded_inputs && limited ? 4 : 0));
            }
            if (bind_sizes && limited) {
                VkDeviceSize sizes[]{positions_size - offsets[0], color_bytes - color_stride};
                vkCmdBindVertexBuffers2EXT(cmd, 0, 2, vertex_buffers, offsets, sizes, nullptr);
            } else if (cmd == secondary) {
                // Both captured binds must retain their values when the caller reuses its storage.
                VkBuffer buffer = vertex_buffers[0];
                VkDeviceSize offset = offsets[0];
                vkCmdBindVertexBuffers(cmd, 0, 1, &buffer, &offset);
                buffer = vertex_buffers[1];
                offset = offsets[1];
                vkCmdBindVertexBuffers(cmd, 1, 1, &buffer, &offset);
            } else {
                vkCmdBindVertexBuffers(cmd, 0, 2, vertex_buffers, offsets);
            }
            const VkVertexInputBindingDescription2EXT color_binding{
                VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 1, 4,
                VK_VERTEX_INPUT_RATE_INSTANCE, 1};
            const VkVertexInputAttributeDescription2EXT color_attribute{
                VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, 0};
            if (set_vertex_input) {
                const VkDeviceSize obsolete_stride = 4;
                vkCmdBindVertexBuffers2EXT(cmd, 0, 1, vertex_buffers, offsets, nullptr, &obsolete_stride);
                const VkVertexInputBindingDescription2EXT descriptions[]{
                    {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 0, 8, VK_VERTEX_INPUT_RATE_VERTEX, 1},
                    color_binding};
                const VkVertexInputAttributeDescription2EXT attrs[]{
                    {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
                    color_attribute};
                set_vertex_input(cmd, 2, descriptions, 2, attrs);
            }
            if (set_restart) set_restart(cmd, VK_FALSE);
            if (set_topology) set_topology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
            const bool clear_depth_stencil = depth_stencil_resolve && (retain_offset_msaa ? frame == 1 : frame % 2 == 1);
            const auto clear_resolve_source = [&] {
                VkClearAttachment clear{depth_stencil_aspects, 0, {}};
                clear.clearValue.depthStencil = {0.375f, 37};
                const VkClearRect rect{ri.renderArea, 0, 1};
                vkCmdClearAttachments(cmd, 1, &clear, 1, &rect);
            };
            if (multiple_subpasses) {
                vkCmdDraw(cmd, 3, instance_count, 1, 2);
                if (depth_subpasses && clear_depth_stencil) clear_resolve_source();
                next_subpass();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                if (reads_transient_msaa) {
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
                    vkCmdBindVertexBuffers(cmd, 0, 2, vertex_buffers, offsets);
                }
                const float consumer_gain = 1.0f;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(consumer_gain), &consumer_gain);
            }
            if (active_feedback) {
                feedback_bind(cmd, 0, 1, &feedback_output.handle, &feedback_offset, &feedback_size);
                if (address_feedback) {
                    VkBindTransformFeedbackBuffer2InfoEXT counter{VK_STRUCTURE_TYPE_BIND_TRANSFORM_FEEDBACK_BUFFER_2_INFO_EXT,
                        nullptr, {start_address + sizeof(uint32_t), sizeof(uint32_t)}, VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR};
                    feedback_begin_address(cmd, 0, 1, &counter);
                    counter.addressRange = {};
                } else {
                    VkBuffer counter = feedback_start.handle;
                    VkDeviceSize counter_offset = sizeof(uint32_t);
                    feedback_begin(cmd, 0, 1, &counter, &counter_offset);
                    counter = VK_NULL_HANDLE;
                    counter_offset = VK_WHOLE_SIZE;
                }
            }
            if (empty_feedback && (!legacy || address_feedback))
                vkCmdDrawIndirect(cmd, feedback_empty_draw.handle, 0, 1, sizeof(VkDrawIndirectCommand));
            vkCmdDraw(cmd, 0, instance_count, 1, 2);
            if (indirect_draws)
                vkCmdDrawIndirect(cmd, direct_indirect.handle, 0, 1, sizeof(direct_args));
            else if (multi_draws) {
                struct Entry { VkMultiDrawInfoEXT draw; uint32_t padding; };
                const Entry entries[]{{{0, 0}, 888}, {{0, 0}, 777}, {{1, 3}, 999}};
                // Exercise the layer's exported entry even on a native device
                // that does not advertise EXT_multi_draw. The driver only sees core draws.
                vkCmdDrawMultiEXT(cmd, 0, nullptr, instance_count, 2, 0);
                vkCmdDrawMultiEXT(cmd, std::size(entries), &entries[0].draw,
                                  instance_count, 2, sizeof(Entry));
            } else if (feedback_draw.handle)
                vkCmdDrawIndirect(cmd, feedback_draw.handle, 0, 1, sizeof(feedback_draw_args));
            else
                vkCmdDraw(cmd, 3, instance_count, 1, 2);
            if (active_feedback && !shader_feedback)
                vkCmdDraw(cmd, 1, instance_count, 1, 2);
            if (conditional_replay && multiview && !conditional_outside) {
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT,
                    0, nullptr, 0, nullptr, 0, nullptr);
            }
            if (set_vertex_input) {
                VkVertexInputBindingDescription2EXT descriptions[]{color_binding,
                    {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 2, 4, VK_VERTEX_INPUT_RATE_VERTEX, 1}};
                descriptions[0].divisor = 0;
                const VkVertexInputAttributeDescription2EXT attrs[]{color_attribute,
                    {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 0, 2, VK_FORMAT_R16G16_SNORM, 0}};
                set_vertex_input(cmd, 2, descriptions, 2, attrs);
                const VkDeviceSize alternate_offset = 2, alternate_stride = 8;
                vkCmdBindVertexBuffers2EXT(cmd, 2, 1, &alternate.handle, &alternate_offset, nullptr, &alternate_stride);
            }
            if (bind_index2)
                bind_index2(cmd, index_buffer, index_offset, indices_size - index_bias, index_type);
            else
                vkCmdBindIndexBuffer(cmd, index_buffer, index_offset, index_type);
            if (set_restart) set_restart(cmd, VK_TRUE);
            if (set_topology) set_topology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
            if (in_pass_query) vkCmdBeginQuery(cmd, occlusion, 0, VK_QUERY_CONTROL_PRECISE_BIT);
            if (counted)
                vkCmdDrawIndexedIndirectCountKHR(cmd, indexed_indirect.handle, 0,
                    indirect_count.handle, 0, uint32_t(std::size(indexed_args)), sizeof(IndexedDraw));
            else if (indirect_draws)
                vkCmdDrawIndexedIndirect(cmd, indexed_indirect.handle, 0, visible_draw_count,
                                         sizeof(IndexedDraw));
            else if (multi_draws) {
                struct Entry { VkMultiDrawIndexedInfoEXT draw; uint32_t padding; };
                const int32_t offset = 1;
                const Entry entries[]{{{0, 0, 0}, 777},
                    {{1, indexed_count, shared_vertex_offset ? -200 : offset}, 999}};
                vkCmdDrawMultiIndexedEXT(cmd, std::size(entries), &entries[0].draw,
                                         instance_count, 2, sizeof(Entry),
                                         shared_vertex_offset ? &offset : nullptr);
            } else if (feedback_indexed.handle)
                vkCmdDrawIndexedIndirect(cmd, feedback_indexed.handle, 0, 1, sizeof(feedback_index_args));
            else
                vkCmdDrawIndexed(cmd, indexed_count, instance_count, 1, 1, 2);
            if (active_feedback) {
                if (empty_feedback)
                    vkCmdDrawIndirect(cmd, feedback_empty_draw.handle, 0, 1, sizeof(VkDrawIndirectCommand));
                if (address_feedback) {
                    const VkBindTransformFeedbackBuffer2InfoEXT counter{VK_STRUCTURE_TYPE_BIND_TRANSFORM_FEEDBACK_BUFFER_2_INFO_EXT,
                        nullptr, {end_address + sizeof(uint32_t), sizeof(uint32_t)}, VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR};
                    feedback_end_address(cmd, 0, 1, &counter);
                } else {
                    const VkDeviceSize counter_offset = sizeof(uint32_t);
                    feedback_end(cmd, 0, 1, &feedback_final.handle, &counter_offset);
                }
            }
            if (in_pass_query) {
                vkCmdEndQuery(cmd, occlusion, 0);
                vkCmdDraw(cmd, 3, instance_count, 1, 2);
                vkCmdBeginQuery(cmd, occlusion, 1, VK_QUERY_CONTROL_PRECISE_BIT);
                vkCmdEndQuery(cmd, occlusion, 1);
            }
            if (set_restart) {
                set_restart(cmd, VK_FALSE);
                vkCmdDrawIndexed(cmd, 3, instance_count, 1 + indexed_count, 1, 2);
            }
            if (set_topology) {
                const float fan_gain = 0.5f;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(fan_gain), &fan_gain);
                set_topology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN);
                vkCmdDrawIndexed(cmd, indexed_count, instance_count, 1, 1, 2);
            }
            if (secondary_draws) {
                success(vkEndCommandBuffer(secondary), "end inherited secondary");
                cmd = primary;
                const VkCommandBuffer repeated[]{secondary, secondary};
                vkCmdExecuteCommands(cmd, uint32_t(std::size(repeated)), repeated);
            }
            if (clear_depth_stencil && !depth_subpasses) clear_resolve_source();
            if (conditional_replay && !conditional_outside) vkCmdEndConditionalRenderingEXT(cmd);
            end_scope();
            if (conditional_replay && conditional_outside && !query_in_condition) vkCmdEndConditionalRenderingEXT(cmd);
            if (occlusion && !in_pass_query) {
                vkCmdEndQuery(cmd, occlusion, 0);
                vkCmdBeginQuery(cmd, occlusion, 1, VK_QUERY_CONTROL_PRECISE_BIT);
                vkCmdEndQuery(cmd, occlusion, 1);
            }
            if (native_query_copy.handle) {
                vkCmdCopyQueryPoolResults(cmd, occlusion, 0, 1, native_query_copy.handle, 0, sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                vkCmdCopyQueryPoolResults(cmd, occlusion, 0, 1, native_query_copy.handle, 8, sizeof(uint32_t),
                    VK_QUERY_RESULT_WAIT_BIT);
                vkCmdCopyQueryPoolResults(cmd, occlusion, 0, 1, native_query_copy.handle, 16, 2 * sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
                vkCmdCopyQueryPoolResults(cmd, occlusion, 0, 2, native_query_copy.handle, 32, 24,
                    VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
                vkCmdCopyQueryPoolResults(cmd, occlusion, 2, 1, native_query_copy.handle, 72, 2 * sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_PARTIAL_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            }
            if (query_in_condition) vkCmdEndConditionalRenderingEXT(cmd);
            transition(cmd, target, legacy && color_resolve && !multiview ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL :
                                                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT);
            transition(cmd, storage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageSubresource.layerCount = target.layers;
            copy.imageExtent = {1, 1, 1};
            copy.imageOffset.x = pixel_x;
            copy.imageExtent.width = viewport_width;
            vkCmdCopyImageToBuffer(cmd, target.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   pixels.handle, 1, &copy);
            copy.imageExtent = {3, instance_count, 1};
            copy.imageSubresource.layerCount = 1;
            copy.imageOffset.x = 0;
            vkCmdCopyImageToBuffer(cmd, storage.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   values.handle, 1, &copy);
            if (depth_stencil_resolve) {
                if (separate_depth_stencil) {
                    transition(cmd, resolved_depth_stencil,
                        legacy && !multiview ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : depth_layout,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
                    transition(cmd, resolved_depth_stencil, VK_IMAGE_LAYOUT_GENERAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_ASPECT_STENCIL_BIT);
                } else {
                    transition(cmd, resolved_depth_stencil, legacy && !multiview ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : depth_layout,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT, depth_stencil_aspects);
                }
                std::array<VkBufferImageCopy, 8> regions{};
                for (uint32_t layer = 0; layer < target.layers; ++layer) {
                    auto& depth = regions[layer];
                    depth.bufferOffset = sizeof(float) * layer;
                    depth.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, layer, 1};
                    depth.imageExtent = {1, 1, 1};
                    auto& stencil = regions[target.layers + layer];
                    stencil = depth;
                    stencil.bufferOffset += sizeof(float) * target.layers;
                    stencil.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
                }
                vkCmdCopyImageToBuffer(cmd, resolved_depth_stencil.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       depth_stencil_pixels.handle, 2 * target.layers, regions.data());
            }
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
            success(vkEndCommandBuffer(cmd), "end command buffer");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            uint64_t draw_value = frame + 1;
            VkTimelineSemaphoreSubmitInfo timeline_submit{
                VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            if (async_timeline) {
                timeline_submit.signalSemaphoreValueCount = 1;
                timeline_submit.pSignalSemaphoreValues = &draw_value;
                submit.pNext = &timeline_submit;
                submit.signalSemaphoreCount = 1;
                submit.pSignalSemaphores = &timeline;
            }
            success(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit");
            success(vkQueueWaitIdle(queue), "wait GPU");
            if (occlusion) {
                uint64_t result[2][2]{};
                success(query_results(device, occlusion, 0, 2, sizeof(result), result, sizeof(result[0]),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT),
                        "read occlusion samples");
                const auto expected = predicate_skips ? 0 : uint64_t(instance_count) * (tess_replay_points ? 6 :
                    in_pass_query ? 1 : multiple_subpasses ? 3 : 2);
                std::printf("Occlusion samples: %llu expected %llu, empty query: %llu\n",
                    (unsigned long long)result[0][0], (unsigned long long)expected,
                    (unsigned long long)result[1][0]);
                if (tess_replay_points) {
                    const auto* values = static_cast<const uint32_t*>(counters.mapped);
                    std::printf("Point-mode TES counter: %u, fragment invocations: %u\n", values[4], values[5]);
                    require(values[5] == expected, "every visible tessellation point runs the fragment shader");
                    const auto* rgba = static_cast<const uint8_t*>(pixels.mapped);
                    for (uint32_t x = 0; x < viewport_width; ++x)
                        require(rgba[4 * x] == 0 && rgba[4 * x + 1] == 255 && rgba[4 * x + 2] == 0 && rgba[4 * x + 3] == 255,
                            "each captured tessellation point retains its pixel and primitive ID");
                }
                if (native_query_copy.handle) {
                    const auto* gpu = static_cast<const uint64_t*>(native_query_copy.mapped);
                    std::printf("GPU same-command query copies: 64-bit=%llu 32-bit=%u 64-bit-with-availability=%llu ready=%llu\n",
                        (unsigned long long)gpu[0], uint32_t(gpu[1]), (unsigned long long)gpu[2], (unsigned long long)gpu[3]);
                    require(gpu[0] == expected && uint32_t(gpu[1]) == expected && gpu[2] == expected && gpu[3],
                        "GPU query copies agree with host readback");
                    const auto* narrow = static_cast<const uint32_t*>(native_query_copy.mapped);
                    require(narrow[8] == expected && narrow[9] && narrow[10] == 71 &&
                            narrow[14] == 0 && narrow[15] && narrow[16] == 72 && gpu[9] == 0 && gpu[10] == 0,
                        "GPU query copies preserve stride, untouched bytes and unavailable results");
                }
                require(result[0][0] == expected && result[0][1] && result[1][0] == 0 && result[1][1],
                        "occlusion query counts exactly the draws between the application markers");
                if (segmented_queries) {
                    uint32_t narrow[2][3]{{0, 0, 71}, {0, 0, 72}};
                    success(query_results(device, occlusion, 0, 2, sizeof(narrow), narrow, sizeof(narrow[0]),
                                VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_WAIT_BIT),
                            "read and wait for 32-bit occlusion samples");
                    require(narrow[0][0] == expected && narrow[0][1] && narrow[0][2] == 71 &&
                            narrow[1][0] == 0 && narrow[1][1] && narrow[1][2] == 72,
                            "32-bit occlusion readback preserves availability and result stride");
                }
                if (frame == 0 && std::getenv("VKFIX_TEST_OCCLUSION_SEGMENT_SUM")) {
                    require(expected == 4, "query sum fixture needs four visible samples");
                    verify_occlusion_segment_sum();
                }
            }
            if (async_timeline) {
                uint64_t observed = 0;
                success(vkGetSemaphoreCounterValue(device, timeline, &observed),
                        "query draw timeline");
                require(observed == draw_value, "compute/replay draw timeline completion");
                if (frame + 1 == frames)
                    std::printf("PASS: asynchronous timeline completes the compute/replay draw\n");
            }
            const auto counter = static_cast<uint32_t *>(counters.mapped);
            finish_frame(frame);
            if (predicate_skips) {
                const uint8_t clear[]{0, 0, 255, 255};
                const auto* stored = static_cast<const uint32_t*>(values.mapped);
                const auto* colors = static_cast<const uint8_t*>(pixels.mapped);
                bool clear_preserved = true;
                for (uint32_t layer = 0; layer < target.layers; ++layer)
                    clear_preserved &= !std::memcmp(colors + sizeof(clear) * layer, clear, sizeof(clear));
                require(counter[0] == 0 && counter[1] == 123 &&
                        std::all_of(stored, stored + 3 * instance_count, [](uint32_t value) { return value == 0; }) &&
                        clear_preserved,
                        "false predicate skips pre-raster side effects and the replay draw");
                std::puts("PASS: false predicate preserves SSBO, storage image and clear color");
                continue;
            }
            if (frame + 1 == frames)
                std::printf("SSBO counters: %u, %u\n", counter[0], counter[1]);
            const uint32_t draw_vertices = (counted ? 2 * indexed_vertices : 3 + indexed_vertices) +
                                           (dynamic_restart ? 3 : 0) + (dynamic_topology ? indexed_vertices : 0) +
                                           ((multiple_subpasses || in_pass_query) ? 3 : 0) +
                                           uint32_t(active_feedback && !shader_feedback);
            const uint32_t draws_per_view = draw_vertices * instance_count * (secondary_draws ? 2 : 1);
            require(counter[0] == draws_per_view * (multiview ? 2 : 1) && counter[1] == 123,
                    "SSBO atomic side effects, excluding restart indices");
            if (active_feedback) {
                constexpr uint32_t expected_ids[]{201, 202, 203, 301, 302, 303, 203, 201, 202, 303, 301, 302};
                uint32_t expected[(feedback_offset + feedback_size + 8) / sizeof(uint32_t)]{};
                for (size_t i = 0; i < std::size(expected_ids); ++i)
                    expected[(feedback_offset + feedback_initial_count + 8 * i + 4) / sizeof(uint32_t)] =
                        shader_feedback ? 79225 : expected_ids[i];
                const auto* final_counters = static_cast<const uint32_t*>(feedback_final.mapped);
                const auto final_count = final_counters[1];
                const auto* actual = static_cast<const uint32_t*>(feedback_output.mapped);
                if (memcmp(actual, expected, sizeof(expected)) || final_count != feedback_final_count) {
                    std::printf("Feedback counter: %u, expected %llu. Output:", final_count,
                        static_cast<unsigned long long>(feedback_final_count));
                    for (size_t i = 0; i < std::size(expected); ++i)
                        if (actual[i] != expected[i]) std::printf(" [%zu]=%u (expected %u)", i, actual[i], expected[i]);
                    std::puts("");
                }
                require(!memcmp(actual, expected, sizeof(expected)) && final_count == feedback_final_count &&
                        final_counters[0] == end_counts[0] && final_counters[2] == end_counts[2],
                    "active capture appends complete primitives and returns the final counter after internal render splits");
                std::puts("PASS: active transform feedback survives direct and indexed vertex-store replay");
                if (empty_feedback)
                    std::puts("PASS: zero indirect draws preserve the running capture and final counter");
                if (address_feedback)
                    std::puts("PASS: device-address feedback loads and publishes exactly one 32-bit counter");
                if (shader_feedback)
                    std::puts("PASS: shader-stage transform feedback preserves data and counter across split draws");
            }
            if (multiview)
                require(counter[3] == second_view * draws_per_view,
                        "only selected ViewIndex values contribute to vertex atomics");
            if (indirect_draws)
                require(counter[3] == (counted ? 5u : 1u) * indexed_vertices * instance_count,
                        "gl_DrawID preserves the ordinal across empty records and replay groups");
            if (multi_draws)
                require(counter[3] == (2 * 3 + indexed_vertices) * instance_count,
                        "direct multi-draw keeps draw ordinals across empty strided records");
            if (geometry_effects) {
                std::printf("Geometry SSBO counter: %u\n", counter[2]);
                const auto primitives = dynamic_topology ? (counted ? 9u : 7u) : draw_vertices / 3;
                require(counter[2] == primitives * instance_count * increment,
                        "direct and indexed geometry atomics");
                if (primitive_restart) {
                    std::printf("Geometry PrimitiveId sum: %u\n", counter[4]);
                    require(counter[4] == (counted ? 2 : 1) * instance_count,
                            "geometry PrimitiveId remains consecutive across restart segments");
                }
            }
            if (tess_control)
                require(counter[2] == (native_control ? 0 : draw_vertices * instance_count * increment),
                    "control-stage atomics occur once per output vertex");
            if (evaluation_draw) {
                std::printf("TES application counter: %u\n", counter[4]);
                // A level-64 equal-spaced triangle has 6144 triangles and 192 boundary edges.
                const auto evaluation_vertices = dense_evaluation ? draw_vertices / 3 * 3169 :
                    tess_replay_lines ? draw_vertices / 3 * 2 : draw_vertices;
                require(counter[4] == evaluation_vertices * instance_count * evaluation_increment,
                        "TES atomics execute once across application draws");
            }
            const auto* layer_pixels = static_cast<const uint8_t*>(pixels.mapped);
            const auto* pixel = layer_pixels + 4 * base_layer;
            const bool last_instance_red = instance_divisor == 2;
            const int restart_green = dynamic_restart ? (counted ? 160 : 128) : counted ? 255 : 192;
            const int legacy_green = secondary_draws ? 255 : primitive_restart ? restart_green :
                (instance_divisor == 0 || in_pass_query) ? 191 : 128;
            const int expected_green = dynamic_topology ? (preserve_blend ? (counted ? 208 : 144) : 128) :
                dynamic_input ? (preserve_blend ? (counted ? 128 : 96) : 255) :
                limited ? 0 : preserve_blend ? legacy_green :
                last_instance_red ? 0 : 255;
            const int input_green = input_attachment ? expected_green / 2 : expected_green;
            const bool green_matches = std::abs(int(pixel[1]) - input_green) <= (preserve_blend ? 3 : 0);
            const bool pixel_matches = depth_subpasses ?
                pixel[0] == (clear_depth_stencil ? 96 : 0) && pixel[1] == 0 && pixel[2] == 0 && pixel[3] == 255 :
                packed_input_formats ?
                std::abs(int(pixel[0]) - (preserve_blend ? 0 : 25)) <= 1 &&
                    std::abs(int(pixel[1]) - (preserve_blend ? 64 : 128)) <= (preserve_blend ? 3 : 1) &&
                    std::abs(int(pixel[2]) - (preserve_blend ? 255 : 191)) <= 1 && pixel[3] == 170 :
                pixel[0] == (!limited && !preserve_blend && last_instance_red ? 255 : 0) && green_matches &&
                    pixel[2] == (preserve_blend ? 255 : 0) &&
                    pixel[3] == (multiple_subpasses || dynamic_topology ? 128 : limited ? 0 : 255);
            if (frame + 1 == frames || !pixel_matches)
                std::printf("Replay pixel: %u,%u,%u,%u\n", pixel[0], pixel[1], pixel[2], pixel[3]);
            if (depth_stencil_resolve) {
                const auto* bytes = static_cast<const uint8_t*>(depth_stencil_pixels.mapped);
                bool matches = true;
                for (uint32_t layer = 0; layer < target.layers; ++layer) {
                    float depth;
                    memcpy(&depth, bytes + layer * sizeof(depth), sizeof(depth));
                    const auto stencil = bytes[(target.layers + layer) * sizeof(depth)];
                    const bool inactive = multiview && !((view_mask << base_layer) & (1u << layer));
                    const float expected_depth = inactive ? 0.75f : retain_offset_msaa ?
                        (frame == 0 ? 0.125f : 0.375f) :
                        clear_depth_stencil ? 0.375f : layer == base_layer + second_view ? 0.25f : 0.0f;
                    const auto expected_stencil = inactive ? 93 : retain_offset_msaa && frame == 0 ? 53 : 37;
                    std::printf("Depth/stencil resolve layer %u: %g, %u\n", layer, depth, unsigned(stencil));
                    if (multiview)
                        std::printf("Color resolve layer %u: %u,%u,%u,%u\n", layer, layer_pixels[4 * layer],
                            layer_pixels[4 * layer + 1], layer_pixels[4 * layer + 2], layer_pixels[4 * layer + 3]);
                    matches &= depth == expected_depth && stencil == expected_stencil;
                }
                require(matches, "depth/stencil resolve preserves active and inactive layers");
            }
            if (!pixel_matches)
                std::printf("SSBO at pixel failure: %u, %u\n", counter[0], counter[1]);
            require(pixel_matches,
                "vertex input fetch, normalized instance color and atomic-return output replay");
            if (multiview) {
                const uint8_t red[]{uint8_t(reads_transient_msaa ? (clear_depth_stencil ? 96 : 64) : 255), 0, 0, 255};
                const uint8_t blue[]{0, 0, 255, 255};
                require(!std::memcmp(pixel + 4 * second_view, red, sizeof(red)), "selected nonzero view is red");
                for (uint32_t layer = 0; layer < target.layers; ++layer) {
                    if (!((view_mask << base_layer) & (1u << layer)))
                        require(!std::memcmp(layer_pixels + 4 * layer, blue, sizeof(blue)), "inactive layer stays blue");
                }
                std::printf("PASS: views 0 and %u have distinct raster output and ViewIndex atomics sum to %u\n",
                            second_view, counter[3]);
            }
            const auto image_values = static_cast<uint32_t *>(values.mapped);
            for (uint32_t y = 0; y < instance_count; ++y)
                for (uint32_t x = 0; x < 3; ++x) {
                    const uint32_t writes = dynamic_topology ? (counted ? 0 : 1) +
                        (counted ? 3 : 2) * (x == 1 ? 1 : 2) :
                        (primitive_restart ? (counted ? 4 : 3) : 2) + (dynamic_restart ? 1 : 0);
                    const auto expected = ((y + 2) * 100 + x + 1) * (image_atomics ? writes : 1);
                    if (frame + 1 == frames && (!dense_evaluation || y == 0 || y + 1 == instance_count))
                        std::printf("Storage image %u,%u: %u\n", x, y, image_values[y * 3 + x]);
                    require(image_values[y * 3 + x] == expected,
                            "storage image writes, base vertex/index offset and instance index");
                }
        }
        const auto elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - timed_start).count();
        std::printf("GPU loop: measured_frames=%u warmup_frames=%u elapsed_ms=%.3f ms_per_frame=%.6f\n",
                    frames - warmup_frames, warmup_frames, elapsed_ms, elapsed_ms / (frames - warmup_frames));
        if (bounded_inputs || bind_sizes)
            std::printf("PASS: GPU bounds fetches return zero and full-range rebindings restore vertex data\n");
        if (aliased_inputs)
            std::printf("PASS: aliased vertex/index inputs with %u copies per frame\n", expected_copies);
        std::printf(
            "PASS: %u GPU frames retain correct data and release scratch/layout resources\n",
            frames);
        if (indirect_draws)
            std::printf("PASS: GPU-written indirect arguments preserve draw parameters and skip inactive records\n");
        if (multi_draws)
            std::printf("PASS: direct multi-draw preserves strided records, DrawIndex and %s indexed offsets\n",
                        shared_vertex_offset ? "shared" : "per-draw");
        if (inline_preraster)
            std::printf("PASS: inline pre-raster SPIR-V is consumed before Vulkan pipeline creation returns\n");
        if (color_resolve)
            std::printf("PASS: four-sample color resolve retains both draws with a discardable multisample source\n");
        if (transient_msaa)
            std::printf("PASS: transient MSAA sources survive vertex replay\n");
        if (input_attachment)
            std::printf("PASS: fragment input attachment data survives vertex replay splits\n");
        if (multiple_subpasses)
            std::printf("PASS: both subpasses execute vertex atomics and forward an attachment written by the first draw\n");
        if (secondary_draws)
            std::printf("PASS: executing the same secondary twice preserves both sets of atomics and all blending\n");
        if (derivation != Derivation::None)
            std::printf("PASS: derived pipeline created by %s draws after its parent is destroyed\n",
                        derivation == Derivation::BatchIndex ? "batch index" : "parent handle");
        if (tess_control && !native_control)
            std::printf("PASS: control-stage atomics, cross-invocation output and native tessellation replay\n");
        if (evaluation_draw)
            std::printf("PASS: normal application draws preserve evaluation-stage atomics and raster output\n");
        if (dynamic_restart)
            std::printf("PASS: dynamic restart toggles correctly and the disabled draw treats UINT8_MAX as a vertex\n");
        if (dynamic_topology)
            std::printf("PASS: one pipeline assembles triangle lists, strips and fans with distinct raster contributions\n");
        if (dynamic_input)
            std::printf("PASS: one pipeline switches formats, bindings, strides and divisor after destroying its source shader\n"
                        "Dynamic vertex input copied %llu bytes\n",
                (unsigned long long)(vertex_stats(device).copied_input_bytes - baseline.copied_input_bytes));
        if (packed_input_formats)
            std::printf("PASS: half-float positions and packed 10:10:10:2 colors reach normal application draws\n");
        if (narrow_interfaces && !half_bit_patterns)
            std::printf("PASS: storage-only Float16 input and Float16/Int16 varyings survive native rasterization\n");
        if (half_bit_patterns)
            std::printf("PASS: the fragment shader sees the half NaN payload, negative zero, subnormal and infinity bits\n");
        success(vkBeginCommandBuffer(cmd, &begin), "begin rejection test");
        begin_scope();
        if (multiple_subpasses) next_subpass();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        if (set_restart) set_restart(cmd, VK_FALSE);
        if (set_topology) set_topology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        if (set_vertex_input) set_vertex_input(cmd, 0, nullptr, 0, nullptr);
        const uint32_t indirect_words[] = {3, 1, 0, 0};
        auto indirect =
            buffer(sizeof(indirect_words), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, indirect_words);
        vkCmdDrawIndirect(cmd, indirect.handle, 0, 1, sizeof(indirect_words));
        end_scope();
        require(vkEndCommandBuffer(cmd) == VK_ERROR_FEATURE_NOT_PRESENT,
                "indirect draw with missing descriptors must fail recording");
        std::printf("PASS: indirect draw with missing descriptors rejected without submission\n");
        std::printf("PASS: actual GPU compute/replay, SSBO atomics and storage image writes\n");
        vkDestroyCommandPool(device, pool, nullptr);
        pool = VK_NULL_HANDLE;
        require(vertex_stats(device).command_buffers == 0,
                "destroying a native command pool removes tracked commands");
        vkDestroyPipelineLayout(device, layout, nullptr);
        layout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        set_layout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(device, empty_layout, nullptr);
        empty_layout = VK_NULL_HANDLE;
        auto retained = vertex_stats(device);
        // The subpass recorder owns an extra layout used only to replay
        // bindings. Destroying the public layout can release that copy.
        require(retained.cloned_pipeline_layouts + 1 == baseline.cloned_pipeline_layouts &&
                    retained.cloned_set_layouts == baseline.cloned_set_layouts,
                "live replay pipelines retain their original layout definitions");
        vkDestroyPipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
        if (input_producer_pipeline) {
            vkDestroyPipeline(device, input_producer_pipeline, nullptr);
            input_producer_pipeline = VK_NULL_HANDLE;
        }
        auto retired = vertex_stats(device);
        require(retired.cloned_pipeline_layouts == 0 && retired.cloned_set_layouts == 0,
                "destroying the last pipeline releases cloned layouts before device shutdown");
        std::printf(
            "PASS: native layout and command-pool lifetimes retire every final reference\n");
    }
};
int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        Test test;
        bool image_atomics = false, async_timeline = false, automatic = false, optimized = false;
        bool bounded_inputs = false, aliased_inputs = false, bind_sizes = false;
        bool pipeline_cache = false, legacy = false, update_after_bind = false, render_pass2 = false;
        bool full_layout = false, pushed_sets = false, sized_index = false, equivalent_layouts = false;
        bool geometry = false, geometry_kernel = false, linked_geometry = false, geometry_raster = false;
        bool geometry_effects = false, indirect_draws = false, counted = false;
        bool strip_adjacency = false, tess_control = false, native_control = false, tess_evaluation = false;
        bool capture_tess_geometry = false;
        bool tess_geometry_runtime = false, tess_geometry_composed = false, tess_geometry_evaluation = false;
        bool tess_geometry_multiview = false, tess_geometry_msaa = false;
        VkFormat tess_geometry_msaa_depth = VK_FORMAT_UNDEFINED;
        bool tess_geometry_write_depth = false;
        bool tess_geometry_depth_resolve = false;
        bool evaluation_draw = false;
        bool primitive_restart = false;
        bool dynamic_restart = false, core_restart = false;
        bool dynamic_topology = false, core_topology = false;
        bool dynamic_input = false;
        bool vertex_format_kernel = false, packed_input_formats = false;
        bool narrow_interfaces = false;
        bool half_bit_patterns = false, multi_draws = false, shared_vertex_offset = false;
        bool inline_preraster = false, color_resolve = false, input_attachment = false, multiple_subpasses = false;
        bool vulkan_1_0 = false, occlusion_query = false, in_pass_query = false, secondary_draws = false;
        bool dynamic_secondary = false;
        bool multiview = false, depth_stencil_resolve = false, separate_depth_stencil = false;
        bool adjacent_multiview = false, offset_multiview = false, retain_offset_msaa = false, transient_msaa = false;
        bool imageless_transient = false, transient_depth_array = false;
        bool conditional_replay = false, conditional_outside = false;
        auto derivation = Test::Derivation::None;
        std::optional<uint32_t> instance_divisor;
        VkIndexType index_type = VK_INDEX_TYPE_UINT16;
        uint32_t frames = 1;
        uint32_t input_bytes = 0, expected_copies = 2;
        for (int i = 1; i < argc; ++i) {
            image_atomics |= !strcmp(argv[i], "--image-atomics");
            async_timeline |= !strcmp(argv[i], "--timeline");
            automatic |= !strcmp(argv[i], "--auto");
            optimized |= !strcmp(argv[i], "--optimized");
            bounded_inputs |= !strcmp(argv[i], "--bounds");
            aliased_inputs |= !strcmp(argv[i], "--aliased");
            bind_sizes |= !strcmp(argv[i], "--bind-sizes");
            pipeline_cache |= !strcmp(argv[i], "--pipeline-cache");
            legacy |= !strcmp(argv[i], "--legacy-render-pass");
            render_pass2 |= !strcmp(argv[i], "--legacy-render-pass2");
            update_after_bind |= !strcmp(argv[i], "--update-after-bind");
            full_layout |= !strcmp(argv[i], "--full-layout");
            pushed_sets |= !strcmp(argv[i], "--push-descriptors");
            sized_index |= !strcmp(argv[i], "--sized-index");
            equivalent_layouts |= !strcmp(argv[i], "--equivalent-layouts");
            geometry |= !strcmp(argv[i], "--geometry");
            geometry_effects |= !strcmp(argv[i], "--geometry-effects");
            indirect_draws |= !strcmp(argv[i], "--indirect");
            counted |= !strcmp(argv[i], "--indirect-count");
            strip_adjacency |= !strcmp(argv[i], "--geometry-adjacency-kernel");
            tess_control |= !strcmp(argv[i], "--tess-control");
            native_control |= !strcmp(argv[i], "--native-tess-control");
            tess_evaluation |= !strcmp(argv[i], "--tess-evaluation");
            capture_tess_geometry |= !strcmp(argv[i], "--capture-tess-geometry");
            tess_geometry_runtime |= !strcmp(argv[i], "--tess-geometry-runtime");
            tess_geometry_composed |= !strcmp(argv[i], "--tess-geometry-composed");
            tess_geometry_evaluation |= !strcmp(argv[i], "--tess-geometry-all-stages");
            tess_geometry_multiview |= !strcmp(argv[i], "--tess-geometry-multiview");
            tess_geometry_msaa |= !strcmp(argv[i], "--tess-msaa-color");
            if (!strcmp(argv[i], "--tess-msaa-depth")) tess_geometry_msaa_depth = VK_FORMAT_D16_UNORM;
            if (!strcmp(argv[i], "--tess-msaa-depth32")) tess_geometry_msaa_depth = VK_FORMAT_D32_SFLOAT;
            tess_geometry_write_depth |= !strcmp(argv[i], "--tess-msaa-depth-write");
            tess_geometry_depth_resolve |= !strcmp(argv[i], "--tess-msaa-depth-resolve");
            evaluation_draw |= !strcmp(argv[i], "--tess-evaluation-draw");
            primitive_restart |= !strcmp(argv[i], "--primitive-restart");
            dynamic_restart |= !strcmp(argv[i], "--dynamic-restart");
            core_restart |= !strcmp(argv[i], "--dynamic-restart-core");
            dynamic_topology |= !strcmp(argv[i], "--dynamic-topology");
            core_topology |= !strcmp(argv[i], "--dynamic-topology-core");
            dynamic_input |= !strcmp(argv[i], "--dynamic-input");
            vertex_format_kernel |= !strcmp(argv[i], "--vertex-format-kernel");
            packed_input_formats |= !strcmp(argv[i], "--packed-input-formats");
            narrow_interfaces |= !strcmp(argv[i], "--narrow-interfaces");
            half_bit_patterns |= !strcmp(argv[i], "--half-bit-patterns");
            multi_draws |= !strcmp(argv[i], "--multi-draw");
            shared_vertex_offset |= !strcmp(argv[i], "--multi-draw-shared-offset");
            inline_preraster |= !strcmp(argv[i], "--inline-preraster");
            color_resolve |= !strcmp(argv[i], "--color-resolve");
            depth_stencil_resolve |= !strcmp(argv[i], "--depth-stencil-resolve");
            separate_depth_stencil |= !strcmp(argv[i], "--separate-depth-stencil");
            input_attachment |= !strcmp(argv[i], "--input-attachment");
            multiple_subpasses |= !strcmp(argv[i], "--multiple-subpasses");
            vulkan_1_0 |= !strcmp(argv[i], "--vulkan-1.0");
            occlusion_query |= !strcmp(argv[i], "--occlusion-query");
            in_pass_query |= !strcmp(argv[i], "--occlusion-in-pass");
            secondary_draws |= !strcmp(argv[i], "--secondary-draws");
            dynamic_secondary |= !strcmp(argv[i], "--dynamic-secondary");
            if (!strcmp(argv[i], "--dynamic-multiview-secondary")) multiview = dynamic_secondary = true;
            if (!strcmp(argv[i], "--legacy-multiview")) multiview = legacy = true;
            if (!strcmp(argv[i], "--dynamic-multiview")) multiview = true;
            adjacent_multiview |= !strcmp(argv[i], "--adjacent-multiview");
            offset_multiview |= !strcmp(argv[i], "--offset-multiview");
            retain_offset_msaa |= !strcmp(argv[i], "--retain-offset-msaa");
            transient_msaa |= !strcmp(argv[i], "--transient-msaa");
            imageless_transient |= !strcmp(argv[i], "--imageless-transient");
            transient_depth_array |= !strcmp(argv[i], "--transient-depth-array");
            conditional_replay |= !strcmp(argv[i], "--conditional-replay");
            conditional_outside |= !strcmp(argv[i], "--conditional-outside");
            if (!strcmp(argv[i], "--derivative-index")) derivation = Test::Derivation::BatchIndex;
            if (!strcmp(argv[i], "--derivative-handle")) derivation = Test::Derivation::Handle;
            if (!strcmp(argv[i], "--instance-divisor=0")) instance_divisor = 0;
            if (!strcmp(argv[i], "--instance-divisor=2")) instance_divisor = 2;
            geometry_kernel |= !strcmp(argv[i], "--geometry-kernel");
            linked_geometry |= !strcmp(argv[i], "--linked-geometry-kernel");
            geometry_raster |= !strcmp(argv[i], "--geometry-raster");
            if (!strcmp(argv[i], "--index8")) index_type = VK_INDEX_TYPE_UINT8;
            if (!strcmp(argv[i], "--index32")) index_type = VK_INDEX_TYPE_UINT32;
            for (auto option : {std::make_pair("--input-bytes=", &input_bytes),
                                std::make_pair("--expected-copies=", &expected_copies)}) {
                const size_t length = strlen(option.first);
                if (!strncmp(argv[i], option.first, length)) {
                    char* end = nullptr;
                    auto value = strtoul(argv[i] + length, &end, 10);
                    const auto limit = option.second == &expected_copies ? 5ul : 16ul * 1024 * 1024;
                    require(end && !*end && (value > 0 || option.second == &expected_copies) && value <= limit,
                            "invalid benchmark argument");
                    *option.second = uint32_t(value);
                }
            }
            if (!strncmp(argv[i], "--frames=", 9)) {
                char *end = nullptr;
                auto count = strtoul(argv[i] + 9, &end, 10);
                require(end && !*end && count > 0 && count <= 100000, "invalid stress frame count");
                frames = uint32_t(count);
            }
        }
        dynamic_restart |= core_restart;
        dynamic_topology |= core_topology;
        geometry_effects |= dynamic_topology;
        if (dynamic_restart) index_type = VK_INDEX_TYPE_UINT8;
        input_attachment |= multiple_subpasses;
        legacy |= multiple_subpasses || secondary_draws;
        secondary_draws |= dynamic_secondary;
        multiview |= tess_geometry_multiview;
        tess_geometry_write_depth |= tess_geometry_depth_resolve;
        if (tess_geometry_write_depth && tess_geometry_msaa_depth == VK_FORMAT_UNDEFINED)
            tess_geometry_msaa_depth = VK_FORMAT_D16_UNORM;
        tess_geometry_msaa |= tess_geometry_msaa_depth != VK_FORMAT_UNDEFINED;
        tess_geometry_evaluation |= tess_geometry_msaa;
        tess_geometry_evaluation |= tess_geometry_multiview;
        tess_geometry_composed |= tess_geometry_evaluation;
        tess_geometry_runtime |= tess_geometry_composed;
        test.run(image_atomics, async_timeline, automatic, frames, optimized,
                 bounded_inputs, aliased_inputs, bind_sizes, input_bytes, expected_copies, pipeline_cache,
                 legacy || render_pass2, update_after_bind, render_pass2, full_layout, pushed_sets,
                 index_type, sized_index, equivalent_layouts, geometry || geometry_effects,
                 geometry_kernel || linked_geometry || strip_adjacency, linked_geometry || strip_adjacency,
                 geometry_raster, geometry_effects, indirect_draws || counted, counted, strip_adjacency,
                 tess_control || native_control || evaluation_draw, native_control, tess_evaluation,
                 evaluation_draw, instance_divisor, primitive_restart || dynamic_restart,
                 dynamic_restart, core_restart, dynamic_topology, core_topology, dynamic_input,
                 vertex_format_kernel, packed_input_formats, narrow_interfaces || half_bit_patterns,
                 half_bit_patterns, multi_draws || shared_vertex_offset, shared_vertex_offset,
                 inline_preraster, derivation, color_resolve || depth_stencil_resolve || transient_msaa, input_attachment,
                 multiple_subpasses, vulkan_1_0, occlusion_query || in_pass_query, in_pass_query, secondary_draws,
                 multiview, depth_stencil_resolve, separate_depth_stencil, adjacent_multiview, offset_multiview,
                 retain_offset_msaa, transient_msaa, imageless_transient, transient_depth_array,
                 conditional_replay || conditional_outside, conditional_outside,
                 capture_tess_geometry || tess_geometry_runtime, tess_geometry_runtime, tess_geometry_composed,
                 tess_geometry_evaluation, tess_geometry_multiview, tess_geometry_msaa, tess_geometry_msaa_depth,
                 tess_geometry_write_depth, tess_geometry_depth_resolve);
        return 0;
    } catch (const std::exception &error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
