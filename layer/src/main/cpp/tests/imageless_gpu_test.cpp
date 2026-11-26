#include "core/native_probe_resources.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
using vkfix::nativeprobe::check;
namespace {
struct Context {
    VkInstance instance{}; VkDevice device{};
    bool pending = false, retain_device = false;
    PFN_vkGetInstanceProcAddr gipa{}; PFN_vkGetDeviceProcAddr gdpa{};
    template<class T> T get(const char* name) {
        auto fn = reinterpret_cast<T>(gipa(instance,name));
        if (!fn) throw std::runtime_error(name); return fn;
    }
    template<class T> T dev(const char* name) {
        auto fn = reinterpret_cast<T>(gdpa(device,name));
        if (!fn) throw std::runtime_error(name); return fn;
    }
} p;
}
int main(int argc, char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    if (argc != 2) { printf("Usage: imageless_gpu_test <renderer.so>\n"); return 2; }
    setenv("VULKAN_FIX_EMULATE_IMAGELESS_FRAMEBUFFER","force",1);
    setenv("VULKAN_FIX_DISABLE_PIPELINE_CACHE","1",1);
    try {
        auto library = dlopen(argv[1],RTLD_NOW | RTLD_LOCAL);
        if (!library) throw std::runtime_error(dlerror());
        p.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library,"vkGetInstanceProcAddr"));
        if (!p.gipa) throw std::runtime_error("missing instance resolver");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        check(p.get<PFN_vkCreateInstance>("vkCreateInstance")(&ici,nullptr,&p.instance),"create instance");
        uint32_t count = 0; auto enumerate = p.get<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        check(enumerate(p.instance,&count,nullptr),"GPU count");
        if (!count) throw std::runtime_error("no GPU");
        std::vector<VkPhysicalDevice> physicals(count);
        check(enumerate(p.instance,&count,physicals.data()),"enumerate GPUs");
        const auto physical = physicals[0];
        auto queues = p.get<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        queues(physical,&count,nullptr); std::vector<VkQueueFamilyProperties> families(count); queues(physical,&count,families.data());
        uint32_t family = 0;
        while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++family;
        if (family == count) throw std::runtime_error("no graphics queue");
        float priority = 1;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &priority;
        VkPhysicalDeviceImagelessFramebufferFeatures feature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES};
        feature.imagelessFramebuffer = VK_TRUE;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &feature;
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        check(p.get<PFN_vkCreateDevice>("vkCreateDevice")(physical,&dci,nullptr,&p.device),"create device");
        p.gdpa = p.get<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        {
            VkImageView active_view{}; VkFramebuffer targets[2]{};
            vkfix::nativeprobe::Resources<Context> gpu(p,physical,family);
            auto image = gpu.image(); auto pixels = gpu.buffer(16*16*4,VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; view.image = image.handle;
            view.viewType = VK_IMAGE_VIEW_TYPE_2D; view.format = VK_FORMAT_R8G8B8A8_UNORM;
            view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
            check(p.dev<PFN_vkCreateImageView>("vkCreateImageView")(p.device,&view,nullptr,&active_view),"create replaceable view");
            gpu.objects.push_back([&] { if (active_view) p.dev<PFN_vkDestroyImageView>("vkDestroyImageView")(p.device,active_view,nullptr); });
            VkAttachmentDescription attachment{}; attachment.format = view.format; attachment.samples = VK_SAMPLE_COUNT_1_BIT;
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; attachment.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            VkAttachmentReference color{0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription subpass{}; subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1; subpass.pColorAttachments = &color;
            VkSubpassDependency dependency{0,VK_SUBPASS_EXTERNAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT,0};
            VkRenderPassCreateInfo rci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            rci.attachmentCount = rci.subpassCount = rci.dependencyCount = 1;
            rci.pAttachments = &attachment; rci.pSubpasses = &subpass; rci.pDependencies = &dependency;
            VkRenderPass pass{};
            check(p.dev<PFN_vkCreateRenderPass>("vkCreateRenderPass")(p.device,&rci,nullptr,&pass),"render pass");
            gpu.objects.push_back([=] { p.dev<PFN_vkDestroyRenderPass>("vkDestroyRenderPass")(p.device,pass,nullptr); });
            VkFramebufferAttachmentImageInfo image_info{VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO};
            image_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            image_info.width = image_info.height = 16; image_info.layerCount = image_info.viewFormatCount = 1;
            image_info.pViewFormats = &view.format;
            VkFramebufferAttachmentsCreateInfo attachments{VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO};
            attachments.attachmentImageInfoCount = 1; attachments.pAttachmentImageInfos = &image_info;
            VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO}; fci.pNext = &attachments;
            fci.flags = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT; fci.renderPass = pass;
            fci.attachmentCount = fci.layers = 1; fci.width = fci.height = 16;
            for (auto& target : targets) check(p.dev<PFN_vkCreateFramebuffer>("vkCreateFramebuffer")(p.device,&fci,nullptr,&target),"imageless framebuffer");
            gpu.objects.push_back([&] { for (auto target : targets) if (target) p.dev<PFN_vkDestroyFramebuffer>("vkDestroyFramebuffer")(p.device,target,nullptr); });
            auto render = [&](unsigned owner, bool pass2, unsigned channel) {
                auto cmd = gpu.begin();
                VkClearValue clear{}; clear.color.float32[channel] = clear.color.float32[3] = 1;
                VkRenderPassAttachmentBeginInfo actual{VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO};
                actual.attachmentCount = 1; actual.pAttachments = &active_view;
                VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO}; begin.pNext = &actual;
                begin.renderPass = pass; begin.framebuffer = targets[owner]; begin.renderArea.extent = {16,16};
                begin.clearValueCount = 1; begin.pClearValues = &clear;
                if (pass2) {
                    VkSubpassBeginInfo sub{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO}; VkSubpassEndInfo end{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
                    p.dev<PFN_vkCmdBeginRenderPass2>("vkCmdBeginRenderPass2")(cmd,&begin,&sub);
                    p.dev<PFN_vkCmdEndRenderPass2>("vkCmdEndRenderPass2")(cmd,&end);
                } else {
                    p.dev<PFN_vkCmdBeginRenderPass>("vkCmdBeginRenderPass")(cmd,&begin,VK_SUBPASS_CONTENTS_INLINE);
                    p.dev<PFN_vkCmdEndRenderPass>("vkCmdEndRenderPass")(cmd);
                }
                if (begin.framebuffer != targets[owner] || begin.pNext != &actual || actual.pAttachments != &active_view)
                    throw std::runtime_error("caller begin input mutated");
                VkBufferImageCopy copy{}; copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,0,0,1}; copy.imageExtent = {16,16,1};
                p.dev<PFN_vkCmdCopyImageToBuffer>("vkCmdCopyImageToBuffer")(cmd,image.handle,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,pixels.handle,1,&copy);
                gpu.host_barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
                gpu.submit(cmd); gpu.invalidate(pixels);
                const auto bytes = static_cast<const uint8_t*>(pixels.mapped);
                for (unsigned pixel = 0; pixel < 256; ++pixel) for (unsigned c = 0; c < 4; ++c)
                    if (bytes[4*pixel+c] != (c == channel || c == 3 ? 255 : 0)) throw std::runtime_error("imageless pixel mismatch");
                printf("PASS: imageless owner=%u RenderPass%u channel=%u: 256 pixels\n",owner,pass2 ? 2 : 1,channel);
            };
            render(0,false,0); render(0,true,1); render(1,false,2);
            p.dev<PFN_vkDestroyFramebuffer>("vkDestroyFramebuffer")(p.device,targets[0],nullptr); targets[0] = VK_NULL_HANDLE;
            render(1,true,0);
            p.dev<PFN_vkDestroyImageView>("vkDestroyImageView")(p.device,active_view,nullptr); active_view = VK_NULL_HANDLE;
            check(p.dev<PFN_vkCreateImageView>("vkCreateImageView")(p.device,&view,nullptr,&active_view),"replace attachment view");
            render(1,false,1); render(1,true,2);
        }
        p.dev<PFN_vkDestroyDevice>("vkDestroyDevice")(p.device,nullptr); p.device = VK_NULL_HANDLE;
        p.get<PFN_vkDestroyInstance>("vkDestroyInstance")(p.instance,nullptr);
        printf("PASS: deferred imageless cache reuse, owner retirement and view replacement through public Vulkan entry points\n");
        return 0;
    } catch (const std::exception& error) {
        printf("FAIL: %s\n",error.what());
        if (p.pending) std::_Exit(1);
        return 1;
    }
}
