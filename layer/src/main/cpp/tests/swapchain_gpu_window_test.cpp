#include "runtime/emulated_swapchains.h"
#include "backend/native_vulkan.h"
#include "core/native_probe_resources.h"
#include <media/NdkImageReader.h>
#include <android/hardware_buffer.h>
#include <chrono>
#include <cstdio>
#include <thread>

namespace {
using vkfix::nativeprobe::check;
struct Device {
    VkInstance instance{};
    VkDevice device{};
    bool pending = false, retain_device = false;
    template<class T> T get(const char* name) { return reinterpret_cast<T>(vkGetInstanceProcAddr(instance,name)); }
    template<class T> T dev(const char* name) { return reinterpret_cast<T>(vkGetDeviceProcAddr(device,name)); }
} gpu;
VkQueue graphics_queue{};
uint32_t family{};
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void verify_frame(AImageReader* reader, const uint8_t (&color)[4]) {
    AImage* raw{};
    media_status_t status{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        status = AImageReader_acquireNextImage(reader,&raw);
        if (status != AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    require(status == AMEDIA_OK,"window did not receive frame");
    std::unique_ptr<AImage,decltype(&AImage_delete)> frame(raw,AImage_delete);
    uint8_t* bytes{}; int length{}, stride{}, pixel{};
    require(AImage_getPlaneData(raw,0,&bytes,&length) == AMEDIA_OK &&
        AImage_getPlaneRowStride(raw,0,&stride) == AMEDIA_OK &&
        AImage_getPlanePixelStride(raw,0,&pixel) == AMEDIA_OK &&
        stride >= 28 && pixel == 4 && length >= 2*stride+28,"unexpected window plane");
    for (int y = 0; y < 3; ++y) for (int x = 0; x < 7; ++x)
        require(!std::memcmp(bytes+y*stride+x*4,color,4),"window pixel differs from GPU clear");
}
}
int main() {
    try {
        VkInstanceCreateInfo instance{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        const char* surface_extension = VK_KHR_SURFACE_EXTENSION_NAME;
        instance.enabledExtensionCount = 1; instance.ppEnabledExtensionNames = &surface_extension;
        check(vkCreateInstance(&instance,nullptr,&gpu.instance),"instance");
        uint32_t count{};
        check(vkEnumeratePhysicalDevices(gpu.instance,&count,nullptr),"GPU count");
        require(count != 0,"no GPU");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(gpu.instance,&count,devices.data()),"GPUs");
        auto physical = devices[0];
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,families.data());
        while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++family;
        require(family < count,"no graphics queue");
        float priority = 1;
        VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue.queueFamilyIndex = family; queue.queueCount = 1; queue.pQueuePriorities = &priority;
        VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        const char* extension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
        device.enabledExtensionCount = 1; device.ppEnabledExtensionNames = &extension;
        device.queueCreateInfoCount = 1; device.pQueueCreateInfos = &queue;
        check(vkCreateDevice(physical,&device,nullptr,&gpu.device),"device");
        vkGetDeviceQueue(gpu.device,family,0,&graphics_queue);
        auto table = std::make_shared<vkfix::backend::DeviceDispatchTable>(vkfix::backend::load_native_device(
            gpu.device, vkfix::backend::DeviceCapabilities(VK_API_VERSION_1_0,{extension}),
            [](void*,VkDevice d,const char* name) { return reinterpret_cast<void*>(vkGetDeviceProcAddr(d,name)); }));
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(physical,&memory);
        AImageReader* raw{};
        require(AImageReader_newWithUsage(7,3,AIMAGE_FORMAT_RGBA_8888,AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,2,&raw) == AMEDIA_OK,"image reader");
        std::unique_ptr<AImageReader,decltype(&AImageReader_delete)> reader(raw,AImageReader_delete);
        ANativeWindow* borrowed{};
        require(AImageReader_getWindow(raw,&borrowed) == AMEDIA_OK,"window");
        ANativeWindow_acquire(borrowed);
        std::shared_ptr<ANativeWindow> window(borrowed,ANativeWindow_release);
        vkfix::runtime::EmulatedSwapchains swaps({
            [](VkDevice, VkQueue& q,uint32_t& f) { q = graphics_queue; f = family; return true; },
            [](VkQueue q,uint32_t n,const VkSubmitInfo* s,VkFence f,PFN_vkQueueSubmit fn) { return fn(q,n,s,f); },
            [](VkQueue q) { return vkQueueWaitIdle(q); }});
        for (auto format : {VK_FORMAT_R8G8B8A8_UNORM,VK_FORMAT_B8G8R8A8_UNORM}) {
            VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
            info.imageFormat = format; info.imageExtent = {7,3}; info.minImageCount = format == VK_FORMAT_R8G8B8A8_UNORM ? 2 : 3;
            info.imageArrayLayers = 1; info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            VkSwapchainKHR swap{};
            check(swaps.create(gpu.device,table,window,memory,info,nullptr,&swap),"emulated create");
            uint32_t images_count = 3; VkImage images[3]{}; VkResult result{};
            require(swaps.images(gpu.device,swap,&images_count,images,result),"images route"); check(result,"images");
            require(images_count == info.minImageCount,"unexpected image count");
            VkSwapchainKHR replacement{};
            for (unsigned frame = 0; frame < 4; ++frame) {
                vkfix::nativeprobe::Resources<Device> commands(gpu,physical,family);
                uint32_t index{};
                require(swaps.acquire(gpu.device,swap,{},{},&index,result),"acquire route"); check(result,"acquire");
                require(index == frame % images_count,"image rotation");
                auto cmd = commands.begin();
                VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.image = images[index]; barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
                barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,0,nullptr,1,&barrier);
                VkClearColorValue clear{};
                const uint8_t expected[]{uint8_t(20+frame),uint8_t(90+frame),uint8_t(180-frame),uint8_t(250-frame)};
                for (unsigned c=0;c<4;++c) clear.float32[c] = expected[c]/255.0f;
                vkCmdClearColorImage(cmd,images[index],barrier.newLayout,&clear,1,&barrier.subresourceRange);
                barrier.oldLayout = barrier.newLayout; barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; barrier.dstAccessMask = 0;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,nullptr,0,nullptr,1,&barrier);
                commands.submit(cmd);
                if (frame == 3) {
                    info.oldSwapchain = swap;
                    check(swaps.create(gpu.device,table,window,memory,info,nullptr,&replacement),"replace before present");
                    uint32_t untouched = 99;
                    require(swaps.acquire(gpu.device,swap,{},{},&untouched,result) &&
                            result == VK_ERROR_OUT_OF_DATE_KHR && untouched == 99,"retired swapchain allowed acquisition");
                }
                VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                present.swapchainCount = 1; present.pSwapchains = &swap; present.pImageIndices = &index;
                VkResult item = VK_NOT_READY; present.pResults = &item;
                require(swaps.present(gpu.device,graphics_queue,&present,result),"present route");
                check(result,"present"); check(item,"per-swapchain result"); verify_frame(reader.get(),expected);
            }
            require(swaps.destroy(gpu.device,swap,nullptr),"destroy");
            uint32_t first = 99;
            require(swaps.acquire(gpu.device,replacement,{},{},&first,result) && result == VK_SUCCESS &&
                    first == 0,"new swapchain cannot acquire after predecessor destruction");
            require(swaps.destroy(gpu.device,replacement,nullptr),"destroy replacement");
            std::printf("PASS: format %d, %u swapchain images, four GPU frames and 84 Android window pixels including reuse and post-retirement present\n",int(format),images_count);
        }
        vkDestroyDevice(gpu.device,nullptr); vkDestroyInstance(gpu.instance,nullptr);
        return 0;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n",error.what()); return 1;
    }
}
