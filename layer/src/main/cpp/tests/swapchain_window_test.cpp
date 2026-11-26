#include "runtime/swapchain_window.h"
#include "runtime/android_surfaces.h"
#include <media/NdkImageReader.h>
#include <android/hardware_buffer.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

int main() {
    constexpr uint32_t w = 7, h = 3;
    AImageReader* raw_reader{};
    if (AImageReader_newWithUsage(w, h, AIMAGE_FORMAT_RGBA_8888, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
                                  2, &raw_reader) != AMEDIA_OK) return 1;
    std::unique_ptr<AImageReader, decltype(&AImageReader_delete)> reader(raw_reader, AImageReader_delete);
    ANativeWindow* window{};
    if (AImageReader_getWindow(reader.get(), &window) != AMEDIA_OK) return 1;
    vkfix::runtime::AndroidSurfaces surfaces;
    const auto instance = reinterpret_cast<VkInstance>(uintptr_t(0x551));
    VkAndroidSurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    info.window = window;
    VkSurfaceKHR surface{};
    if (surfaces.create(instance,&info,nullptr,&surface,nullptr,nullptr) != VK_SUCCESS) return 1;
    const auto retained = surfaces.lookup(instance,surface);
    surfaces.destroy(instance,surface,nullptr,nullptr);
    if (!retained.synthetic || retained.window.get() != window || surfaces.lookup(instance,surface).window) return 1;
    window = retained.window.get();
    for (VkFormat format : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM,
                            VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB}) {
        const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
        std::array<uint8_t,w*h*4> expected{}, input{};
        for (unsigned i = 0; i < w*h; ++i) {
            auto* color = &expected[i*4];
            color[0] = 17+i; color[1] = 100+i; color[2] = 203-i; color[3] = 255-i;
            auto* src = &input[i*4];
            src[0] = color[bgra ? 2 : 0]; src[1] = color[1]; src[2] = color[bgra ? 0 : 2]; src[3] = color[3];
        }
        if (vkfix::runtime::configure_swapchain_window(window,{w,h},format) != VK_SUCCESS ||
            vkfix::runtime::post_swapchain_pixels(window,{w,h},format,input.data()) != VK_SUCCESS) return 1;
        AImage* raw_image{};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        media_status_t status;
        do {
            status = AImageReader_acquireNextImage(reader.get(), &raw_image);
            if (status != AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (std::chrono::steady_clock::now() < deadline);
        if (status != AMEDIA_OK) return 1;
        std::unique_ptr<AImage, decltype(&AImage_delete)> image(raw_image,AImage_delete);
        int32_t stride{}, pixel_stride{}; uint8_t* bytes{}; int length{};
        if (AImage_getPlaneData(image.get(),0,&bytes,&length) != AMEDIA_OK ||
            AImage_getPlaneRowStride(image.get(),0,&stride) != AMEDIA_OK ||
            AImage_getPlanePixelStride(image.get(),0,&pixel_stride) != AMEDIA_OK ||
            pixel_stride != 4 || stride < int(w*4) || length < int((h-1)*stride+w*4)) return 1;
        for (unsigned y = 0; y < h; ++y) {
            if (std::memcmp(bytes+y*stride, expected.data()+y*w*4, w*4)) {
                std::printf("FAIL: format %d row %u, stride %d\n", int(format), y, stride);
                return 1;
            }
        }
        std::printf("PASS: format %d, %u RGBA window pixels including alpha, consumer stride %d\n",int(format),w*h,stride);
    }
    return vkfix::runtime::configure_swapchain_window(window,{w,h},VK_FORMAT_R16G16B16A16_SFLOAT) ==
        VK_ERROR_FORMAT_NOT_SUPPORTED ? 0 : 1;
}
