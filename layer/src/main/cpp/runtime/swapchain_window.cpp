#include "swapchain_window.h"
#include <android/native_window.h>
#include <algorithm>
#include <cstring>
#include <limits>

namespace vkfix::runtime {
namespace {
bool is_bgra(VkFormat format) {
    return format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
}
bool supported(VkFormat format) {
    return is_bgra(format) || format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB;
}
}
VkResult configure_swapchain_window(ANativeWindow* window, VkExtent2D extent, VkFormat format) {
    if (!supported(format)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    if (!extent.width || !extent.height || extent.width > INT32_MAX || extent.height > INT32_MAX ||
        uint64_t(extent.width) * extent.height > std::numeric_limits<size_t>::max() / 4)
        return VK_ERROR_INITIALIZATION_FAILED;
    return ANativeWindow_setBuffersGeometry(window, extent.width, extent.height, WINDOW_FORMAT_RGBA_8888) == 0
        ? VK_SUCCESS : VK_ERROR_SURFACE_LOST_KHR;
}
VkResult post_swapchain_pixels(ANativeWindow* window, VkExtent2D extent, VkFormat format, const void* pixels) {
    if (!supported(format)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    ANativeWindow_Buffer buffer{};
    if (ANativeWindow_lock(window, &buffer, nullptr) != 0) return VK_ERROR_SURFACE_LOST_KHR;
    VkResult result = VK_ERROR_SURFACE_LOST_KHR;
    if (buffer.format == WINDOW_FORMAT_RGBA_8888 && buffer.bits && buffer.width > 0 &&
        buffer.height > 0 && buffer.stride >= buffer.width) {
        const size_t width = std::min(extent.width, uint32_t(buffer.width));
        const size_t height = std::min(extent.height, uint32_t(buffer.height));
        const bool swap_channels = is_bgra(format);
        for (size_t y = 0; y < height; ++y) {
            const auto* src = static_cast<const uint8_t*>(pixels) + y * extent.width * 4;
            auto* dst = static_cast<uint8_t*>(buffer.bits) + y * buffer.stride * 4;
            if (!swap_channels) {
                std::memcpy(dst, src, width * 4);
                continue;
            }
            for (size_t x = 0; x < width; ++x, src += 4, dst += 4) {
                dst[0] = src[2]; dst[1] = src[1]; dst[2] = src[0]; dst[3] = src[3];
            }
        }
        result = VK_SUCCESS;
    }
    if (ANativeWindow_unlockAndPost(window) != 0) return VK_ERROR_SURFACE_LOST_KHR;
    return result;
}
}
