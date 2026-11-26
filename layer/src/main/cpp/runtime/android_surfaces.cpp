#include "android_surfaces.h"
#include <algorithm>
#include <atomic>
#include <new>

namespace vkfix::runtime {
namespace {
template<class T, size_t N>
VkResult enumerate_supported(const T (&supported)[N], uint32_t* count, T* output) {
    if (!count) return VK_ERROR_INITIALIZATION_FAILED;
    if (!output) {
        *count = N;
        return VK_SUCCESS;
    }
    const uint32_t written = std::min(*count, static_cast<uint32_t>(N));
    std::copy_n(supported, written, output);
    *count = written;
    return written < N ? VK_INCOMPLETE : VK_SUCCESS;
}
}

VkResult AndroidSurfaces::formats(uint32_t* count, VkSurfaceFormatKHR* output) {
    static constexpr VkSurfaceFormatKHR formats[] = {
        {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}
    };
    return enumerate_supported(formats, count, output);
}

VkResult AndroidSurfaces::present_modes(uint32_t* count, VkPresentModeKHR* output) {
    static constexpr VkPresentModeKHR modes[] = {
        VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR
    };
    return enumerate_supported(modes, count, output);
}

VkSurfaceCapabilitiesKHR SurfaceWindow::capabilities(uint32_t target_min_images) const {
    VkSurfaceCapabilitiesKHR caps{};
    uint32_t w = 1920, h = 1080;
    if (window) {
        int width = ANativeWindow_getWidth(window.get());
        int height = ANativeWindow_getHeight(window.get());
        if (width > 0 && height > 0) { w = uint32_t(width); h = uint32_t(height); }
    }

    caps.minImageCount = target_min_images;
    caps.maxImageCount = std::max(4u, target_min_images);
    caps.currentExtent = {w, h};
    caps.minImageExtent = {1, 1};
    caps.maxImageExtent = {4096, 4096};
    caps.maxImageArrayLayers = 1;
    caps.supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    caps.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    caps.supportedCompositeAlpha =
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    caps.supportedUsageFlags =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    return caps;
}

SurfaceWindow AndroidSurfaces::lookup(VkInstance instance, VkSurfaceKHR surface) const {
    std::lock_guard lock(mutex_);
    const auto found = surfaces_.find({instance, surface});
    return found == surfaces_.end() ? SurfaceWindow{} : found->second;
}

VkResult AndroidSurfaces::create(VkInstance instance, const VkAndroidSurfaceCreateInfoKHR* info,
        const VkAllocationCallbacks* allocator, VkSurfaceKHR* out, PFN_vkCreateAndroidSurfaceKHR create_native,
        PFN_vkDestroySurfaceKHR destroy_native) {
    if (!info || !out) return VK_ERROR_INITIALIZATION_FAILED;
    *out = VK_NULL_HANDLE;
    VkSurfaceKHR surface{};
    SurfaceWindow entry;
    try {
        if (info->window) {
            ANativeWindow_acquire(info->window);
            entry.window = std::shared_ptr<ANativeWindow>(info->window, ANativeWindow_release);
        }
        entry.synthetic = !create_native || !destroy_native;
        if (!entry.synthetic) {
            const VkResult result = create_native(instance, info, allocator, &surface);
            if (result == VK_ERROR_EXTENSION_NOT_PRESENT) entry.synthetic = true;
            else if (result != VK_SUCCESS) return result;
            else if (!surface) return VK_ERROR_INITIALIZATION_FAILED;
        }
        {
            std::lock_guard lock(mutex_);
            if (entry.synthetic) {
                static std::atomic<uint64_t> next{0x5A000000};
                do {
                    surface = (VkSurfaceKHR)next.fetch_add(1, std::memory_order_relaxed);
                } while (surfaces_.count({instance,surface}));
            }
            if (surfaces_.emplace(std::make_pair(instance,surface),entry).second) {
                *out = surface;
                return VK_SUCCESS;
            }
        }
    } catch (const std::bad_alloc&) {
        if (!entry.synthetic && surface && destroy_native) destroy_native(instance,surface,allocator);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    // A native result must not alias another live public handle in this instance.
    destroy_native(instance,surface,allocator);
    return VK_ERROR_INITIALIZATION_FAILED;
}
void AndroidSurfaces::destroy(VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator,
                             PFN_vkDestroySurfaceKHR destroy_native) {
    SurfaceWindow retired;
    {
        std::lock_guard lock(mutex_);
        const auto found = surfaces_.find({instance,surface});
        if (found != surfaces_.end()) {
            retired = std::move(found->second);
            surfaces_.erase(found);
        }
    }
    if (!retired.synthetic && destroy_native) destroy_native(instance,surface,allocator);
}
}
