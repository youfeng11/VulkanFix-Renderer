#ifndef SWAPCHAIN_H
#define SWAPCHAIN_H

#include "extension_module_base.h"
#include "runtime/emulated_swapchains.h"
#include <android/native_window.h>
#include <vector>
#include "runtime/android_surfaces.h"

class SwapchainModule : public ExtensionModuleBase {
public:
    SwapchainModule();
    bool is_synthetic_surface(VkInstance, VkSurfaceKHR) override;

    bool on_create_swapchain(
        VkDevice device,
        const VkSwapchainCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSwapchainKHR* pSwapchain,
        VkResult& outResult) override;

    bool on_destroy_swapchain(
        VkDevice device,
        VkSwapchainKHR swapchain,
        const VkAllocationCallbacks* pAllocator) override;

    bool on_get_swapchain_images(
        VkDevice device,
        VkSwapchainKHR swapchain,
        uint32_t* pSwapchainImageCount,
        VkImage* pSwapchainImages,
        VkResult& outResult) override;

    bool on_acquire_next_image(
        VkDevice device,
        VkSwapchainKHR swapchain,
        uint64_t timeout,
        VkSemaphore semaphore,
        VkFence fence,
        uint32_t* pImageIndex,
        VkResult& outResult) override;

    bool on_queue_present(
        VkDevice device, VkQueue queue,
        const VkPresentInfoKHR* pPresentInfo,
        VkResult& outResult) override;

    bool on_get_physical_device_surface_support(
        VkPhysicalDevice physicalDevice,
        uint32_t queueFamilyIndex,
        VkSurfaceKHR surface,
        VkBool32* pSupported,
        VkResult& outResult) override;

    bool on_get_physical_device_surface_capabilities(
        VkPhysicalDevice physicalDevice,
        VkSurfaceKHR surface,
        VkSurfaceCapabilitiesKHR* pSurfaceCapabilities,
        VkResult& outResult) override;

    bool on_get_physical_device_surface_formats(
        VkPhysicalDevice physicalDevice,
        VkSurfaceKHR surface,
        uint32_t* pSurfaceFormatCount,
        VkSurfaceFormatKHR* pSurfaceFormats,
        VkResult& outResult) override;

    bool on_get_physical_device_surface_present_modes(
        VkPhysicalDevice physicalDevice,
        VkSurfaceKHR surface,
        uint32_t* pPresentModeCount,
        VkPresentModeKHR* pPresentModes,
        VkResult& outResult) override;

    bool on_create_android_surface(
        VkInstance instance,
        const VkAndroidSurfaceCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSurfaceKHR* pSurface,
        VkResult& outResult) override;

    bool on_destroy_surface(
        VkInstance instance,
        VkSurfaceKHR surface,
        const VkAllocationCallbacks* pAllocator) override;

private:
    vkfix::runtime::AndroidSurfaces surfaces_;
    vkfix::runtime::EmulatedSwapchains emulated_;
};
#endif
