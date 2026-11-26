#include "runtime/swapchain_resources.h"
#include "core/layer_manager.h"
#include "modules/vulkan_1_0/swapchain.h"
#include "runtime/surface_queries.h"
#include "state/swapchain_state.h"
#include "policy/presentation.h"
#include "backend/surface_present_modes.h"
#include "core/layer_module.h"
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace {
const auto swapchain_handle = (VkSwapchainKHR)uint64_t(0xa17700000055ull);
const auto surface_handle = (VkSurfaceKHR)uint64_t(0xa18800000055ull);
struct Provider {
    VkDevice device{}; VkInstance instance{}; VkPhysicalDevice physical{};
    const VkAllocationCallbacks* allocator = nullptr;
    vkfix::backend::DeviceDispatchTable* native = nullptr;
    vkfix::state::SwapchainState* metadata = nullptr;
    bool valid = true, handled = false, partial = false, fail_formats = false;
    unsigned lookups = 0, destroys = 0, notifications = 0, acquire_hooks = 0, zero_formats = 0;
    VkFormat format{};
    VkResult create_failure = VK_SUCCESS;
    std::vector<uint32_t> image_counts;
    std::vector<uint64_t> timeouts;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkDevice device, const VkAllocationCallbacks* allocator = nullptr, bool check_allocator = false) {
    auto& p = providers[N]; p.valid &= p.device == device && (!check_allocator || allocator == p.allocator); return p;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice device, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain) {
    auto& p = provider<N>(device,allocator,true); p.image_counts.push_back(info->minImageCount); *swapchain = swapchain_handle;
    p.valid &= info->imageFormat == p.format; if (p.create_failure != VK_SUCCESS) return p.create_failure; return info->minImageCount == 4 ? VK_ERROR_INITIALIZATION_FAILED : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy(VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device,allocator,true); ++p.destroys; p.valid &= swapchain == swapchain_handle && !p.metadata->get(device,swapchain);
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL images(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count, VkImage* output) {
    auto& p = provider<N>(device); p.valid &= swapchain == swapchain_handle;
    if (!output) { *count = 2; return VK_SUCCESS; }
    if (!*count) return VK_INCOMPLETE;
    output[0] = (VkImage)uint64_t(0xa199); *count = 1; return p.partial ? VK_INCOMPLETE : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL acquire(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore, VkFence, uint32_t* index) {
    auto& p = provider<N>(device); p.valid &= swapchain == swapchain_handle; p.timeouts.push_back(timeout);
    if (timeout == 5000000000ull) { *index = 1; return VK_SUCCESS; } return VK_TIMEOUT;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL acquire2(VkDevice device, const VkAcquireNextImageInfoKHR* info, uint32_t* index) {
    provider<N>(device).valid &= info->deviceMask == 1; return acquire<N>(device,info->swapchain,info->timeout,info->semaphore,info->fence,index);
}
const vkfix::backend::DeviceDispatchTable* lookup(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.lookups; return p.native; }
void* resolve_device(void* owner, VkDevice device, const char*) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; return nullptr; }
uint32_t preferred(void*) { return 4; }
bool track(void*, VkDevice) { return false; }
struct Observer : IVulkanLayerModule {
    Provider& p;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "presentation runtime observer"; }
    bool on_create_swapchain(VkDevice device, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain, VkResult& result) override {
        p.valid &= device == p.device && allocator == p.allocator; if (!p.handled) return false; *swapchain = swapchain_handle; result = VK_SUCCESS; return true;
    }
    bool on_destroy_swapchain(VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) override { p.valid &= device == p.device && allocator == p.allocator && !p.metadata->get(device,swapchain); return p.handled; }
    bool on_acquire_next_image(VkDevice device, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*, VkResult& result) override { p.valid &= device == p.device; ++p.acquire_hooks; result = VK_NOT_READY; return p.handled; }
    void on_post_get_swapchain_images(VkDevice device, VkSwapchainKHR swapchain, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, uint32_t count, const VkImage*) override {
        ++p.notifications; p.valid &= device == p.device && swapchain == swapchain_handle && format == p.format && extent.width == 32 && usage == VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT && count == 1 && p.metadata->get(device,swapchain).has_value();
    }
};
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL support(VkPhysicalDevice physical, uint32_t family, VkSurfaceKHR surface, VkBool32* supported) { auto& p = providers[N]; p.valid &= physical == p.physical && family == 2 && surface == surface_handle; *supported = VK_FALSE; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL capabilities(VkPhysicalDevice physical, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* output) { auto& p = providers[N]; p.valid &= physical == p.physical; *output = {}; output->minImageCount = 1; output->maxImageCount = 2; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL formats(VkPhysicalDevice physical, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* output) {
    auto& p = providers[N]; p.valid &= physical == p.physical;
    if (p.fail_formats) return VK_ERROR_SURFACE_LOST_KHR;
    if (!output) { *count = 2; return VK_SUCCESS; }
    if (!*count) { ++p.zero_formats; return VK_INCOMPLETE; }
    *output = {p.format,VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}; *count = 1; return VK_INCOMPLETE;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_surface(VkInstance instance, const VkAndroidSurfaceCreateInfoKHR*, const VkAllocationCallbacks* allocator, VkSurfaceKHR* surface) { auto& p = providers[N]; p.valid &= instance == p.instance && allocator == p.allocator; *surface = surface_handle; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_surface(VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator) { auto& p = providers[N]; p.valid &= instance == p.instance && surface == surface_handle && allocator == p.allocator; }
template<unsigned N> void* resolve_instance(void* owner, VkInstance instance, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= &p == &providers[N] && instance == p.instance;
#define ROUTE(vk, fn) if (!std::strcmp(name,vk)) return (void*)fn<N>
    ROUTE("vkGetPhysicalDeviceSurfaceSupportKHR",support); ROUTE("vkGetPhysicalDeviceSurfaceCapabilitiesKHR",capabilities); ROUTE("vkGetPhysicalDeviceSurfaceFormatsKHR",formats);
    ROUTE("vkCreateAndroidSurfaceKHR",create_surface); ROUTE("vkDestroySurfaceKHR",destroy_surface);
#undef ROUTE
    return nullptr;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t; t.CreateSwapchain = create<N>; t.DestroySwapchain = destroy<N>; t.GetSwapchainImages = images<N>; t.AcquireNextImage = acquire<N>; t.AcquireNextImage2 = acquire2<N>; return t;
}
}
namespace {
// Mark ownership only on successful native calls. A failed call deliberately
// writes a non-null output to catch cleanup of an undefined handle.
void readback_lifetime_cases(void (*check)(bool,const char*)) {
    static unsigned fail, stage, live;
    static bool valid;
    auto device = reinterpret_cast<VkDevice>(uintptr_t(0xeda01));
    vkfix::backend::DeviceDispatchTable native{};
    native.CreateBuffer = [](VkDevice,const VkBufferCreateInfo*,const VkAllocationCallbacks*,VkBuffer* out) VKAPI_PTR {
        *out = VkBuffer(uintptr_t(1)); if (++stage == fail) return VK_ERROR_DEVICE_LOST;
        live |= 1; return VK_SUCCESS;
    };
    native.GetBufferMemoryRequirements = [](VkDevice,VkBuffer,VkMemoryRequirements* out) VKAPI_PTR { *out = {256,4,3}; };
    native.AllocateMemory = [](VkDevice,const VkMemoryAllocateInfo* info,const VkAllocationCallbacks*,VkDeviceMemory* out) VKAPI_PTR {
        valid &= info->memoryTypeIndex == 1; *out = VkDeviceMemory(uintptr_t(2));
        if (++stage == fail) return VK_ERROR_DEVICE_LOST;
        live |= 2; return VK_SUCCESS;
    };
    native.BindBufferMemory = [](VkDevice,VkBuffer,VkDeviceMemory,VkDeviceSize) VKAPI_PTR {
        return ++stage == fail ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
    };
    native.MapMemory = [](VkDevice,VkDeviceMemory,VkDeviceSize,VkDeviceSize,VkMemoryMapFlags,void** out) VKAPI_PTR {
        *out = reinterpret_cast<void*>(uintptr_t(3)); if (++stage == fail) return VK_ERROR_DEVICE_LOST;
        live |= 4; return VK_SUCCESS;
    };
    native.CreateCommandPool = [](VkDevice,const VkCommandPoolCreateInfo* info,const VkAllocationCallbacks*,VkCommandPool* out) VKAPI_PTR {
        valid &= info->queueFamilyIndex == 5; *out = VkCommandPool(uintptr_t(4));
        if (++stage == fail) return VK_ERROR_DEVICE_LOST;
        live |= 8; return VK_SUCCESS;
    };
    native.AllocateCommandBuffers = [](VkDevice,const VkCommandBufferAllocateInfo*,VkCommandBuffer* out) VKAPI_PTR {
        *out = reinterpret_cast<VkCommandBuffer>(uintptr_t(5)); return ++stage == fail ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
    };
    native.DestroyCommandPool = [](VkDevice,VkCommandPool,const VkAllocationCallbacks*) VKAPI_PTR { valid &= (live & 8) != 0; live &= ~8u; };
    native.UnmapMemory = [](VkDevice,VkDeviceMemory) VKAPI_PTR { valid &= (live & 4) != 0; live &= ~4u; };
    native.DestroyBuffer = [](VkDevice,VkBuffer,const VkAllocationCallbacks*) VKAPI_PTR { valid &= (live & 1) != 0; live &= ~1u; };
    native.FreeMemory = [](VkDevice,VkDeviceMemory,const VkAllocationCallbacks*) VKAPI_PTR { valid &= live == 2; live &= ~2u; };
    VkPhysicalDeviceMemoryProperties props{}; props.memoryTypeCount = 2;
    props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    props.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    vkfix::runtime::SwapchainReadback out{};
    valid = true;
    for (fail = 1; fail <= 6; ++fail) {
        stage = 0;
        check(vkfix::runtime::create_swapchain_readback(device,native,{8,8},5,props,nullptr,out) == VK_ERROR_DEVICE_LOST &&
              !live && !out.buffer && !out.memory && !out.mapped && !out.command && !out.pool && valid,
              "readback initialization propagates native failure and retires acquired resources");
    }
    stage = 0;
    check(vkfix::runtime::create_swapchain_readback(device,native,{8,8},5,props,nullptr,out) == VK_SUCCESS &&
          live == 15 && out.command && valid, "readback retry selects coherent host memory and the owning queue family");
    vkfix::runtime::release_swapchain_readback(device,native,nullptr,out);
    check(!live && !out.command && valid, "readback destruction unmaps and destroys the buffer before freeing memory");
    props.memoryTypeCount = 1; stage = 0;
    check(vkfix::runtime::create_swapchain_readback(device,native,{8,8},5,props,nullptr,out) == VK_ERROR_FEATURE_NOT_PRESENT &&
          stage == 1 && !live && valid, "readback rejects incompatible memory before allocation");
}
void readback_record_cases(void (*check)(bool,const char*)) {
    static unsigned calls;
    static bool valid, fail_begin, fail_end;
    vkfix::backend::DeviceDispatchTable native{};
    native.BeginCommandBuffer = [](VkCommandBuffer,const VkCommandBufferBeginInfo*) VKAPI_PTR {
        ++calls; return fail_begin ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
    };
    native.CmdPipelineBarrier = [](VkCommandBuffer,VkPipelineStageFlags src,VkPipelineStageFlags dst,VkDependencyFlags,
        uint32_t memory_count,const VkMemoryBarrier* memory,uint32_t,const VkBufferMemoryBarrier*,
        uint32_t image_count,const VkImageMemoryBarrier* image) VKAPI_PTR {
        valid &= image_count == 1 && image && image->image == VkImage(uintptr_t(7));
        if (++calls == 2) {
            valid &= image->oldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR && image->newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
                image->dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT && dst == VK_PIPELINE_STAGE_TRANSFER_BIT;
        } else {
            valid &= calls == 4 && image->oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL && image->newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR &&
                src == VK_PIPELINE_STAGE_TRANSFER_BIT && (dst & VK_PIPELINE_STAGE_HOST_BIT) && memory_count == 1 &&
                memory->srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT && memory->dstAccessMask == VK_ACCESS_HOST_READ_BIT;
        }
    };
    native.CmdCopyImageToBuffer = [](VkCommandBuffer,VkImage image,VkImageLayout layout,VkBuffer buffer,
            uint32_t count,const VkBufferImageCopy* copy) VKAPI_PTR {
        valid &= ++calls == 3 && image == VkImage(uintptr_t(7)) && buffer == VkBuffer(uintptr_t(8)) &&
            layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL && count == 1 &&
            copy->imageExtent.width == 13 && copy->imageExtent.height == 5;
    };
    native.EndCommandBuffer = [](VkCommandBuffer) VKAPI_PTR { ++calls; return fail_end ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS; };
    vkfix::runtime::SwapchainReadback target{};
    target.buffer = VkBuffer(uintptr_t(8));
    auto record = [&] { return vkfix::runtime::record_swapchain_readback(native,target,VkImage(uintptr_t(7)),{13,5}); };
    valid = true; fail_begin = true; calls = 0;
    check(record() == VK_ERROR_DEVICE_LOST && calls == 1, "failed readback begin records no barriers or copy");
    fail_begin = false; fail_end = true; calls = 0;
    check(record() == VK_ERROR_OUT_OF_HOST_MEMORY && calls == 5 && valid,
          "readback propagates end failure after recording the ordered copy");
    fail_end = false; calls = 0;
    check(record() == VK_SUCCESS && calls == 5 && valid,
          "readback preserves presented contents, restores the image layout and makes copied bytes host-visible");
}
const auto emulated_device = reinterpret_cast<VkDevice>(uintptr_t(0xede00));
unsigned allocated_images, allocated_memory, released_images, released_memory;
enum class ImageFailure { None, Create, Allocate, Bind };
ImageFailure fail_at{};
unsigned batch_position{};
bool valid_image_info = true;
VkResult VKAPI_CALL emulated_image(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks*, VkImage* out) {
    ++batch_position;
    valid_image_info &= info->arrayLayers == 2 && info->sharingMode == VK_SHARING_MODE_CONCURRENT &&
        info->queueFamilyIndexCount == 2 && info->pQueueFamilyIndices &&
        info->pQueueFamilyIndices[0] == 2 && info->pQueueFamilyIndices[1] == 5;
    if (batch_position == 2 && fail_at == ImageFailure::Create) {
        *out = VkImage(uintptr_t(999)); return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    *out = VkImage(uintptr_t(100 + ++allocated_images)); return VK_SUCCESS;
}
void VKAPI_CALL emulated_requirements(VkDevice, VkImage, VkMemoryRequirements* out) { *out = {128, 4, 4}; }
VkResult VKAPI_CALL emulated_alloc(VkDevice, const VkMemoryAllocateInfo* allocation, const VkAllocationCallbacks*, VkDeviceMemory* out) {
    valid_image_info &= allocation->memoryTypeIndex == 2;
    if (batch_position == 2 && fail_at == ImageFailure::Allocate) {
        *out = VkDeviceMemory(uintptr_t(999)); return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    *out = VkDeviceMemory(uintptr_t(200 + ++allocated_memory)); return VK_SUCCESS;
}
VkResult VKAPI_CALL emulated_bind(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) {
    return batch_position == 2 && fail_at == ImageFailure::Bind ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}
void VKAPI_CALL emulated_release(VkDevice, VkImage, const VkAllocationCallbacks*) { ++released_images; }
void VKAPI_CALL emulated_free(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) { ++released_memory; }
VkResult module_create_status = VK_ERROR_EXTENSION_NOT_PRESENT;
VkResult VKAPI_CALL unavailable_swapchain(VkDevice, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR*) {
    return module_create_status;
}
}
static VkResult VKAPI_CALL reject_present_wait(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) {
    return VK_ERROR_DEVICE_LOST;
}
namespace {
const VkInstance synthetic_owner = reinterpret_cast<VkInstance>(uintptr_t(0x5ce1));
const VkInstance native_owner = reinterpret_cast<VkInstance>(uintptr_t(0x5ce2));
VkSurfaceKHR reused_surface{};
VkResult native_create_result = VK_SUCCESS;
unsigned native_surface_destroys{}, wrong_surface_calls{};
VkResult VKAPI_CALL owner_create(VkInstance instance, const VkAndroidSurfaceCreateInfoKHR*,
                                 const VkAllocationCallbacks*, VkSurfaceKHR* surface) {
    if (instance == synthetic_owner) return VK_ERROR_EXTENSION_NOT_PRESENT;
    *surface = reused_surface; return native_create_result;
}
void VKAPI_CALL owner_destroy(VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks*) {
    if (instance == native_owner && surface == reused_surface) ++native_surface_destroys;
    else ++wrong_surface_calls;
}
VkResult VKAPI_CALL partial_formats(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* output) {
    *count = 1;
    output[0] = {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    return VK_INCOMPLETE;
}
VkResult VKAPI_CALL lost_modes(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, VkPresentModeKHR*) {
    return VK_ERROR_SURFACE_LOST_KHR;
}
VkResult VKAPI_CALL lost_support(VkPhysicalDevice,uint32_t,VkSurfaceKHR,VkBool32*) {
    return VK_ERROR_SURFACE_LOST_KHR;
}
VkResult VKAPI_CALL lost_caps(VkPhysicalDevice,VkSurfaceKHR,VkSurfaceCapabilitiesKHR*) {
    return VK_ERROR_SURFACE_LOST_KHR;
}
VkResult VKAPI_CALL owner_caps(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR*) {
    ++wrong_surface_calls; return VK_ERROR_SURFACE_LOST_KHR;
}
}
void* surface_owner_test_proc(VkInstance instance, const char* name) {
    if (instance != synthetic_owner && instance != native_owner) return nullptr;
    if (instance == native_owner && !strcmp(name,"vkGetPhysicalDeviceSurfaceSupportKHR")) return (void*)lost_support;
    if (instance == native_owner && !strcmp(name,"vkGetPhysicalDeviceSurfaceCapabilitiesKHR")) return (void*)lost_caps;
    if (instance == native_owner && !strcmp(name,"vkGetPhysicalDeviceSurfaceFormatsKHR")) return (void*)partial_formats;
    if (instance == native_owner && !strcmp(name,"vkGetPhysicalDeviceSurfacePresentModesKHR")) return (void*)lost_modes;
    if (!strcmp(name,"vkCreateAndroidSurfaceKHR")) return (void*)owner_create;
    if (!strcmp(name,"vkDestroySurfaceKHR")) return (void*)owner_destroy;
    if (!strcmp(name,"vkGetPhysicalDeviceSurfaceCapabilitiesKHR")) { ++wrong_surface_calls; return (void*)owner_caps; }
    return nullptr;
}
void* emulated_swapchain_test_proc(VkDevice device, const char* name) {
    if (device != emulated_device) return nullptr;
    if (!strcmp(name,"vkQueueSubmit")) return (void*)reject_present_wait;
    if (!strcmp(name,"vkCreateSwapchainKHR")) return (void*)unavailable_swapchain;
    if (!strcmp(name,"vkCreateImage")) return (void*)emulated_image;
    if (!strcmp(name,"vkGetImageMemoryRequirements")) return (void*)emulated_requirements;
    if (!strcmp(name,"vkAllocateMemory")) return (void*)emulated_alloc;
    if (!strcmp(name,"vkBindImageMemory")) return (void*)emulated_bind;
    if (!strcmp(name,"vkDestroyImage")) return (void*)emulated_release;
    if (!strcmp(name,"vkFreeMemory")) return (void*)emulated_free;
    return nullptr;
}
void run_presentation_runtime_regressions(void (*check)(bool,const char*)) {
    {
        SwapchainModule module;
        VkResult status{};
        VkAndroidSurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
        VkSurfaceKHR synthetic{}, native{};
        const auto physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0x5ce3));
        auto& instances = vkfix::state::InstanceState::get();
        instances.remember(synthetic_owner,VK_API_VERSION_1_0,VK_API_VERSION_1_0,{});
        instances.remember_physicals(synthetic_owner,1,&physical);
        module.on_create_android_surface(synthetic_owner,&info,nullptr,&synthetic,status);
        reused_surface = synthetic;
        for (const auto failure : {VK_ERROR_NATIVE_WINDOW_IN_USE_KHR,VK_ERROR_OUT_OF_HOST_MEMORY}) {
            native_create_result = failure;
            native = synthetic;
            check(module.on_create_android_surface(native_owner,&info,nullptr,&native,status) &&
                  status == failure && !native && !module.is_synthetic_surface(native_owner,synthetic),
                  "failed native surface creation reports the original error without publishing a substitute");
        }
        native_create_result = VK_SUCCESS;
        module.on_create_android_surface(native_owner,&info,nullptr,&native,status);
        check(synthetic && native == synthetic && module.is_synthetic_surface(synthetic_owner,synthetic) &&
              !module.is_synthetic_surface(native_owner,native),
              "equal Android surface handles on two instances retain independent native ownership");
        VkSurfaceCapabilitiesKHR caps{};
        check(module.on_get_physical_device_surface_capabilities(physical,synthetic,&caps,status) &&
              status == VK_SUCCESS && caps.minImageCount && !wrong_surface_calls,
              "synthetic surface capabilities never call an available native surface query");
        vkfix::runtime::SurfaceContext surface_context{synthetic_owner, physical, nullptr,
            [](void*, VkInstance, const char*) -> void* { ++wrong_surface_calls; return nullptr; },
            &module, [](void*) -> uint32_t { return 3; }};
        vkfix::runtime::SurfaceQueries queries(surface_context);
        VkPhysicalDeviceSurfaceInfo2KHR surface_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
        surface_info.surface = synthetic;
        VkSurfaceCapabilities2KHR caps2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
        uint32_t format_count = 0;
        check(queries.capabilities2(&surface_info,&caps2) == VK_SUCCESS &&
              queries.formats2(&surface_info,&format_count,nullptr) == VK_SUCCESS && format_count == 4 &&
              caps2.surfaceCapabilities.minImageCount >= 3 && !wrong_surface_calls,
              "surface2 queries lower synthetic handles through the module without a native lookup");
        VkSurfaceFormatKHR synthetic_format{VK_FORMAT_UNDEFINED,VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
        uint32_t capacity = 0;
        check(queries.formats(synthetic,&capacity,&synthetic_format) == VK_INCOMPLETE &&
              capacity == 0 && synthetic_format.format == VK_FORMAT_UNDEFINED,
              "zero-capacity synthetic format enumeration preserves caller storage");
        VkPresentModeKHR synthetic_modes[2]{VK_PRESENT_MODE_IMMEDIATE_KHR,VK_PRESENT_MODE_IMMEDIATE_KHR};
        capacity = 1;
        check(queries.modes(synthetic,&capacity,synthetic_modes) == VK_INCOMPLETE && capacity == 1 &&
              synthetic_modes[0] == VK_PRESENT_MODE_FIFO_KHR && synthetic_modes[1] == VK_PRESENT_MODE_IMMEDIATE_KHR,
              "partial synthetic mode enumeration writes only the supplied capacity");
        const auto native_physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0x5ce4));
        instances.remember(native_owner,VK_API_VERSION_1_0,VK_API_VERSION_1_0,{});
        instances.remember_physicals(native_owner,1,&native_physical);
        uint32_t written = 1;
        VkSurfaceFormatKHR partial[2]{};
        check(module.on_get_physical_device_surface_formats(native_physical,native,&written,partial,status) &&
              status == VK_INCOMPLETE && written == 1 && partial[0].format == VK_FORMAT_B8G8R8A8_SRGB &&
              partial[1].format == VK_FORMAT_UNDEFINED,
              "partial native surface format inventory retains the driver payload and status");
        check(module.on_get_physical_device_surface_present_modes(native_physical,native,&written,nullptr,status) &&
              status == VK_ERROR_SURFACE_LOST_KHR,
              "native present-mode enumeration propagates a lost surface");
        VkBool32 supported = VK_FALSE;
        check(module.on_get_physical_device_surface_support(native_physical,0,native,&supported,status) &&
              status == VK_ERROR_SURFACE_LOST_KHR && !supported,
              "lost native surface cannot be reported as supporting the queue");
        VkSurfaceCapabilitiesKHR lost{};
        lost.minImageCount = 91;
        check(module.on_get_physical_device_surface_capabilities(native_physical,native,&lost,status) &&
              status == VK_ERROR_SURFACE_LOST_KHR && lost.minImageCount == 91,
              "failed native capabilities are neither synthesized nor adjusted by image count policy");
        instances.forget(native_owner);
        module.on_destroy_surface(synthetic_owner,synthetic,nullptr);
        module.on_destroy_surface(native_owner,native,nullptr);
        check(!wrong_surface_calls && native_surface_destroys == 1,
              "destroying a synthetic surface never reaches the driver and its native sibling is destroyed once");
        instances.forget(synthetic_owner);
    }
    readback_lifetime_cases(check);
    readback_record_cases(check);
    {
        SwapchainModule module;
        VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        info.imageFormat = VK_FORMAT_R8G8B8A8_UNORM; info.imageExtent = {8,8};
        info.minImageCount = 3; info.imageArrayLayers = 1; info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkResult status{}; VkSwapchainKHR swapchain{};
        const uint32_t families[] = {2,5};
        info.imageArrayLayers = 2;
        info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2; info.pQueueFamilyIndices = families;
        module_create_status = VK_ERROR_SURFACE_LOST_KHR;
        check(module.on_create_swapchain(emulated_device,&info,nullptr,&swapchain,status) &&
              status == module_create_status && !swapchain && !allocated_images,
              "native surface loss prevents the module from allocating an emulated swapchain");
        module_create_status = VK_ERROR_EXTENSION_NOT_PRESENT;
        for (auto failure : {ImageFailure::Create, ImageFailure::Allocate, ImageFailure::Bind}) {
            fail_at = failure; batch_position = 0;
            swapchain = VkSwapchainKHR(uintptr_t(888));
            const VkResult expected = failure == ImageFailure::Bind ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DEVICE_MEMORY;
            check(module.on_create_swapchain(emulated_device,&info,nullptr,&swapchain,status) && status == expected &&
                  !swapchain && batch_position == 2 && released_images == allocated_images && released_memory == allocated_memory,
                  "partial emulated image allocation returns the native error and releases only acquired objects");
        }
        fail_at = ImageFailure::None; batch_position = 0;
        check(module.on_create_swapchain(emulated_device,&info,nullptr,&swapchain,status) &&
              status == VK_SUCCESS && batch_position >= 3 && valid_image_info, "emulated swapchain allocates images using its device table");
        uint32_t index = 99;
        const auto foreign = reinterpret_cast<VkDevice>(uintptr_t(0xede01));
        uint32_t foreign_count = 99;
        check(!module.on_get_swapchain_images(foreign,swapchain,&foreign_count,nullptr,status) &&
              !module.on_acquire_next_image(foreign,swapchain,0,{},{},&index,status) &&
              !module.on_destroy_swapchain(foreign,swapchain,nullptr) && index == 99 && foreign_count == 99,
              "equal numeric swapchain handles on another logical device cannot consume emulated images");
        const auto other_bits = vkfix::DeviceObjectKey::make(emulated_device,swapchain).handle ^ (uint64_t{1} << 40);
        const auto high_handle = (VkSwapchainKHR)other_bits;
        check(!module.on_destroy_swapchain(emulated_device,high_handle,nullptr),
              "a native swapchain sharing the low 32 bits cannot retire an emulated swapchain");
        check(module.on_acquire_next_image(emulated_device,swapchain,0,{},VkFence(uintptr_t(1)),&index,status) &&
              status == VK_ERROR_INITIALIZATION_FAILED && index == 99,
              "acquire cannot publish an index when its fence cannot be submitted");
        check(module.on_acquire_next_image(emulated_device,swapchain,0,{},{},&index,status) &&
              status == VK_SUCCESS && index == 0, "failed acquire leaves the first image available for retry");
        VkSemaphore wait = VkSemaphore(uintptr_t(9));
        VkResult per_swapchain = VK_SUCCESS;
        VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        present.waitSemaphoreCount = 1; present.pWaitSemaphores = &wait;
        present.swapchainCount = 1; present.pSwapchains = &swapchain;
        present.pImageIndices = &index; present.pResults = &per_swapchain;
        check(!module.on_queue_present(foreign,reinterpret_cast<VkQueue>(uintptr_t(0x923)),&present,status) &&
              per_swapchain == VK_SUCCESS, "foreign queue device leaves an equal native swapchain handle for native present");
        check(module.on_queue_present(emulated_device, reinterpret_cast<VkQueue>(uintptr_t(0x922)), &present, status) &&
              status == VK_ERROR_DEVICE_LOST && per_swapchain == VK_ERROR_DEVICE_LOST,
              "failed emulated present wait propagates the queue error to the caller and swapchain result");
        const char* setting = std::getenv("VULKAN_FIX_SWAPCHAIN_MIN_IMAGES");
        const std::string saved_setting = setting ? setting : "";
        const bool had_setting = setting != nullptr;
        setenv("VULKAN_FIX_SWAPCHAIN_MIN_IMAGES","2",1);
        info.minImageCount = 2; batch_position = 0;
        info.oldSwapchain = swapchain;
        module_create_status = VK_ERROR_DEVICE_LOST; // A synthetic old handle must never reach this driver.
        VkSwapchainKHR double_buffered{};
        const bool handled = module.on_create_swapchain(emulated_device,&info,nullptr,&double_buffered,status);
        if (had_setting) setenv("VULKAN_FIX_SWAPCHAIN_MIN_IMAGES",saved_setting.c_str(),1);
        else unsetenv("VULKAN_FIX_SWAPCHAIN_MIN_IMAGES");
        uint32_t actual_count = 0;
        check(handled && status == VK_SUCCESS &&
              module.on_get_swapchain_images(emulated_device,double_buffered,&actual_count,nullptr,status) &&
              status == VK_SUCCESS && actual_count == 2 && batch_position == 2,
              "two-image preference reaches the emulated allocation and image inventory");
        uint32_t untouched = 91;
        check(module.on_acquire_next_image(emulated_device,swapchain,0,{},{},&untouched,status) &&
              status == VK_ERROR_OUT_OF_DATE_KHR && untouched == 91,
              "replacing an emulated swapchain retires the old image acquisition route");
        present.waitSemaphoreCount = 0;
        check(module.on_queue_present(emulated_device,reinterpret_cast<VkQueue>(uintptr_t(0x922)),&present,status) &&
              status == VK_SUCCESS && per_swapchain == VK_SUCCESS,
              "an image acquired before emulated retirement can still be presented");
        info.oldSwapchain = double_buffered; batch_position = 0; fail_at = ImageFailure::Bind;
        VkSwapchainKHR failed{};
        check(module.on_create_swapchain(emulated_device,&info,nullptr,&failed,status) &&
              status == VK_ERROR_DEVICE_LOST && !failed &&
              module.on_acquire_next_image(emulated_device,double_buffered,0,{},{},&untouched,status) &&
              status == VK_ERROR_OUT_OF_DATE_KHR && untouched == 91,
              "failed emulated replacement still retires the old swapchain");
        module_create_status = VK_ERROR_EXTENSION_NOT_PRESENT; fail_at = ImageFailure::None;
        if (double_buffered) module.on_destroy_swapchain(emulated_device,double_buffered,nullptr);
        LayerManager::get().remove_device_dispatch_table(emulated_device);
        check(module.on_destroy_swapchain(emulated_device,swapchain,nullptr) &&
              released_images == allocated_images && released_memory == allocated_memory,
              "emulated swapchain releases native images and memory through its retained device table");
    }

    using namespace vkfix::runtime;
    providers = {};
    check(vkfix::preferred_swapchain_images(nullptr) == 3 && vkfix::preferred_swapchain_images("1") == 3 && vkfix::preferred_swapchain_images("9") == 3 && vkfix::preferred_swapchain_images("2") == 2 && vkfix::preferred_swapchain_images("8") == 8,
        "presentation policy retains the existing preferred-image override bounds and default");
    check(vkfix::requested_present_mode(VK_PRESENT_MODE_MAILBOX_KHR,"FiFo","1") == VK_PRESENT_MODE_FIFO_KHR &&
          vkfix::requested_present_mode(VK_PRESENT_MODE_FIFO_KHR,"unknown","1") == VK_PRESENT_MODE_FIFO_KHR &&
          vkfix::requested_present_mode(VK_PRESENT_MODE_FIFO_KHR,nullptr,"TRUE") == VK_PRESENT_MODE_MAILBOX_KHR &&
          vkfix::requested_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR,nullptr,"1") == VK_PRESENT_MODE_IMMEDIATE_KHR,
          "present mode override takes precedence and automatic mailbox preference applies only to FIFO");
    static unsigned enumerations;
    auto shrinking_modes = [](VkPhysicalDevice,VkSurfaceKHR,uint32_t* count,VkPresentModeKHR* values) VKAPI_PTR {
        if (!values) { *count = 3; return VK_SUCCESS; }
        if (++enumerations == 1) return VK_INCOMPLETE;
        *count = 1; values[0] = VK_PRESENT_MODE_MAILBOX_KHR; return VK_SUCCESS;
    };
    const auto physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0x200));
    enumerations = 0;
    check(vkfix::backend::supports_present_mode(physical,surface_handle,VK_PRESENT_MODE_MAILBOX_KHR,shrinking_modes) &&
          enumerations == 2 && !vkfix::backend::supports_present_mode(physical,surface_handle,VK_PRESENT_MODE_IMMEDIATE_KHR,shrinking_modes),
          "surface mode inventory retries incomplete reads and ignores unused capacity after the count shrinks");
    vkfix::state::SwapchainState metadata;
    VkAllocationCallbacks allocator{}; std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    std::array<std::vector<std::unique_ptr<IVulkanLayerModule>>,2> observers; std::array<std::recursive_mutex,2> observer_mutex;
    std::array<SwapchainDevice,2> contexts;
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xa101 + i)); p.instance = reinterpret_cast<VkInstance>(uintptr_t(0xa111 + i)); p.physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0xa121 + i)); p.allocator = i ? nullptr : &allocator; p.native = &native[i]; p.metadata = &metadata; p.format = i ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
        auto observer = std::make_unique<Observer>(p); const auto module = observer.get(); observers[i].push_back(std::move(observer));
        auto& c = contexts[i]; c.device = p.device; c.owner = &p; c.lookup_dispatch = lookup; c.resolve = resolve_device; c.metadata = &metadata; c.module = module; c.observers = &observers[i]; c.observers_mutex = &observer_mutex[i]; c.track_images = track; c.preferred_images = preferred;
        SwapchainResources swapchain(c); VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR}; info.surface = surface_handle; info.minImageCount = 2; info.imageFormat = p.format; info.imageExtent = {32,16}; info.imageArrayLayers = 1; info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; VkSwapchainKHR handle{};
        for (auto error : {VK_ERROR_DEVICE_LOST,VK_ERROR_OUT_OF_DEVICE_MEMORY,VK_ERROR_SURFACE_LOST_KHR}) {
            p.create_failure = error; p.image_counts.clear();
            check(swapchain.create(&info,p.allocator,&handle) == error && !handle &&
                  p.image_counts == std::vector<uint32_t>{4} && !metadata.get(p.device,swapchain_handle),
                  "terminal native swapchain errors are returned once without publishing undefined output");
        }
        p.create_failure = VK_ERROR_INITIALIZATION_FAILED;
        info.oldSwapchain = swapchain_handle; p.image_counts.clear();
        check(swapchain.create(&info,p.allocator,&handle) == VK_ERROR_INITIALIZATION_FAILED && !handle &&
              p.image_counts == std::vector<uint32_t>{4}, "replacement applies preferences once and never retries a retired old swapchain");
        info.oldSwapchain = VK_NULL_HANDLE; p.create_failure = VK_SUCCESS; p.image_counts.clear();
        check(swapchain.create(&info,p.allocator,&handle) == VK_SUCCESS && handle == swapchain_handle && p.image_counts == std::vector<uint32_t>{4,2} && info.minImageCount == 2 && metadata.get(p.device,handle)->format == p.format,
            "presentation runtime retries a rejected preferred image count with the untouched original swapchain request");
        VkImage image{}; uint32_t count = 1; p.partial = true;
        check(swapchain.images(handle,&count,&image) == VK_INCOMPLETE && !p.notifications,
            "presentation runtime preserves partial image enumeration without issuing a complete-inventory observer callback");
        p.partial = false; count = 1;
        check(swapchain.images(handle,&count,&image) == VK_SUCCESS && p.notifications == 1,
            "presentation runtime notifies image observers with device-specific logical swapchain metadata outside the state lock");
        uint32_t index = 77; p.timeouts.clear();
        check(swapchain.acquire(handle,123,VK_NULL_HANDLE,VK_NULL_HANDLE,&index) == VK_SUCCESS && index == 1 && p.timeouts == std::vector<uint64_t>{123,5000000000ull},
            "presentation runtime preserves the bounded retry after a finite acquire timeout");
        p.timeouts.clear(); swapchain.acquire(handle,0,VK_NULL_HANDLE,VK_NULL_HANDLE,&index); swapchain.acquire(handle,UINT64_MAX,VK_NULL_HANDLE,VK_NULL_HANDLE,&index);
        check(p.timeouts == std::vector<uint64_t>{0,UINT64_MAX},"presentation runtime does not retry poll or infinite acquire timeouts");
        VkAcquireNextImageInfoKHR acquire_info{VK_STRUCTURE_TYPE_ACQUIRE_NEXT_IMAGE_INFO_KHR}; acquire_info.swapchain = handle; acquire_info.timeout = 123; acquire_info.deviceMask = 1; p.timeouts.clear();
        check(swapchain.acquire2(&acquire_info,&index) == VK_SUCCESS && acquire_info.timeout == 123 && acquire_info.deviceMask == 1 && p.timeouts == std::vector<uint64_t>{123,5000000000ull},
            "presentation runtime owns its acquire2 retry input and preserves the caller's timeout and device mask");
        native[i].AcquireNextImage2 = nullptr; const auto hooks = p.acquire_hooks; p.timeouts.clear();
        check(swapchain.acquire2(&acquire_info,&index) == VK_SUCCESS && p.acquire_hooks == hooks + 2 && p.timeouts == std::vector<uint64_t>{123,5000000000ull},
            "presentation runtime retains the existing module and legacy-acquire fallback order when acquire2 is absent");
        p.handled = true; const auto lookups = p.lookups; p.timeouts.clear();
        check(swapchain.acquire(handle,123,VK_NULL_HANDLE,VK_NULL_HANDLE,&index) == VK_NOT_READY && p.lookups == lookups && p.timeouts.empty(),
            "presentation runtime makes no backend query after the swapchain module handles acquire");
        p.handled = false; swapchain.destroy(handle,p.allocator); p.handled = true;
        const auto before_module_create = p.lookups;
        VkSwapchainKHR module_handle{};
        check(swapchain.create(&info,p.allocator,&module_handle) == VK_SUCCESS && p.lookups == before_module_create,
            "presentation runtime publishes handled swapchain metadata without resolving the native backend");
        VkBaseOutStructure marker{VK_STRUCTURE_TYPE_MAX_ENUM,nullptr}; VkDeviceGroupPresentCapabilitiesKHR group{VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_CAPABILITIES_KHR}; group.pNext = &marker; VkDeviceGroupPresentModeFlagsKHR mode = 0;
        check(swapchain.group_capabilities(&group) == VK_SUCCESS && group.presentMask[0] == 1 && !group.presentMask[1] && group.pNext == &marker && swapchain.group_modes(surface_handle,&mode) == VK_SUCCESS && mode == VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR,
            "presentation runtime keeps the legacy singleton present topology without changing caller extension headers");

        SurfaceContext surface_context{p.instance,p.physical,&p,i ? resolve_instance<1> : resolve_instance<0>,nullptr,preferred}; SurfaceQueries surface(surface_context);
        VkBool32 supported = VK_TRUE; check(surface.support(2,surface_handle,&supported) == VK_SUCCESS && !supported,
            "surface runtime resolves native support from the supplied physical-device owning instance");
        VkPhysicalDeviceSurfaceInfo2KHR surface_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR}; surface_info.surface = surface_handle;
        VkSurfaceCapabilities2KHR capabilities{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR}; capabilities.pNext = &marker;
        check(surface.capabilities2(&surface_info,&capabilities) == VK_SUCCESS && capabilities.surfaceCapabilities.minImageCount == 2 && capabilities.surfaceCapabilities.maxImageCount == 2 && capabilities.pNext == &marker,
            "surface runtime bounds preferred image counts by native surface limits while retaining query2 headers");
        VkSurfaceFormat2KHR output{VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR}; output.pNext = &marker; count = 1;
        check(surface.formats2(&surface_info,&count,&output) == VK_INCOMPLETE && count == 1 && output.surfaceFormat.format == p.format && output.pNext == &marker && output.sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR,
            "surface runtime writes only format payloads during legacy query2 fallback and preserves sType and pNext");
        const auto saved = output.surfaceFormat; count = 0;
        check(surface.formats2(&surface_info,&count,&output) == VK_INCOMPLETE && !count && p.zero_formats == 1 && !std::memcmp(&saved,&output.surfaceFormat,sizeof saved),
            "surface runtime sends a nonnull zero-capacity legacy format query without writing beyond caller capacity");
        p.fail_formats = true; count = 1;
        check(surface.formats2(&surface_info,&count,&output) == VK_ERROR_SURFACE_LOST_KHR && count == 1 && output.pNext == &marker && !std::memcmp(&saved,&output.surfaceFormat,sizeof saved),
            "surface runtime propagates legacy format errors without publishing partial payloads or destroying extension headers");
        VkAndroidSurfaceCreateInfoKHR android_info{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR}; VkSurfaceKHR surface_out{};
        check(surface.create(&android_info,p.allocator,&surface_out) == VK_SUCCESS && surface_out == surface_handle,
            "surface runtime keeps Android creation on the explicit instance and allocator boundary");
        surface.destroy(surface_out,p.allocator);
    }
    check(metadata.get(providers[0].device,swapchain_handle)->format != metadata.get(providers[1].device,swapchain_handle)->format,
        "swapchain state preserves equal native swapchain handles with different device formats");
    SwapchainResources(contexts[0]).destroy(swapchain_handle,providers[0].allocator);
    check(!metadata.get(providers[0].device,swapchain_handle) && metadata.get(providers[1].device,swapchain_handle) && providers[0].destroys == 1,
        "swapchain state retires one device's metadata before native destruction without erasing another device's equal handle");
    metadata.forget_device(providers[1].device);
    check(metadata.empty(),"swapchain state releases metadata owned by a retiring device");
    SwapchainResources(contexts[1]).destroy(swapchain_handle,nullptr);
    check(providers[0].valid && providers[1].valid && providers[1].destroys == 1,
        "presentation runtime isolates native providers, metadata, acquisition arguments and allocator identities across devices");
}
