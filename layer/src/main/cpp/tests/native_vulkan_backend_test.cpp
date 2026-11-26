#include "backend/native_vulkan.h"
#include "backend/timeline_support.h"
#include <cstring>
#include <cstdio>
#include <set>
using namespace vkfix::backend;
namespace {
unsigned failures = 0;
void check(bool ok, const char* text) { printf("%s: %s\n",ok ? "PASS" : "FAIL",text); failures += !ok; }
struct Provider {
    VkDevice device{};
    std::set<std::string> requested, missing;
    bool wrong_device = false;
    static void* resolve(void* context, VkDevice device, const char* name) {
        auto& self = *static_cast<Provider*>(context);
        self.wrong_device |= self.device != device; self.requested.emplace(name);
        return self.missing.count(name) ? nullptr : reinterpret_cast<void*>(uintptr_t(0x1234));
    }
};
DeviceDispatchTable load(Provider& provider, uint32_t api, const std::vector<const char*>& extensions = {}, const VkAllocationCallbacks* allocator = nullptr) {
    provider.requested.clear();
    return load_native_device(provider.device,DeviceCapabilities(api,extensions),Provider::resolve,&provider,allocator);
}
}
namespace {
struct TimelineProbe {
    VkPhysicalDevice physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0x224));
    VkInstance instance = reinterpret_cast<VkInstance>(uintptr_t(0x225));
    unsigned arrays = 0, aggregate = 0, individual = 0;
    bool valid = true, feature = true;
    std::set<std::string> requested;
} probe;
void VKAPI_CALL timeline_properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties* out) {
    probe.valid &= physical == probe.physical;
    out->apiVersion = VK_API_VERSION_1_2;
}
VkResult VKAPI_CALL timeline_extensions(VkPhysicalDevice physical, const char*, uint32_t* count, VkExtensionProperties* out) {
    probe.valid &= physical == probe.physical;
    if (!out) { *count = 1; return VK_SUCCESS; }
    if (++probe.arrays == 1) return VK_INCOMPLETE;
    std::strcpy(out->extensionName, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    return VK_SUCCESS;
}
void VKAPI_CALL timeline_features(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* out) {
    probe.valid &= physical == probe.physical;
    auto* base = static_cast<VkBaseOutStructure*>(out->pNext);
    if (base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
        ++probe.aggregate;
        static_cast<VkPhysicalDeviceVulkan12Features*>(out->pNext)->timelineSemaphore = probe.feature;
    } else {
        probe.valid &= base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        ++probe.individual;
        static_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(out->pNext)->timelineSemaphore = probe.feature;
    }
}
void* timeline_resolve(void* context, VkInstance instance, const char* name) {
    probe.valid &= context == &probe && instance == probe.instance;
    probe.requested.insert(name);
    if (!std::strcmp(name,"vkGetPhysicalDeviceProperties")) return (void*)timeline_properties;
    if (!std::strcmp(name,"vkEnumerateDeviceExtensionProperties")) return (void*)timeline_extensions;
    if (!std::strcmp(name,"vkGetPhysicalDeviceFeatures2") || !std::strcmp(name,"vkGetPhysicalDeviceFeatures2KHR"))
        return (void*)timeline_features;
    return nullptr;
}
void test_timeline_routes() {
    using vkfix::NativeQuery2Route;
    const auto query = [](uint32_t target, NativeQuery2Route route) {
        return query_timeline_support(probe.instance, probe.physical, target, route, timeline_resolve, &probe);
    };
    check(!query(VK_API_VERSION_1_0, NativeQuery2Route::Legacy) && probe.requested.empty(),
          "legacy instance without features2 never queries timeline support");
    check(query(VK_API_VERSION_1_0, NativeQuery2Route::KHR) && !probe.aggregate && probe.individual == 1 &&
          probe.arrays == 2 && !probe.requested.count("vkGetPhysicalDeviceFeatures2") && probe.valid,
          "KHR timeline route retries incomplete enumeration and honors the instance target");
    probe.feature = false;
    check(!query(VK_API_VERSION_1_0, NativeQuery2Route::KHR),
          "an advertised timeline extension with a false feature cannot enable native operation");
    probe = {};
    check(query(VK_API_VERSION_1_2, NativeQuery2Route::Core) && probe.aggregate == 1 && !probe.individual &&
          !probe.requested.count("vkEnumerateDeviceExtensionProperties") && probe.valid,
          "core timeline support uses the owning provider's aggregate without extension enumeration");
}
}
int main() {
    test_timeline_routes();
    Provider provider; provider.device = reinterpret_cast<VkDevice>(uintptr_t(7));
    char temporary[VK_MAX_EXTENSION_NAME_SIZE]; std::snprintf(temporary,sizeof temporary,"%s",VK_KHR_MAINTENANCE2_EXTENSION_NAME);
    DeviceCapabilities owned(VK_API_VERSION_1_0,{temporary}); temporary[0] = 'X';
    check(owned.extension_enabled(VK_KHR_MAINTENANCE2_EXTENSION_NAME) && owned.shader_routes() == vkfix::NativeInputAttachmentAspects,
        "capabilities own enabled names beyond the caller's storage lifetime");
    check(!owned.extension_enabled(nullptr) && !owned.extension_enabled(VK_KHR_MAINTENANCE1_EXTENSION_NAME) &&
        !owned.supports(VK_API_VERSION_1_1,VK_KHR_MULTIVIEW_EXTENSION_NAME),"unenabled extensions cannot authorize native capabilities");
    auto table = load(provider,VK_API_VERSION_1_0);
    check(!table.GetBufferDeviceAddress && !provider.requested.count("vkGetBufferDeviceAddressKHR") &&
          !provider.requested.count("vkGetBufferDeviceAddressEXT") && !provider.requested.count("vkGetBufferDeviceAddress"),
          "legacy device without an enabled address extension ignores all nonnull address stubs");
    for (auto ext : {VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME}) {
        Provider scoped;
        scoped.device = provider.device;
        const bool khr = std::string(ext) == VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
        const auto routed = load(scoped,VK_API_VERSION_1_1,{ext});
        check(routed.GetBufferDeviceAddress && scoped.requested.count(khr ? "vkGetBufferDeviceAddressKHR" : "vkGetBufferDeviceAddressEXT") &&
              !scoped.requested.count(khr ? "vkGetBufferDeviceAddressEXT" : "vkGetBufferDeviceAddressKHR") &&
              !scoped.requested.count("vkGetBufferDeviceAddress"),
              "pre-1.2 buffer addresses use only the explicitly enabled extension spelling");
        check(bool(routed.GetBufferOpaqueCaptureAddress) == khr && bool(routed.GetDeviceMemoryOpaqueCaptureAddress) == khr &&
              bool(scoped.requested.count("vkGetBufferOpaqueCaptureAddressKHR")) == khr &&
              bool(scoped.requested.count("vkGetDeviceMemoryOpaqueCaptureAddressKHR")) == khr &&
              !scoped.requested.count("vkGetBufferOpaqueCaptureAddress") && !scoped.requested.count("vkGetDeviceMemoryOpaqueCaptureAddress"),
              "only KHR buffer addresses authorize native capture queries on a pre-1.2 device");
    }
    Provider core_capture;
    core_capture.device = provider.device;
    const auto core_table = load(core_capture,VK_API_VERSION_1_2);
    check(core_table.GetBufferOpaqueCaptureAddress && core_table.GetDeviceMemoryOpaqueCaptureAddress &&
          !core_capture.requested.count("vkGetBufferOpaqueCaptureAddressKHR") &&
          !core_capture.requested.count("vkGetDeviceMemoryOpaqueCaptureAddressKHR"),
          "core 1.2 capture queries resolve without requesting KHR aliases");
    check(!table.CmdDrawIndirectCount && !table.CmdDrawIndexedIndirectCount &&
          !provider.requested.count("vkCmdDrawIndirectCountAMD") && !provider.requested.count("vkCmdDrawIndirectCountKHR") &&
          !provider.requested.count("vkCmdDrawIndirectCount"), "legacy devices ignore unenabled counted-draw stubs");
    for (const auto ext : {VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME,VK_AMD_DRAW_INDIRECT_COUNT_EXTENSION_NAME}) {
        Provider scoped; scoped.device = provider.device;
        const bool khr = std::string(ext) == VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME;
        const auto native = load(scoped,VK_API_VERSION_1_1,{ext});
        check(native.CmdDrawIndirectCount && native.CmdDrawIndexedIndirectCount &&
              scoped.requested.count(khr ? "vkCmdDrawIndirectCountKHR" : "vkCmdDrawIndirectCountAMD") &&
              !scoped.requested.count(khr ? "vkCmdDrawIndirectCountAMD" : "vkCmdDrawIndirectCountKHR") &&
              !scoped.requested.count("vkCmdDrawIndirectCount"), "counted draws resolve only the enabled extension family");
        scoped.missing.insert(khr ? "vkCmdDrawIndexedIndirectCountKHR" : "vkCmdDrawIndexedIndirectCountAMD");
        const auto partial = load(scoped,VK_API_VERSION_1_1,{ext});
        check(!partial.CmdDrawIndirectCount && !partial.CmdDrawIndexedIndirectCount,
              "incomplete counted-draw extension family is never published");
    }
    check(table.CmdDraw && table.QueueSubmit && !table.GetDeviceQueue2 && !table.BindImageMemory2 &&
        !table.CreateRenderPass2 && !table.CreateDescriptorUpdateTemplate && !table.CmdDispatchBase && !table.capabilities.shader_routes(),
        "legacy native device retains base commands without admitting promoted loader stubs");
    check(!provider.requested.count("vkBindImageMemory2") && !provider.requested.count("vkBindImageMemory2KHR") &&
        !provider.requested.count("vkGetDeviceQueue2") && !provider.requested.count("vkCreateRenderPass2KHR"),
        "unenabled promoted families are never queried from the provider");
    table = load(provider,VK_API_VERSION_1_0,{VK_KHR_BIND_MEMORY_2_EXTENSION_NAME,VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
        VK_KHR_DESCRIPTOR_UPDATE_TEMPLATE_EXTENSION_NAME,VK_KHR_MAINTENANCE1_EXTENSION_NAME,VK_KHR_DEVICE_GROUP_EXTENSION_NAME,
        VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME});
    check(table.BindImageMemory2 && table.GetImageMemoryRequirements2 && table.CreateDescriptorUpdateTemplate && table.CreateRenderPass2 &&
        table.TrimCommandPool && table.CmdDispatchBase && provider.requested.count("vkBindImageMemory2KHR") && !provider.requested.count("vkBindImageMemory2") &&
        provider.requested.count("vkCreateRenderPass2KHR") && !provider.requested.count("vkCreateRenderPass2"),
        "enabled legacy KHR backends use their exact spellings without core-stub fallback");
    check(table.capabilities.shader_routes() == (vkfix::NativeDeviceGroup | vkfix::NativeMaintenance1),
        "shader and command routing use the same per-device native enablement snapshot");
    table = load(provider,VK_API_VERSION_1_1);
    check(table.GetDeviceQueue2 && table.BindImageMemory2 && table.GetImageMemoryRequirements2 && table.CreateDescriptorUpdateTemplate &&
        table.CmdDispatchBase && !table.CreateRenderPass2 && provider.requested.count("vkBindImageMemory2") && !provider.requested.count("vkBindImageMemory2KHR"),
        "Core1.1 uses core entry points without authorizing Core1.2 renderpass2");
    constexpr uint32_t core11 = vkfix::NativeStorageBufferClass | vkfix::NativeMultiview | vkfix::NativeDeviceGroup |
        vkfix::NativeDrawParameters | vkfix::Native16BitStorage | vkfix::NativeVariablePointers | vkfix::NativeRelaxedBlockLayout |
        vkfix::NativeInputAttachmentAspects | vkfix::NativeMaintenance1;
    check(table.capabilities.shader_routes() == core11,"Core1.1 shader routes exclude newer memory model semantics");
    table = load(provider,VK_API_VERSION_1_2,{VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME});
    check(table.CreateRenderPass2 && provider.requested.count("vkCreateRenderPass2") && !provider.requested.count("vkCreateRenderPass2KHR") &&
        table.capabilities.shader_routes() == (core11 | vkfix::NativeVulkanMemoryModel),"Core1.2 takes precedence over KHR aliases");
    provider.missing = {"vkDestroyDescriptorUpdateTemplateKHR","vkCmdNextSubpass2KHR"};
    table = load(provider,VK_API_VERSION_1_0,{VK_KHR_DESCRIPTOR_UPDATE_TEMPLATE_EXTENSION_NAME,VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME});
    check(!table.CreateDescriptorUpdateTemplate && !table.DestroyDescriptorUpdateTemplate && !table.UpdateDescriptorSetWithTemplate &&
        !table.CreateRenderPass2 && !table.CmdBeginRenderPass2 && !table.CmdNextSubpass2 && !table.CmdEndRenderPass2,
        "incomplete native families cannot split creation and destruction across implementations");
    check(!provider.requested.count("vkDestroyDescriptorUpdateTemplate") && !provider.requested.count("vkCmdNextSubpass2"),
        "missing KHR commands never fall through to unenabled core stubs");
    provider.missing.clear(); VkAllocationCallbacks allocator{}; allocator.pUserData = &provider;
    table = load(provider,VK_API_VERSION_1_0,{},&allocator); allocator.pUserData = nullptr;
    check(table.allocationCallbacks && table.allocationCallbacks->pUserData == &provider,"dispatch snapshots own device allocator callback copies");
    Provider second; second.device = reinterpret_cast<VkDevice>(uintptr_t(8)); second.missing.insert("vkCmdDraw");
    const auto other = load(second,VK_API_VERSION_1_0);
    check(table.CmdDraw && !other.CmdDraw && !provider.wrong_device && !second.wrong_device,
        "devices resolve through their own explicit context without global provider state");
    const auto empty = load_native_device(VK_NULL_HANDLE,DeviceCapabilities{},Provider::resolve,&provider);
    check(!empty.CmdDraw && !empty.CreateImage,"a missing device publishes no callable table");
    printf("Native Vulkan backend failures: %u\n",failures); return failures ? 1 : 0;
}
