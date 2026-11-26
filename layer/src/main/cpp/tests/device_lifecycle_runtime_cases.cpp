#include "runtime/device_lifecycle.h"
#include "runtime/device_repairs.h"
#include "state/device_state.h"
#include "state/execution_state.h"
#include "state/shader_device_state.h"
#include "state/swapchain_state.h"
#include "core/layer_module.h"
#include "core/native_instance_state.h"
#include "core/public_proc_state.h"
#include "core/timeline_scheduler.h"
#include <array>
#include <cstring>
#include <thread>

namespace {
struct Provider {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    const VkAllocationCallbacks* allocator = nullptr;
    VkAllocationCallbacks inherited{};
    vkfix::backend::DeviceDispatchTable native;
    vkfix::state::DeviceState* identities = nullptr;
    vkfix::state::ShaderDeviceState* shaders = nullptr;
    uint32_t target_api = VK_API_VERSION_1_0;
    unsigned subgroup_queries = 0;
    bool valid = true, fail = false, published = false;
    unsigned creates = 0, destroys = 0, pre = 0, post = 0, module_destroys = 0;
};
std::array<Provider,2> providers;
Provider& physical_provider(VkPhysicalDevice physical) {
    for (auto& p : providers) if (p.physical == physical) return p;
    providers[0].valid = false; return providers[0];
}
Provider& device_provider(VkDevice device) {
    for (auto& p : providers) if (p.device == device) return p;
    providers[0].valid = false; return providers[0];
}
VKAPI_ATTR void VKAPI_CALL public_features(VkPhysicalDevice, VkPhysicalDeviceFeatures2* features) { features->features = {}; }
VKAPI_ATTR void VKAPI_CALL properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties* properties) {
    auto& p = physical_provider(physical); *properties = {}; properties->apiVersion = p.physical == providers[0].physical ? VK_API_VERSION_1_0 : VK_API_VERSION_1_3;
}
VKAPI_ATTR VkResult VKAPI_CALL extensions(VkPhysicalDevice physical, const char* layer, uint32_t* count, VkExtensionProperties* out) {
    auto& p = physical_provider(physical); p.valid &= !layer;
    if (!out) { *count = 1; return VK_SUCCESS; }
    if (!*count) return VK_INCOMPLETE;
    *out = {}; std::strcpy(out->extensionName,VK_KHR_MAINTENANCE1_EXTENSION_NAME); out->specVersion = 2; *count = 1; return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL create(VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator, VkDevice* device) {
    auto& p = physical_provider(physical); ++p.creates; p.valid &= allocator == p.allocator && info->enabledExtensionCount == 1 &&
        !std::strcmp(info->ppEnabledExtensionNames[0],VK_KHR_MAINTENANCE1_EXTENSION_NAME) && !p.published && !p.shaders->get(p.device).max_spirv_version;
    *device = p.device; return p.fail ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy(VkDevice device, const VkAllocationCallbacks* allocator) {
    auto& p = device_provider(device); ++p.destroys;
    p.valid &= allocator == p.allocator && !p.published && !p.identities->physical(device) && !p.identities->uses_compatibility(device) && !p.shaders->get(device).max_spirv_version;
}
void VKAPI_CALL subgroup_properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties2* out) {
    auto& provider = physical_provider(physical);
    ++provider.subgroup_queries;
    auto* subgroup = static_cast<VkPhysicalDeviceSubgroupProperties*>(out->pNext);
    if (!subgroup || subgroup->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
        provider.valid = false;
        return;
    }
    subgroup->subgroupSize = 32;
    subgroup->supportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
    subgroup->supportedOperations = VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
}
void* resolve_instance(void* owner, VkInstance instance, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= instance == p.instance;
    if (p.target_api == VK_API_VERSION_1_1 && !std::strcmp(name,"vkGetPhysicalDeviceProperties2")) return (void*)subgroup_properties;
    if (p.target_api == VK_API_VERSION_1_1 && !std::strcmp(name,"vkGetPhysicalDeviceFeatures2")) return (void*)public_features;
    if (!std::strcmp(name,"vkGetPhysicalDeviceFeatures")) return nullptr;
    if (!std::strcmp(name,"vkCreateDevice")) return (void*)create;
    if (!std::strcmp(name,"vkGetPhysicalDeviceProperties")) return (void*)properties;
    if (!std::strcmp(name,"vkEnumerateDeviceExtensionProperties")) return (void*)extensions;
    p.valid = false; return nullptr;
}
void* resolve_device(void* owner, VkDevice device, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device;
    if (!std::strcmp(name,"vkDestroyDevice")) return (void*)destroy;
    p.valid = false; return nullptr;
}
struct Observer : IVulkanLayerModule {
    Provider& p;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "device lifecycle observer"; }
    void on_pre_create_device(VkPhysicalDevice physical, VkDeviceCreateInfo*, VkPhysicalDeviceFeatures*, std::vector<const char*>& extensions, void*& data) override {
        ++p.pre; p.valid &= physical == p.physical && !p.published; extensions.push_back(VK_KHR_MAINTENANCE1_EXTENSION_NAME); data = &p;
    }
    void on_post_create_device(VkPhysicalDevice physical, VkDevice device, VkResult result, void* data) override {
        ++p.post; p.valid &= physical == p.physical && data == &p && !p.published && !p.shaders->get(p.device).max_spirv_version &&
            (p.fail ? result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !device : result == VK_SUCCESS && device == p.device);
    }
    void on_destroy_device(VkDevice device) override {
        ++p.module_destroys; p.valid &= device == p.device && !p.published && !p.identities->physical(device) && p.identities->uses_compatibility(device) && p.shaders->get(device).max_spirv_version == (p.target_api == VK_API_VERSION_1_1 ? 0x10300u : 0x10000u);
    }
};
void publish(void* owner, VkDevice device, uint32_t api, const std::vector<const char*>& names, const VkAllocationCallbacks* allocator) {
    auto& p = *static_cast<Provider*>(owner);
    p.valid &= device == p.device && p.identities->physical(device) == p.physical && p.identities->uses_compatibility(device) && !p.shaders->get(device).max_spirv_version &&
        api == p.target_api && allocator && allocator->pUserData == &p;
    p.native.capabilities = vkfix::backend::DeviceCapabilities(api,names);
    p.native.allocationCallbacks = *allocator; p.published = true;
}
const vkfix::backend::DeviceDispatchTable* dispatch(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device && p.published; return &p.native; }
void bypass(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device && p.published && !p.shaders->get(device).max_spirv_version; }
void retire(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device && p.published; p.published = false; }
}
void run_device_lifecycle_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix;
    state::ShaderDeviceState state_store;
    const auto a = reinterpret_cast<VkDevice>(uintptr_t(0x123400000055ull)), b = reinterpret_cast<VkDevice>(uintptr_t(0x567800000055ull));
    state_store.set_version(VK_NULL_HANDLE,0x10000); state_store.set_routes(VK_NULL_HANDLE,1,true);
    check(state_store.empty(),"device shader state never publishes a null logical device");
    state_store.set_version(a,0x10000); state_store.set_routes(a,0,true); state_store.set_broadcast(a,{32,false});
    state_store.set_version(b,0x10300); state_store.set_routes(b,NativeMultiview,false); state_store.set_broadcast(b,{64,true});
    auto copied = state_store.get(a); copied.max_spirv_version = 0;
    check(state_store.get(a).max_spirv_version == 0x10000 && state_store.get(b).broadcast.shuffle && state_store.get(b).broadcast.max_size == 64,
        "device shader state owns independent full-width identities and returns detached snapshots");
    std::atomic<bool> go{false}; std::atomic<unsigned> errors{0};
    std::thread writer([&] { while (!go.load()) {} for (unsigned i = 0; i < 100000; ++i) state_store.set_routes(a,i & 1 ? NativeMultiview : 0,!(i & 1)); });
    std::thread reader([&] { go = true; for (unsigned i = 0; i < 100000; ++i) { const auto snapshot = state_store.get(a); if (snapshot.software_multiview == bool(snapshot.native_routes & NativeMultiview)) ++errors; } });
    writer.join(); reader.join();
    check(!errors && state_store.get(a).max_spirv_version == 0x10000 && state_store.get(a).broadcast.max_size == 32,
        "device shader state publishes route and software-multiview changes atomically without clobbering other configuration");
    state_store.forget(a);
    check(!state_store.get(a).max_spirv_version && state_store.get(b).max_spirv_version == 0x10300,
        "device shader state retirement preserves another device sharing the same low handle bits");
    state_store.forget(b); check(state_store.empty(),"device shader state releases every configuration on retirement");

    providers = {};
    state::DeviceState identities; state::ExecutionState execution; state::ShaderDeviceState shaders; state::SwapchainState swapchains; runtime::DeviceRepairs repairs;
    TimelineScheduler scheduler; std::atomic<uint32_t> count{0};
    std::array<std::vector<std::unique_ptr<IVulkanLayerModule>>,2> modules;
    std::array<runtime::DeviceLifecycleContext,2> contexts;
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.instance = reinterpret_cast<VkInstance>(uintptr_t(0xe301 + i)); p.physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0xe311 + i)); p.device = reinterpret_cast<VkDevice>(uintptr_t(0xe321 + i));
        p.identities = &identities; p.shaders = &shaders; p.inherited.pUserData = &p; p.allocator = i ? nullptr : &p.inherited;
        remember_native_instance(p.instance,VK_API_VERSION_1_0,VK_API_VERSION_1_3,{}, {},VK_API_VERSION_1_0,&p.inherited);
        remember_physical_devices(p.instance,1,&p.physical);
        modules[i].push_back(std::make_unique<Observer>(p));
        auto& c = contexts[i]; c.instance = p.instance; c.physical = p.physical; c.provider_context = &p; c.resolve_instance = resolve_instance; c.resolve_device = resolve_device;
        c.public_features = public_features; c.modules = &modules[i]; c.scheduler = &scheduler; c.identities = &identities; c.execution = &execution; c.shaders = &shaders; c.swapchains = &swapchains; c.repairs = &repairs; c.device_count = &count;
        c.owner = &p; c.initialize_dispatch = publish; c.native_dispatch = dispatch; c.update_bypass = bypass; c.remove_dispatch = retire;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; VkDevice device{};
        check(runtime::DeviceLifecycle(c).create(&info,p.allocator,&device) == VK_SUCCESS && device == p.device && p.pre == 1 && p.post == 1 && p.published && info.enabledExtensionCount == 0 && !info.ppEnabledExtensionNames,
            "device lifecycle publishes only after native creation and module hooks while preserving the application request");
        check(shaders.get(device).max_spirv_version == 0x10000 && shaders.get(device).native_routes == NativeMaintenance1 && p.native.capabilities.api_version() == VK_API_VERSION_1_0 && p.native.allocationCallbacks->pUserData == &p,
            "device lifecycle caps native API at the instance target and inherits allocator identity into the backend snapshot");
        const auto* trim = proc_metadata("vkTrimCommandPoolKHR");
        check(trim && !public_device_proc_allowed(device,*trim) && p.native.capabilities.extension_enabled(VK_KHR_MAINTENANCE1_EXTENSION_NAME),
            "device lifecycle keeps a module's private native extension separate from the application's public extension contract");
        VkSwapchainCreateInfoKHR swapchain_info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        swapchain_info.imageFormat = i ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_B8G8R8A8_UNORM;
        swapchains.remember(device,(VkSwapchainKHR)uint64_t(0xe34400000055ull),swapchain_info);
    }
    runtime::DeviceLifecycle(contexts[0]).destroy(providers[0].device,providers[0].allocator);
    check(count == 1 && !identities.physical(providers[0].device) && identities.physical(providers[1].device) == providers[1].physical && !shaders.get(providers[0].device).max_spirv_version && shaders.get(providers[1].device).max_spirv_version == 0x10000 &&
        !swapchains.get(providers[0].device,(VkSwapchainKHR)uint64_t(0xe34400000055ull)) && swapchains.get(providers[1].device,(VkSwapchainKHR)uint64_t(0xe34400000055ull)),
        "device lifecycle retires one device without clearing another device's identity, capabilities or equal swapchain handle");
    runtime::DeviceLifecycle(contexts[1]).destroy(providers[1].device,nullptr);
    check(!count && identities.empty() && shaders.empty() && swapchains.empty() && repairs.empty() && !execution.counts().commands,
        "device lifecycle completes route, shader, swapchain, repair and command ownership retirement");
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; auto c = contexts[i]; p.fail = true;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; VkDevice device{};
        check(runtime::DeviceLifecycle(c).create(&info,p.allocator,&device) == VK_ERROR_OUT_OF_DEVICE_MEMORY && !p.published && !count && p.pre == 2 && p.post == 2 && p.destroys == 1,
            "device lifecycle reports failed native creation to post-hooks without publishing or destroying undefined native output");
        VkPhysicalDeviceFeatures features{}; features.geometryShader = VK_TRUE; info.pEnabledFeatures = &features; const auto creates = p.creates;
        check(runtime::DeviceLifecycle(c).create(&info,p.allocator,&device) == VK_ERROR_FEATURE_NOT_PRESENT && !device && p.creates == creates && p.pre == 2 && p.post == 2,
            "device lifecycle rejects unsupported public features before module rewriting or native creation");
        forget_native_instance(p.instance);
    }
    check(providers[0].valid && providers[1].valid && providers[0].module_destroys == 1 && providers[1].module_destroys == 1,
        "device lifecycle preserves explicit provider context and callback ordering through creation, publication and destruction");
    auto& p = providers[1];
    p.fail = false;
    p.target_api = VK_API_VERSION_1_1;
    remember_native_instance(p.instance,p.target_api,VK_API_VERSION_1_3,{}, {},p.target_api,&p.inherited);
    remember_physical_devices(p.instance,1,&p.physical);
    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    VkDevice device{};
    const auto result = runtime::DeviceLifecycle(contexts[1]).create(&info,p.allocator,&device);
    check(result == VK_SUCCESS && p.valid && p.subgroup_queries == 1 && !providers[0].subgroup_queries &&
          shaders.get(device).broadcast.max_size == 32,
          "Vulkan 1.1 device creation obtains subgroup size from its own instance provider");
    if (result == VK_SUCCESS) runtime::DeviceLifecycle(contexts[1]).destroy(device,p.allocator);
    forget_native_instance(p.instance);
}
