#include "runtime/instance_lifecycle.h"
#include "state/instance_state.h"
#include "core/public_proc_state.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct Provider {
    VkInstance instance{}, published{};
    VkPhysicalDevice physical{};
    const VkAllocationCallbacks* allocator = nullptr;
    vkfix::state::InstanceState* state = nullptr;
    bool valid = true, fail_create = false, retry = true, omit_version = false;
    unsigned creates = 0, destroys = 0, version_calls = 0, layer_enumerations = 0;
    uint32_t target = 0;
    std::vector<std::string> extensions, events;
};
std::array<Provider,2> providers;
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL version(uint32_t* out) { ++providers[N].version_calls; *out = N ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL extensions(const char* layer, uint32_t* count, VkExtensionProperties* out) {
    auto& p = providers[N]; if (layer) { p.valid &= !std::strcmp(layer,"capture-layer"); ++p.layer_enumerations; }
    const char* names[]{VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME};
    const auto required = layer ? 1u : 2u;
    if (!out) { *count = required; return VK_SUCCESS; }
    if (!layer && p.retry) { p.retry = false; return VK_INCOMPLETE; }
    const auto written = std::min(*count,required);
    for (unsigned i = 0; i < written; ++i) { out[i] = {}; std::strcpy(out[i].extensionName,layer ? VK_EXT_DEBUG_REPORT_EXTENSION_NAME : names[i]); out[i].specVersion = 1; }
    *count = written; return written < required ? VK_INCOMPLETE : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator, VkInstance* instance) {
    auto& p = providers[N]; ++p.creates; p.events.push_back("native:create");
    p.valid &= allocator == p.allocator && !p.published && info->enabledLayerCount == 1 && !std::strcmp(info->ppEnabledLayerNames[0],"capture-layer");
    p.target = info->pApplicationInfo->apiVersion; p.extensions.clear();
    for (unsigned i = 0; i < info->enabledExtensionCount; ++i) p.extensions.emplace_back(info->ppEnabledExtensionNames[i]);
    *instance = p.instance; return p.fail_create ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy(VkInstance instance, const VkAllocationCallbacks* allocator) {
    auto& p = providers[N]; ++p.destroys; p.valid &= allocator == p.allocator && instance == p.instance && p.state->owner(p.physical) == instance;
    p.events.push_back("native:destroy");
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL physicals(VkInstance instance, uint32_t* count, VkPhysicalDevice* out) {
    auto& p = providers[N]; p.valid &= instance == p.instance;
    if (!out) { *count = 2; return VK_SUCCESS; }
    if (!*count) return VK_INCOMPLETE;
    *out = p.physical; *count = 1; return VK_INCOMPLETE;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL layers(uint32_t* count, VkLayerProperties* out) {
    if (!out) { *count = 1; return VK_SUCCESS; }
    if (!*count) return VK_INCOMPLETE;
    *out = {}; std::strcpy(out->layerName,"capture-layer"); *count = 1; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL device_layers(VkPhysicalDevice physical, uint32_t* count, VkLayerProperties* out) {
    providers[N].valid &= physical == providers[N].physical; return layers<N>(count,out);
}
template<unsigned N> void* resolve(void* owner, VkInstance instance, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= &p == &providers[N];
    if (!std::strcmp(name,"vkCreateInstance")) { p.valid &= !instance; return (void*)create<N>; }
    if (!std::strcmp(name,"vkEnumerateInstanceExtensionProperties")) { p.valid &= !instance; return (void*)extensions<N>; }
    if (!std::strcmp(name,"vkEnumerateInstanceVersion")) { p.valid &= !instance; return p.omit_version ? nullptr : (void*)version<N>; }
    if (!std::strcmp(name,"vkDestroyInstance")) { p.valid &= instance == p.instance; return (void*)destroy<N>; }
    if (!std::strcmp(name,"vkEnumeratePhysicalDevices")) { p.valid &= instance == p.instance; return (void*)physicals<N>; }
    if (!std::strcmp(name,"vkEnumerateInstanceLayerProperties")) { p.valid &= !instance; return (void*)layers<N>; }
    if (!std::strcmp(name,"vkEnumerateDeviceLayerProperties")) { p.valid &= instance == p.instance; return (void*)device_layers<N>; }
    p.valid = false; return nullptr;
}
bool capture(void* owner) { auto& p = *static_cast<Provider*>(owner); p.events.push_back("capture:init"); return false; }
void capture_destroy(void* owner, VkInstance instance) { auto& p = *static_cast<Provider*>(owner); p.valid &= instance == p.instance; p.events.push_back("capture:destroy"); }
void publish(void* owner, VkInstance instance) { auto& p = *static_cast<Provider*>(owner); p.valid &= instance == p.instance; p.published = instance; p.events.push_back("publish"); }
void retire(void* owner, VkInstance instance) { auto& p = *static_cast<Provider*>(owner); p.valid &= instance == p.instance && !p.state->owner(p.physical); if (p.published == instance) p.published = VK_NULL_HANDLE; p.events.push_back("retire"); }
}
void run_instance_lifecycle_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix;
    providers = {};
    state::InstanceState state;
    std::array<std::atomic<uint32_t>,2> versions{};
    std::array<runtime::InstanceLifecycleContext,2> contexts;
    VkAllocationCallbacks allocator{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
    const char* names[]{VK_EXT_DEBUG_UTILS_EXTENSION_NAME,VK_EXT_DEBUG_REPORT_EXTENSION_NAME}; const char* layer = "capture-layer";
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; info.pApplicationInfo = &app; info.enabledExtensionCount = 2; info.ppEnabledExtensionNames = names; info.enabledLayerCount = 1; info.ppEnabledLayerNames = &layer;
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.instance = reinterpret_cast<VkInstance>(uintptr_t(0xb101 + i)); p.physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0xb111 + i)); p.allocator = i ? nullptr : &allocator; p.state = &state;
        auto& c = contexts[i]; c.provider_context = &p; c.resolve = i ? resolve<1> : resolve<0>; c.loader_version = &versions[i]; c.instances = &state; c.owner = &p;
        c.prepare_capture = capture; c.destroy_capture = capture_destroy; c.publish_instance = publish; c.retire_instance = retire;
        runtime::InstanceLifecycle service(c); VkInstance instance{};
        check(service.create(&info,p.allocator,&instance) == VK_SUCCESS && instance == p.instance && p.published == instance && p.events == std::vector<std::string>{"capture:init","native:create","publish"} && p.layer_enumerations == 2 && !p.retry,
            "instance runtime gathers layer extensions with bounded retry before native creation and publication");
        check(p.target == (i ? VK_API_VERSION_1_3 : VK_API_VERSION_1_0) && app.apiVersion == VK_API_VERSION_1_3 && info.ppEnabledExtensionNames == names && info.enabledExtensionCount == 2 && info.pApplicationInfo == &app,
            "instance runtime clamps only old loaders and keeps the application version and extension arrays unchanged");
        check(std::find(p.extensions.begin(),p.extensions.end(),VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == p.extensions.end() && std::find(p.extensions.begin(),p.extensions.end(),VK_EXT_DEBUG_REPORT_EXTENSION_NAME) != p.extensions.end() && (i || std::find(p.extensions.begin(),p.extensions.end(),VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME) != p.extensions.end()),
            "instance runtime separates layer-served extensions from native layer extensions and promoted query dependencies");
        VkPhysicalDevice physical{}; uint32_t count = 1;
        check(service.physicals(instance,&count,&physical) == VK_INCOMPLETE && count == 1 && physical == p.physical && state.owner(physical) == instance,
            "instance runtime records physical ownership even when native enumeration reports an incomplete inventory");
        auto snapshot = state.for_physical(physical);
        check(snapshot && snapshot->target_api == p.target && snapshot->public_api == VK_API_VERSION_1_3 && snapshot->instance_api == (i ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0) && snapshot->enabled_layers.count("capture-layer") &&
            state.query_context(physical)->query2 == (i ? NativeQuery2Route::Core : NativeQuery2Route::KHR),
            "instance state preserves distinct public, requested native and negotiated API versions with the correct query route");
        snapshot->enabled_layers.clear();
        check(state.for_physical(physical)->enabled_layers.count("capture-layer") && (i || state.allocation_callbacks(instance).has_value()),
            "instance state returns owned snapshots without exposing mutable internal extension or allocator records");
        VkLayerProperties native_layer{}; count = 1;
        const auto layer_result = service.layers(&count,&native_layer); count = 1;
        check(layer_result == VK_SUCCESS && service.device_layers(physical,&count,&native_layer) == VK_SUCCESS && count == 1 && !std::strcmp(native_layer.layerName,"capture-layer"),
            "instance runtime uses the physical device's owner for device-layer enumeration without caching another instance's function");
        VkExtensionProperties advertised{}; count = 1;
        check(service.extensions(nullptr,&count,&advertised) == VK_INCOMPLETE && count == 1 && !std::strcmp(advertised.extensionName,VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME),
            "instance runtime combines layer-served extension advertisement with native inventory while respecting output capacity");
        uint32_t version_out = 0; check(service.version(&version_out) == VK_SUCCESS && version_out == VK_API_VERSION_1_2 && p.version_calls == 2,
            "instance runtime preserves public version promotion independently from its cached raw creation target");
        const auto creates = p.creates; const char* missing = "VK_NONEXISTENT_instance_test"; auto unsupported = info; unsupported.enabledExtensionCount = 1; unsupported.ppEnabledExtensionNames = &missing;
        check(service.create(&unsupported,p.allocator,&instance) == VK_ERROR_EXTENSION_NOT_PRESENT && !instance && p.creates == creates && state.owner(physical) == p.instance,
            "instance runtime rejects an unavailable extension before native creation without discarding a live instance");
    }
    providers[0].events.clear(); runtime::InstanceLifecycle(contexts[0]).destroy(providers[0].instance,providers[0].allocator);
    check(!state.owner(providers[0].physical) && state.owner(providers[1].physical) == providers[1].instance && !providers[0].published && providers[0].events == std::vector<std::string>{"capture:destroy","native:destroy","retire"},
        "instance runtime destroys diagnostics and native resources before retiring ownership while preserving another instance");
    providers[1].events.clear(); runtime::InstanceLifecycle(contexts[1]).destroy(providers[1].instance,nullptr);
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.fail_create = true; VkInstance instance{};
        check(runtime::InstanceLifecycle(contexts[i]).create(&info,p.allocator,&instance) == VK_ERROR_OUT_OF_HOST_MEMORY && !p.published && !state.owner(p.physical) && p.destroys == 1,
            "instance runtime never publishes or retires undefined output from a failed native create");
    }
    auto no_version = contexts[0]; providers[0].omit_version = true; no_version.promote_version = false; uint32_t version_out = 0;
    check(runtime::InstanceLifecycle(no_version).version(&version_out) == VK_SUCCESS && version_out == VK_API_VERSION_1_0 && runtime::InstanceLifecycle(no_version).version(nullptr) == VK_ERROR_INITIALIZATION_FAILED,
        "instance runtime supports loaders without version enumeration and retains null-output error handling");
    check(providers[0].valid && providers[1].valid,
        "instance runtime keeps provider, capture callbacks, allocators and loader-version caches isolated across contexts");
}
