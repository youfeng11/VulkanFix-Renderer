#include "instance_lifecycle.h"
#include "state/instance_state.h"
#include "core/extension_dependencies.h"
#include "core/public_proc_state.h"
#include "core/device_group_routes.h"
#include "core/layer_module.h"
#include <algorithm>
#include <new>
#include <cstring>
#include <string>
#include <vector>

namespace vkfix::runtime {
static constexpr VkExtensionProperties layer_instance_extensions[] = {
    {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_SURFACE_SPEC_VERSION},
    {VK_KHR_ANDROID_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_SPEC_VERSION},
    {VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_EXT_DEBUG_UTILS_SPEC_VERSION},
};


uint32_t InstanceLifecycle::native_version() {
    auto& s_version = *context_.loader_version;
    const uint32_t cached = s_version.load(std::memory_order_relaxed);
    if (cached != 0) return cached;

    PFN_vkEnumerateInstanceVersion fn = context_.proc<PFN_vkEnumerateInstanceVersion>(VK_NULL_HANDLE,"vkEnumerateInstanceVersion");
    uint32_t version = VK_API_VERSION_1_0;
    if (fn != nullptr) {
        uint32_t reported = 0;
        if (fn(&reported) == VK_SUCCESS && reported != 0) {
            version = reported;
        }
    }
    s_version.store(version, std::memory_order_relaxed);
    return version;
}

VkResult InstanceLifecycle::create(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance
) {
    PFN_vkCreateInstance real_fn =
        context_.proc<PFN_vkCreateInstance>(VK_NULL_HANDLE,"vkCreateInstance");
    if (!real_fn) {
        LOGE("vkCreateInstance: driver symbol not found!");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    if (!pCreateInfo) {
        return real_fn(pCreateInfo, pAllocator, pInstance);
    }

    const bool capture_available = context_.prepare_capture && context_.prepare_capture(context_.owner);

    // Check natively supported instance extensions
    PFN_vkEnumerateInstanceExtensionProperties real_enum =
        context_.proc<PFN_vkEnumerateInstanceExtensionProperties>(VK_NULL_HANDLE,"vkEnumerateInstanceExtensionProperties");
    std::vector<std::string> nativeExts;
    auto gatherInstanceExtensions = [&](const char *layer) {
        if (!real_enum) return VK_ERROR_INITIALIZATION_FAILED;
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            uint32_t count = 0;
            auto status = real_enum(layer, &count, nullptr);
            if (status != VK_SUCCESS) return status;
            std::vector<VkExtensionProperties> values(count);
            status = count ? real_enum(layer, &count, values.data()) : VK_SUCCESS;
            if (status == VK_INCOMPLETE) continue;
            if (status != VK_SUCCESS) return status;
            for (uint32_t i = 0; i < count; ++i) nativeExts.emplace_back(values[i].extensionName);
            return VK_SUCCESS;
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    VkResult enumerationResult = gatherInstanceExtensions(nullptr);

    // Also include extensions provided by enabled layers (e.g. RenderDoc / validation layers)
    if (pCreateInfo->enabledLayerCount > 0 && pCreateInfo->ppEnabledLayerNames) {
        for (uint32_t l = 0; enumerationResult == VK_SUCCESS && l < pCreateInfo->enabledLayerCount; ++l) {
            const char* layerName = pCreateInfo->ppEnabledLayerNames[l];
            if (layerName) enumerationResult = gatherInstanceExtensions(layerName);
        }
    }
    if (enumerationResult != VK_SUCCESS) {
        if (pInstance) *pInstance = VK_NULL_HANDLE;
        return enumerationResult;
    }

    // Always preserve debug utils and debug report if RenderDoc is active or requested
    if (capture_available) {
        nativeExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        nativeExts.push_back(VK_EXT_DEBUG_REPORT_EXTENSION_NAME);
    }

    VkInstanceCreateInfo modCI = *pCreateInfo;
    std::vector<const char*> enabledExts;
    if (pCreateInfo->enabledExtensionCount > 0 && pCreateInfo->ppEnabledExtensionNames) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
            const char* ext = pCreateInfo->ppEnabledExtensionNames[i];
            bool isNative = false;
            for (const auto& ne : nativeExts) {
                if (ne == ext) { isNative = true; break; }
            }
            if (isNative) {
                enabledExts.push_back(ext);
            } else {
                const bool emulated = std::any_of(std::begin(layer_instance_extensions), std::end(layer_instance_extensions),
                    [&](const VkExtensionProperties& property) { return strcmp(ext, property.extensionName) == 0; });
                if (!emulated) {
                    if (pInstance) *pInstance = VK_NULL_HANDLE;
                    return VK_ERROR_EXTENSION_NOT_PRESENT;
                }
                LOGI("vkCreateInstance: serving instance extension in the layer: %s", ext);
            }
        }
        modCI.enabledExtensionCount = (uint32_t)enabledExts.size();
        modCI.ppEnabledExtensionNames = enabledExts.empty() ? nullptr : enabledExts.data();
    }

    // If we advertised 1.2 to the application but the loader is older, create
    // the instance with the loader's real version; all 1.2 entry points are
    // served by the layer and its emulation modules.
    VkApplicationInfo appInfoCopy{};
    if (modCI.pApplicationInfo != nullptr) {
        const uint32_t realVersion = native_version();
        // Vulkan 1.1+ loaders must accept higher application versions. Keep
        // that target so a newer physical device can still expose its API.
        if (realVersion < VK_API_VERSION_1_1 && modCI.pApplicationInfo->apiVersion > realVersion) {
            appInfoCopy = *modCI.pApplicationInfo;
            appInfoCopy.apiVersion = realVersion;
            modCI.pApplicationInfo = &appInfoCopy;
            LOGI("vkCreateInstance: clamped apiVersion 0x%x -> real loader 0x%x",
                 pCreateInfo->pApplicationInfo->apiVersion, realVersion);
        }
    }

    vkfix::ExtensionEnvironment environment;
    environment.instance_creation = true;
    const uint32_t targetApi = modCI.pApplicationInfo && modCI.pApplicationInfo->apiVersion
                                   ? modCI.pApplicationInfo->apiVersion : VK_API_VERSION_1_0;
    const uint32_t publicApi = pCreateInfo->pApplicationInfo && pCreateInfo->pApplicationInfo->apiVersion
                                   ? pCreateInfo->pApplicationInfo->apiVersion : VK_API_VERSION_1_0;
    environment.instance_api = std::min(targetApi, native_version());
    environment.available.insert(nativeExts.begin(), nativeExts.end());
    // Core 1.1 queries can require instance extensions on the 1.0 loader.
    // They must be enabled now, not first discovered during vkCreateDevice.
    auto promotedInstances = vkfix::promoted_instance_extensions(publicApi, environment);
    enabledExts.insert(enabledExts.end(), promotedInstances.begin(), promotedInstances.end());
    auto dependencyPlan = vkfix::close_extension_dependencies(enabledExts, environment);
    if (dependencyPlan.result != VK_SUCCESS) {
        LOGE("vkCreateInstance: missing native dependency: %s", dependencyPlan.missing.c_str());
        if (pInstance) *pInstance = VK_NULL_HANDLE;
        return dependencyPlan.result;
    }
    modCI.enabledExtensionCount = uint32_t(dependencyPlan.names.size());
    modCI.ppEnabledExtensionNames = dependencyPlan.names.empty() ? nullptr : dependencyPlan.names.data();
    VkResult res = real_fn(&modCI, pAllocator, pInstance);
    if (res == VK_SUCCESS && pInstance && *pInstance != VK_NULL_HANDLE) {
        std::vector<const char *> enabledLayers;
        if (pCreateInfo->enabledLayerCount && pCreateInfo->ppEnabledLayerNames)
            enabledLayers.assign(pCreateInfo->ppEnabledLayerNames,
                                 pCreateInfo->ppEnabledLayerNames + pCreateInfo->enabledLayerCount);
        context_.instances->remember(*pInstance, targetApi, native_version(), dependencyPlan.names, enabledLayers, publicApi, pAllocator);
        const auto recorded = vkfix::remember_public_instance(*pInstance, *pCreateInfo);
        if (recorded != VK_SUCCESS) {
            if (auto destroy = context_.proc<PFN_vkDestroyInstance>(*pInstance,"vkDestroyInstance"))
                destroy(*pInstance, pAllocator);
            context_.instances->forget(*pInstance);
            *pInstance = VK_NULL_HANDLE;
            return recorded;
        }
        if (context_.publish_instance) context_.publish_instance(context_.owner,*pInstance);
        LOGI("Created VkInstance %p", *pInstance);
    }
    return res;
}

void InstanceLifecycle::destroy(
    VkInstance instance,
    const VkAllocationCallbacks* pAllocator
) {
    if (context_.destroy_capture) context_.destroy_capture(context_.owner,instance);
    PFN_vkDestroyInstance real_fn =
        context_.proc<PFN_vkDestroyInstance>(instance,"vkDestroyInstance");
    if (real_fn) {
        real_fn(instance, pAllocator);
    }
    context_.instances->forget(instance);
    vkfix::forget_public_instance(instance);
    if (context_.retire_instance) context_.retire_instance(context_.owner,instance);
}

VkResult InstanceLifecycle::physicals(
    VkInstance instance, uint32_t* pCount, VkPhysicalDevice* pDevices) {
    vkfix::invalidate_public_device_extensions(instance);
    auto native = context_.proc<PFN_vkEnumeratePhysicalDevices>(instance,"vkEnumeratePhysicalDevices");
    if (!native) return VK_ERROR_INITIALIZATION_FAILED;
    auto result = native(instance, pCount, pDevices);
    if (pDevices && pCount && (result == VK_SUCCESS || result == VK_INCOMPLETE))
        context_.instances->remember_physicals(instance, *pCount, pDevices);
    return result;
}

VkResult InstanceLifecycle::extensions(
    const char* pLayer,
    uint32_t* pCount,
    VkExtensionProperties* pProps
) {
    PFN_vkEnumerateInstanceExtensionProperties real_fn =
        context_.proc<PFN_vkEnumerateInstanceExtensionProperties>(VK_NULL_HANDLE,"vkEnumerateInstanceExtensionProperties");

    std::vector<VkExtensionProperties> exts;
    if (real_fn) {
        uint32_t count = 0;
        if (real_fn(pLayer, &count, NULL) == VK_SUCCESS && count > 0) {
            exts.resize(count);
            real_fn(pLayer, &count, exts.data());
        }
    }

    auto add_ext = [&](const char* name, uint32_t spec) {
        for (const auto& e : exts) {
            if (strcmp(e.extensionName, name) == 0) return;
        }
        VkExtensionProperties p{};
        strncpy(p.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE - 1);
        p.specVersion = spec;
        exts.push_back(p);
    };

    for (const auto& extension : layer_instance_extensions)
        add_ext(extension.extensionName, extension.specVersion);

    if (!pProps) {
        if (pCount) *pCount = (uint32_t)exts.size();
        return VK_SUCCESS;
    }
    if (!pCount) return VK_ERROR_INITIALIZATION_FAILED;

    uint32_t toCopy = std::min(*pCount, (uint32_t)exts.size());
    memcpy(pProps, exts.data(), toCopy * sizeof(VkExtensionProperties));
    *pCount = toCopy;
    return (toCopy < exts.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

VkResult InstanceLifecycle::version(
    uint32_t* pApiVersion
) {
    if (!pApiVersion) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkEnumerateInstanceVersion real_fn =
        context_.proc<PFN_vkEnumerateInstanceVersion>(VK_NULL_HANDLE,"vkEnumerateInstanceVersion");
    if (real_fn) {
        VkResult res = real_fn(pApiVersion);
        // The layer claims Vulkan 1.2 support (see claim_vulkan_1_2). The real
        // version is still used internally, e.g. as the SPIR-V downgrade target.
        if (res == VK_SUCCESS && context_.promote_version && *pApiVersion < VK_API_VERSION_1_2) {
            *pApiVersion = VK_API_VERSION_1_2;
        }
        return res;
    }
    *pApiVersion = context_.promote_version ? VK_API_VERSION_1_2 : VK_API_VERSION_1_0;
    return VK_SUCCESS;
}

static VkResult enumerate_groups(IVulkanLayerModule* module,
    VkInstance instance,
    uint32_t* pPhysicalDeviceGroupCount,
    VkPhysicalDeviceGroupProperties* pPhysicalDeviceGroupProperties
) {
    VkResult res = VK_SUCCESS;
    if (module && module->is_enabled()) {
        if (module->on_enumerate_physical_device_groups(
                instance, pPhysicalDeviceGroupCount, pPhysicalDeviceGroupProperties, res)) {
            return res;
        }
    }

    return vkfix::enumerate_layer_device_groups(instance,pPhysicalDeviceGroupCount,pPhysicalDeviceGroupProperties);
}

VkResult InstanceLifecycle::groups(VkInstance instance, uint32_t* count, VkPhysicalDeviceGroupProperties* groups) {
    invalidate_public_device_extensions(instance);
    const auto result = enumerate_groups(context_.device_group_module,instance,count,groups);
    if (groups && count && (result == VK_SUCCESS || result == VK_INCOMPLETE))
        for (uint32_t i = 0; i < *count; ++i)
            context_.instances->remember_physicals(instance,groups[i].physicalDeviceCount,groups[i].physicalDevices);
    return result;
}

VkResult InstanceLifecycle::layers(uint32_t* count, VkLayerProperties* properties) {
    const auto native = context_.proc<PFN_vkEnumerateInstanceLayerProperties>(VK_NULL_HANDLE,"vkEnumerateInstanceLayerProperties");
    return native ? native(count,properties) : VkResult(0);
}

VkResult InstanceLifecycle::device_layers(VkPhysicalDevice physical, uint32_t* count, VkLayerProperties* properties) {
    const auto instance = context_.instances->owner(physical);
    const auto native = context_.proc<PFN_vkEnumerateDeviceLayerProperties>(instance,"vkEnumerateDeviceLayerProperties");
    return native ? native(physical,count,properties) : VkResult(0);
}
VkResult InstanceLifecycle::device_extensions(VkInstance instance, std::vector<std::string>& extensions) {
    try {
        auto enumerate = context_.proc<PFN_vkEnumeratePhysicalDevices>(instance,"vkEnumeratePhysicalDevices");
        if (!enumerate) return VK_ERROR_INITIALIZATION_FAILED;
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            uint32_t count = 0;
            auto status = enumerate(instance, &count, nullptr);
            if (status != VK_SUCCESS) return status;
            std::vector<VkPhysicalDevice> physical(count);
            status = count ? enumerate(instance, &count, physical.data()) : VK_SUCCESS;
            if (status == VK_INCOMPLETE) continue;
            if (status != VK_SUCCESS) return status;
            context_.instances->remember_physicals(instance, count, physical.data());
            for (uint32_t i = 0; i < count; ++i) {
                for (unsigned retry = 0; retry < 8; ++retry) {
                    uint32_t size = 0;
                    status = context_.public_device_extensions(physical[i], nullptr, &size, nullptr);
                    if (status != VK_SUCCESS) return status;
                    std::vector<VkExtensionProperties> values(size);
                    status = size ? context_.public_device_extensions(physical[i], nullptr, &size, values.data()) : VK_SUCCESS;
                    if (status == VK_INCOMPLETE) continue;
                    if (status != VK_SUCCESS) return status;
                    for (uint32_t j = 0; j < size; ++j)
                        extensions.emplace_back(values[j].extensionName);
                    break;
                }
                if (status == VK_INCOMPLETE) return status;
            }
            return VK_SUCCESS;
        }
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    return VK_INCOMPLETE;
}

}
