#include "vertex_attribute_divisor.h"
#include "driver_loader.h"
#include "layer_manager.h"
#include "core/native_instance_state.h"
#include "vk_pnext.h"
#include "vk_debug_utils.h"
#include <string.h>
#include <stdlib.h>
#include <algorithm>

REGISTER_LAYER_MODULE(VertexAttributeDivisorModule);

namespace {
// Unique across module instances as well as mutations, so a TLS entry cannot
// match a newly constructed module that happens to reuse an old address.
std::atomic<uint64_t> next_divisor_generation{1};
}

VertexAttributeDivisorModule::VertexAttributeDivisorModule() {
    m_pipeline_generation.store(next_divisor_generation.fetch_add(1));
    LOGI("Initialized Vulkan Vertex Attribute Divisor emulation module (with full instance rate divisor support)");
}

VertexAttributeDivisorModule::~VertexAttributeDivisorModule() {
    for (auto& entry : m_cmd_states) entry.second->valid.store(false, std::memory_order_release);
}

VertexAttributeDivisorModule::PhysDeviceInfo VertexAttributeDivisorModule::probe_phys_device(VkPhysicalDevice physDev) {
    PhysDeviceInfo info{};
    auto owner = vkfix::native_instance_for_physical(physDev);
    if (!owner) owner = get_last_instance();
    {
        std::shared_lock<std::shared_mutex> lock(m_rw_mutex);
        auto it = m_phys_devices.find((uint64_t)(uintptr_t)physDev);
        if (it != m_phys_devices.end()) {
            if (it->second.probed) {
                return it->second;
            }
            info = it->second;
        }
    }

    // 1. Probe native device extensions if not already known
    if (!info.probed) {
        PFN_vkEnumerateDeviceExtensionProperties real_ext_fn =
            (PFN_vkEnumerateDeviceExtensionProperties) get_real_proc(owner, VK_NULL_HANDLE, "vkEnumerateDeviceExtensionProperties");
        if (real_ext_fn) {
            uint32_t count = 0;
            if (real_ext_fn(physDev, NULL, &count, NULL) == VK_SUCCESS && count > 0) {
                std::vector<VkExtensionProperties> exts(count);
                if (real_ext_fn(physDev, NULL, &count, exts.data()) == VK_SUCCESS) {
                    for (const auto& e : exts) {
                        if (strcmp(e.extensionName, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) == 0) {
                            info.native_has_ext = true;
                        }
                        if (strcmp(e.extensionName, VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) == 0) {
                            info.native_has_khr = true;
                        }
                    }
                }
            }
        }
    }

    // 2. Probe native feature support (vertexAttributeInstanceRateDivisor and zeroDivisor)
    EmulationMode mode = parse_emulation_mode("VULKAN_FIX_EMULATE_DIVISOR", "FORCE_EMULATE_DIVISOR");
    bool forced = (mode == EmulationMode::ForceEmulate);
    bool skip = (mode == EmulationMode::Skip);

    if (skip) {
        info.native_has_rate_divisor = true;
        info.native_has_zero_divisor = true;
    } else if (!forced && (info.native_has_ext || info.native_has_khr)) {
        PFN_vkGetPhysicalDeviceFeatures2 real_gpf2 = (PFN_vkGetPhysicalDeviceFeatures2)
            get_real_proc(owner, VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures2");
        if (!real_gpf2) {
            real_gpf2 = (PFN_vkGetPhysicalDeviceFeatures2)
                get_real_proc(owner, VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures2KHR");
        }

        if (real_gpf2) {
            VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT divisorFeatures{};
            divisorFeatures.sType = info.native_has_khr
                ? VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR
                : VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
            divisorFeatures.pNext = nullptr;

            VkPhysicalDeviceFeatures2 features2{};
            features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features2.pNext = &divisorFeatures;

            real_gpf2(physDev, &features2);

            info.native_has_rate_divisor = (divisorFeatures.vertexAttributeInstanceRateDivisor == VK_TRUE);
            info.native_has_zero_divisor = (divisorFeatures.vertexAttributeInstanceRateZeroDivisor == VK_TRUE);
        }
    }

    info.probed = true;
    {
        std::unique_lock<std::shared_mutex> lock(m_rw_mutex);
        m_phys_devices[(uint64_t)(uintptr_t)physDev] = info;
    }

    LOGI("Physical device %p: native EXT=%d, native KHR=%d, native rateDivisor=%d, native zeroDivisor=%d",
         physDev, info.native_has_ext, info.native_has_khr, info.native_has_rate_divisor, info.native_has_zero_divisor);

    return info;
}

bool VertexAttributeDivisorModule::is_device_native(VkDevice device) {
    if (device == VK_NULL_HANDLE) return false;
    bool cached_native;
    if (m_native_cache.lookup(device, cached_native)) return cached_native;
    std::shared_lock<std::shared_mutex> lock(m_rw_mutex);
    auto it = m_device_needs_emulation.find((uint64_t)(uintptr_t)device);
    if (it != m_device_needs_emulation.end()) {
        bool native = !it->second;
        m_native_cache.remember(device, native);
        return native;
    }
    return false;
}

VkDevice VertexAttributeDivisorModule::get_device_for_cmd(VkCommandBuffer cmd) {
    VkDevice dev = LayerManager::get().get_device_for_cmd(cmd);
    if (dev != VK_NULL_HANDLE) return dev;
    std::lock_guard<std::mutex> lock(m_cmd_mutex);
    auto it = m_cmd_devices.find((uint64_t)(uintptr_t)cmd);
    if (it != m_cmd_devices.end()) {
        return it->second;
    }
    return m_last_device.load();
}

VertexAttributeDivisorModule::CmdBufferState* VertexAttributeDivisorModule::get_or_create_cmd_state(VkCommandBuffer cmd) {
    thread_local const VertexAttributeDivisorModule* s_cached_owner = nullptr;
    thread_local VkCommandBuffer s_cached_cmd = VK_NULL_HANDLE;
    thread_local std::shared_ptr<CmdBufferState> s_cached_state;
    if (__builtin_expect(s_cached_owner == this && cmd == s_cached_cmd && s_cached_state &&
                         s_cached_state->valid.load(std::memory_order_acquire), 1)) {
        return s_cached_state.get();
    }

    std::lock_guard<std::mutex> lock(m_cmd_mutex);
    auto& state = m_cmd_states[(uint64_t)(uintptr_t)cmd];
    if (!state) {
        state = std::make_shared<CmdBufferState>();
        auto owner = m_cmd_devices.find((uint64_t)(uintptr_t)cmd);
        if (owner != m_cmd_devices.end()) state->device = owner->second;
    }
    s_cached_owner = this;
    s_cached_cmd = cmd;
    s_cached_state = state;
    return state.get();
}

void VertexAttributeDivisorModule::on_enumerate_device_extensions(
    VkPhysicalDevice physicalDevice,
    std::vector<VkExtensionProperties>& extensions
) {
    bool has_ext = vku::has_extension(extensions, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
    bool has_khr = vku::has_extension(extensions, VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);

    // Save native driver extension presence
    {
        std::unique_lock<std::shared_mutex> lock(m_rw_mutex);
        auto& info = m_phys_devices[(uint64_t)(uintptr_t)physicalDevice];
        info.native_has_ext = has_ext;
        info.native_has_khr = has_khr;
    }

    // ALWAYS inject VK_EXT_vertex_attribute_divisor if not natively present
    if (!has_ext) {
        VkExtensionProperties extProps{};
        memset(&extProps, 0, sizeof(extProps));
        strncpy(extProps.extensionName, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_MAX_EXTENSION_NAME_SIZE - 1);
        extProps.specVersion = VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_SPEC_VERSION;
        extensions.push_back(extProps);
        LOGI("Injected extension: %s (v%u)", VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_SPEC_VERSION);
    }

    // ALWAYS inject VK_KHR_vertex_attribute_divisor if not natively present
    if (!has_khr) {
        VkExtensionProperties khrProps{};
        memset(&khrProps, 0, sizeof(khrProps));
        strncpy(khrProps.extensionName, VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_MAX_EXTENSION_NAME_SIZE - 1);
        khrProps.specVersion = VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_SPEC_VERSION;
        extensions.push_back(khrProps);
        LOGI("Injected extension: %s (v%u)", VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_SPEC_VERSION);
    }
}

void VertexAttributeDivisorModule::on_pre_get_features2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures,
    void*& pUserData
) {
    pUserData = nullptr;
    if (!pFeatures) return;

    PhysDeviceInfo info = probe_phys_device(physicalDevice);

    // If native driver does not support either extension natively, unlink divisor feature structs
    // so the driver does not fail on unrecognized sType
    if (!info.native_has_ext && !info.native_has_khr) {
        void* unlinked = vku::unlink_pnext(pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT);
        if (!unlinked) {
            unlinked = vku::unlink_pnext(pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR);
        }
        pUserData = unlinked;
    }
}

void VertexAttributeDivisorModule::on_post_get_features2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures,
    void* pUserData
) {
    if (!pFeatures) return;

    if (pUserData) {
        auto* feat = vku::relink_pnext<VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT>(
            pFeatures->pNext, pUserData);
        feat->vertexAttributeInstanceRateDivisor = VK_TRUE;
        feat->vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
        LOG_OPT_DEBUG("Supplied vertexAttributeInstanceRateDivisor = VK_TRUE, vertexAttributeInstanceRateZeroDivisor = VK_TRUE");
    } else {
        auto* featExt = vku::find_pnext_mut<VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT>(
            pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT);
        if (featExt) {
            featExt->vertexAttributeInstanceRateDivisor = VK_TRUE;
            featExt->vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
            LOG_OPT_DEBUG("Ensured vertexAttributeInstanceRateDivisor = VK_TRUE in EXT features");
        }
        auto* featKhr = vku::find_pnext_mut<VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR>(
            pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR);
        if (featKhr) {
            featKhr->vertexAttributeInstanceRateDivisor = VK_TRUE;
            featKhr->vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
            LOG_OPT_DEBUG("Ensured vertexAttributeInstanceRateDivisor = VK_TRUE in KHR features");
        }
    }

    auto* v14 = vku::find_pnext_mut<VkPhysicalDeviceVulkan14Features>(
        pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES);
    if (v14) {
        v14->vertexAttributeInstanceRateDivisor = VK_TRUE;
        v14->vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
        LOG_OPT_DEBUG("Supplied vertexAttributeInstanceRateDivisor = VK_TRUE in VkPhysicalDeviceVulkan14Features");
    }
}

void VertexAttributeDivisorModule::on_pre_get_properties2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2* pProperties,
    void*& pUserData
) {
    pUserData = nullptr;
    if (!pProperties) return;

    PhysDeviceInfo info = probe_phys_device(physicalDevice);

    if (!info.native_has_ext && !info.native_has_khr) {
        void* unlinked = vku::unlink_pnext(pProperties->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT);
        if (!unlinked) {
            unlinked = vku::unlink_pnext(pProperties->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR);
        }
        pUserData = unlinked;
    }
}

void VertexAttributeDivisorModule::on_post_get_properties2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2* pProperties,
    void* pUserData
) {
    if (!pProperties) return;

    if (pUserData) {
        auto* props = vku::relink_pnext<VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT>(
            pProperties->pNext, pUserData);
        props->maxVertexAttribDivisor = UINT32_MAX;
        LOG_OPT_DEBUG("Supplied maxVertexAttribDivisor = UINT32_MAX");
    }
    // EXT and KHR properties have distinct sTypes and may coexist. Relinking
    // one removed node must not skip the other node left in the query chain.
    {
        auto* extProps = vku::find_pnext_mut<VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT>(
            pProperties->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT);
        if (extProps && extProps->maxVertexAttribDivisor == 0) {
            extProps->maxVertexAttribDivisor = UINT32_MAX;
        }
        auto* khrProps = vku::find_pnext_mut<VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR>(
            pProperties->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR);
        if (khrProps && khrProps->maxVertexAttribDivisor == 0) {
            khrProps->maxVertexAttribDivisor = UINT32_MAX;
        }
    }

    auto* v14Props = vku::find_pnext_mut<VkPhysicalDeviceVulkan14Properties>(
        pProperties->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES);
    if (v14Props && v14Props->maxVertexAttribDivisor == 0) {
        v14Props->maxVertexAttribDivisor = UINT32_MAX;
        LOG_OPT_DEBUG("Supplied maxVertexAttribDivisor = UINT32_MAX in VkPhysicalDeviceVulkan14Properties");
    }
}

void VertexAttributeDivisorModule::on_pre_create_device(
    VkPhysicalDevice physicalDevice,
    VkDeviceCreateInfo* pCreateInfo,
    VkPhysicalDeviceFeatures* pEnabledFeatures,
    std::vector<const char*>& enabledExtensions,
    void*& pUserData
) {
    pUserData = nullptr;
    if (!pCreateInfo) return;

    PhysDeviceInfo info = probe_phys_device(physicalDevice);

    // 1. Only strip extensions if native driver does not support them!
    if (!info.native_has_ext) {
        if (vku::strip_extension(enabledExtensions, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME)) {
            LOGI("vkCreateDevice: stripped %s (native driver lacks support)", VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
        }
    }
    if (!info.native_has_khr) {
        if (vku::strip_extension(enabledExtensions, VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME)) {
            LOGI("vkCreateDevice: stripped %s (native driver lacks support)", VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
        }
    }

    // 2. Features handling:
    if (!info.native_has_ext && !info.native_has_khr) {
        void* unlinked = vku::unlink_pnext(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT);
        if (!unlinked) {
            unlinked = vku::unlink_pnext(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR);
        }
        pUserData = unlinked;
        if (pUserData) {
            LOGI("vkCreateDevice: safely unlinked divisor features struct from pNext");
        }
    } else {
        // Driver supports extension, but may not support divisor > 1 or zero divisor natively
        if (!info.native_has_rate_divisor) {
            auto* extFeat = vku::find_pnext_mut<VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT>(
                pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT);
            if (extFeat) {
                extFeat->vertexAttributeInstanceRateDivisor = VK_FALSE;
                if (!info.native_has_zero_divisor) {
                    extFeat->vertexAttributeInstanceRateZeroDivisor = VK_FALSE;
                }
                LOGI("vkCreateDevice: disabled unsupported rateDivisor in EXT features for native driver");
            }
            auto* khrFeat = vku::find_pnext_mut<VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR>(
                pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR);
            if (khrFeat) {
                khrFeat->vertexAttributeInstanceRateDivisor = VK_FALSE;
                if (!info.native_has_zero_divisor) {
                    khrFeat->vertexAttributeInstanceRateZeroDivisor = VK_FALSE;
                }
                LOGI("vkCreateDevice: disabled unsupported rateDivisor in KHR features for native driver");
            }
        }
    }

    // 3. Disable divisor features in Vulkan 1.4 features if chained and driver lacks hardware support
    if (!info.native_has_rate_divisor) {
        auto* v14 = vku::find_pnext_mut<VkPhysicalDeviceVulkan14Features>(
            pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES);
        if (v14) {
            v14->vertexAttributeInstanceRateDivisor = VK_FALSE;
            if (!info.native_has_zero_divisor) {
                v14->vertexAttributeInstanceRateZeroDivisor = VK_FALSE;
            }
            LOGI("vkCreateDevice: disabled vertexAttributeInstanceRateDivisor in VkPhysicalDeviceVulkan14Features");
        }
    }
}

void VertexAttributeDivisorModule::on_post_create_device(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    VkResult result,
    void* pUserData
) {
    if (result == VK_SUCCESS && device != VK_NULL_HANDLE) {
        PhysDeviceInfo info = probe_phys_device(physicalDevice);

        // A device needs emulation if native driver lacks rate divisor (> 1) or zero divisor (== 0),
        // or lacks the extension entirely
        bool needs_emu = (!info.native_has_rate_divisor || !info.native_has_zero_divisor ||
                          (!info.native_has_ext && !info.native_has_khr));

        {
            std::unique_lock<std::shared_mutex> lock(m_rw_mutex);
            m_device_needs_emulation[(uint64_t)(uintptr_t)device] = needs_emu;
            m_last_device = device;
            m_native_cache.remember(device, !needs_emu);
        }

        LOGI("Device %p created: divisor emulation %s", device,
             needs_emu ? "ENABLED (sub-draw batching & stride rewrite)" : "DISABLED (driver native)");
    }
}

void VertexAttributeDivisorModule::on_destroy_device(VkDevice device) {
    {
        std::unique_lock<std::shared_mutex> rw_lock(m_rw_mutex);
        m_device_needs_emulation.erase((uint64_t)(uintptr_t)device);
        for (auto it = m_pipeline_divisors.begin(); it != m_pipeline_divisors.end(); ) {
            if (it->first.device == device) it = m_pipeline_divisors.erase(it);
            else ++it;
        }
        for (auto it = m_pending_divisors.begin(); it != m_pending_divisors.end(); ) {
            if (it->second.device == device) it = m_pending_divisors.erase(it);
            else ++it;
        }
        m_pipeline_generation.store(next_divisor_generation.fetch_add(1), std::memory_order_release);
        m_native_cache.invalidate();
    }
    {
        std::lock_guard<std::mutex> cmd_lock(m_cmd_mutex);
        for (auto it = m_cmd_devices.begin(); it != m_cmd_devices.end(); ) {
            if (it->second == device) {
                auto state = m_cmd_states.find(it->first);
                if (state != m_cmd_states.end()) {
                    state->second->valid.store(false, std::memory_order_release);
                    state->second->active_divisor_info.reset();
                }
                m_cmd_states.erase(it->first);
                it = m_cmd_devices.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (m_last_device.load() == device) {
        m_last_device = VK_NULL_HANDLE;
    }
}

bool VertexAttributeDivisorModule::needs_pipeline_interception(
    VkDevice device,
    uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo* pCreateInfos
) {
    if (is_device_native(device) || !pCreateInfos || createInfoCount == 0) return false;

    for (uint32_t i = 0; i < createInfoCount; i++) {
        const VkPipelineVertexInputStateCreateInfo* vi = pCreateInfos[i].pVertexInputState;
        if (vi != NULL && vi->pNext != NULL) {
            if (vku::has_pnext(vi->pNext, VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) ||
                vku::has_pnext(vi->pNext, VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR)) {
                return true;
            }
        }
    }

    return false;
}

void VertexAttributeDivisorModule::on_modify_pipeline_create_info(
    VkDevice device,
    uint32_t index,
    VkGraphicsPipelineCreateInfo& createInfo,
    VkPipelineVertexInputStateCreateInfo& viState,
    std::vector<void*>& allocationsToFree
) {
    if (is_device_native(device) || viState.pNext == NULL) return;

    const auto* divState = vku::find_pnext<VkPipelineVertexInputDivisorStateCreateInfoEXT>(
        viState.pNext, VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT);
    if (!divState) {
        divState = vku::find_pnext<VkPipelineVertexInputDivisorStateCreateInfoEXT>(
            viState.pNext, VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR);
    }

    if (!divState || divState->vertexBindingDivisorCount == 0 || !divState->pVertexBindingDivisors) return;

    PipelineDivisorInfo info;
    info.device = device;

    // Collect divisor descriptions
    for (uint32_t d = 0; d < divState->vertexBindingDivisorCount; d++) {
        uint32_t b = divState->pVertexBindingDivisors[d].binding;
        uint32_t div = divState->pVertexBindingDivisors[d].divisor;

        uint32_t orig_stride = 0;
        if (viState.vertexBindingDescriptionCount > 0 && viState.pVertexBindingDescriptions != NULL) {
            for (uint32_t vb = 0; vb < viState.vertexBindingDescriptionCount; vb++) {
                if (viState.pVertexBindingDescriptions[vb].binding == b) {
                    orig_stride = viState.pVertexBindingDescriptions[vb].stride;
                    break;
                }
            }
        }

        BindingDivisorInfo bInfo;
        bInfo.binding = b;
        bInfo.divisor = div;
        bInfo.original_stride = orig_stride;
        info.divisors.push_back(bInfo);

        if (div > 1) {
            info.has_divisor_greater_than_one = true;
            LOG_OPT_DEBUG("Pipeline %u: binding %u configured with divisor %u (stride %u)", index, b, div, orig_stride);
        }
    }

    // Set stride = 0 for all bindings with divisor == 0 or divisor > 1
    // (stride = 0 ensures the GPU fixed-function vertex fetcher reads from the exact offset we bind per sub-draw)
    if (viState.vertexBindingDescriptionCount > 0 && viState.pVertexBindingDescriptions != NULL) {
        VkVertexInputBindingDescription* modBindings = (VkVertexInputBindingDescription*)
            malloc(sizeof(VkVertexInputBindingDescription) * viState.vertexBindingDescriptionCount);
        if (modBindings) {
            memcpy(modBindings, viState.pVertexBindingDescriptions, sizeof(VkVertexInputBindingDescription) * viState.vertexBindingDescriptionCount);
            for (const auto& b : info.divisors) {
                if (b.divisor == 0 || b.divisor > 1) {
                    for (uint32_t vb = 0; vb < viState.vertexBindingDescriptionCount; vb++) {
                        if (modBindings[vb].binding == b.binding) {
                            modBindings[vb].stride = 0;
                            LOG_OPT_DEBUG("Pipeline %u: binding %u set stride=0 for emulation (original stride %u, divisor %u)",
                                index, b.binding, b.original_stride, b.divisor);
                            break;
                        }
                    }
                }
            }
            viState.pVertexBindingDescriptions = modBindings;
            allocationsToFree.push_back(modBindings);
        }
    }

    // Unlink divisor state struct from pNext so native driver does not receive it
    vku::remove_pnext(viState.pNext, VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT);
    vku::remove_pnext(viState.pNext, VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR);

    createInfo.pVertexInputState = &viState;

    // Save pending info
    std::unique_lock<std::shared_mutex> lock(m_rw_mutex);
    m_pending_divisors[&createInfo] = std::move(info);
}

void VertexAttributeDivisorModule::on_post_create_graphics_pipelines(
    VkDevice device,
    uint32_t count,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkPipeline* pPipelines,
    VkPipelineCache
) {
    if (!pCreateInfos || count == 0) return;

    std::unique_lock<std::shared_mutex> lock(m_rw_mutex);
    bool changed = false;
    for (uint32_t i = 0; i < count; i++) {
        auto pending = m_pending_divisors.find(&pCreateInfos[i]);
        if (pending == m_pending_divisors.end()) continue;
        if (pPipelines && pPipelines[i] != VK_NULL_HANDLE) {
            auto info = std::make_shared<PipelineDivisorInfo>(std::move(pending->second));
            m_pipeline_divisors[vkfix::DeviceObjectKey::make(device, pPipelines[i])] = info;
            changed = true;
            if (info->has_divisor_greater_than_one) {
                m_has_divisor_pipelines.store(true, std::memory_order_release);
                LOGI("Pipeline %p registered with vertexAttributeInstanceRateDivisor emulation", (void*)pPipelines[i]);
            }
        }
        m_pending_divisors.erase(pending);
    }
    if (changed)
        m_pipeline_generation.store(next_divisor_generation.fetch_add(1), std::memory_order_release);
}

void VertexAttributeDivisorModule::on_destroy_pipeline(
    VkDevice device,
    VkPipeline pipeline
) {
    if (pipeline == VK_NULL_HANDLE) return;

    std::unique_lock<std::shared_mutex> lock(m_rw_mutex);
    if (m_pipeline_divisors.erase(vkfix::DeviceObjectKey::make(device, pipeline)))
        m_pipeline_generation.store(next_divisor_generation.fetch_add(1), std::memory_order_release);
}

void VertexAttributeDivisorModule::on_post_allocate_command_buffers(
    VkDevice device,
    const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkResult result,
    VkCommandBuffer* pCommandBuffers
) {
    if (result == VK_SUCCESS && pAllocateInfo && pCommandBuffers) {
        std::lock_guard<std::mutex> lock(m_cmd_mutex);
        for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; i++) {
            m_cmd_devices[(uint64_t)(uintptr_t)pCommandBuffers[i]] = device;
        }
    }
}

void VertexAttributeDivisorModule::on_free_command_buffers(
    VkDevice device,
    uint32_t count,
    const VkCommandBuffer* pCommandBuffers
) {
    if (!pCommandBuffers) return;

    std::lock_guard<std::mutex> lock(m_cmd_mutex);
    for (uint32_t i = 0; i < count; i++) {
        auto state = m_cmd_states.find((uint64_t)(uintptr_t)pCommandBuffers[i]);
        if (state != m_cmd_states.end()) {
            state->second->valid.store(false, std::memory_order_release);
            state->second->active_divisor_info.reset();
        }
        m_cmd_devices.erase((uint64_t)(uintptr_t)pCommandBuffers[i]);
        m_cmd_states.erase((uint64_t)(uintptr_t)pCommandBuffers[i]);
    }
}

void VertexAttributeDivisorModule::on_reset_command_buffer(
    VkCommandBuffer commandBuffer,
    VkCommandBufferResetFlags flags
) {
    std::lock_guard<std::mutex> lock(m_cmd_mutex);
    auto it = m_cmd_states.find((uint64_t)(uintptr_t)commandBuffer);
    if (it != m_cmd_states.end()) {
        it->second->current_pipeline = VK_NULL_HANDLE;
        it->second->active_divisor_info = nullptr;
    }
}

void VertexAttributeDivisorModule::on_cmd_bind_pipeline(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline
) {
    if (!m_has_divisor_pipelines.load(std::memory_order_relaxed)) return;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) return;

    CmdBufferState* state = get_or_create_cmd_state(commandBuffer);
    if (!state) return;

    state->current_pipeline = pipeline;

    thread_local VkPipeline s_last_pipeline = VK_NULL_HANDLE;
    thread_local VkDevice s_last_device = VK_NULL_HANDLE;
    thread_local uint64_t s_last_generation = 0;
    thread_local std::shared_ptr<PipelineDivisorInfo> s_last_divisor_info = nullptr;
    const auto generation = m_pipeline_generation.load(std::memory_order_acquire);
    if (__builtin_expect(pipeline == s_last_pipeline && state->device == s_last_device &&
                         generation == s_last_generation, 1)) {
        state->active_divisor_info = s_last_divisor_info;
        return;
    }

    std::shared_lock<std::shared_mutex> lock(m_rw_mutex);
    auto it = m_pipeline_divisors.find(vkfix::DeviceObjectKey::make(state->device, pipeline));
    if (it != m_pipeline_divisors.end()) {
        state->active_divisor_info = it->second;
    } else {
        state->active_divisor_info = nullptr;
    }
    s_last_pipeline = pipeline;
    s_last_device = state->device;
    s_last_generation = m_pipeline_generation.load(std::memory_order_relaxed);
    s_last_divisor_info = state->active_divisor_info;
}

void VertexAttributeDivisorModule::on_cmd_bind_vertex_buffers(
    VkCommandBuffer commandBuffer,
    uint32_t firstBinding,
    uint32_t bindingCount,
    const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets
) {
    if (!m_has_divisor_pipelines.load(std::memory_order_relaxed)) return;
    if (!pBuffers || !pOffsets || bindingCount == 0) return;

    CmdBufferState* state = get_or_create_cmd_state(commandBuffer);
    if (!state) return;

    for (uint32_t i = 0; i < bindingCount; i++) {
        uint32_t b = firstBinding + i;
        if (b < CmdBufferState::MAX_VERTEX_BINDINGS) {
            state->bound_buffers[b] = pBuffers[i];
            state->bound_offsets[b] = pOffsets[i];
        }
    }
}

void VertexAttributeDivisorModule::on_cmd_bind_vertex_buffers2(
    VkCommandBuffer commandBuffer,
    uint32_t firstBinding,
    uint32_t bindingCount,
    const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets,
    VkDeviceSize* pStrides
) {
    on_cmd_bind_vertex_buffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
    if (!pStrides || bindingCount == 0) return;

    CmdBufferState* state = get_or_create_cmd_state(commandBuffer);
    if (!state || !state->active_divisor_info ||
        !state->active_divisor_info->has_divisor_greater_than_one) {
        return;
    }
    for (const BindingDivisorInfo& binding : state->active_divisor_info->divisors) {
        if (binding.divisor <= 1) continue;
        if (binding.binding < firstBinding || binding.binding >= firstBinding + bindingCount) continue;
        pStrides[binding.binding - firstBinding] = 0;
        LOG_OPT_DEBUG("VertexAttributeDivisor: zeroed dynamic stride for divisor binding %u", binding.binding);
    }
}

bool VertexAttributeDivisorModule::has_active_divisor_pipeline(VkCommandBuffer commandBuffer) {
    if (!m_has_divisor_pipelines.load(std::memory_order_relaxed)) return false;
    CmdBufferState* state = get_or_create_cmd_state(commandBuffer);
    return state && state->active_divisor_info && state->active_divisor_info->has_divisor_greater_than_one;
}
bool VertexAttributeDivisorModule::on_cmd_draw(
    VkCommandBuffer commandBuffer,
    uint32_t vertexCount,
    uint32_t instanceCount,
    uint32_t firstVertex,
    uint32_t firstInstance
) {
    if (!m_has_divisor_pipelines.load(std::memory_order_relaxed) || instanceCount == 0) return false;

    CmdBufferState* state = get_or_create_cmd_state(commandBuffer);
    if (!state || !state->active_divisor_info || !state->active_divisor_info->has_divisor_greater_than_one) {
        return false;
    }

    const auto& div_info = *state->active_divisor_info;
    VkDevice device = get_device_for_cmd(commandBuffer);
    const auto& dt = LayerManager::get().get_dispatch_table(device);
    PFN_vkCmdBindVertexBuffers real_bind_vb = dt.CmdBindVertexBuffers;
    PFN_vkCmdDraw real_draw = dt.CmdDraw;
    if (!real_bind_vb || !real_draw) return false;

    uint32_t inst = firstInstance;
    uint32_t remaining = instanceCount;

    vku::cmd_begin_label(commandBuffer, "[VulkanFix] Divisor Emulation Draw");

    while (remaining > 0) {
        // Calculate max instances in this chunk such that all divisor element indices remain constant
        uint32_t chunk_size = remaining;
        for (const auto& b : div_info.divisors) {
            if (b.divisor > 1) {
                uint32_t elem = inst / b.divisor;
                uint32_t next_boundary = (elem + 1) * b.divisor;
                uint32_t can_draw = next_boundary - inst;
                if (can_draw < chunk_size) {
                    chunk_size = can_draw;
                }
            }
        }

        // For each divisor binding, temporarily rebind with the element offset
        for (const auto& b : div_info.divisors) {
            if (b.divisor > 1 && b.binding < CmdBufferState::MAX_VERTEX_BINDINGS && state->bound_buffers[b.binding] != VK_NULL_HANDLE) {
                uint32_t elem = inst / b.divisor;
                VkDeviceSize orig_offset = state->bound_offsets[b.binding];
                VkDeviceSize new_offset = orig_offset + (VkDeviceSize)elem * b.original_stride;
                VkBuffer buf = state->bound_buffers[b.binding];
                real_bind_vb(commandBuffer, b.binding, 1, &buf, &new_offset);
            }
        }

        real_draw(commandBuffer, vertexCount, chunk_size, firstVertex, inst);

        inst += chunk_size;
        remaining -= chunk_size;
    }

    // Restore original offsets on the command buffer
    for (const auto& b : div_info.divisors) {
        if (b.divisor > 1 && b.binding < CmdBufferState::MAX_VERTEX_BINDINGS && state->bound_buffers[b.binding] != VK_NULL_HANDLE) {
            VkDeviceSize orig_offset = state->bound_offsets[b.binding];
            VkBuffer buf = state->bound_buffers[b.binding];
            real_bind_vb(commandBuffer, b.binding, 1, &buf, &orig_offset);
        }
    }

    vku::cmd_end_label(commandBuffer);
    return true;
}

bool VertexAttributeDivisorModule::on_cmd_draw_indexed(
    VkCommandBuffer commandBuffer,
    uint32_t indexCount,
    uint32_t instanceCount,
    uint32_t firstIndex,
    int32_t vertexOffset,
    uint32_t firstInstance
) {
    if (!m_has_divisor_pipelines.load(std::memory_order_relaxed) || instanceCount == 0) return false;

    CmdBufferState* state = get_or_create_cmd_state(commandBuffer);
    if (!state || !state->active_divisor_info || !state->active_divisor_info->has_divisor_greater_than_one) {
        return false;
    }

    const auto& div_info = *state->active_divisor_info;
    VkDevice device = get_device_for_cmd(commandBuffer);
    const auto& dt = LayerManager::get().get_dispatch_table(device);
    PFN_vkCmdBindVertexBuffers real_bind_vb = dt.CmdBindVertexBuffers;
    PFN_vkCmdDrawIndexed real_draw_indexed = dt.CmdDrawIndexed;
    if (!real_bind_vb || !real_draw_indexed) return false;

    uint32_t inst = firstInstance;
    uint32_t remaining = instanceCount;

    vku::cmd_begin_label(commandBuffer, "[VulkanFix] Divisor Emulation DrawIndexed");

    while (remaining > 0) {
        uint32_t chunk_size = remaining;
        for (const auto& b : div_info.divisors) {
            if (b.divisor > 1) {
                uint32_t elem = inst / b.divisor;
                uint32_t next_boundary = (elem + 1) * b.divisor;
                uint32_t can_draw = next_boundary - inst;
                if (can_draw < chunk_size) {
                    chunk_size = can_draw;
                }
            }
        }

        for (const auto& b : div_info.divisors) {
            if (b.divisor > 1 && b.binding < CmdBufferState::MAX_VERTEX_BINDINGS && state->bound_buffers[b.binding] != VK_NULL_HANDLE) {
                uint32_t elem = inst / b.divisor;
                VkDeviceSize orig_offset = state->bound_offsets[b.binding];
                VkDeviceSize new_offset = orig_offset + (VkDeviceSize)elem * b.original_stride;
                VkBuffer buf = state->bound_buffers[b.binding];
                real_bind_vb(commandBuffer, b.binding, 1, &buf, &new_offset);
            }
        }

        real_draw_indexed(commandBuffer, indexCount, chunk_size, firstIndex, vertexOffset, inst);

        inst += chunk_size;
        remaining -= chunk_size;
    }

    // Restore original offsets on the command buffer
    for (const auto& b : div_info.divisors) {
        if (b.divisor > 1 && b.binding < CmdBufferState::MAX_VERTEX_BINDINGS && state->bound_buffers[b.binding] != VK_NULL_HANDLE) {
            VkDeviceSize orig_offset = state->bound_offsets[b.binding];
            VkBuffer buf = state->bound_buffers[b.binding];
            real_bind_vb(commandBuffer, b.binding, 1, &buf, &orig_offset);
        }
    }

    vku::cmd_end_label(commandBuffer);
    return true;
}


