#include "vertex_pipeline_stores_and_atomics.h"
#include "core/vertex_store_emulator.h"
#include "driver_loader.h"
#include "layer_manager.h"
#include "vk_pnext.h"
#include <algorithm>
#include <cstdlib>
#include <memory>

// Automatic compute/replay fallback. Unsupported pipeline and command forms fail
// explicitly rather than executing vertex stores on an unsupported driver.
static EmulationMode compute_emulation_mode() {
    const auto feature =
        parse_emulation_mode("VULKAN_FIX_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS_FEATURE",
                             "FORCE_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS_FEATURE");
    if (feature != EmulationMode::Auto)
        return feature;
    return parse_emulation_mode("VULKAN_FIX_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS",
                                "FORCE_EMULATE_VERTEX_PIPELINE_STORES_AND_ATOMICS");
}

REGISTER_LAYER_MODULE(VertexPipelineStoresAndAtomicsModule);

namespace {
struct DevicePreparation {
    bool capture_tess_eval = false, capture_point_size = false;
    bool segment_occlusion = false;
    VkDeviceSize feedback_capture_limit = 0;
    uint32_t feedback_record_limit = 0;
    bool float16 = false, int16 = false;
    bool indirect_first_instance = false;
    bool address_counters = false;
    bool geometry_shader = false;
    VkDeviceCreateInfo* create_info = nullptr;
    VkPhysicalDeviceShaderFloat16Int8Features added_float16{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT added_feedback{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};

    ~DevicePreparation() {
        if (!create_info) return;
        const auto unlink = [&](VkBaseOutStructure* added) {
            if (create_info->pNext == added) {
                create_info->pNext = added->pNext;
                return;
            }
            // Later modules can prepend feature nodes to the forwarded chain.
            for (auto* node = static_cast<VkBaseOutStructure*>(const_cast<void*>(create_info->pNext));
                 node; node = node->pNext) {
                if (node->pNext == added) {
                    node->pNext = added->pNext;
                    return;
                }
            }
        };
        unlink(reinterpret_cast<VkBaseOutStructure*>(&added_feedback));
        unlink(reinterpret_cast<VkBaseOutStructure*>(&added_float16));
    }
};

bool native_extension(VkPhysicalDevice physical, const char* name) {
    const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(get_real_proc(
        get_last_instance(), VK_NULL_HANDLE, "vkEnumerateDeviceExtensionProperties"));
    uint32_t count = 0;
    if (!enumerate || enumerate(physical, nullptr, &count, nullptr) != VK_SUCCESS || !count)
        return false;
    std::vector<VkExtensionProperties> extensions(count);
    return enumerate(physical, nullptr, &count, extensions.data()) == VK_SUCCESS &&
        std::any_of(extensions.begin(), extensions.begin() + count,
            [name](const auto& extension) { return strcmp(extension.extensionName, name) == 0; });
}

void prepare_feedback_capture(VkPhysicalDevice physical, VkDeviceCreateInfo& ci,
                              std::vector<const char*>& extensions, DevicePreparation& preparation) {
    auto* requested = vku::find_pnext_mut<VkPhysicalDeviceTransformFeedbackFeaturesEXT>(ci.pNext,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT);
    if (!native_extension(physical, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME)) return;
    const auto instance = get_last_instance();
    auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(get_real_proc(instance, {}, "vkGetPhysicalDeviceFeatures2"));
    if (!query)
        query = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(get_real_proc(instance, {}, "vkGetPhysicalDeviceFeatures2KHR"));
    auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(get_real_proc(instance, {}, "vkGetPhysicalDeviceProperties2"));
    if (!properties)
        properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(get_real_proc(instance, {}, "vkGetPhysicalDeviceProperties2KHR"));
    if (!query || !properties) return;
    VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &feedback};
    query(physical, &features);
    if (!feedback.transformFeedback) return;
    VkPhysicalDeviceTransformFeedbackPropertiesEXT limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 queried{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
    properties(physical, &queried);
    if (!limits.maxTransformFeedbackBufferSize) return;
    if (std::none_of(extensions.begin(), extensions.end(), [](const char* name) {
        return strcmp(name, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME) == 0;
    })) extensions.push_back(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
    if (requested) {
        requested->transformFeedback = VK_TRUE;
    } else {
        preparation.create_info = &ci;
        preparation.added_feedback.transformFeedback = VK_TRUE;
        preparation.added_feedback.pNext = const_cast<void*>(ci.pNext);
        ci.pNext = &preparation.added_feedback;
    }
    preparation.feedback_capture_limit = limits.maxTransformFeedbackBufferSize;
    preparation.feedback_record_limit = std::min({limits.maxTransformFeedbackStreamDataSize,
        limits.maxTransformFeedbackBufferDataSize, limits.maxTransformFeedbackBufferDataStride});
}

void prepare_16bit_arithmetic(VkPhysicalDevice physical, VkDeviceCreateInfo& ci, VkPhysicalDeviceFeatures& features,
                              std::vector<const char*>& extensions, DevicePreparation& preparation) {
    const auto* storage = vku::find_pnext<VkPhysicalDevice16BitStorageFeatures>(ci.pNext,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES);
    const auto* v11 = vku::find_pnext<VkPhysicalDeviceVulkan11Features>(ci.pNext,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    auto* v12 = vku::find_pnext_mut<VkPhysicalDeviceVulkan12Features>(ci.pNext,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    auto* small = vku::find_pnext_mut<VkPhysicalDeviceShaderFloat16Int8Features>(ci.pNext,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES);
    preparation.int16 = features.shaderInt16;
    preparation.float16 = (v12 && v12->shaderFloat16) || (small && small->shaderFloat16);
    if ((!storage || !storage->storageInputOutput16) && (!v11 || !v11->storageInputOutput16))
        return;

    // The application's 16-bit I/O becomes compute Private/Workgroup memory.
    // Enable the driver arithmetic features it needs only on the emulated device.
    const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(get_real_proc(
        get_last_instance(), VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures"));
    VkPhysicalDeviceFeatures native{};
    if (query) query(physical, &native);
    if (native.shaderInt16) features.shaderInt16 = preparation.int16 = VK_TRUE;
    if (preparation.float16) return;

    auto query2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(get_real_proc(
        get_last_instance(), VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures2"));
    if (!query2)
        query2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(get_real_proc(
            get_last_instance(), VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures2KHR"));
    if (!query2) return;
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get_real_proc(
        get_last_instance(), VK_NULL_HANDLE, "vkGetPhysicalDeviceProperties"));
    VkPhysicalDeviceProperties device_properties{};
    if (properties) properties(physical, &device_properties);
    const bool core = device_properties.apiVersion >= VK_API_VERSION_1_2;
    const bool already_enabled = std::any_of(extensions.begin(), extensions.end(), [](const char* extension) {
        return strcmp(extension, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0;
    });
    if (!core && !native_extension(physical, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) return;
    VkPhysicalDeviceShaderFloat16Int8Features available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &available};
    query2(physical, &supported);
    if (!available.shaderFloat16) return;
    if (!core && !already_enabled) extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    if (v12) {
        v12->shaderFloat16 = VK_TRUE;
    } else if (small) {
        small->shaderFloat16 = VK_TRUE;
    } else {
        preparation.create_info = &ci;
        preparation.added_float16.shaderFloat16 = VK_TRUE;
        preparation.added_float16.pNext = const_cast<void*>(ci.pNext);
        ci.pNext = &preparation.added_float16;
    }
    preparation.float16 = true;
}
}

VertexPipelineStoresAndAtomicsModule::VertexPipelineStoresAndAtomicsModule() {
    LOGI("Initialized vertexPipelineStoresAndAtomics capability module");
    if (compute_emulation_mode() == EmulationMode::ForceEmulate) {
        LOGW("vertexPipelineStoresAndAtomics: compute/replay fallback selected; unsupported draws "
             "will fail explicitly");
    }
}

bool VertexPipelineStoresAndAtomicsModule::is_phys_device_native(VkPhysicalDevice physDev) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_phys_native_support.find((uint64_t)(uintptr_t)physDev);
    if (it != m_phys_native_support.end()) {
        return it->second;
    }

    PFN_vkGetPhysicalDeviceFeatures real_fn = (PFN_vkGetPhysicalDeviceFeatures)get_real_proc(
        get_last_instance(), VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures");
    bool native = false;
    if (real_fn) {
        VkPhysicalDeviceFeatures feat{};
        real_fn(physDev, &feat);
        native = (feat.vertexPipelineStoresAndAtomics == VK_TRUE);
    }
    m_phys_native_support[(uint64_t)(uintptr_t)physDev] = native;
    if (!native) {
        LOGI("Physical device %p lacks native vertexPipelineStoresAndAtomics; compute/replay "
             "fallback available",
             physDev);
    } else {
        LOGI("Physical device %p natively supports vertexPipelineStoresAndAtomics", physDev);
    }
    return native;
}

bool VertexPipelineStoresAndAtomicsModule::should_emulate(VkPhysicalDevice physicalDevice) {
    const auto mode = compute_emulation_mode();
    if (mode == EmulationMode::Skip)
        return false;
    return mode == EmulationMode::ForceEmulate || !is_phys_device_native(physicalDevice);
}

bool VertexPipelineStoresAndAtomicsModule::is_device_native(VkDevice device) {
    if (device == VK_NULL_HANDLE)
        return false;
    bool cached_native;
    if (m_native_cache.lookup(device, cached_native)) return cached_native;
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_device_native_support.find((uint64_t)(uintptr_t)device);
    if (it != m_device_native_support.end()) {
        m_native_cache.remember(device, it->second);
        return it->second;
    }
    if (!m_phys_native_support.empty()) {
        bool all_native = true;
        for (const auto &kv : m_phys_native_support) {
            if (!kv.second) {
                all_native = false;
                break;
            }
        }
        return all_native;
    }
    return false;
}

void VertexPipelineStoresAndAtomicsModule::on_get_features(VkPhysicalDevice physicalDevice,
                                                           VkPhysicalDeviceFeatures *pFeatures) {
    if (!pFeatures)
        return;
    if (should_emulate(physicalDevice)) {
        pFeatures->vertexPipelineStoresAndAtomics = VK_TRUE;
        LOG_OPT_DEBUG(
            "Emulated vertexPipelineStoresAndAtomics = VK_TRUE in vkGetPhysicalDeviceFeatures");
    }
}

void VertexPipelineStoresAndAtomicsModule::on_post_get_features2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2 *pFeatures, void *pUserData) {
    if (!pFeatures)
        return;
    if (should_emulate(physicalDevice)) {
        pFeatures->features.vertexPipelineStoresAndAtomics = VK_TRUE;
        void *curr = pFeatures->pNext;
        while (curr != nullptr) {
            auto *h = static_cast<VkBaseOutStructure *>(curr);
            if (h->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
                auto *f2 = reinterpret_cast<VkPhysicalDeviceFeatures2 *>(h);
                f2->features.vertexPipelineStoresAndAtomics = VK_TRUE;
            }
            curr = h->pNext;
        }
        LOG_OPT_DEBUG(
            "Emulated vertexPipelineStoresAndAtomics = VK_TRUE in vkGetPhysicalDeviceFeatures2");
    }
}

void VertexPipelineStoresAndAtomicsModule::on_get_properties(VkPhysicalDevice,
                                                             VkPhysicalDeviceProperties *) {}
void VertexPipelineStoresAndAtomicsModule::on_post_get_properties2(VkPhysicalDevice,
                                                                   VkPhysicalDeviceProperties2 *,
                                                                   void *) {}

void VertexPipelineStoresAndAtomicsModule::on_pre_create_device(
    VkPhysicalDevice physicalDevice, VkDeviceCreateInfo *pCreateInfo,
    VkPhysicalDeviceFeatures *pEnabledFeatures, std::vector<const char *> &enabledExtensions,
    void *&pUserData) {
    pUserData = nullptr;
    if (!pCreateInfo || !should_emulate(physicalDevice))
        return;
    bool emulate = false;

    // 1. If application enabled vertexPipelineStoresAndAtomics in pEnabledFeatures, strip it for
    // real driver
    if (pEnabledFeatures && pEnabledFeatures->vertexPipelineStoresAndAtomics) {
        emulate = true;
        pEnabledFeatures->vertexPipelineStoresAndAtomics = VK_FALSE;
        LOGI("vkCreateDevice: stripped vertexPipelineStoresAndAtomics from pEnabledFeatures to "
             "prevent hardware driver failure");
    }

    // 2. If application chained VkPhysicalDeviceFeatures2 in pCreateInfo->pNext, strip it as well
    void *curr = (void *)pCreateInfo->pNext;
    auto* features = pEnabledFeatures;
    while (curr != NULL) {
        VkBaseOutStructure *h = (VkBaseOutStructure *)curr;
        if (h->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
            VkPhysicalDeviceFeatures2 *f2 = (VkPhysicalDeviceFeatures2 *)h;
            features = &f2->features;
            if (f2->features.vertexPipelineStoresAndAtomics) {
                emulate = true;
                f2->features.vertexPipelineStoresAndAtomics = VK_FALSE;
                LOGI("vkCreateDevice: stripped vertexPipelineStoresAndAtomics from "
                     "VkPhysicalDeviceFeatures2 in pNext");
            }
        }
        curr = (void *)h->pNext;
    }
    if (!emulate || !features) return;
    auto preparation = std::make_unique<DevicePreparation>();
    const auto* address_commands = vku::find_pnext<VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR>(
        pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR);
    const auto* address = vku::find_pnext<VkPhysicalDeviceBufferDeviceAddressFeatures>(
        pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES);
    const auto* v12 = vku::find_pnext<VkPhysicalDeviceVulkan12Features>(
        pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    preparation->address_counters = address_commands && address_commands->deviceAddressCommands &&
        ((address && address->bufferDeviceAddress) || (v12 && v12->bufferDeviceAddress));
    prepare_16bit_arithmetic(physicalDevice, *pCreateInfo, *features, enabledExtensions, *preparation);
    if (features->tessellationShader) {
        const auto compute_queries = features->pipelineStatisticsQuery ||
            std::any_of(enabledExtensions.begin(), enabledExtensions.end(), [](const char* name) {
                return !strcmp(name, VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME);
            });
        const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(get_real_proc(
            get_last_instance(), VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures"));
        VkPhysicalDeviceFeatures native{};
        if (query)
            query(physicalDevice, &native);
        // The production path replays the captured primitives through geometry.
        // Recording and result copies also share one private totals buffer.
        preparation->segment_occlusion = native.geometryShader && !compute_queries &&
            pCreateInfo->queueCreateInfoCount == 1;
        if (native.geometryShader &&
            (preparation->segment_occlusion || std::getenv("VKFIX_TEST_SEGMENTED_OCCLUSION")))
            features->geometryShader = VK_TRUE;
        preparation->geometry_shader = features->geometryShader;
        if (features->geometryShader && native.drawIndirectFirstInstance) {
            // A byte-count draw can have a nonzero firstInstance even when the
            // application did not enable it for ordinary indirect draws.
            features->drawIndirectFirstInstance = VK_TRUE;
            preparation->indirect_first_instance = true;
        }
        if (native.fragmentStoresAndAtomics) {
            features->fragmentStoresAndAtomics = VK_TRUE;
            preparation->capture_tess_eval = true;
            preparation->capture_point_size = features->shaderTessellationAndGeometryPointSize;
        } else {
            prepare_feedback_capture(physicalDevice, *pCreateInfo, enabledExtensions, *preparation);
            preparation->capture_point_size = features->shaderTessellationAndGeometryPointSize;
        }
    }
    pUserData = preparation.release();
}

void VertexPipelineStoresAndAtomicsModule::on_post_create_device(VkPhysicalDevice physicalDevice,
                                                                 VkDevice device, VkResult result,
                                                                 void *pUserData) {
    std::unique_ptr<DevicePreparation> preparation(static_cast<DevicePreparation*>(pUserData));
    if (result == VK_SUCCESS && device != VK_NULL_HANDLE) {
        // Remember this create call's decision, including whether the feature
        // was requested. Environment changes cannot reroute an existing device.
        const bool emulate = preparation != nullptr;
        bool native = is_phys_device_native(physicalDevice) && !emulate;
        if (emulate)
            VertexStoreEmulator::get().enable(device, physicalDevice, preparation->capture_tess_eval,
                preparation->capture_point_size, preparation->float16, preparation->int16,
                preparation->feedback_capture_limit, preparation->feedback_record_limit,
                preparation->indirect_first_instance, preparation->address_counters, preparation->geometry_shader,
                preparation->segment_occlusion);
        std::lock_guard<std::mutex> lock(m_mutex);
        m_device_native_support[(uint64_t)(uintptr_t)device] = native;
        m_native_cache.invalidate();
        LOGI("Device %p created: vertexPipelineStoresAndAtomics %s", device,
             native ? "NATIVE" : (emulate ? "EMULATED" : "DISABLED"));
    }
}

void VertexPipelineStoresAndAtomicsModule::on_destroy_device(VkDevice device) {
    VertexStoreEmulator::get().destroy_device(device);
    std::lock_guard<std::mutex> lock(m_mutex);
    m_device_native_support.erase((uint64_t)(uintptr_t)device);
    m_native_cache.invalidate();
}
