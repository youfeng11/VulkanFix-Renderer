#include "physical_queries.h"
#include "core/layer_module.h"
#include "core/vk_pnext.h"
#include "core/native_instance_state.h"
#include "core/legacy_query_array.h"
#include "core/promoted_features.h"
#include "core/promoted_properties.h"
#include "core/core11_aggregate_repair.h"
#include "core/driver_info.h"
#include <algorithm>
#include <cstring>
#include <new>

namespace vkfix::runtime {
VkResult PhysicalQueries::extensions(
    const char* pLayerName,
    uint32_t* pPropertyCount,
    VkExtensionProperties* pProperties
) {
    const auto physicalDevice = context_.physical;
    PFN_vkEnumerateDeviceExtensionProperties real_fn =
        context_.proc<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    if (pLayerName != NULL) {
        return real_fn(physicalDevice, pLayerName, pPropertyCount, pProperties);
    }

    uint32_t real_count = 0;
    VkResult res = real_fn(physicalDevice, NULL, &real_count, NULL);
    if (res != VK_SUCCESS) return res;

    std::vector<VkExtensionProperties> extensions;
    if (real_count > 0) {
        extensions.resize(real_count);
        res = real_fn(physicalDevice, NULL, &real_count, extensions.data());
        if (res != VK_SUCCESS) return res;
    }

    {
        for (auto& mod : *context_.modules) {
            if (mod->is_enabled()) {
                mod->on_enumerate_device_extensions(physicalDevice, extensions);
            }
        }
    }

    uint32_t total_count = (uint32_t) extensions.size();
    if (pProperties == NULL) {
        *pPropertyCount = total_count;
        return VK_SUCCESS;
    }

    uint32_t to_copy = (*pPropertyCount < total_count) ? *pPropertyCount : total_count;
    memcpy(pProperties, extensions.data(), sizeof(VkExtensionProperties) * to_copy);
    *pPropertyCount = to_copy;

    return (to_copy < total_count) ? VK_INCOMPLETE : VK_SUCCESS;
}

void PhysicalQueries::features(
    VkPhysicalDeviceFeatures* pFeatures
) {
    const auto physicalDevice = context_.physical;
    if (!pFeatures) return;

    PFN_vkGetPhysicalDeviceFeatures real_fn =
        context_.proc<PFN_vkGetPhysicalDeviceFeatures>("vkGetPhysicalDeviceFeatures");
    if (real_fn) {
        real_fn(physicalDevice, pFeatures);
    }

    for (auto& mod : *context_.modules) {
        if (mod->is_enabled()) {
            mod->on_get_features(physicalDevice, pFeatures);
        }
    }
}

void PhysicalQueries::features2(
    VkPhysicalDeviceFeatures2* pFeatures
) {
    const auto physicalDevice = context_.physical;
    if (!pFeatures) return;

    const auto query2 = context_.query2<PFN_vkGetPhysicalDeviceFeatures2>(
        "vkGetPhysicalDeviceFeatures2", "vkGetPhysicalDeviceFeatures2KHR");
    const auto legacy = query2 ? nullptr : context_.proc<PFN_vkGetPhysicalDeviceFeatures>("vkGetPhysicalDeviceFeatures");
    PromotedFeatureQuery promotions(physicalDevice, pFeatures, {query2, legacy,
        context_.proc<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties"),
        context_.proc<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties"),
        context_.query2<PFN_vkGetPhysicalDeviceProperties2>(
            "vkGetPhysicalDeviceProperties2", "vkGetPhysicalDeviceProperties2KHR")});

    const size_t mod_count = context_.modules->size();
    void* stack_user_data[32] = {nullptr};
    std::vector<void*> heap_user_data;
    void** user_data = stack_user_data;
    if (__builtin_expect(mod_count > 32, 0)) {
        heap_user_data.resize(mod_count, nullptr);
        user_data = heap_user_data.data();
    }

    for (size_t i = 0; i < mod_count; i++) {
        if ((*context_.modules)[i]->is_enabled()) {
            (*context_.modules)[i]->on_pre_get_features2(physicalDevice, pFeatures, user_data[i]);
        }
    }

    if (query2) {
        promotions.query_native();
        vkfix::repair_vulkan11_features(physicalDevice, pFeatures, promotions.native_api_version(), query2);
    } else if (legacy) {
        legacy(physicalDevice, &pFeatures->features);
    }

    for (size_t i = 0; i < mod_count; i++) {
        if ((*context_.modules)[i]->is_enabled()) {
            (*context_.modules)[i]->on_get_features(physicalDevice, &pFeatures->features);
            (*context_.modules)[i]->on_post_get_features2(physicalDevice, pFeatures, user_data[i]);
        }
    }
}

void PhysicalQueries::properties(
    VkPhysicalDeviceProperties* pProperties
) {
    const auto physicalDevice = context_.physical;
    if (!pProperties) return;

    PFN_vkGetPhysicalDeviceProperties real_fn =
        context_.proc<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
    if (real_fn) {
        real_fn(physicalDevice, pProperties);
    }

    for (auto& mod : *context_.modules) {
        if (mod->is_enabled()) {
            mod->on_get_properties(physicalDevice, pProperties);
        }
    }
}

void PhysicalQueries::properties2( VkPhysicalDeviceProperties2* pProperties
) {
    const auto physicalDevice = context_.physical;
    if (!pProperties) return;
    uint32_t nativeApi;
    {
        const auto query2 = context_.query2<PFN_vkGetPhysicalDeviceProperties2>(
            "vkGetPhysicalDeviceProperties2", "vkGetPhysicalDeviceProperties2KHR");
        PromotedPropertyQuery promotion(physicalDevice, pProperties,
            {context_.instance, context_.provider_context, context_.resolve, query2});
        nativeApi = promotion.native_api_version();
        std::vector<void*> user_data(context_.modules->size(), nullptr);
        for (size_t i = 0; i < context_.modules->size(); ++i)
            if ((*context_.modules)[i]->is_enabled())
                (*context_.modules)[i]->on_pre_get_properties2(physicalDevice, pProperties, user_data[i]);
        promotion.query_native();
        vkfix::repair_vulkan11_properties(physicalDevice, pProperties, nativeApi, query2);
        for (size_t i = 0; i < context_.modules->size(); ++i)
            if ((*context_.modules)[i]->is_enabled()) {
                (*context_.modules)[i]->on_get_properties(physicalDevice, &pProperties->properties);
                (*context_.modules)[i]->on_post_get_properties2(physicalDevice, pProperties, user_data[i]);
            }
    }
    vkfix::set_vulkan_fix_driver_info(*pProperties, nativeApi);
}

void PhysicalQueries::queue_families2(
    uint32_t* pQueueFamilyPropertyCount,
    VkQueueFamilyProperties2* pQueueFamilyProperties
) {
    const auto physicalDevice = context_.physical;
    const auto real_fn = context_.query2<PFN_vkGetPhysicalDeviceQueueFamilyProperties2>(
        "vkGetPhysicalDeviceQueueFamilyProperties2", "vkGetPhysicalDeviceQueueFamilyProperties2KHR");
    if (real_fn) {
        real_fn(physicalDevice, pQueueFamilyPropertyCount, pQueueFamilyProperties);
        if (pQueueFamilyPropertyCount && pQueueFamilyProperties &&
            *pQueueFamilyPropertyCount > 0) {
            auto real_qfp = context_.proc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
            if (real_qfp) {
                uint32_t reference_count = *pQueueFamilyPropertyCount;
                std::vector<VkQueueFamilyProperties> reference(reference_count);
                real_qfp(physicalDevice, &reference_count, reference.data());
                if (reference_count == *pQueueFamilyPropertyCount) {
                    bool same = true;
                    for (uint32_t i = 0; same && i < reference_count; ++i) {
                        const auto &reported = pQueueFamilyProperties[i].queueFamilyProperties;
                        const auto &expected = reference[i];
                        same = reported.queueFlags == expected.queueFlags &&
                               reported.queueCount == expected.queueCount &&
                               reported.timestampValidBits == expected.timestampValidBits &&
                               reported.minImageTransferGranularity.width == expected.minImageTransferGranularity.width &&
                               reported.minImageTransferGranularity.height == expected.minImageTransferGranularity.height &&
                               reported.minImageTransferGranularity.depth == expected.minImageTransferGranularity.depth;
                    }
                    if (!same) {
                        LOGW("vkGetPhysicalDeviceQueueFamilyProperties2 mismatch repaired from legacy query");
                        for (uint32_t i = 0; i < reference_count; ++i)
                            pQueueFamilyProperties[i].queueFamilyProperties = reference[i];
                    }
                }
            }
        }
        return;
    }

    if (!pQueueFamilyPropertyCount) return;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties real_qfp =
        context_.proc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
    if (!real_qfp) return;

    if (!pQueueFamilyProperties) {
        real_qfp(physicalDevice, pQueueFamilyPropertyCount, nullptr);
        return;
    }

    vkfix::query_legacy_array<VkQueueFamilyProperties>(
        pQueueFamilyPropertyCount, pQueueFamilyProperties,
        [&](uint32_t* count, VkQueueFamilyProperties* values) {
            real_qfp(physicalDevice, count, values);
        },
        [](VkQueueFamilyProperties2& output, const VkQueueFamilyProperties& payload) {
            output.queueFamilyProperties = payload;
        });
}

void PhysicalQueries::memory2(
    VkPhysicalDeviceMemoryProperties2* pMemoryProperties
) {
    const auto physicalDevice = context_.physical;
    const auto real_fn = context_.query2<PFN_vkGetPhysicalDeviceMemoryProperties2>(
        "vkGetPhysicalDeviceMemoryProperties2", "vkGetPhysicalDeviceMemoryProperties2KHR");
    if (real_fn) {
        real_fn(physicalDevice, pMemoryProperties);
        if (pMemoryProperties) {
            auto real_mp = context_.proc<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
            if (real_mp) {
                VkPhysicalDeviceMemoryProperties reference{};
                real_mp(physicalDevice, &reference);
                const auto &reported = pMemoryProperties->memoryProperties;
                bool same = reported.memoryTypeCount == reference.memoryTypeCount &&
                            reported.memoryHeapCount == reference.memoryHeapCount;
                for (uint32_t i = 0; same && i < reported.memoryTypeCount; ++i)
                    same = reported.memoryTypes[i].propertyFlags == reference.memoryTypes[i].propertyFlags &&
                           reported.memoryTypes[i].heapIndex == reference.memoryTypes[i].heapIndex;
                for (uint32_t i = 0; same && i < reported.memoryHeapCount; ++i)
                    same = reported.memoryHeaps[i].size == reference.memoryHeaps[i].size &&
                           reported.memoryHeaps[i].flags == reference.memoryHeaps[i].flags;
                if (!same) {
                    LOGW("vkGetPhysicalDeviceMemoryProperties2 mismatch repaired from legacy query");
                    pMemoryProperties->memoryProperties = reference;
                }
            }
        }
        return;
    }
    if (pMemoryProperties) {
        PFN_vkGetPhysicalDeviceMemoryProperties real_mp =
            context_.proc<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
        if (real_mp) {
            real_mp(physicalDevice, &pMemoryProperties->memoryProperties);
        }
    }
}

void PhysicalQueries::sparse_format2(
    const VkPhysicalDeviceSparseImageFormatInfo2* pFormatInfo,
    uint32_t* pPropertyCount,
    VkSparseImageFormatProperties2* pProperties
) {
    const auto physicalDevice = context_.physical;
    const auto real_fn = context_.query2<PFN_vkGetPhysicalDeviceSparseImageFormatProperties2>(
        "vkGetPhysicalDeviceSparseImageFormatProperties2", "vkGetPhysicalDeviceSparseImageFormatProperties2KHR");
    if (real_fn) {
        const uint32_t capacity = pPropertyCount ? *pPropertyCount : 0;
        real_fn(physicalDevice, pFormatInfo, pPropertyCount, pProperties);
        if (!pFormatInfo || !pPropertyCount) return;
        auto real_sfp = context_.proc<PFN_vkGetPhysicalDeviceSparseImageFormatProperties>("vkGetPhysicalDeviceSparseImageFormatProperties");
        if (!real_sfp) return;
        if (!pProperties) {
            uint32_t reference_count = 0;
            real_sfp(physicalDevice, pFormatInfo->format, pFormatInfo->type, pFormatInfo->samples,
                     pFormatInfo->usage, pFormatInfo->tiling, &reference_count, nullptr);
            if (reference_count != *pPropertyCount) {
                LOGW("vkGetPhysicalDeviceSparseImageFormatProperties2 count repaired from legacy query");
                *pPropertyCount = reference_count;
            }
            return;
        }
        uint32_t reference_count = capacity;
        if (reference_count == 0) return;
        std::vector<VkSparseImageFormatProperties> reference(reference_count);
        real_sfp(physicalDevice, pFormatInfo->format, pFormatInfo->type, pFormatInfo->samples,
                 pFormatInfo->usage, pFormatInfo->tiling, &reference_count, reference.data());
        const uint32_t reported_count = std::min(*pPropertyCount, capacity);
        if (reference_count != reported_count) return;
        bool same = true;
        for (uint32_t i = 0; same && i < reference_count; ++i) {
            const auto &reported = pProperties[i].properties;
            const auto &expected = reference[i];
            same = reported.aspectMask == expected.aspectMask &&
                   reported.flags == expected.flags &&
                   reported.imageGranularity.width == expected.imageGranularity.width &&
                   reported.imageGranularity.height == expected.imageGranularity.height &&
                   reported.imageGranularity.depth == expected.imageGranularity.depth;
        }
        if (!same) {
            LOGW("vkGetPhysicalDeviceSparseImageFormatProperties2 mismatch repaired from legacy query");
            for (uint32_t i = 0; i < reference_count; ++i)
                pProperties[i].properties = reference[i];
        }
        return;
    }
    if (!pFormatInfo || !pPropertyCount) return;
    PFN_vkGetPhysicalDeviceSparseImageFormatProperties real_sfp =
        context_.proc<PFN_vkGetPhysicalDeviceSparseImageFormatProperties>("vkGetPhysicalDeviceSparseImageFormatProperties");
    if (!real_sfp) {
        *pPropertyCount = 0;
        return;
    }
    if (!pProperties) {
        real_sfp(physicalDevice, pFormatInfo->format, pFormatInfo->type, pFormatInfo->samples, pFormatInfo->usage, pFormatInfo->tiling, pPropertyCount, nullptr);
        return;
    }
    vkfix::query_legacy_array<VkSparseImageFormatProperties>(
        pPropertyCount, pProperties,
        [&](uint32_t* count, VkSparseImageFormatProperties* values) {
            real_sfp(physicalDevice, pFormatInfo->format, pFormatInfo->type,
                     pFormatInfo->samples, pFormatInfo->usage, pFormatInfo->tiling,
                     count, values);
        },
        [](VkSparseImageFormatProperties2& output, const VkSparseImageFormatProperties& payload) {
            output.properties = payload;
        });
}

void PhysicalQueries::external_buffer(
    const VkPhysicalDeviceExternalBufferInfo* pExternalBufferInfo,
    VkExternalBufferProperties* pExternalBufferProperties
) {
    const auto physicalDevice = context_.physical;
    const auto real_fn = context_.routed<PFN_vkGetPhysicalDeviceExternalBufferProperties>(context_.external_memory,
        "vkGetPhysicalDeviceExternalBufferProperties", "vkGetPhysicalDeviceExternalBufferPropertiesKHR");
    if (real_fn) {
        real_fn(physicalDevice, pExternalBufferInfo, pExternalBufferProperties);
        return;
    }
    if (pExternalBufferProperties) {
        pExternalBufferProperties->externalMemoryProperties.externalMemoryFeatures = 0;
        pExternalBufferProperties->externalMemoryProperties.exportFromImportedHandleTypes = 0;
        pExternalBufferProperties->externalMemoryProperties.compatibleHandleTypes = 0;
    }
}

void PhysicalQueries::external_fence(
    const VkPhysicalDeviceExternalFenceInfo* pExternalFenceInfo,
    VkExternalFenceProperties* pExternalFenceProperties
) {
    const auto physicalDevice = context_.physical;
    const auto real_fn = context_.routed<PFN_vkGetPhysicalDeviceExternalFenceProperties>(context_.external_fence,
        "vkGetPhysicalDeviceExternalFenceProperties", "vkGetPhysicalDeviceExternalFencePropertiesKHR");
    if (real_fn) {
        real_fn(physicalDevice, pExternalFenceInfo, pExternalFenceProperties);
        return;
    }
    if (pExternalFenceProperties) {
        pExternalFenceProperties->exportFromImportedHandleTypes = 0;
        pExternalFenceProperties->compatibleHandleTypes = 0;
        pExternalFenceProperties->externalFenceFeatures = 0;
    }
}

void PhysicalQueries::external_semaphore(
    const VkPhysicalDeviceExternalSemaphoreInfo* pExternalSemaphoreInfo,
    VkExternalSemaphoreProperties* pExternalSemaphoreProperties
) {
    const auto physicalDevice = context_.physical;
    const auto real_fn = context_.routed<PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(context_.external_semaphore,
        "vkGetPhysicalDeviceExternalSemaphoreProperties", "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR");
    if (real_fn) {
        real_fn(physicalDevice, pExternalSemaphoreInfo, pExternalSemaphoreProperties);
        return;
    }
    if (pExternalSemaphoreProperties) {
        pExternalSemaphoreProperties->exportFromImportedHandleTypes = 0;
        pExternalSemaphoreProperties->compatibleHandleTypes = 0;
        pExternalSemaphoreProperties->externalSemaphoreFeatures = 0;
    }
}

void PhysicalQueries::queue_families(uint32_t* count, VkQueueFamilyProperties* values) {
    const auto native = context_.proc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
    if (native) native(context_.physical,count,values);
}

void PhysicalQueries::memory(VkPhysicalDeviceMemoryProperties* values) {
    const auto native = context_.proc<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
    if (native) native(context_.physical,values);
}

void PhysicalQueries::sparse_format(VkFormat format, VkImageType type, VkSampleCountFlagBits samples, VkImageUsageFlags usage, VkImageTiling tiling, uint32_t* count, VkSparseImageFormatProperties* values) {
    const auto native = context_.proc<PFN_vkGetPhysicalDeviceSparseImageFormatProperties>("vkGetPhysicalDeviceSparseImageFormatProperties");
    if (native) native(context_.physical,format,type,samples,usage,tiling,count,values);
}
}
