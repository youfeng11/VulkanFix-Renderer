#include "core/vk_common.h"
#include "core/layer_manager.h"
#include "core/driver_loader.h"
#include "core/native_instance_state.h"
#include "core/public_proc_state.h"
#include "core/tbdr_barrier_optimizer.h"
#include "capture_entry.h"
#include <new>
#include <vector>
#include <string>

namespace {
template <const char* Name, typename Info>
VKAPI_ATTR void VKAPI_CALL guarded_copy(VkCommandBuffer cmd, const Info* info) {
    TBDRBarrierOptimizer::get().on_cmd_action(cmd);
    const auto device = LayerManager::get().get_device_for_cmd(cmd);
    if (!device) return;
    using Copy = void (VKAPI_PTR *)(VkCommandBuffer, const Info*);
    const auto native = reinterpret_cast<Copy>(get_real_proc(VK_NULL_HANDLE, device, Name));
    if (native) native(cmd, info);
}

#define COPY_LIST(X) \
    X(vkCmdCopyBuffer2, VkCopyBufferInfo2) X(vkCmdCopyBuffer2KHR, VkCopyBufferInfo2) \
    X(vkCmdCopyImage2, VkCopyImageInfo2) X(vkCmdCopyImage2KHR, VkCopyImageInfo2) \
    X(vkCmdCopyBufferToImage2, VkCopyBufferToImageInfo2) X(vkCmdCopyBufferToImage2KHR, VkCopyBufferToImageInfo2) \
    X(vkCmdCopyImageToBuffer2, VkCopyImageToBufferInfo2) X(vkCmdCopyImageToBuffer2KHR, VkCopyImageToBufferInfo2) \
    X(vkCmdBlitImage2, VkBlitImageInfo2) X(vkCmdBlitImage2KHR, VkBlitImageInfo2) \
    X(vkCmdResolveImage2, VkResolveImageInfo2) X(vkCmdResolveImage2KHR, VkResolveImageInfo2)
#define COPY_NAME(name, info) constexpr char name##_name[] = #name;
COPY_LIST(COPY_NAME)
#undef COPY_NAME

PFN_vkVoidFunction guarded_copy_proc(const char* name) {
#define COPY_MATCH(cmd, info) \
    if (!strcmp(name, #cmd)) return reinterpret_cast<PFN_vkVoidFunction>(guarded_copy<cmd##_name, info>);
    COPY_LIST(COPY_MATCH)
#undef COPY_MATCH
    return nullptr;
}
#undef COPY_LIST

bool command_buffer_lifecycle_proc(const char* name) {
    return !strcmp(name, "vkBeginCommandBuffer") || !strcmp(name, "vkEndCommandBuffer") ||
        !strcmp(name, "vkResetCommandBuffer") || !strcmp(name, "vkAllocateCommandBuffers") ||
        !strcmp(name, "vkFreeCommandBuffers") || !strcmp(name, "vkResetCommandPool") ||
        !strcmp(name, "vkDestroyCommandPool") || !strcmp(name, "vkDestroyDevice");
}
bool transfer_memory_proc(const char* name) {
    return !strcmp(name, "vkAllocateMemory") || !strcmp(name, "vkFreeMemory") ||
        !strcmp(name, "vkDestroyBuffer") || !strcmp(name, "vkBindBufferMemory") ||
        !strcmp(name, "vkBindBufferMemory2") || !strcmp(name, "vkBindBufferMemory2KHR") ||
        !strcmp(name, "vkDestroyImage") || !strcmp(name, "vkBindImageMemory") ||
        !strcmp(name, "vkBindImageMemory2") || !strcmp(name, "vkBindImageMemory2KHR");
}
}

extern "C" {
static inline PFN_vkVoidFunction lookup_layer_proc(const char* pName, bool is_device_only) {
    if (!pName) return NULL;

    #define MATCH(name) if (strcmp(pName, #name) == 0) return (PFN_vkVoidFunction) (void*) name

    if (strncmp(pName, "vulkan_fix_", 11) == 0) {
        MATCH(vulkan_fix_trigger_capture);
        MATCH(vulkan_fix_start_capture);
        MATCH(vulkan_fix_end_capture);
        MATCH(vulkan_fix_is_renderdoc_attached);
        MATCH(vulkan_fix_start_capture_checked);
        MATCH(vulkan_fix_end_capture_checked);
        return NULL;
    }

    if (pName[0] != 'v' || pName[1] != 'k') return NULL;
    MATCH(vkAllocateDescriptorSets);
    MATCH(vkFreeDescriptorSets);
    MATCH(vkCreateDescriptorPool);
    MATCH(vkResetDescriptorPool);
    MATCH(vkDestroyDescriptorPool);
    MATCH(vkUpdateDescriptorSets);
    MATCH(vkBindImageMemory);
    MATCH(vkGetImageMemoryRequirements);
    MATCH(vkCmdSetBlendConstants);
    MATCH(vkCmdSetDepthBias);
    MATCH(vkCmdSetDepthBounds);
    MATCH(vkCmdSetLineWidth);
    MATCH(vkCmdSetScissor);
    MATCH(vkCmdSetViewportWithCount);
    MATCH(vkCmdSetViewportWithCountEXT);
    MATCH(vkCmdSetScissorWithCount);
    MATCH(vkCmdSetScissorWithCountEXT);
    MATCH(vkCmdSetRasterizerDiscardEnable);
    MATCH(vkCmdSetRasterizerDiscardEnableEXT);
    MATCH(vkCmdBindShadersEXT);
    MATCH(vkCmdExecuteGeneratedCommandsEXT);
    MATCH(vkCmdExecuteGeneratedCommandsNV);
    MATCH(vkCmdBindPipelineShaderGroupNV);
    MATCH(vkCmdSetStencilCompareMask);
    MATCH(vkCmdSetStencilReference);
    MATCH(vkCmdSetStencilWriteMask);
    MATCH(vkCmdSetEvent);
    MATCH(vkCmdResetEvent);
    MATCH(vkCmdWriteTimestamp);
    MATCH(vkCmdResetQueryPool);
    MATCH(vkCmdWaitEvents);

    switch (pName[2]) {
    case 'C': {
        if (pName[3] == 'm' && pName[4] == 'd') { // vkCmd... (Highest frequency hot path)
            MATCH(vkCmdBeginDebugUtilsLabelEXT);
            MATCH(vkCmdEndDebugUtilsLabelEXT);
            MATCH(vkCmdInsertDebugUtilsLabelEXT);
            MATCH(vkCmdDrawIndexed);
            MATCH(vkCmdDraw);
            MATCH(vkCmdBindPipeline);
            MATCH(vkCmdBindDescriptorSets);
            MATCH(vkCmdBindDescriptorSets2);
            MATCH(vkCmdBindDescriptorSets2KHR);
            MATCH(vkCmdPushConstants2);
            MATCH(vkCmdPushConstants2KHR);
            MATCH(vkCmdBindIndexBuffer2);
            MATCH(vkCmdBindIndexBuffer2KHR);
            MATCH(vkCmdSetPrimitiveRestartIndexEXT);
            MATCH(vkCmdSetPrimitiveRestartEnable);
            MATCH(vkCmdSetPrimitiveRestartEnableEXT);
            MATCH(vkCmdSetPrimitiveTopology);
            MATCH(vkCmdSetPrimitiveTopologyEXT);
            MATCH(vkCmdSetVertexInputEXT);
            MATCH(vkCmdBeginConditionalRenderingEXT);
            MATCH(vkCmdEndConditionalRenderingEXT);
            MATCH(vkCmdDrawMultiEXT);
            MATCH(vkCmdDrawMultiIndexedEXT);
            MATCH(vkCmdBindIndexBuffer);
            MATCH(vkCmdPushConstants);
            MATCH(vkCmdSetViewport);
            MATCH(vkCmdBeginQuery);
            MATCH(vkCmdEndQuery);
            MATCH(vkCmdBeginQueryIndexedEXT);
            MATCH(vkCmdEndQueryIndexedEXT);
            MATCH(vkCmdBindTransformFeedbackBuffersEXT);
            MATCH(vkCmdBeginTransformFeedbackEXT);
            MATCH(vkCmdEndTransformFeedbackEXT);
            MATCH(vkCmdBindTransformFeedbackBuffers2EXT);
            MATCH(vkCmdBeginTransformFeedback2EXT);
            MATCH(vkCmdEndTransformFeedback2EXT);
            MATCH(vkCmdBindVertexBuffers);
            MATCH(vkCmdBindVertexBuffers2);
            MATCH(vkCmdBindVertexBuffers2EXT);
            MATCH(vkCmdPushDescriptorSetKHR);
            MATCH(vkCmdPushDescriptorSetWithTemplateKHR);
            MATCH(vkCmdBeginRendering);
            MATCH(vkCmdBeginRenderingKHR);
            MATCH(vkCmdEndRendering);
            MATCH(vkCmdEndRenderingKHR);
            MATCH(vkCmdPipelineBarrier);
            MATCH(vkCmdPipelineBarrier2);
            MATCH(vkCmdPipelineBarrier2KHR);
            MATCH(vkCmdDrawIndexedIndirect);
            MATCH(vkCmdDrawIndirect);
            MATCH(vkCmdDrawIndirectByteCountEXT);
            MATCH(vkCmdDrawIndirectByteCount2EXT);
            MATCH(vkCmdDrawIndexedIndirectCount);
            MATCH(vkCmdDrawIndexedIndirectCountKHR);
            MATCH(vkCmdDrawIndexedIndirectCountAMD);
            MATCH(vkCmdDrawIndirectCount);
            MATCH(vkCmdDrawIndirectCountKHR);
            MATCH(vkCmdDrawIndirectCountAMD);
            MATCH(vkCmdSetEvent2);
            MATCH(vkCmdSetEvent2KHR);
            MATCH(vkCmdResetEvent2);
            MATCH(vkCmdResetEvent2KHR);
            MATCH(vkCmdWaitEvents2);
            MATCH(vkCmdWaitEvents2KHR);
            MATCH(vkCmdWriteTimestamp2);
            MATCH(vkCmdWriteTimestamp2KHR);
            MATCH(vkCmdSetEvent);
            MATCH(vkCmdResetEvent);
            MATCH(vkCmdWaitEvents);
            MATCH(vkCmdWriteTimestamp);
            MATCH(vkCmdResetQueryPool);
            MATCH(vkCmdBeginRenderPass2);
            MATCH(vkCmdBeginRenderPass2KHR);
            MATCH(vkCmdNextSubpass2);
            MATCH(vkCmdNextSubpass2KHR);
            MATCH(vkCmdEndRenderPass2);
            MATCH(vkCmdEndRenderPass2KHR);
            MATCH(vkCmdDispatchBase);
            MATCH(vkCmdDispatchBaseKHR);
            MATCH(vkCmdSetDeviceMask);
            MATCH(vkCmdSetDeviceMaskKHR);
            MATCH(vkCmdBeginRenderPass);
            MATCH(vkCmdNextSubpass);
            MATCH(vkCmdEndRenderPass);
            MATCH(vkCmdDispatch);
            MATCH(vkCmdDispatchIndirect);
            MATCH(vkCmdCopyBuffer);
            MATCH(vkCmdCopyImage);
            MATCH(vkCmdCopyBufferToImage);
            MATCH(vkCmdCopyImageToBuffer);
            MATCH(vkCmdFillBuffer);
            MATCH(vkCmdUpdateBuffer);
            MATCH(vkCmdResolveImage);
            MATCH(vkCmdCopyQueryPoolResults);
            MATCH(vkCmdBlitImage);
            MATCH(vkCmdClearAttachments);
            MATCH(vkCmdClearColorImage);
            MATCH(vkCmdClearDepthStencilImage);
            MATCH(vkCmdExecuteCommands);
            return NULL;
        }
        // vkCreate...
        if (!is_device_only) {
            MATCH(vkCreateInstance);
            MATCH(vkCreateDevice);
            MATCH(vkCreateAndroidSurfaceKHR);
            MATCH(vkCreateDebugUtilsMessengerEXT);
        }
        MATCH(vkCreateGraphicsPipelines);
        MATCH(vkCreateBuffer);
        MATCH(vkCreateCommandPool);
        MATCH(vkCreateQueryPool);
        MATCH(vkCreateComputePipelines);
        MATCH(vkCreatePipelineCache);
        MATCH(vkCreateDescriptorSetLayout);
        MATCH(vkCreatePipelineLayout);
        MATCH(vkCreateDescriptorUpdateTemplate);
        MATCH(vkCreateDescriptorUpdateTemplateKHR);
        MATCH(vkCreateImage);
        MATCH(vkCreateImageView);
        MATCH(vkCreateSampler);
        MATCH(vkCreateShaderModule);
        MATCH(vkCreateShadersEXT);
        MATCH(vkCreateFramebuffer);
        MATCH(vkCreateSemaphore);
        MATCH(vkCreateRenderPass2);
        MATCH(vkCreateRenderPass);
        MATCH(vkCreateRenderPass2KHR);
        MATCH(vkCreateSamplerYcbcrConversion);
        MATCH(vkCreateSamplerYcbcrConversionKHR);
        MATCH(vkCreateSwapchainKHR);
        return NULL;
    }
    case 'D': {
        MATCH(vkDestroyPipeline);
        MATCH(vkDestroyPipelineCache);
        MATCH(vkDestroyDescriptorSetLayout);
        MATCH(vkDestroyPipelineLayout);
        MATCH(vkDestroyDescriptorUpdateTemplate);
        MATCH(vkDestroyDescriptorUpdateTemplateKHR);
        MATCH(vkDestroyImage);
        MATCH(vkDestroyImageView);
        MATCH(vkDestroySampler);
        MATCH(vkDestroyFramebuffer);
        MATCH(vkDestroyRenderPass);
        MATCH(vkDestroySemaphore);
        MATCH(vkDestroySamplerYcbcrConversion);
        MATCH(vkDestroySamplerYcbcrConversionKHR);
        MATCH(vkDestroySwapchainKHR);
        MATCH(vkDestroyDevice);
        MATCH(vkDestroyShaderModule);
        MATCH(vkDestroyBuffer);
        MATCH(vkDestroyCommandPool);
        MATCH(vkDestroyQueryPool);
        if (!is_device_only) {
            MATCH(vkDestroyInstance);
            MATCH(vkDestroySurfaceKHR);
            MATCH(vkDestroyDebugUtilsMessengerEXT);
        }
        MATCH(vkDeviceWaitIdle);
        return NULL;
    }
    case 'G': {
        MATCH(vkGetDeviceProcAddr);
        if (!is_device_only) {
            MATCH(vkGetInstanceProcAddr);
            MATCH(vkGetPhysicalDeviceFeatures);
            MATCH(vkGetPhysicalDeviceFeatures2);
            MATCH(vkGetPhysicalDeviceFeatures2KHR);
            MATCH(vkGetPhysicalDeviceProperties);
            MATCH(vkGetPhysicalDeviceProperties2);
            MATCH(vkGetPhysicalDeviceProperties2KHR);
            MATCH(vkGetPhysicalDeviceSurfaceSupportKHR);
            MATCH(vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
            MATCH(vkGetPhysicalDeviceSurfaceCapabilities2KHR);
            MATCH(vkGetPhysicalDeviceSurfaceFormatsKHR);
            MATCH(vkGetPhysicalDeviceSurfaceFormats2KHR);
            MATCH(vkGetPhysicalDeviceSurfacePresentModesKHR);
        }
        MATCH(vkGetDeviceQueue);
        MATCH(vkGetFenceStatus);
        MATCH(vkGetDeviceQueue2);
        MATCH(vkGetSemaphoreCounterValue);
        MATCH(vkGetSemaphoreCounterValueKHR);
        MATCH(vkGetBufferDeviceAddress);
        MATCH(vkGetBufferDeviceAddressKHR);
        MATCH(vkGetBufferDeviceAddressEXT);
        MATCH(vkGetBufferOpaqueCaptureAddress);
        MATCH(vkGetBufferOpaqueCaptureAddressKHR);
        MATCH(vkGetDeviceMemoryOpaqueCaptureAddress);
        MATCH(vkGetDeviceMemoryOpaqueCaptureAddressKHR);
        MATCH(vkGetBufferMemoryRequirements2);
        MATCH(vkGetBufferMemoryRequirements2KHR);
        MATCH(vkGetImageMemoryRequirements2);
        MATCH(vkGetImageMemoryRequirements2KHR);
        MATCH(vkGetQueryPoolResults);
        MATCH(vkGetDeviceImageMemoryRequirements);
        MATCH(vkGetDeviceImageMemoryRequirementsKHR);
        MATCH(vkGetImageSparseMemoryRequirements2);
        MATCH(vkGetImageSparseMemoryRequirements2KHR);
        MATCH(vkGetDescriptorSetLayoutSupport);
        MATCH(vkGetDescriptorSetLayoutSupportKHR);
        MATCH(vkGetDeviceGroupPeerMemoryFeatures);
        MATCH(vkGetDeviceGroupPeerMemoryFeaturesKHR);
        MATCH(vkGetDeviceGroupPresentCapabilitiesKHR);
        MATCH(vkGetDeviceGroupSurfacePresentModesKHR);
        MATCH(vkGetPhysicalDeviceFormatProperties);
        MATCH(vkGetPhysicalDeviceFormatProperties2);
        MATCH(vkGetPhysicalDeviceFormatProperties2KHR);
        MATCH(vkGetPhysicalDeviceImageFormatProperties);
        MATCH(vkGetPhysicalDeviceImageFormatProperties2);
        MATCH(vkGetPhysicalDeviceImageFormatProperties2KHR);
        MATCH(vkGetPhysicalDeviceQueueFamilyProperties2);
        MATCH(vkGetPhysicalDeviceQueueFamilyProperties2KHR);
        MATCH(vkGetPhysicalDeviceMemoryProperties2);
        MATCH(vkGetPhysicalDeviceMemoryProperties2KHR);
        MATCH(vkGetPhysicalDeviceSparseImageFormatProperties2);
        MATCH(vkGetPhysicalDeviceSparseImageFormatProperties2KHR);
        MATCH(vkGetPhysicalDeviceExternalBufferProperties);
        MATCH(vkGetPhysicalDeviceExternalBufferPropertiesKHR);
        MATCH(vkGetPhysicalDeviceExternalFenceProperties);
        MATCH(vkGetPhysicalDeviceExternalFencePropertiesKHR);
        MATCH(vkGetPhysicalDeviceExternalSemaphoreProperties);
        MATCH(vkGetPhysicalDeviceExternalSemaphorePropertiesKHR);
        MATCH(vkGetSwapchainImagesKHR);
        MATCH(vkGetPipelineCacheData);
        return NULL;
    }
    case 'M': {
        MATCH(vkMergePipelineCaches);
        return NULL;
    }
    case 'Q': {
        MATCH(vkQueueSubmit);
        MATCH(vkQueueBindSparse);
        MATCH(vkQueueSubmit2);
        MATCH(vkQueueSubmit2KHR);
        MATCH(vkQueueWaitIdle);
        MATCH(vkQueuePresentKHR);
        return NULL;
    }
    case 'A': {
        MATCH(vkAllocateMemory);
        MATCH(vkAllocateCommandBuffers);
        MATCH(vkAcquireNextImageKHR);
        MATCH(vkAcquireNextImage2KHR);
        return NULL;
    }
    case 'B': {
        MATCH(vkBeginCommandBuffer);
        MATCH(vkBindBufferMemory);
        MATCH(vkBindBufferMemory2);
        MATCH(vkBindBufferMemory2KHR);
        MATCH(vkBindImageMemory2);
        MATCH(vkBindImageMemory2KHR);
        return NULL;
    }
    case 'F': {
        MATCH(vkFreeCommandBuffers);
        MATCH(vkFreeMemory);
        return NULL;
    }
    case 'R': {
        MATCH(vkResetCommandBuffer);
        MATCH(vkResetCommandPool);
        MATCH(vkResetQueryPool);
        MATCH(vkResetQueryPoolEXT);
        return NULL;
    }
    case 'S': {
        MATCH(vkSetDebugUtilsObjectNameEXT);
        MATCH(vkSetDebugUtilsObjectTagEXT);
        if (!is_device_only) {
            MATCH(vkSubmitDebugUtilsMessageEXT);
        }
        MATCH(vkSignalSemaphore);
        MATCH(vkSignalSemaphoreKHR);
        return NULL;
    }
    case 'W': {
        MATCH(vkWaitForFences);
        MATCH(vkWaitSemaphores);
        MATCH(vkWaitSemaphoresKHR);
        return NULL;
    }
    case 'U': {
        MATCH(vkUpdateDescriptorSetWithTemplate);
        MATCH(vkUpdateDescriptorSetWithTemplateKHR);
        return NULL;
    }
    case 'T': {
        MATCH(vkTrimCommandPool);
        MATCH(vkTrimCommandPoolKHR);
        return NULL;
    }
    case 'E': {
        MATCH(vkEndCommandBuffer);
        if (!is_device_only) {
            MATCH(vkEnumeratePhysicalDevices);
            MATCH(vkEnumerateDeviceExtensionProperties);
            MATCH(vkEnumerateInstanceVersion);
        }
        MATCH(vkEnumeratePhysicalDeviceGroups);
        MATCH(vkEnumeratePhysicalDeviceGroupsKHR);
        return NULL;
    }
    default:
        break;
    }

    #undef MATCH
    return NULL;
}

static PFN_vkVoidFunction track_native_command(const char *name, PFN_vkVoidFunction proc,
                                               bool guard_copies = false) {
    if (proc && strncmp(name, "vkCmd", 5) == 0) {
        if (guard_copies) {
            if (auto guarded = guarded_copy_proc(name)) return guarded;
        }
        if (TBDRBarrierOptimizer::get().is_enabled())
            TBDRBarrierOptimizer::get().on_untracked_command(name);
    }
    return proc;
}

static VkResult instance_device_extension_inventory(VkInstance instance, std::vector<std::string>& extensions) {
    return LayerManager::get().dispatch_instance_device_extensions(instance,extensions);
}

VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                    const char *pName) {
    if (!pName)
        return NULL;

    const auto metadata = vkfix::proc_metadata(pName);
    if (metadata && !vkfix::public_instance_proc_allowed(instance, *metadata, instance_device_extension_inventory))
        return nullptr;
    if (!metadata && !instance && strncmp(pName, "vk", 2) == 0)
        return nullptr;

    PFN_vkVoidFunction custom_proc = LayerManager::get().get_custom_proc(pName);
    if (custom_proc)
        return track_native_command(pName, custom_proc);

    PFN_vkVoidFunction matched = lookup_layer_proc(pName, false);
    if (matched)
        return matched;

    init_real_vulkan();
    PFN_vkGetInstanceProcAddr real_gipa = get_real_instance_proc_addr();
    if (real_gipa) {
        return track_native_command(pName, real_gipa(instance, pName), true);
    }
    return NULL;
}

VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                                  const char *pName) {
    if (!pName)
        return NULL;

    const auto metadata = vkfix::proc_metadata(pName);
    if (metadata && !vkfix::public_device_proc_allowed(device, *metadata))
        return nullptr;
    if (!device && strncmp(pName, "vk", 2) == 0)
        return nullptr;
    if ((!strcmp(pName, "vkGetDeviceImageMemoryRequirements") ||
         !strcmp(pName, "vkGetDeviceImageMemoryRequirementsKHR")) &&
        !LayerManager::get().get_dispatch_table(device).GetDeviceImageMemoryRequirements)
        return nullptr;

    PFN_vkVoidFunction custom_proc = LayerManager::get().get_custom_proc(pName);
    if (custom_proc)
        return track_native_command(pName, custom_proc);

    init_real_vulkan();
    PFN_vkGetDeviceProcAddr real_gdpa = get_real_device_proc_addr();

    // Keep the tracked recording route even when a different device disables dedup.
    auto& optimizer = TBDRBarrierOptimizer::get();
    const bool batching = optimizer.tracks_transfers(device);
    const bool recording = strncmp(pName, "vkCmd", 5) == 0;
    if ((recording && (optimizer.is_enabled() || batching)) ||
        (batching && (command_buffer_lifecycle_proc(pName) || transfer_memory_proc(pName)))) {
        if (auto tracked = lookup_layer_proc(pName, true))
            return tracked;
    }

    // Breakthrough 1: Zero-Overhead Direct Bypass
    // If the device natively supports the requested feature and requires no layer emulation,
    // directly return the real driver's function pointer, completely bypassing the layer!
    if (device != VK_NULL_HANDLE &&
        !LayerManager::get().should_intercept_device_proc(device, pName)) {
        for (const char* name : {"vkCmdDrawIndirectCount", "vkCmdDrawIndirectCountKHR", "vkCmdDrawIndirectCountAMD"}) {
            if (!strcmp(pName, name)) {
                const auto selected = LayerManager::get().get_dispatch_table(device).CmdDrawIndirectCount;
                return selected ? reinterpret_cast<PFN_vkVoidFunction>(selected) : lookup_layer_proc(pName, true);
            }
        }
        for (const char* name : {"vkCmdDrawIndexedIndirectCount", "vkCmdDrawIndexedIndirectCountKHR", "vkCmdDrawIndexedIndirectCountAMD"}) {
            if (!strcmp(pName, name)) {
                const auto selected = LayerManager::get().get_dispatch_table(device).CmdDrawIndexedIndirectCount;
                return selected ? reinterpret_cast<PFN_vkVoidFunction>(selected) : lookup_layer_proc(pName, true);
            }
        }
        if (!strcmp(pName, "vkGetBufferDeviceAddress") || !strcmp(pName, "vkGetBufferDeviceAddressKHR") ||
            !strcmp(pName, "vkGetBufferDeviceAddressEXT")) {
            const auto selected = LayerManager::get().get_dispatch_table(device).GetBufferDeviceAddress;
            return selected ? reinterpret_cast<PFN_vkVoidFunction>(selected) : lookup_layer_proc(pName, true);
        }
        if (real_gdpa) {
            PFN_vkVoidFunction real_fn = real_gdpa(device, pName);
            if (real_fn)
                return track_native_command(pName, real_fn, batching);
        }
    }

    PFN_vkVoidFunction matched = lookup_layer_proc(pName, true);
    if (matched)
        return matched;

    if (real_gdpa && device != VK_NULL_HANDLE) {
        return track_native_command(pName, real_gdpa(device, pName), batching);
    }

    return NULL;
}

}

namespace vkfix {
void configure_legacy_transfer_batching(VkPhysicalDevice physical, VkDevice device) {
    auto& optimizer = TBDRBarrierOptimizer::get();
    if (!optimizer.is_enabled()) return;
    auto& manager = LayerManager::get();
    const auto& dispatch = manager.get_dispatch_table(device);
    const auto api = dispatch.capabilities.api_version();
    if (!dispatch.CmdPipelineBarrier || VK_API_VERSION_VARIANT(api) != 0 || api >= VK_API_VERSION_1_2) return;
    const auto tracked = [](const char* name) {
        if (TBDRBarrierOptimizer::state_only_command(name)) return true;
        if (LayerManager::get().get_custom_proc(name)) return false;
        return lookup_layer_proc(name, true) || guarded_copy_proc(name);
    };
    if (const auto blocker = untracked_recording_route(device, tracked, get_real_instance_proc_addr(),
                                                       get_real_device_proc_addr())) {
        LOGI("Transfer barrier batching unavailable: %s", blocker);
        return;
    }
    const auto instance = native_instance_for_physical(physical);
    const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_real_proc(instance, VK_NULL_HANDLE, "vkGetPhysicalDeviceProperties"));
    VkPhysicalDeviceProperties properties{};
    if (query) query(physical, &properties);
    optimizer.enable_transfer_batching(device, properties.limits.bufferImageGranularity);
    if (optimizer.tracks_transfers(device)) LOGI("Transfer barrier batching enabled");
}
}
