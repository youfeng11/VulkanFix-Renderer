#include "native_vulkan.h"

namespace vkfix::backend {
DeviceDispatchTable load_native_device(VkDevice device, DeviceCapabilities capabilities,
    DeviceProcResolver resolve, void* context, const VkAllocationCallbacks* allocator) {
    DeviceDispatchTable dt{};
    dt.capabilities = std::move(capabilities);
    if (allocator) dt.allocationCallbacks = *allocator;
    if (!device || !resolve) return dt;
    const auto nativeApi = dt.capabilities.api_version();
    const auto enabled = [&](const char* name) { return dt.capabilities.extension_enabled(name); };
    #define LOAD_PROC(name) \
        dt.name = (decltype(dt.name)) resolve(context, device, "vk" #name)
    #define LOAD_PROC_OPT(field, name) \
        dt.field = (decltype(dt.field)) resolve(context, device, name)

    LOAD_PROC(CreateBuffer);
    LOAD_PROC(CreateBufferView);
    LOAD_PROC(DestroyBufferView);
    LOAD_PROC(FlushMappedMemoryRanges);
    LOAD_PROC(InvalidateMappedMemoryRanges);
    LOAD_PROC(GetDeviceMemoryCommitment);
    LOAD_PROC(GetImageSubresourceLayout);
    LOAD_PROC(DestroyBuffer);
    LOAD_PROC(AllocateMemory);
    LOAD_PROC(FreeMemory);
    LOAD_PROC(MapMemory);
    LOAD_PROC(UnmapMemory);
    LOAD_PROC(BindBufferMemory);
    LOAD_PROC(BindImageMemory);
    LOAD_PROC(GetBufferMemoryRequirements);
    LOAD_PROC(GetImageMemoryRequirements);
    LOAD_PROC(GetImageSparseMemoryRequirements);
    LOAD_PROC(CmdDraw);
    LOAD_PROC(CmdDrawIndexed);
    LOAD_PROC(CmdDrawIndirect);
    LOAD_PROC(CmdDrawIndexedIndirect);
    LOAD_PROC(CmdBindPipeline);
    LOAD_PROC(CmdBindIndexBuffer);
    LOAD_PROC(CmdPushConstants);
    LOAD_PROC(CmdSetViewport);
    LOAD_PROC(CmdSetScissor);
    LOAD_PROC(CmdBindVertexBuffers);
    LOAD_PROC(CmdBindVertexBuffers2);
    if (!dt.CmdBindVertexBuffers2) {
        LOAD_PROC_OPT(CmdBindVertexBuffers2, "vkCmdBindVertexBuffers2EXT");
    }
    LOAD_PROC(BeginCommandBuffer);
    LOAD_PROC(ResetCommandBuffer);
    LOAD_PROC(EndCommandBuffer);
    LOAD_PROC(CreateCommandPool);
    LOAD_PROC(ResetCommandPool);
    LOAD_PROC(CmdPipelineBarrier);
    LOAD_PROC(CmdPipelineBarrier2);
    if (!dt.CmdPipelineBarrier2) {
        LOAD_PROC_OPT(CmdPipelineBarrier2, "vkCmdPipelineBarrier2KHR");
    }
    LOAD_PROC(CmdBeginRendering);
    if (!dt.CmdBeginRendering) {
        LOAD_PROC_OPT(CmdBeginRendering, "vkCmdBeginRenderingKHR");
    }
    LOAD_PROC(CmdEndRendering);
    if (!dt.CmdEndRendering) {
        LOAD_PROC_OPT(CmdEndRendering, "vkCmdEndRenderingKHR");
    }
    LOAD_PROC(CmdPushDescriptorSetKHR);
    LOAD_PROC(QueueSubmit);
    LOAD_PROC(QueueBindSparse);
    LOAD_PROC_OPT(QueueSubmit2, "vkQueueSubmit2KHR");
    if (!dt.QueueSubmit2) {
        LOAD_PROC(QueueSubmit2);
    }
    LOAD_PROC(CmdSetEvent);
    LOAD_PROC(CmdResetEvent);
    LOAD_PROC(CmdWaitEvents);
    LOAD_PROC(CmdWriteTimestamp);
    LOAD_PROC_OPT(CmdWriteTimestamp2, "vkCmdWriteTimestamp2KHR");
    if (!dt.CmdWriteTimestamp2) {
        LOAD_PROC(CmdWriteTimestamp2);
    }
    LOAD_PROC(QueueWaitIdle);
    LOAD_PROC(DeviceWaitIdle);
    LOAD_PROC(GetDeviceQueue);
    if (nativeApi >= VK_API_VERSION_1_1) {
        LOAD_PROC(GetDeviceQueue2);
    }
    LOAD_PROC(CreateGraphicsPipelines);
    LOAD_PROC(CreateComputePipelines);
    LOAD_PROC(CreateShaderModule);
    LOAD_PROC(DestroyShaderModule);
    LOAD_PROC(CreatePipelineCache);
    LOAD_PROC(DestroyPipelineCache);
    LOAD_PROC(GetPipelineCacheData);
    LOAD_PROC(MergePipelineCaches);
    LOAD_PROC(DestroyPipeline);
    LOAD_PROC(CreateDescriptorSetLayout);
    LOAD_PROC(DestroyDescriptorSetLayout);
    LOAD_PROC(CreatePipelineLayout);
    LOAD_PROC(DestroyPipelineLayout);
    LOAD_PROC(AllocateCommandBuffers);
    LOAD_PROC(FreeCommandBuffers);
    if (nativeApi >= VK_API_VERSION_1_3)
        LOAD_PROC(GetDeviceImageMemoryRequirements);
    else if (enabled(VK_KHR_MAINTENANCE_4_EXTENSION_NAME))
        LOAD_PROC_OPT(GetDeviceImageMemoryRequirements, "vkGetDeviceImageMemoryRequirementsKHR");
    LOAD_PROC(CreateImage);
    LOAD_PROC(DestroyImage);
    LOAD_PROC(CreateImageView);
    LOAD_PROC(DestroyImageView);
    LOAD_PROC(CreateSampler);
    LOAD_PROC(DestroySampler);
    LOAD_PROC(CmdBeginRenderPass);
    LOAD_PROC(CmdNextSubpass);
    LOAD_PROC(CmdEndRenderPass);
    LOAD_PROC(CreateRenderPass);
    LOAD_PROC(DestroyRenderPass);
    LOAD_PROC(GetRenderAreaGranularity);
    LOAD_PROC(CreateFramebuffer);
    LOAD_PROC(DestroyFramebuffer);
    LOAD_PROC(UpdateDescriptorSets);
    LOAD_PROC(CmdBindDescriptorSets);
    LOAD_PROC(AllocateDescriptorSets);
    LOAD_PROC(FreeDescriptorSets);
    LOAD_PROC(ResetDescriptorPool);
    LOAD_PROC(CreateDescriptorPool);
    LOAD_PROC(DestroyDescriptorPool);
    LOAD_PROC(CreateSemaphore);
    LOAD_PROC(DestroySemaphore);
    LOAD_PROC(GetSemaphoreCounterValue);
    if (!dt.GetSemaphoreCounterValue) {
        LOAD_PROC_OPT(GetSemaphoreCounterValue, "vkGetSemaphoreCounterValueKHR");
    }
    LOAD_PROC(WaitSemaphores);
    if (!dt.WaitSemaphores) {
        LOAD_PROC_OPT(WaitSemaphores, "vkWaitSemaphoresKHR");
    }
    LOAD_PROC(SignalSemaphore);
    if (!dt.SignalSemaphore) {
        LOAD_PROC_OPT(SignalSemaphore, "vkSignalSemaphoreKHR");
    }
    LOAD_PROC(ResetQueryPool);
    if (!dt.ResetQueryPool) {
        LOAD_PROC_OPT(ResetQueryPool, "vkResetQueryPoolEXT");
    }
    // A promoted core name is not an alias on an older logical device. In
    // particular Android can return a non-null loader stub for that name.
    if (nativeApi >= VK_API_VERSION_1_2) {
        LOAD_PROC(CreateRenderPass2);
        LOAD_PROC(CmdBeginRenderPass2);
        LOAD_PROC(CmdNextSubpass2);
        LOAD_PROC(CmdEndRenderPass2);
    } else if (enabled(VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME)) {
        LOAD_PROC_OPT(CreateRenderPass2, "vkCreateRenderPass2KHR");
        LOAD_PROC_OPT(CmdBeginRenderPass2, "vkCmdBeginRenderPass2KHR");
        LOAD_PROC_OPT(CmdNextSubpass2, "vkCmdNextSubpass2KHR");
        LOAD_PROC_OPT(CmdEndRenderPass2, "vkCmdEndRenderPass2KHR");
    }
    const bool nativeRenderPass2 = dt.CreateRenderPass2 && dt.CmdBeginRenderPass2 &&
                                  dt.CmdNextSubpass2 && dt.CmdEndRenderPass2;
    dt.depth_stencil_resolve = nativeRenderPass2 &&
        (nativeApi >= VK_API_VERSION_1_2 || enabled(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME));
    if (!nativeRenderPass2) {
        dt.CreateRenderPass2 = nullptr;
        dt.CmdBeginRenderPass2 = nullptr;
        dt.CmdNextSubpass2 = nullptr;
        dt.CmdEndRenderPass2 = nullptr;
    }
    if (nativeApi >= VK_API_VERSION_1_2) {
        LOAD_PROC(CmdDrawIndirectCount);
        LOAD_PROC(CmdDrawIndexedIndirectCount);
    }
    if ((!dt.CmdDrawIndirectCount || !dt.CmdDrawIndexedIndirectCount) && enabled(VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME)) {
        LOAD_PROC_OPT(CmdDrawIndirectCount, "vkCmdDrawIndirectCountKHR");
        LOAD_PROC_OPT(CmdDrawIndexedIndirectCount, "vkCmdDrawIndexedIndirectCountKHR");
    }
    if ((!dt.CmdDrawIndirectCount || !dt.CmdDrawIndexedIndirectCount) && enabled(VK_AMD_DRAW_INDIRECT_COUNT_EXTENSION_NAME)) {
        LOAD_PROC_OPT(CmdDrawIndirectCount, "vkCmdDrawIndirectCountAMD");
        LOAD_PROC_OPT(CmdDrawIndexedIndirectCount, "vkCmdDrawIndexedIndirectCountAMD");
    }
    if (!dt.CmdDrawIndirectCount || !dt.CmdDrawIndexedIndirectCount) {
        dt.CmdDrawIndirectCount = nullptr;
        dt.CmdDrawIndexedIndirectCount = nullptr;
    }
    if (nativeApi >= VK_API_VERSION_1_2) {
        LOAD_PROC(GetBufferDeviceAddress);
        LOAD_PROC(GetBufferOpaqueCaptureAddress);
        LOAD_PROC(GetDeviceMemoryOpaqueCaptureAddress);
    }
    if (enabled(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) {
        if (!dt.GetBufferOpaqueCaptureAddress)
            LOAD_PROC_OPT(GetBufferOpaqueCaptureAddress, "vkGetBufferOpaqueCaptureAddressKHR");
        if (!dt.GetDeviceMemoryOpaqueCaptureAddress)
            LOAD_PROC_OPT(GetDeviceMemoryOpaqueCaptureAddress, "vkGetDeviceMemoryOpaqueCaptureAddressKHR");
    }
    if (!dt.GetBufferDeviceAddress && enabled(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME))
        LOAD_PROC_OPT(GetBufferDeviceAddress, "vkGetBufferDeviceAddressKHR");
    if (!dt.GetBufferDeviceAddress && enabled(VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME))
        LOAD_PROC_OPT(GetBufferDeviceAddress, "vkGetBufferDeviceAddressEXT");
    if (nativeApi >= VK_API_VERSION_1_1) {
        LOAD_PROC(BindBufferMemory2);
        LOAD_PROC(BindImageMemory2);
    } else if (enabled(VK_KHR_BIND_MEMORY_2_EXTENSION_NAME)) {
        LOAD_PROC_OPT(BindBufferMemory2, "vkBindBufferMemory2KHR");
        LOAD_PROC_OPT(BindImageMemory2, "vkBindImageMemory2KHR");
    }
    if (nativeApi >= VK_API_VERSION_1_1) {
        LOAD_PROC(GetBufferMemoryRequirements2);
        LOAD_PROC(GetImageMemoryRequirements2);
        LOAD_PROC(GetImageSparseMemoryRequirements2);
    } else if (enabled(VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME)) {
        LOAD_PROC_OPT(GetBufferMemoryRequirements2, "vkGetBufferMemoryRequirements2KHR");
        LOAD_PROC_OPT(GetImageMemoryRequirements2, "vkGetImageMemoryRequirements2KHR");
        LOAD_PROC_OPT(GetImageSparseMemoryRequirements2, "vkGetImageSparseMemoryRequirements2KHR");
    }
    if (nativeApi >= VK_API_VERSION_1_1) {
        LOAD_PROC(CreateDescriptorUpdateTemplate);
        LOAD_PROC(DestroyDescriptorUpdateTemplate);
        LOAD_PROC(UpdateDescriptorSetWithTemplate);
    } else if (enabled(VK_KHR_DESCRIPTOR_UPDATE_TEMPLATE_EXTENSION_NAME)) {
        LOAD_PROC_OPT(CreateDescriptorUpdateTemplate, "vkCreateDescriptorUpdateTemplateKHR");
        LOAD_PROC_OPT(DestroyDescriptorUpdateTemplate, "vkDestroyDescriptorUpdateTemplateKHR");
        LOAD_PROC_OPT(UpdateDescriptorSetWithTemplate, "vkUpdateDescriptorSetWithTemplateKHR");
    }
    const bool nativeTemplates = dt.CreateDescriptorUpdateTemplate && dt.DestroyDescriptorUpdateTemplate && dt.UpdateDescriptorSetWithTemplate;
    if (!nativeTemplates) {
        dt.CreateDescriptorUpdateTemplate = nullptr;
        dt.DestroyDescriptorUpdateTemplate = nullptr;
        dt.UpdateDescriptorSetWithTemplate = nullptr;
    }
    if (nativeApi >= VK_API_VERSION_1_1) {
        LOAD_PROC(GetDescriptorSetLayoutSupport);
        LOAD_PROC(TrimCommandPool);
    } else {
        if (enabled(VK_KHR_MAINTENANCE3_EXTENSION_NAME)) {
            LOAD_PROC_OPT(GetDescriptorSetLayoutSupport, "vkGetDescriptorSetLayoutSupportKHR");
        }
        if (enabled(VK_KHR_MAINTENANCE1_EXTENSION_NAME)) {
            LOAD_PROC_OPT(TrimCommandPool, "vkTrimCommandPoolKHR");
        }
    }
    if (nativeApi >= VK_API_VERSION_1_1) {
        LOAD_PROC(CmdDispatchBase);
        LOAD_PROC(CmdSetDeviceMask);
        LOAD_PROC(GetDeviceGroupPeerMemoryFeatures);
    } else if (enabled(VK_KHR_DEVICE_GROUP_EXTENSION_NAME)) {
        LOAD_PROC_OPT(CmdDispatchBase, "vkCmdDispatchBaseKHR");
        LOAD_PROC_OPT(CmdSetDeviceMask, "vkCmdSetDeviceMaskKHR");
        LOAD_PROC_OPT(GetDeviceGroupPeerMemoryFeatures, "vkGetDeviceGroupPeerMemoryFeaturesKHR");
    }
    LOAD_PROC_OPT(CreateSwapchain, "vkCreateSwapchainKHR");
    LOAD_PROC_OPT(DestroySwapchain, "vkDestroySwapchainKHR");
    LOAD_PROC_OPT(GetSwapchainImages, "vkGetSwapchainImagesKHR");
    LOAD_PROC_OPT(AcquireNextImage, "vkAcquireNextImageKHR");
    LOAD_PROC_OPT(AcquireNextImage2, "vkAcquireNextImage2KHR");
    LOAD_PROC_OPT(QueuePresent, "vkQueuePresentKHR");
    LOAD_PROC(CreateFence);
    LOAD_PROC(CreateQueryPool);
    LOAD_PROC(DestroyQueryPool);
    LOAD_PROC(GetQueryPoolResults);
    LOAD_PROC(CreateEvent);
    LOAD_PROC(DestroyEvent);
    LOAD_PROC(GetEventStatus);
    LOAD_PROC(SetEvent);
    LOAD_PROC(ResetEvent);
    LOAD_PROC(DestroyFence);
    LOAD_PROC(WaitForFences);
    LOAD_PROC(GetFenceStatus);
    LOAD_PROC(ResetFences);
    LOAD_PROC(CmdResetQueryPool);
    LOAD_PROC(CmdBeginQuery);
    LOAD_PROC(CmdEndQuery);
    LOAD_PROC(DestroyCommandPool);
    LOAD_PROC_OPT(CmdBeginDebugUtilsLabelEXT, "vkCmdBeginDebugUtilsLabelEXT");
    LOAD_PROC_OPT(CmdEndDebugUtilsLabelEXT, "vkCmdEndDebugUtilsLabelEXT");
    LOAD_PROC_OPT(CmdInsertDebugUtilsLabelEXT, "vkCmdInsertDebugUtilsLabelEXT");
    LOAD_PROC_OPT(SetDebugUtilsObjectNameEXT, "vkSetDebugUtilsObjectNameEXT");
    LOAD_PROC_OPT(SetDebugUtilsObjectTagEXT, "vkSetDebugUtilsObjectTagEXT");
    LOAD_PROC_OPT(CmdDispatch, "vkCmdDispatch");
    LOAD_PROC_OPT(CmdDispatchIndirect, "vkCmdDispatchIndirect");
    LOAD_PROC_OPT(CmdCopyBuffer, "vkCmdCopyBuffer");
    LOAD_PROC(CmdFillBuffer);
    LOAD_PROC(CmdUpdateBuffer);
    LOAD_PROC(CmdCopyQueryPoolResults);
    LOAD_PROC_OPT(CmdCopyImage, "vkCmdCopyImage");
    LOAD_PROC_OPT(CmdResolveImage, "vkCmdResolveImage");
    LOAD_PROC_OPT(CmdBlitImage, "vkCmdBlitImage");
    LOAD_PROC_OPT(CmdCopyBufferToImage, "vkCmdCopyBufferToImage");
    LOAD_PROC_OPT(CmdCopyImageToBuffer, "vkCmdCopyImageToBuffer");
    LOAD_PROC_OPT(CmdClearAttachments, "vkCmdClearAttachments");
    LOAD_PROC_OPT(CmdClearColorImage, "vkCmdClearColorImage");
    LOAD_PROC_OPT(CmdClearDepthStencilImage, "vkCmdClearDepthStencilImage");
    LOAD_PROC_OPT(CmdExecuteCommands, "vkCmdExecuteCommands");

    #undef LOAD_PROC
    #undef LOAD_PROC_OPT
    return dt;
}
}
