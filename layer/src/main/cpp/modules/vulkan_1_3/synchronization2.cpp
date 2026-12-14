#include "synchronization2.h"
#include "backend/legacy_synchronization.h"
#include "driver_loader.h"
#include "driver_trust.h"
#include "layer_manager.h"
#include "native_instance_state.h"
#include "timeline_scheduler.h"
#include "volume_attachment.h"
#include "multiview_commands.h"
#include "tbdr_barrier_optimizer.h"
#include "vk_pnext.h"
#include <string.h>
#include <strings.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
#include <memory_resource>

REGISTER_LAYER_MODULE(Synchronization2Module);
Synchronization2Module::Synchronization2Module() {
    LOGI("Initialized Vulkan VK_KHR_synchronization2 & synchronization2 feature emulation module");
}

bool Synchronization2Module::is_phys_device_native(VkPhysicalDevice physDev) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_phys_native_support.find((uint64_t)(uintptr_t)physDev);
    if (it != m_phys_native_support.end()) {
        return it->second;
    }

    EmulationMode mode = parse_emulation_mode("VULKAN_FIX_EMULATE_SYNCHRONIZATION2", "FORCE_EMULATE_SYNCHRONIZATION2");
    if (mode == EmulationMode::ForceEmulate) {
        LOGI("Synchronization2: FORCE EMULATE enabled for physical device %p", physDev);
        m_phys_native_support[(uint64_t)(uintptr_t)physDev] = false;
        return false;
    }
    if (mode == EmulationMode::Skip) {
        LOGI("Synchronization2: SKIP/BYPASS enabled for physical device %p", physDev);
        m_phys_native_support[(uint64_t)(uintptr_t)physDev] = true;
        return true;
    }

    auto instance = vkfix::native_instance_for_physical(physDev);
    if (!instance) instance = get_last_instance();
    bool native = false;
    PFN_vkEnumerateDeviceExtensionProperties real_ext_fn =
        (PFN_vkEnumerateDeviceExtensionProperties) get_real_proc(instance, VK_NULL_HANDLE, "vkEnumerateDeviceExtensionProperties");
    if (real_ext_fn) {
        uint32_t count = 0;
        if (real_ext_fn(physDev, NULL, &count, NULL) == VK_SUCCESS && count > 0) {
            std::vector<VkExtensionProperties> exts(count);
            if (real_ext_fn(physDev, NULL, &count, exts.data()) == VK_SUCCESS) {
                for (const auto& e : exts) {
                    if (strcmp(e.extensionName, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME) == 0) {
                        native = true;
                        break;
                    }
                }
            }
        }
    }

    // Also check if Vulkan 1.3 synchronization2 feature is natively enabled
    if (!native) {
        PFN_vkGetPhysicalDeviceProperties real_props_fn =
            (PFN_vkGetPhysicalDeviceProperties) get_real_proc(instance, VK_NULL_HANDLE, "vkGetPhysicalDeviceProperties");
        if (real_props_fn) {
            VkPhysicalDeviceProperties props{};
            real_props_fn(physDev, &props);
            if (props.apiVersion >= VK_API_VERSION_1_3) {
                PFN_vkGetPhysicalDeviceFeatures2 real_gpf2 =
                    (PFN_vkGetPhysicalDeviceFeatures2) get_real_proc(instance, VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures2");
                if (real_gpf2) {
                    VkPhysicalDeviceVulkan13Features v13Features{};
                    v13Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                    v13Features.pNext = nullptr;

                    VkPhysicalDeviceFeatures2 features2{};
                    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                    features2.pNext = &v13Features;

                    real_gpf2(physDev, &features2);
                    if (v13Features.synchronization2 == VK_TRUE) {
                        native = true;
                    }
                }
            }
        }
    }

    m_phys_native_support[(uint64_t)(uintptr_t)physDev] = native;
    if (!native) {
        LOGI("Physical device %p lacks native VK_KHR_synchronization2, enabling emulation layer!", physDev);
    } else {
        LOGI("Physical device %p natively supports VK_KHR_synchronization2", physDev);
    }
    return native;
}

bool Synchronization2Module::is_device_native(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return false;
    }
    if (__builtin_expect(device == m_primary_dev.load(std::memory_order_relaxed), 1)) {
        return m_primary_native.load(std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_device_routes.find(device);
    return it != m_device_routes.end() && it->second.native;
}

bool Synchronization2Module::prefers_legacy(VkDevice device, LegacyRoute route) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto it = m_device_routes.find(device);
    return it != m_device_routes.end() && (it->second.legacy & route);
}

bool Synchronization2Module::prefers_legacy_submit(VkDevice device) {
    return prefers_legacy(device, LegacySubmit);
}

bool Synchronization2Module::prefers_legacy_reset(VkDevice device) {
    return prefers_legacy(device, LegacyReset);
}

void Synchronization2Module::on_enumerate_device_extensions(
    VkPhysicalDevice physicalDevice,
    std::vector<VkExtensionProperties>& extensions
) {
    bool has_ext = vku::has_extension(extensions, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    if (!has_ext) {
        VkExtensionProperties prop{};
        memset(&prop, 0, sizeof(prop));
        strncpy(prop.extensionName, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME, VK_MAX_EXTENSION_NAME_SIZE - 1);
        prop.specVersion = VK_KHR_SYNCHRONIZATION_2_SPEC_VERSION;
        extensions.push_back(prop);
        LOGI("Injected extension: %s (v%u)", VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME, prop.specVersion);
    }
}

void Synchronization2Module::on_pre_get_features2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures,
    void*& pUserData
) {
    pUserData = nullptr;
    if (is_phys_device_native(physicalDevice) || !pFeatures) return;

    pUserData = vku::unlink_pnext(pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR);
    if (pUserData) {
        LOG_OPT_DEBUG("Synchronization2: unlinked VkPhysicalDeviceSynchronization2FeaturesKHR from pFeatures2->pNext");
    }
}

void Synchronization2Module::on_post_get_features2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures,
    void* pUserData
) {
    if (!pFeatures) return;
    if (is_phys_device_native(physicalDevice)) return;

    if (pUserData) {
        auto* syncFeatures = vku::relink_pnext<VkPhysicalDeviceSynchronization2FeaturesKHR>(
            pFeatures->pNext, pUserData);
        if (syncFeatures) {
            syncFeatures->synchronization2 = VK_TRUE;
            LOG_OPT_DEBUG("Synchronization2: supplied synchronization2 = VK_TRUE in VkPhysicalDeviceSynchronization2FeaturesKHR");
        }
    } else {
        auto* syncFeatures = vku::find_pnext_mut<VkPhysicalDeviceSynchronization2FeaturesKHR>(
            pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR);
        if (syncFeatures) {
            syncFeatures->synchronization2 = VK_TRUE;
            LOG_OPT_DEBUG("Synchronization2: supplied synchronization2 = VK_TRUE in VkPhysicalDeviceSynchronization2FeaturesKHR");
        }
    }

    auto* v13 = vku::find_pnext_mut<VkPhysicalDeviceVulkan13Features>(
        pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    if (v13) {
        v13->synchronization2 = VK_TRUE;
        LOG_OPT_DEBUG("Synchronization2: supplied synchronization2 = VK_TRUE in VkPhysicalDeviceVulkan13Features");
    }
}

void Synchronization2Module::on_pre_create_device(
    VkPhysicalDevice physicalDevice,
    VkDeviceCreateInfo* pCreateInfo,
    VkPhysicalDeviceFeatures* pEnabledFeatures,
    std::vector<const char*>& enabledExtensions,
    void*& pUserData
) {
    pUserData = nullptr;
    if (!pCreateInfo) return;
    if (is_phys_device_native(physicalDevice)) {
        const auto mode = parse_emulation_mode("VULKAN_FIX_EMULATE_SYNCHRONIZATION2",
                                               "FORCE_EMULATE_SYNCHRONIZATION2");
        const auto *feature = vku::find_pnext<VkPhysicalDeviceSynchronization2Features>(
            pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES);
        const auto *core = vku::find_pnext<VkPhysicalDeviceVulkan13Features>(
            pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
        const auto *group = vku::find_pnext<VkDeviceGroupDeviceCreateInfo>(
            pCreateInfo->pNext, VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO);
        if (mode == EmulationMode::Auto && (!group || group->physicalDeviceCount <= 1) &&
            ((feature && feature->synchronization2) || (core && core->synchronization2))) {
            auto instance = vkfix::native_instance_for_physical(physicalDevice);
            if (!instance) instance = get_last_instance();
            const vkfix::NativeDriverProbes probes(instance, physicalDevice, get_real_instance_proc_addr());
            const auto measurement = probes.measure(vkfix::DriverProbe::Sync2Submit);
            const bool use_legacy = vkfix::select_driver_repair(measurement,vkfix::AutomaticRepair::ObservedDefect).enabled;
            uintptr_t routes = use_legacy ? LegacySubmit : 0;
            LOGI("Driver probe synchronization2 submit: %s (%s); prefer legacy=%u",
                 vkfix::driver_probe_verdict_name(measurement.verdict), measurement.detail.c_str(),
                 unsigned(use_legacy));
            const auto events = probes.measure(vkfix::DriverProbe::Sync2Events);
            const bool use_legacy_reset = vkfix::use_measured_repair(events,nullptr);
            if (use_legacy_reset) routes |= LegacyReset;
            LOGI("Driver probe synchronization2 events: %s (%s); prefer legacy reset=%u",
                 vkfix::driver_probe_verdict_name(events.verdict), events.detail.c_str(), unsigned(use_legacy_reset));
            pUserData = reinterpret_cast<void *>(routes);
        }
        return;
    }

    // 1. Strip extension from enabledExtensions
    if (vku::strip_extension(enabledExtensions, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)) {
        LOGI("vkCreateDevice: stripped %s from enabledExtensions", VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    }

    // 2. Unlink VkPhysicalDeviceSynchronization2FeaturesKHR from pCreateInfo->pNext
    if (vku::unlink_pnext(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR)) {
        LOGI("vkCreateDevice: unlinked VkPhysicalDeviceSynchronization2FeaturesKHR from pNext");
    }

    // 3. Disable synchronization2 in VkPhysicalDeviceVulkan13Features if chained
    auto* v13 = vku::find_pnext_mut<VkPhysicalDeviceVulkan13Features>(
        pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    if (v13) {
        v13->synchronization2 = VK_FALSE;
        LOGI("vkCreateDevice: disabled synchronization2 in VkPhysicalDeviceVulkan13Features");
    }
}

void Synchronization2Module::on_post_create_device(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    VkResult result,
    void* pUserData
) {
    if (result == VK_SUCCESS && device != VK_NULL_HANDLE) {
        bool native = is_phys_device_native(physicalDevice);
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_device_routes[device] = {native, native ? reinterpret_cast<uintptr_t>(pUserData) : 0};
        }
        m_primary_dev.store(device, std::memory_order_release);
        m_primary_native.store(native, std::memory_order_release);
        LOGI("Device %p created: synchronization2 native=%d", device, native);
    }
}

void Synchronization2Module::on_destroy_device(VkDevice device) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_device_routes.erase(device);
    if (m_primary_dev.load(std::memory_order_relaxed) == device) {
        m_primary_dev.store(VK_NULL_HANDLE, std::memory_order_release);
        m_primary_native.store(false, std::memory_order_release);
    }
}

bool Synchronization2Module::on_cmd_set_event2(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    const VkDependencyInfo* pDependencyInfo
) {
    VkDevice device = LayerManager::get().get_device_for_cmd(commandBuffer);
    const auto attachments = LayerManager::get().image_command_policy(device);
    if (is_device_native(device) && !attachments.legacy_layouts) return false;

    static std::atomic<uint64_t> emulated_set_event2{0};
    const uint64_t set_index = emulated_set_event2.fetch_add(1, std::memory_order_relaxed) + 1;
    if (set_index == 1 || (set_index & 255u) == 0) {
        LOGI("synchronization2: emulated %llu vkCmdSetEvent2 call(s)",
             static_cast<unsigned long long>(set_index));
    }

    VkPipelineStageFlags combinedSrc = 0;
    if (pDependencyInfo) {
        for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; ++i) {
            combinedSrc |= vkfix::backend::legacy_stage_mask(pDependencyInfo->pMemoryBarriers[i].srcStageMask);
        }
        for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; ++i) {
            combinedSrc |= vkfix::backend::legacy_stage_mask(pDependencyInfo->pBufferMemoryBarriers[i].srcStageMask);
        }
        for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
            combinedSrc |= vkfix::backend::legacy_stage_mask(pDependencyInfo->pImageMemoryBarriers[i].srcStageMask);
        }
    }
    if (combinedSrc == 0) {
        combinedSrc = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }

    const auto& dt = LayerManager::get().get_dispatch_table(device);
    if (dt.CmdSetEvent) {
        if (attachments.volume_sync()) combinedSrc = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        dt.CmdSetEvent(commandBuffer, event, combinedSrc);
    }
    return true;
}

bool Synchronization2Module::on_cmd_reset_event2(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    VkPipelineStageFlags2 stageMask
) {
    VkDevice device = LayerManager::get().get_device_for_cmd(commandBuffer);
    const auto attachments = LayerManager::get().image_command_policy(device);
    const auto& dt = LayerManager::get().get_dispatch_table(device);
    const VkPipelineStageFlags legacy_stage = vkfix::backend::legacy_stage_mask(stageMask);
    if (is_device_native(device) && !attachments.volume_sync()) {
        // Only use the measured repair when the stage scope survives exactly.
        if (!prefers_legacy_reset(device) || !dt.CmdResetEvent || !stageMask || legacy_stage != stageMask)
            return false;
    }

    static std::atomic<uint64_t> emulated_reset_event2{0};
    const uint64_t reset_index = emulated_reset_event2.fetch_add(1, std::memory_order_relaxed) + 1;
    if (reset_index == 1 || (reset_index & 255u) == 0) {
        LOGI("synchronization2: emulated %llu vkCmdResetEvent2 call(s)",
             static_cast<unsigned long long>(reset_index));
    }

    if (dt.CmdResetEvent) {
        dt.CmdResetEvent(commandBuffer, event, attachments.volume_sync() ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT :
            legacy_stage ? legacy_stage : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    return true;
}

bool Synchronization2Module::on_cmd_wait_events2(
    VkCommandBuffer commandBuffer,
    uint32_t eventCount,
    const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos
) {
    VkDevice device = LayerManager::get().get_device_for_cmd(commandBuffer);
    const auto attachments = LayerManager::get().image_command_policy(device);
    if (is_device_native(device) && !attachments.legacy_layouts) return false;

    if (eventCount == 0 || !pEvents) return true;

    static std::atomic<uint64_t> emulated_wait_events2{0};
    const uint64_t wait_index = emulated_wait_events2.fetch_add(1, std::memory_order_relaxed) + 1;
    if (wait_index == 1 || (wait_index & 255u) == 0) {
        LOGI("synchronization2: emulated %llu vkCmdWaitEvents2 call(s)",
             static_cast<unsigned long long>(wait_index));
    }

    VkPipelineStageFlags combinedSrc = 0;
    VkPipelineStageFlags combinedDst = 0;

    constexpr uint32_t SBO_LIMIT = 16;
    VkMemoryBarrier sMemBarriers[SBO_LIMIT];
    std::vector<VkMemoryBarrier> hMemBarriers;
    VkBufferMemoryBarrier sBufBarriers[SBO_LIMIT];
    std::vector<VkBufferMemoryBarrier> hBufBarriers;
    VkImageMemoryBarrier sImgBarriers[SBO_LIMIT];
    std::vector<VkImageMemoryBarrier> hImgBarriers;

    uint32_t memCount = 0;
    uint32_t bufCount = 0;
    uint32_t imgCount = 0;

    if (pDependencyInfos) {
        for (uint32_t e = 0; e < eventCount; ++e) {
            const auto& dep = pDependencyInfos[e];
            memCount += dep.memoryBarrierCount;
            bufCount += dep.bufferMemoryBarrierCount;
            imgCount += dep.imageMemoryBarrierCount;
        }
    }

    VkMemoryBarrier* pMemData = sMemBarriers;
    if (memCount > SBO_LIMIT) {
        hMemBarriers.resize(memCount);
        pMemData = hMemBarriers.data();
    }

    VkBufferMemoryBarrier* pBufData = sBufBarriers;
    if (bufCount > SBO_LIMIT) {
        hBufBarriers.resize(bufCount);
        pBufData = hBufBarriers.data();
    }

    VkImageMemoryBarrier* pImgData = sImgBarriers;
    if (imgCount > SBO_LIMIT) {
        hImgBarriers.resize(imgCount);
        pImgData = hImgBarriers.data();
    }

    uint32_t curMem = 0;
    uint32_t curBuf = 0;
    uint32_t curImg = 0;

    if (pDependencyInfos) {
        for (uint32_t e = 0; e < eventCount; ++e) {
            const auto& dep = pDependencyInfos[e];
            vkfix::backend::lower_dependency(dep, pMemData + curMem, pBufData + curBuf,
                pImgData + curImg, combinedSrc, combinedDst);
            curMem += dep.memoryBarrierCount;
            curBuf += dep.bufferMemoryBarrierCount;
            curImg += dep.imageMemoryBarrierCount;
        }
    }

    if (combinedSrc == 0) combinedSrc = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (combinedDst == 0) combinedDst = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

    std::vector<VkImageMemoryBarrier> alias_images;
    std::vector<VkMemoryBarrier> alias_memory;
    if (attachments.legacy_layouts) {
        if (attachments.volume_sync()) {
            combinedSrc = combinedSrc == VK_PIPELINE_STAGE_HOST_BIT ? combinedSrc : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | (combinedSrc & VK_PIPELINE_STAGE_HOST_BIT);
            combinedDst = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | (combinedDst & VK_PIPELINE_STAGE_HOST_BIT);
        }
        VkMemoryBarrier dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        const auto status = vkfix::lower_attachment_barriers(device,curImg,pImgData,alias_images,dependency);
        if (status != VK_SUCCESS) { vkfix::MultiviewCommands::get().record_error(commandBuffer,status); return true; }
        if (dependency.srcAccessMask || dependency.dstAccessMask) {
            if (curMem) alias_memory.assign(pMemData,pMemData + curMem);
            alias_memory.push_back(dependency); pMemData = alias_memory.data(); curMem = uint32_t(alias_memory.size());
        }
        pImgData = alias_images.data(); curImg = uint32_t(alias_images.size());
    }

    const auto& dt = LayerManager::get().get_dispatch_table(device);
    PFN_vkCmdWaitEvents real_fn = dt.CmdWaitEvents;
    if (real_fn) {
        real_fn(
            commandBuffer,
            eventCount,
            pEvents,
            combinedSrc,
            combinedDst,
            curMem,
            curMem > 0 ? pMemData : nullptr,
            curBuf,
            curBuf > 0 ? pBufData : nullptr,
            curImg,
            curImg > 0 ? pImgData : nullptr
        );
    }
    return true;
}

static VkPipelineStageFlags legacy_endpoint(VkPipelineStageFlags stages, VkAccessFlags access,
                                            VkPipelineStageFlagBits empty_stage) {
    if (!stages) stages = empty_stage;
    return stages == empty_stage && access ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : stages;
}

static void record_legacy_barrier(VkCommandBuffer cmd, PFN_vkCmdPipelineBarrier record, bool legacy_layouts,
                                  const VkDependencyInfo& info, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                                  const VkMemoryBarrier* memory, const VkBufferMemoryBarrier* buffers,
                                  const VkImageMemoryBarrier* images) {
    if (legacy_layouts) {
        LayerManager::get().dispatch_cmd_pipeline_barrier(cmd,src,dst,info.dependencyFlags,
            info.memoryBarrierCount,memory,info.bufferMemoryBarrierCount,buffers,info.imageMemoryBarrierCount,images);
        return;
    }
    auto& optimizer = TBDRBarrierOptimizer::get();
    VkMemoryBarrier transfer_scope{};
    if (info.pNext || (info.memoryBarrierCount && info.pMemoryBarriers->pNext)) {
        optimizer.on_cmd_action(cmd);
    } else if (optimizer.transfer_barrier(cmd, record, src, dst, info.dependencyFlags,
            info.memoryBarrierCount, memory, info.bufferMemoryBarrierCount, info.imageMemoryBarrierCount,
            transfer_scope)) {
        return;
    }
    record(cmd, src, dst, info.dependencyFlags, info.memoryBarrierCount, memory,
           info.bufferMemoryBarrierCount, buffers, info.imageMemoryBarrierCount, images);
}

static void lower_and_record_legacy_barriers(VkCommandBuffer cmd, PFN_vkCmdPipelineBarrier record,
    bool legacy_layouts, const VkDependencyInfo* pDependencyInfo) {

    VkPipelineStageFlags combinedSrc = 0;
    VkPipelineStageFlags combinedDst = 0;

    constexpr uint32_t SBO_LIMIT = 16;

    VkMemoryBarrier sMemBarriers[SBO_LIMIT];
    std::vector<VkMemoryBarrier> hMemBarriers;
    VkMemoryBarrier* v1MemBarriers = sMemBarriers;
    if (pDependencyInfo->memoryBarrierCount > SBO_LIMIT) {
        hMemBarriers.resize(pDependencyInfo->memoryBarrierCount);
        v1MemBarriers = hMemBarriers.data();
    }

    VkBufferMemoryBarrier sBufBarriers[SBO_LIMIT];
    std::vector<VkBufferMemoryBarrier> hBufBarriers;
    VkBufferMemoryBarrier* v1BufBarriers = sBufBarriers;
    if (pDependencyInfo->bufferMemoryBarrierCount > SBO_LIMIT) {
        hBufBarriers.resize(pDependencyInfo->bufferMemoryBarrierCount);
        v1BufBarriers = hBufBarriers.data();
    }

    VkImageMemoryBarrier sImgBarriers[SBO_LIMIT];
    std::vector<VkImageMemoryBarrier> hImgBarriers;
    VkImageMemoryBarrier* v1ImgBarriers = sImgBarriers;
    if (pDependencyInfo->imageMemoryBarrierCount > SBO_LIMIT) {
        hImgBarriers.resize(pDependencyInfo->imageMemoryBarrierCount);
        v1ImgBarriers = hImgBarriers.data();
    }


    vkfix::backend::lower_dependency(*pDependencyInfo, v1MemBarriers, v1BufBarriers,
        v1ImgBarriers, combinedSrc, combinedDst);
    // Legacy barriers need nonzero masks: TOP has an empty source scope,
    // and BOTTOM has an empty destination scope.
    if (combinedSrc == 0) combinedSrc = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (combinedDst == 0) combinedDst = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

    VkAccessFlags src_access = 0, dst_access = 0;
    // Only these endpoint stages need the accumulated access masks.
    if (combinedSrc == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT ||
        combinedDst == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) {
        const auto collect_access = [&](const auto* barriers, uint32_t count) {
            for (uint32_t i = 0; i < count; ++i) {
                src_access |= barriers[i].srcAccessMask;
                dst_access |= barriers[i].dstAccessMask;
            }
        };
        collect_access(v1MemBarriers, pDependencyInfo->memoryBarrierCount);
        collect_access(v1BufBarriers, pDependencyInfo->bufferMemoryBarrierCount);
        collect_access(v1ImgBarriers, pDependencyInfo->imageMemoryBarrierCount);
    }
    combinedSrc = legacy_endpoint(combinedSrc, src_access, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    combinedDst = legacy_endpoint(combinedDst, dst_access, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    record_legacy_barrier(cmd, record, legacy_layouts, *pDependencyInfo, combinedSrc, combinedDst,
                          v1MemBarriers, v1BufBarriers, v1ImgBarriers);
}

bool Synchronization2Module::on_cmd_pipeline_barrier2(
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo* pDependencyInfo,
    VkDevice device,
    const vkfix::policy::ImageCommandPolicy& attachments
) {
    const auto& dt = LayerManager::get().get_dispatch_table(device);
    if (!attachments.legacy_layouts && is_device_native(device)) {
        if (dt.CmdPipelineBarrier2) return false;
        LOGW("synchronization2: device %p claimed native support but dt.CmdPipelineBarrier2 is null, falling back to emulation", device);
    }
    if (!pDependencyInfo || !dt.CmdPipelineBarrier) return true;

    const auto& info = *pDependencyInfo;
    if (info.memoryBarrierCount == 1 && !info.bufferMemoryBarrierCount && !info.imageMemoryBarrierCount) {
        VkMemoryBarrier memory;
        VkPipelineStageFlags src = 0, dst = 0;
        vkfix::backend::lower_dependency(info, &memory, nullptr, nullptr, src, dst);
        src = legacy_endpoint(src, memory.srcAccessMask, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        dst = legacy_endpoint(dst, memory.dstAccessMask, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        record_legacy_barrier(commandBuffer, dt.CmdPipelineBarrier, attachments.legacy_layouts,
                              info, src, dst, &memory, nullptr, nullptr);
    } else {
        lower_and_record_legacy_barriers(commandBuffer, dt.CmdPipelineBarrier, attachments.legacy_layouts, pDependencyInfo);
    }
    return true;
}

bool Synchronization2Module::on_cmd_write_timestamp2(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags2 stage,
    VkQueryPool queryPool,
    uint32_t query
) {
    VkDevice device = LayerManager::get().get_device_for_cmd(commandBuffer);
    if (is_device_native(device)) return false;

    static std::atomic<uint64_t> emulated_write_timestamp2{0};
    const uint64_t ts_index = emulated_write_timestamp2.fetch_add(1, std::memory_order_relaxed) + 1;
    if (ts_index == 1 || (ts_index & 255u) == 0) {
        LOGI("synchronization2: emulated %llu vkCmdWriteTimestamp2 call(s)",
             static_cast<unsigned long long>(ts_index));
    }

    VkPipelineStageFlags flags = vkfix::backend::legacy_stage_mask(stage);
    VkPipelineStageFlagBits singleStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    if (flags & VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) singleStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    else if (flags & VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT) singleStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    else if (flags & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) singleStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    else if (flags & VK_PIPELINE_STAGE_TRANSFER_BIT) singleStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    else if (flags & VK_PIPELINE_STAGE_VERTEX_SHADER_BIT) singleStage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
    else if (flags & VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) singleStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    else {
        uint32_t bit = flags & (-((int32_t)flags));
        if (bit) singleStage = (VkPipelineStageFlagBits)bit;
    }

    const auto& dt = LayerManager::get().get_dispatch_table(device);
    if (dt.CmdWriteTimestamp) {
        dt.CmdWriteTimestamp(commandBuffer, singleStage, queryPool, query);
    }
    return true;
}

// An optional measured repair only takes batches whose scopes can be
// represented by legacy submission on a single physical device.
static bool can_use_legacy_submit(uint32_t count, const VkSubmitInfo2 *submits) {
    for (uint32_t s = 0; s < count; ++s) {
        const auto &batch = submits[s];
        if (batch.pNext || batch.flags) return false;
        for (uint32_t i = 0; i < batch.commandBufferInfoCount; ++i) {
            const auto &command = batch.pCommandBufferInfos[i];
            if (command.pNext || command.deviceMask > 1) return false;
        }
        for (uint32_t i = 0; i < batch.waitSemaphoreInfoCount; ++i) {
            const auto &wait = batch.pWaitSemaphoreInfos[i];
            if (wait.pNext || wait.deviceIndex || !wait.stageMask ||
                vkfix::backend::legacy_stage_mask(wait.stageMask) != wait.stageMask) return false;
        }
        for (uint32_t i = 0; i < batch.signalSemaphoreInfoCount; ++i) {
            const auto &signal = batch.pSignalSemaphoreInfos[i];
            if (signal.pNext || signal.deviceIndex ||
                signal.stageMask != VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) return false;
        }
    }
    return true;
}

bool Synchronization2Module::on_queue_submit2(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2* pSubmits,
    VkFence fence,
    VkResult& outResult
) try {
    VkDevice device = LayerManager::get().get_device_for_queue(queue);
    const bool native_sync2 = is_device_native(device);
    bool emulated_timeline = false;
    if (native_sync2 && pSubmits)
        for (uint32_t s = 0; s < submitCount && !emulated_timeline; ++s) {
            for (uint32_t i = 0; i < pSubmits[s].waitSemaphoreInfoCount && !emulated_timeline; ++i)
                emulated_timeline |= LayerManager::get().is_timeline_semaphore(
                    device, pSubmits[s].pWaitSemaphoreInfos[i].semaphore);
            for (uint32_t i = 0; i < pSubmits[s].signalSemaphoreInfoCount && !emulated_timeline; ++i)
                emulated_timeline |= LayerManager::get().is_timeline_semaphore(
                    device, pSubmits[s].pSignalSemaphoreInfos[i].semaphore);
        }
    const bool measured_fallback = native_sync2 && prefers_legacy_submit(device) &&
        (!submitCount || (pSubmits && can_use_legacy_submit(submitCount, pSubmits)));
    if (native_sync2 && !emulated_timeline && !vkfix::TimelineScheduler::get().active(device)) {
        const auto &dt = LayerManager::get().get_dispatch_table(device);
        if (dt.QueueSubmit2) {
            if (!measured_fallback) return false;
        } else {
            LOGW("synchronization2: device %p claimed native support but dt.QueueSubmit2 is null, "
                 "falling back to emulation",
                 device);
        }
    }

    if (submitCount == 0 || !pSubmits) {
        outResult = LayerManager::get().dispatch_queue_submit(queue, 0, nullptr, fence);
        return true;
    }

    struct SubmitStorage {
        explicit SubmitStorage(std::pmr::memory_resource* memory)
            : waitSemaphores(memory), waitDstStageMask(memory), waitValues(memory),
              commandBuffers(memory), signalSemaphores(memory), signalValues(memory) {}
        std::pmr::vector<VkSemaphore> waitSemaphores;
        std::pmr::vector<VkPipelineStageFlags> waitDstStageMask;
        std::pmr::vector<uint64_t> waitValues;
        std::pmr::vector<VkCommandBuffer> commandBuffers;
        std::pmr::vector<VkSemaphore> signalSemaphores;
        std::pmr::vector<uint64_t> signalValues;
        VkTimelineSemaphoreSubmitInfo timelineInfo{};
        VkProtectedSubmitInfo protectedInfo{};
        bool hasTimelineValues = false;
        bool hasProtected = false;
    };

    // Ordinary frame submits fit in local storage. Larger batches spill to the heap.
    alignas(std::max_align_t) std::byte local[1024];
    std::pmr::monotonic_buffer_resource memory(local, sizeof(local));
    std::pmr::vector<SubmitStorage> storages(&memory);
    storages.reserve(submitCount);
    std::pmr::vector<VkSubmitInfo> v1Submits(submitCount, &memory);
    const bool include_native_values = measured_fallback && LayerManager::get().has_native_timeline_submit(device);

    for (uint32_t s = 0; s < submitCount; ++s) {
        const auto& sub2 = pSubmits[s];
        auto& storage = storages.emplace_back(&memory);

        if (sub2.pWaitSemaphoreInfos && sub2.waitSemaphoreInfoCount > 0) {
            storage.waitSemaphores.reserve(sub2.waitSemaphoreInfoCount);
            storage.waitDstStageMask.reserve(sub2.waitSemaphoreInfoCount);
            storage.waitValues.reserve(sub2.waitSemaphoreInfoCount);
            for (uint32_t i = 0; i < sub2.waitSemaphoreInfoCount; ++i) {
                const auto& w = sub2.pWaitSemaphoreInfos[i];
                storage.waitSemaphores.push_back(w.semaphore);
                VkPipelineStageFlags stage = vkfix::backend::legacy_stage_mask(w.stageMask);
                if (stage == 0) stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                storage.waitDstStageMask.push_back(stage);
                storage.waitValues.push_back(w.value);
                if ((!measured_fallback && w.value != 0) ||
                    LayerManager::get().is_timeline_semaphore(device, w.semaphore)) storage.hasTimelineValues = true;
            }
        }

        if (sub2.pCommandBufferInfos && sub2.commandBufferInfoCount > 0) {
            storage.commandBuffers.reserve(sub2.commandBufferInfoCount);
            for (uint32_t i = 0; i < sub2.commandBufferInfoCount; ++i) {
                storage.commandBuffers.push_back(sub2.pCommandBufferInfos[i].commandBuffer);
            }
        }

        if (sub2.pSignalSemaphoreInfos && sub2.signalSemaphoreInfoCount > 0) {
            storage.signalSemaphores.reserve(sub2.signalSemaphoreInfoCount);
            storage.signalValues.reserve(sub2.signalSemaphoreInfoCount);
            for (uint32_t i = 0; i < sub2.signalSemaphoreInfoCount; ++i) {
                const auto& sig = sub2.pSignalSemaphoreInfos[i];
                storage.signalSemaphores.push_back(sig.semaphore);
                storage.signalValues.push_back(sig.value);
                if ((!measured_fallback && sig.value != 0) ||
                    LayerManager::get().is_timeline_semaphore(device, sig.semaphore)) storage.hasTimelineValues = true;
            }
        }

        auto& sub1 = v1Submits[s];
        sub1.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub1.pNext = sub2.pNext;
        sub1.waitSemaphoreCount = (uint32_t)storage.waitSemaphores.size();
        sub1.pWaitSemaphores = storage.waitSemaphores.data();
        sub1.pWaitDstStageMask = storage.waitDstStageMask.data();
        sub1.commandBufferCount = (uint32_t)storage.commandBuffers.size();
        sub1.pCommandBuffers = storage.commandBuffers.data();
        sub1.signalSemaphoreCount = (uint32_t)storage.signalSemaphores.size();
        sub1.pSignalSemaphores = storage.signalSemaphores.data();

        if (sub2.flags & VK_SUBMIT_PROTECTED_BIT) {
            storage.hasProtected = true;
            storage.protectedInfo.sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO;
            storage.protectedInfo.pNext = sub1.pNext;
            storage.protectedInfo.protectedSubmit = VK_TRUE;
            sub1.pNext = &storage.protectedInfo;
        }

        // Native timeline semaphore waits may have value zero. Include aligned
        // values for measured conversions whenever the driver enabled timeline
        // semaphores. Binary semaphore values in that structure are ignored.
        if (storage.hasTimelineValues || (include_native_values &&
            (!storage.waitValues.empty() || !storage.signalValues.empty()))) {
            storage.timelineInfo.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            storage.timelineInfo.pNext = sub1.pNext;
            storage.timelineInfo.waitSemaphoreValueCount = (uint32_t)storage.waitValues.size();
            storage.timelineInfo.pWaitSemaphoreValues = storage.waitValues.data();
            storage.timelineInfo.signalSemaphoreValueCount = (uint32_t)storage.signalValues.size();
            storage.timelineInfo.pSignalSemaphoreValues = storage.signalValues.data();
            sub1.pNext = &storage.timelineInfo;
        }
    }

    outResult = LayerManager::get().dispatch_queue_submit(queue, (uint32_t)v1Submits.size(), v1Submits.data(), fence);
    static std::atomic<uint64_t> emulated_submits{0};
    const uint64_t submit_index = emulated_submits.fetch_add(1, std::memory_order_relaxed) + 1;
    if (submit_index == 1 || (submit_index & 255u) == 0) {
        LOGI("synchronization2: emulated %llu vkQueueSubmit2 call(s)",
             static_cast<unsigned long long>(submit_index));
    }
    return true;
} catch (const std::bad_alloc&) {
    outResult = VK_ERROR_OUT_OF_HOST_MEMORY;
    return true;
}
