#include "device_lifecycle.h"
#include "device_repairs.h"
#include "policy/image_commands.h"
#include "state/device_state.h"
#include "state/execution_state.h"
#include "state/shader_device_state.h"
#include "state/swapchain_state.h"
#include "core/layer_module.h"
#include "core/promoted_features.h"
#include "core/feature_request_validation.h"
#include "core/extension_dependencies.h"
#include "core/native_instance_state.h"
#include "core/public_proc_state.h"
#include "core/device_group_routes.h"
#include "core/timeline_scheduler.h"
#include "backend/timeline_dispatch.h"
#include "core/driver_trust.h"
#include "core/discard_state_repair.h"
#include "core/multiview_commands.h"
#include "core/image_type_copy.h"
#include "core/multiview_pipelines.h"
#include "core/multiview_pipeline_layouts.h"
#include "core/multiview_descriptors.h"
#include "core/multiview_attachments.h"
#include "core/shader_module_cache.h"
#include "pipeline_cache_manager.h"
#include "core/renderdoc_manager.h"
#include "core/multiview_render_pass.h"
#include "core/image_slice_copy_repair.h"
#include "core/tbdr_barrier_optimizer.h"
#include "core/vk_pnext.h"
#include "shader/shader_rewriter.h"
#include "modules/vulkan_1_1/descriptor_update_template.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace vkfix::runtime {
VkResult DeviceLifecycle::create(
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice
) {
    const auto physicalDevice = context_.physical;
    const auto nativeInstance = context_.instance;
    PFN_vkCreateDevice real_fn =
        context_.instance_function<PFN_vkCreateDevice>("vkCreateDevice");
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    if (!pCreateInfo) return real_fn(physicalDevice, pCreateInfo, pAllocator, pDevice);

    const auto feature_status = vkfix::validate_device_features(physicalDevice, *pCreateInfo,
                                                              context_.public_features);
    if (feature_status != VK_SUCCESS) {
        if (pDevice) *pDevice = VK_NULL_HANDLE;
        return feature_status;
    }
    const auto* dynamicRendering = vku::find_pnext<VkPhysicalDeviceDynamicRenderingFeatures>(
        pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES);
    const auto* features13 = vku::find_pnext<VkPhysicalDeviceVulkan13Features>(
        pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    const bool requestedDynamicRendering = (dynamicRendering && dynamicRendering->dynamicRendering) ||
        (features13 && features13->dynamicRendering);

    VkDeviceCreateInfo modCreateInfo = *pCreateInfo;
    VkPhysicalDeviceFeatures modFeatures{};
    bool has_mod_features = false;
    if (pCreateInfo->pEnabledFeatures != NULL) {
        modFeatures = *pCreateInfo->pEnabledFeatures;
        modCreateInfo.pEnabledFeatures = &modFeatures;
        has_mod_features = true;
    }

    std::vector<const char*> enabledExtensions;
    if (pCreateInfo->enabledExtensionCount > 0 && pCreateInfo->ppEnabledExtensionNames != NULL) {
        enabledExtensions.assign(
            pCreateInfo->ppEnabledExtensionNames,
            pCreateInfo->ppEnabledExtensionNames + pCreateInfo->enabledExtensionCount
        );
    }

    const auto owner = native_physical_query_context(physicalDevice);
    const auto route = owner ? std::optional(owner->query2) : std::nullopt;
    const auto features2 = backend::resolve_physical_query<PFN_vkGetPhysicalDeviceFeatures2>(
        route, [&](const char* name) { return context_.instance_function<PFN_vkGetPhysicalDeviceFeatures2>(name); },
        "vkGetPhysicalDeviceFeatures2", "vkGetPhysicalDeviceFeatures2KHR");
    const auto properties2 = backend::resolve_physical_query<PFN_vkGetPhysicalDeviceProperties2>(
        route, [&](const char* name) { return context_.instance_function<PFN_vkGetPhysicalDeviceProperties2>(name); },
        "vkGetPhysicalDeviceProperties2", "vkGetPhysicalDeviceProperties2KHR");
    const auto properties = context_.instance_function<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
    const auto enumerate = context_.instance_function<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
    PromotedDeviceFeatures promotedFeatures(physicalDevice, modCreateInfo, enabledExtensions,
        {features2, features2 ? nullptr : context_.instance_function<PFN_vkGetPhysicalDeviceFeatures>("vkGetPhysicalDeviceFeatures"),
         properties, enumerate, properties2});
    if (promotedFeatures.result() != VK_SUCCESS) {
        if (pDevice) *pDevice = VK_NULL_HANDLE;
        return promotedFeatures.result();
    }
    bool requested_multiview = false;
    if (auto* mv = vku::find_pnext<VkPhysicalDeviceMultiviewFeatures>(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES))
        requested_multiview = mv->multiview;
    if (auto* v11 = vku::find_pnext<VkPhysicalDeviceVulkan11Features>(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES))
        requested_multiview |= v11->multiview;
    if (!has_mod_features && modCreateInfo.pEnabledFeatures) {
        modFeatures = *modCreateInfo.pEnabledFeatures;
        modCreateInfo.pEnabledFeatures = &modFeatures;
        has_mod_features = true;
    }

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
            (*context_.modules)[i]->on_pre_create_device(physicalDevice, &modCreateInfo, has_mod_features ? &modFeatures : nullptr, enabledExtensions, user_data[i]);
        }
    }

    vkfix::ExtensionEnvironment environment;
    if (auto context = vkfix::native_state_for_physical(physicalDevice)) {
        environment.instance_api = context->instance_api;
        environment.enabled_instance = context->enabled_extensions;
    }
    VkPhysicalDeviceProperties nativeProperties{};
    if (properties) {
        properties(physicalDevice, &nativeProperties);
        environment.device_api = nativeProperties.apiVersion;
        if (auto context = vkfix::native_state_for_physical(physicalDevice))
            environment.device_api = std::min(environment.device_api, context->target_api);
    }
    VkResult res = VK_SUCCESS;
    auto gatherExtensions = [&](const char *layer) {
        if (!enumerate) return VK_ERROR_INITIALIZATION_FAILED;
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            uint32_t count = 0;
            VkResult status = enumerate(physicalDevice, layer, &count, nullptr);
            if (status != VK_SUCCESS) return status;
            std::vector<VkExtensionProperties> available(count);
            status = count ? enumerate(physicalDevice, layer, &count, available.data()) : VK_SUCCESS;
            if (status == VK_INCOMPLETE) continue;
            if (status != VK_SUCCESS) return status;
            for (uint32_t i = 0; i < count; ++i) environment.available.insert(available[i].extensionName);
            return VK_SUCCESS;
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    const auto nativeContext = vkfix::native_state_for_physical(physicalDevice);
    const bool enableCore11Routes = nativeContext &&
        nativeContext->public_api >= VK_API_VERSION_1_1 && environment.device_api < VK_API_VERSION_1_1;
    const bool enableRenderPass2Route = context_.renderpass2_module && context_.renderpass2_module->is_enabled() &&
        nativeContext && nativeContext->public_api >= VK_API_VERSION_1_2 &&
        environment.device_api < VK_API_VERSION_1_2;
    const bool enableDynamicDepthResolve = requestedDynamicRendering && environment.device_api < VK_API_VERSION_1_2;
    // Core 1.1 callers need promoted command extensions even when they did not
    // spell out any KHR names in VkDeviceCreateInfo.
    if (!enabledExtensions.empty() || enableCore11Routes || enableRenderPass2Route || enableDynamicDepthResolve) {
        res = gatherExtensions(nullptr);
        // Device layers are superseded; enabled layers belong to the instance.
        // Never read the legacy VkDeviceCreateInfo layer-name fields.
        if (auto context = vkfix::native_state_for_physical(physicalDevice))
            for (const auto &layer : context->enabled_layers) {
                if (res != VK_SUCCESS) break;
                res = gatherExtensions(layer.c_str());
            }
    }
    if (res == VK_SUCCESS && enableCore11Routes) {
        auto routes = vkfix::vulkan11_device_extensions(nativeContext->public_api, environment);
        enabledExtensions.insert(enabledExtensions.end(), routes.begin(), routes.end());
    }
    const auto enableOptionalRoute = [&](bool requested, const char* extension) {
        if (res != VK_SUCCESS || !requested || !environment.available.count(extension)) return;
        auto candidate = enabledExtensions;
        candidate.push_back(extension);
        // An unavailable optional prerequisite must leave the emulation route
        // usable instead of making otherwise valid device creation fail.
        if (vkfix::close_extension_dependencies(candidate, environment).result == VK_SUCCESS)
            enabledExtensions.push_back(extension);
    };
    enableOptionalRoute(enableRenderPass2Route, VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
    enableOptionalRoute(enableDynamicDepthResolve, VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
    auto dependencyPlan = res == VK_SUCCESS
                              ? vkfix::close_extension_dependencies(enabledExtensions, environment)
                              : vkfix::ExtensionDependencyPlan{};
    if (res == VK_SUCCESS) res = dependencyPlan.result;
    VkDeviceGroupDeviceCreateInfo group_storage{};
    if (res == VK_SUCCESS) {
        const bool nativeGroup = environment.device_api >= VK_API_VERSION_1_1 ||
            std::any_of(dependencyPlan.names.begin(),dependencyPlan.names.end(),
                [](const char* name) { return strcmp(name,VK_KHR_DEVICE_GROUP_EXTENSION_NAME) == 0; });
        res = vkfix::prepare_device_group_creation(nativeInstance,physicalDevice,*pCreateInfo,modCreateInfo,nativeGroup,group_storage);
    }
    if (res == VK_SUCCESS) {
        modCreateInfo.enabledExtensionCount = uint32_t(dependencyPlan.names.size());
        modCreateInfo.ppEnabledExtensionNames = dependencyPlan.names.empty() ? nullptr : dependencyPlan.names.data();
        res = real_fn(physicalDevice, &modCreateInfo, pAllocator, pDevice);
        if (res == VK_SUCCESS && pDevice && *pDevice) {
            res = vkfix::remember_public_device(*pDevice, nativeInstance, *pCreateInfo);
            if (res != VK_SUCCESS) {
                if (auto destroy = context_.device_function<PFN_vkDestroyDevice>(*pDevice,"vkDestroyDevice"))
                    destroy(*pDevice, pAllocator);
                *pDevice = VK_NULL_HANDLE;
            }
        }
    } else {
        LOGE("vkCreateDevice: native input/dependency preparation failed (%d): %s", res, dependencyPlan.missing.c_str());
        if (pDevice) *pDevice = VK_NULL_HANDLE;
    }

    for (size_t i = 0; i < mod_count; i++) {
        if ((*context_.modules)[i]->is_enabled()) {
            (*context_.modules)[i]->on_post_create_device(physicalDevice, (res == VK_SUCCESS && pDevice) ? *pDevice : VK_NULL_HANDLE, res, user_data[i]);
        }
    }

    if (res == VK_SUCCESS && pDevice && *pDevice != VK_NULL_HANDLE && context_.timeline_module && context_.timeline_module->is_enabled() && !context_.timeline_module->is_device_native(*pDevice)) {
        auto aggregate = vku::find_pnext<VkPhysicalDeviceVulkan12Features>(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
        auto feature = vku::find_pnext<VkPhysicalDeviceTimelineSemaphoreFeatures>(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES);
        auto mode = getenv("VULKAN_FIX_TIMELINE_ASYNC");
        if (((aggregate && aggregate->timelineSemaphore) || (feature && feature->timelineSemaphore)) && (!mode || strcmp(mode,"0"))) {
            auto started = context_.scheduler->start(*pDevice, modCreateInfo,
                vkfix::backend::load_timeline_dispatch(*pDevice,context_.resolve_device,context_.provider_context));
            if (started != VK_SUCCESS) {
                for (auto& module : *context_.modules) if (module->is_enabled()) module->on_destroy_device(*pDevice);
                if (auto destroy = context_.device_function<PFN_vkDestroyDevice>(*pDevice,"vkDestroyDevice")) destroy(*pDevice,pAllocator);
                vkfix::forget_public_device(*pDevice);
                *pDevice=VK_NULL_HANDLE;
                return started;
            }
        }
    }
    if (res == VK_SUCCESS && pDevice && *pDevice != VK_NULL_HANDLE) {
        context_.identities->enable_compatibility(*pDevice);
        context_.execution->remember_device(*pDevice);
        context_.device_count->fetch_add(1, std::memory_order_relaxed);
        context_.identities->remember(*pDevice,physicalDevice);
        const auto inheritedAllocator = vkfix::native_instance_allocation_callbacks(nativeInstance);
        context_.initialize_dispatch(context_.owner,*pDevice, environment.device_api, dependencyPlan.names,
            pAllocator ? pAllocator : inheritedAllocator ? &*inheritedAllocator : nullptr);
        RenderDocManager::get().on_device_created(*pDevice, nativeInstance);
        context_.update_bypass(context_.owner,*pDevice);
        if (auto& cache = PipelineCacheManager::get(); properties && cache.is_enabled()) {
            cache.init_for_device(
                backend::load_pipeline_cache_dispatch(*pDevice, context_.resolve_device, context_.provider_context),
                nativeProperties);
        }

        // Device core functionality is bounded by the application's actual
        // native API target as well as the physical device's supported version.
        // Extensions below are taken only from the native enablement plan.
        const uint32_t api_version = environment.device_api;
        const uint32_t spirv_version = ShaderRewriter::api_version_to_spirv(api_version);
        context_.shaders->set_version(*pDevice, spirv_version);
        const auto shader_routes = context_.native_dispatch(context_.owner,*pDevice)->capabilities.shader_routes();
        context_.shaders->set_routes(*pDevice,shader_routes,requested_multiview && !(shader_routes & vkfix::NativeMultiview));
        const auto shader_state = context_.shaders->get(*pDevice);
        if (policy::image_command_policy(shader_state.max_spirv_version,shader_state.native_routes,shader_state.software_multiview).legacy_layouts && context_.template_module && context_.template_module->is_enabled())
            static_cast<DescriptorUpdateTemplateModule*>(context_.template_module)->set_native_route(*pDevice,false);
        // Probe the native boundary before taking metadata locks. A private
        // native device avoids renderer recursion and the application's queues.
        const vkfix::NativeDriverProbes probes(nativeInstance, physicalDevice, context_.instance_proc);
        const auto repair_plan = vkfix::runtime::prepare_startup_repairs(
            [&](vkfix::DriverProbe probe) { return probes.measure(probe); },
            {getenv("VULKAN_FIX_DEDUP_SAMPLER_ALIASES"),getenv("VULKAN_FIX_PRUNE_UNUSED_UNIFORM_MEMBERS")});
        const auto& sampler_aliases = repair_plan.sampler_aliases;
        const auto& large_uniform = repair_plan.large_uniform;
        const auto& msaa_array_resolve = repair_plan.msaa_array_resolve;
        const bool repair_sampler_aliases = repair_plan.policy.sampler_aliases.enabled;
        const bool repair_large_uniform = repair_plan.policy.uniform_members.enabled;
        LOGI("Driver probe sampler aliases: %s (%s); repair=%u",
             vkfix::driver_probe_verdict_name(sampler_aliases.verdict),
             sampler_aliases.detail.c_str(), unsigned(repair_sampler_aliases));
        LOGI("Driver probe large UBO: %s (%s); repair=%u",
             vkfix::driver_probe_verdict_name(large_uniform.verdict),
             large_uniform.detail.c_str(), unsigned(repair_large_uniform));
        LOGI("Driver probe MSAA array resolve: %s (%s)",
             vkfix::driver_probe_verdict_name(msaa_array_resolve.verdict), msaa_array_resolve.detail.c_str());
        context_.shaders->set_broadcast(*pDevice, promotedFeatures.broadcast_support());
        context_.repairs->remember(*pDevice,repair_plan.policy);
        if (repair_sampler_aliases) LOGI("Measured driver repair: sampler alias deduplication enabled");
        if (repair_large_uniform) LOGI("Measured driver repair: unused large UBO member pruning enabled");
        vkfix::DiscardStateRepair::get().configure_device(nativeInstance, physicalDevice,
            context_.instance_proc, *pDevice, *pCreateInfo);
        LOGI("Created logical device %p (driver api 0x%x, max SPIR-V %s)",
             *pDevice, api_version, ShaderRewriter::spirv_version_string(spirv_version));
    }

    return res;
}

void DeviceLifecycle::destroy(
    VkDevice device,
    const VkAllocationCallbacks* pAllocator
) {
    context_.scheduler->stop(device);
    vkfix::MultiviewCommands::get().forget_device(device);
    vkfix::ImageTypeCopy::get().forget_device(device);
    // Private pipeline callbacks need live module state and dispatch tables.
    vkfix::MultiviewPipelines::get().forget_device(device);
    vkfix::MultiviewPipelineLayouts::get().forget_device(device);
    vkfix::MultiviewDescriptors::get().forget_device(device);
    vkfix::MultiviewAttachments::get().forget_device(device);
    if (context_.swapchains) context_.swapchains->forget_device(device);
    vkfix::ShaderModuleCache::get().forget_device(device);
    PipelineCacheManager::get().on_destroy_device(device);
    RenderDocManager::get().on_device_destroyed(device);
    context_.device_count->fetch_sub(1, std::memory_order_relaxed);
    context_.remove_dispatch(context_.owner,device);
    context_.identities->forget(device);

    const auto retired_commands = context_.execution->forget_device(device);
    for (auto cmd : retired_commands) TBDRBarrierOptimizer::get().on_cmd_free(cmd);

    {
        for (auto& mod : *context_.modules) {
            if (mod->is_enabled()) {
                mod->on_destroy_device(device);
            }
        }
    }

    context_.identities->disable_compatibility(device);

    context_.shaders->forget(device);

    context_.repairs->forget(device);

    // Internal passes can outlive the application's render-pass handle through
    // pipeline/command-buffer snapshots. Retire them while the device is live.
    vkfix::MultiviewRenderPasses::get().forget_device(device);
    vkfix::ImageSliceCopyRepair::get().forget_device(device);
    vkfix::DiscardStateRepair::get().forget_device(device);
    PFN_vkDestroyDevice real_fn =
        context_.device_function<PFN_vkDestroyDevice>(device,"vkDestroyDevice");
    if (real_fn) {
        real_fn(device, pAllocator);
    }
    vkfix::forget_public_device(device);
}
}
