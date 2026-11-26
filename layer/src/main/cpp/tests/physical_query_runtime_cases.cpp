#include "runtime/physical_queries.h"
#include "core/layer_module.h"
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct Provider {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    bool valid = true;
    unsigned module_extensions = 0, feature_pre = 0, feature_post = 0, zero_arrays = 0;
    unsigned feature_resolves = 0, feature_queries = 0;
    VkImageCreateFlags image_flags = 0;
    void* feature_chain = nullptr;
    std::vector<std::string> names;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkPhysicalDevice physical) { auto& p = providers[N]; p.valid &= p.physical == physical; return p; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties* out) { provider<N>(physical); *out = {}; out->apiVersion = N ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0; out->deviceID = N + 17; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL features(VkPhysicalDevice physical, VkPhysicalDeviceFeatures* out) { provider<N>(physical); *out = {}; out->geometryShader = !N; }
template<unsigned N>
VKAPI_ATTR void VKAPI_CALL features2(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* output) {
    auto& p = provider<N>(physical);
    ++p.feature_queries;
    output->features.shaderInt16 = VK_TRUE;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL extensions(VkPhysicalDevice physical, const char*, uint32_t* count, VkExtensionProperties* out) {
    provider<N>(physical); if (!out) { *count = 1; return VK_SUCCESS; } if (!*count) return VK_INCOMPLETE;
    *out = {}; std::strcpy(out->extensionName,VK_KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_EXTENSION_NAME); *count = 1; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL format(VkPhysicalDevice physical, VkFormat, VkFormatProperties* out) { provider<N>(physical); *out = {VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT}; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL format2(VkPhysicalDevice physical, VkFormat, VkFormatProperties2* out) { provider<N>(physical); out->formatProperties = {}; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL image(VkPhysicalDevice physical, VkFormat, VkImageType, VkImageTiling, VkImageUsageFlags, VkImageCreateFlags flags, VkImageFormatProperties* out) {
    auto& p = provider<N>(physical); p.image_flags = flags; *out = {{256,256,1},9,8,VK_SAMPLE_COUNT_1_BIT,1024 * 1024}; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL image2(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2*, VkImageFormatProperties2* out) { provider<N>(physical); out->imageFormatProperties = {}; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL queues(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties* out) {
    auto& p = provider<N>(physical); if (!out) { *count = 1; return; } if (!*count) { ++p.zero_arrays; return; }
    *out = {VK_QUEUE_GRAPHICS_BIT,2,32,{1,1,1}}; *count = 1;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL queues2(VkPhysicalDevice physical, uint32_t* count, VkQueueFamilyProperties2* out) { provider<N>(physical); if (!out) { *count = 1; return; } if (!*count) return; out->queueFamilyProperties = {}; *count = 1; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL memory(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties* out) { provider<N>(physical); *out = {}; out->memoryTypeCount = out->memoryHeapCount = 1; out->memoryTypes[0] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,0}; out->memoryHeaps[0] = {65536,0}; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL memory2(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties2* out) { provider<N>(physical); out->memoryProperties = {}; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL sparse(VkPhysicalDevice physical, VkFormat, VkImageType, VkSampleCountFlagBits, VkImageUsageFlags, VkImageTiling, uint32_t* count, VkSparseImageFormatProperties* out) {
    auto& p = provider<N>(physical); if (!out) { *count = 1; return; } if (!*count) { ++p.zero_arrays; return; }
    *out = {VK_IMAGE_ASPECT_COLOR_BIT,{4,4,1},VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT}; *count = 1;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL sparse2(VkPhysicalDevice physical, const VkPhysicalDeviceSparseImageFormatInfo2*, uint32_t* count, VkSparseImageFormatProperties2* out) { provider<N>(physical); if (!out) { *count = 1; return; } if (!*count) return; out->properties = {}; *count = 1; }
template<unsigned N> void* resolve(void* owner, VkInstance instance, const char* name) {
    auto& p = *static_cast<Provider*>(owner);
    const auto expected_instance = !std::strcmp(name,"vkEnumerateInstanceExtensionProperties") ?
        VK_NULL_HANDLE : p.instance;
    p.valid &= &p == &providers[N] && instance == expected_instance;
    p.names.emplace_back(name);
    if (!std::strcmp(name,"vkGetPhysicalDeviceFeatures2") || !std::strcmp(name,"vkGetPhysicalDeviceFeatures2KHR")) {
        ++p.feature_resolves;
        p.valid &= !std::strcmp(name, N ? "vkGetPhysicalDeviceFeatures2" : "vkGetPhysicalDeviceFeatures2KHR");
        return (void*)features2<N>;
    }
#define ROUTE(vk, fn) if (!std::strcmp(name,vk)) return (void*)fn<N>
    ROUTE("vkGetPhysicalDeviceProperties",properties); ROUTE("vkGetPhysicalDeviceFeatures",features); ROUTE("vkEnumerateDeviceExtensionProperties",extensions);
    ROUTE("vkGetPhysicalDeviceFormatProperties",format); ROUTE("vkGetPhysicalDeviceImageFormatProperties",image); ROUTE("vkGetPhysicalDeviceQueueFamilyProperties",queues);
    ROUTE("vkGetPhysicalDeviceMemoryProperties",memory); ROUTE("vkGetPhysicalDeviceSparseImageFormatProperties",sparse);
    if constexpr (N != 0) {
        ROUTE("vkGetPhysicalDeviceFormatProperties2KHR",format2); ROUTE("vkGetPhysicalDeviceImageFormatProperties2KHR",image2);
        ROUTE("vkGetPhysicalDeviceQueueFamilyProperties2KHR",queues2); ROUTE("vkGetPhysicalDeviceMemoryProperties2KHR",memory2); ROUTE("vkGetPhysicalDeviceSparseImageFormatProperties2KHR",sparse2);
    }
#undef ROUTE
    return nullptr;
}
struct Observer : IVulkanLayerModule {
    Provider& p;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "physical query observer"; }
    void on_enumerate_device_extensions(VkPhysicalDevice physical, std::vector<VkExtensionProperties>& values) override { p.valid &= physical == p.physical; ++p.module_extensions; VkExtensionProperties extension{}; std::strcpy(extension.extensionName,VK_KHR_MAINTENANCE1_EXTENSION_NAME); values.push_back(extension); }
    void on_get_features(VkPhysicalDevice physical, VkPhysicalDeviceFeatures* features) override { p.valid &= physical == p.physical; features->robustBufferAccess = VK_TRUE; }
    void on_pre_get_features2(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* features, void*& data) override { p.valid &= physical == p.physical; ++p.feature_pre; p.feature_chain = features->pNext; features->pNext = nullptr; data = &p; }
    void on_post_get_features2(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* features, void* data) override { p.valid &= physical == p.physical && data == &p; ++p.feature_post; features->pNext = p.feature_chain; }
    void on_get_properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties* properties) override { p.valid &= physical == p.physical; properties->apiVersion = VK_API_VERSION_1_4; }
};
}
void run_physical_query_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {};
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.instance = reinterpret_cast<VkInstance>(uintptr_t(0xd101 + i)); p.physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0xd111 + i));
        std::vector<std::unique_ptr<IVulkanLayerModule>> modules; modules.push_back(std::make_unique<Observer>(p));
        PhysicalQueryContext context; context.instance = p.instance; context.physical = p.physical; context.provider_context = &p; context.resolve = i ? resolve<1> : resolve<0>; context.modules = &modules;
        PhysicalQueries query(context);
        uint32_t count = 0; VkExtensionProperties extension{};
        check(query.extensions(nullptr,&count,nullptr) == VK_SUCCESS && count == 2,
            "physical query runtime merges public module extensions after reading the explicit native provider");
        count = 1; check(query.extensions(nullptr,&count,&extension) == VK_INCOMPLETE && count == 1,
            "physical query runtime preserves extension enumeration capacity and incomplete results");
        const auto hooks = p.module_extensions; count = 1;
        check(query.extensions("native-layer",&count,&extension) == VK_SUCCESS && p.module_extensions == hooks,
            "physical query runtime leaves layer-scoped extension queries on the native boundary");
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        VkPhysicalDeviceFeatures2 feature_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; feature_info.pNext = &timeline;
        auto legacy_context = context;
        legacy_context.query_route = vkfix::NativeQuery2Route::Legacy;
        PhysicalQueries(legacy_context).features2(&feature_info);
        check(feature_info.features.geometryShader == !i && feature_info.features.robustBufferAccess && feature_info.pNext == &timeline && timeline.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES && !timeline.pNext && p.feature_pre == 1 && p.feature_post == 1,
            "physical query runtime runs legacy feature hooks around the supplied provider and restores caller chain links");
        auto routed_context = context;
        routed_context.query_route = i ? vkfix::NativeQuery2Route::Core : vkfix::NativeQuery2Route::KHR;
        VkPhysicalDeviceFeatures2 routed_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        routed_features.pNext = &timeline;
        PhysicalQueries(routed_context).features2(&routed_features);
        check(p.feature_resolves == 1 && p.feature_queries == 2 && routed_features.features.shaderInt16 &&
              routed_features.features.robustBufferAccess && routed_features.pNext == &timeline &&
              p.feature_pre == 2 && p.feature_post == 2,
              "feature promotion and application query reuse the owning provider and run module hooks once");
        VkPhysicalDeviceVulkan12Features aggregate{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        routed_features.pNext = &aggregate;
        PhysicalQueries(routed_context).features2(&routed_features);
        check(aggregate.samplerMirrorClampToEdge && routed_features.pNext == &aggregate && !aggregate.pNext,
              "public aggregate feature aliases use the owning provider's device extension inventory");
        VkPhysicalDeviceProperties properties{}; query.properties(&properties);
        check(properties.apiVersion == VK_API_VERSION_1_4 && properties.deviceID == i + 17,
            "physical query runtime applies public property promotion after the correct instance's raw query");
        VkPhysicalDeviceProperties2 property_output{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        query.properties2(&property_output);
        check(property_output.properties.deviceID == i + 17 && property_output.properties.apiVersion == VK_API_VERSION_1_4,
              "Properties2 fallback reads the owning provider's legacy payload before module promotion");
        VkBaseOutStructure marker{VK_STRUCTURE_TYPE_MAX_ENUM,nullptr}; VkFormatProperties2 format_info{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2}; format_info.pNext = &marker;
        p.names.clear(); query.format2(VK_FORMAT_R8_UNORM,&format_info);
        const auto sampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | (i ? 0u : VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
        check(format_info.formatProperties.linearTilingFeatures == sampled && format_info.formatProperties.bufferFeatures == VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT && format_info.pNext == &marker && p.names[0] == "vkGetPhysicalDeviceFormatProperties2" && p.names[1] == "vkGetPhysicalDeviceFormatProperties2KHR",
            "physical query runtime repairs native query2 payloads and derives legacy transfer bits from native rather than promoted capabilities");
        VkPhysicalDeviceImageFormatInfo2 image_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2}; image_info.format = VK_FORMAT_R8_UNORM; image_info.type = VK_IMAGE_TYPE_2D; image_info.tiling = VK_IMAGE_TILING_OPTIMAL; image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT; image_info.flags = VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT;
        VkImageFormatProperties2 image_output{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2}; image_output.pNext = &marker;
        check(query.image_format2(&image_info,&image_output) == VK_SUCCESS && image_output.imageFormatProperties.maxExtent.width == 256 && image_output.pNext == &marker && image_output.sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2 && image_info.flags == VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT && p.image_flags == (i ? VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT : 0u),
            "physical query runtime lowers singleton image flags on owned input while preserving output headers and native query consistency");
        VkQueueFamilyProperties2 queue{VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2}; queue.pNext = &marker; count = 1;
        query.queue_families2(&count,&queue);
        check(count == 1 && queue.queueFamilyProperties.queueCount == 2 && queue.pNext == &marker && queue.sType == VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
            "physical query runtime packs legacy queue payloads without overwriting array element headers");
        const auto zero_calls = p.zero_arrays; count = 0; const auto old_queue = queue.queueFamilyProperties; query.queue_families2(&count,&queue);
        check(!count && p.zero_arrays == zero_calls && !std::memcmp(&queue.queueFamilyProperties,&old_queue,sizeof old_queue),
            "physical query runtime never converts a zero-capacity nonnull queue output into a count-only request");
        VkPhysicalDeviceMemoryProperties2 memory_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2}; memory_info.pNext = &marker; query.memory2(&memory_info);
        check(memory_info.memoryProperties.memoryHeaps[0].size == 65536 && memory_info.memoryProperties.memoryTypes[0].propertyFlags == VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT && memory_info.pNext == &marker,
            "physical query runtime retains memory property payload repair without modifying caller extension chains");
        VkPhysicalDeviceSparseImageFormatInfo2 sparse_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2}; sparse_info.format = VK_FORMAT_R8_UNORM; sparse_info.type = VK_IMAGE_TYPE_2D; sparse_info.samples = VK_SAMPLE_COUNT_1_BIT; sparse_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkSparseImageFormatProperties2 sparse_output{VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2}; sparse_output.pNext = &marker; count = 1; query.sparse_format2(&sparse_info,&count,&sparse_output);
        check(count == 1 && sparse_output.properties.imageGranularity.width == 4 && sparse_output.pNext == &marker && sparse_output.sType == VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2,
            "physical query runtime preserves sparse-format array headers across native KHR and legacy routes");
        for (const auto route : {vkfix::NativeQuery2Route::Legacy, vkfix::NativeQuery2Route::Core,
                                 vkfix::NativeQuery2Route::KHR}) {
            context.query_route = route;
            PhysicalQueries tracked(context);
            p.names.clear();
            tracked.format2(VK_FORMAT_R8_UNORM,&format_info);
            tracked.image_format2(&image_info,&image_output);
            count = 1; tracked.queue_families2(&count,&queue);
            tracked.memory2(&memory_info);
            count = 1; tracked.sparse_format2(&sparse_info,&count,&sparse_output);
            unsigned core = 0, khr = 0;
            for (const auto& name : p.names) {
                if (name.back() == '2') ++core;
                if (name.size() >= 4 && name.compare(name.size()-4,4,"2KHR") == 0) ++khr;
            }
            check(core == (route == vkfix::NativeQuery2Route::Core ? 5u : 0u) &&
                  khr == (route == vkfix::NativeQuery2Route::KHR ? 5u : 0u),
                  "tracked format, image, queue, memory and sparse queries resolve only the authorized spelling");
        }
        VkExternalBufferProperties external{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES}; external.pNext = &marker; external.externalMemoryProperties.externalMemoryFeatures = ~0u;
        VkPhysicalDeviceExternalBufferInfo external_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO}; query.external_buffer(&external_info,&external);
        check(!external.externalMemoryProperties.externalMemoryFeatures && external.pNext == &marker && external.sType == VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
            "physical query runtime clears unsupported external capability payloads while retaining caller headers");
        VkPhysicalDeviceExternalFenceInfo fence_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO};
        VkExternalFenceProperties fence{VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES};
        VkPhysicalDeviceExternalSemaphoreInfo semaphore_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
        VkExternalSemaphoreProperties semaphore{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        const char* commands[] = {"vkGetPhysicalDeviceExternalBufferPropertiesKHR",
                                  "vkGetPhysicalDeviceExternalFencePropertiesKHR",
                                  "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR"};
        using Route = vkfix::NativeQuery2Route;
        for (unsigned enabled = 0; enabled < 3; ++enabled) {
            context.external_memory = enabled == 0 ? Route::KHR : Route::Legacy;
            context.external_fence = enabled == 1 ? Route::KHR : Route::Legacy;
            context.external_semaphore = enabled == 2 ? Route::KHR : Route::Legacy;
            PhysicalQueries tracked(context);
            p.names.clear();
            tracked.external_buffer(&external_info,&external);
            tracked.external_fence(&fence_info,&fence);
            tracked.external_semaphore(&semaphore_info,&semaphore);
            check(p.names == std::vector<std::string>{commands[enabled]},
                  "external queries resolve only the individually enabled capability extension");
        }
    }
    check(providers[0].valid && providers[1].valid,
        "physical query runtime resolves only the supplied provider, instance and physical-device identity");
}
