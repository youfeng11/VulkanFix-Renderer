#include "runtime/host_sync_resources.h"
#include "runtime/query_resources.h"
#include "runtime/sampler_resources.h"
#include "core/layer_module.h"
#include "core/vk_pnext.h"
#include <array>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {
constexpr uint64_t initial = (1ull << 40) + 13;
const auto semaphore_handle = (VkSemaphore)uint64_t(0xc17700000055ull);
const auto sampler_handle = (VkSampler)uint64_t(0xc18800000055ull);
const auto query_handle = (VkQueryPool)uint64_t(0xc19900000055ull);
struct Provider {
    VkDevice device{};
    vkfix::backend::DeviceDispatchTable* native = nullptr;
    const VkAllocationCallbacks* allocator = nullptr;
    const void* application_chain = nullptr;
    bool valid = true, fail_create = false, post_oom = false, native_timeline = false, handled = false;
    unsigned semaphore_creates = 0, semaphore_destroys = 0, pre = 0, post = 0, counter_calls = 0, wait_calls = 0, signal_calls = 0;
    unsigned sampler_creates = 0, sampler_destroys = 0, conversion_creates = 0, conversion_destroys = 0, query_resets = 0, module_resets = 0, event_calls = 0, fence_calls = 0, query_calls = 0;
    unsigned dispatch_lookups = 0;
    std::vector<std::string> events, names;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkDevice device, const VkAllocationCallbacks* allocator = nullptr, bool check_allocator = false) {
    auto& p = providers[N]; p.valid &= device == p.device && (!check_allocator || allocator == p.allocator); return p;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_semaphore(VkDevice device, const VkSemaphoreCreateInfo* info, const VkAllocationCallbacks* allocator, VkSemaphore* semaphore) {
    auto& p = provider<N>(device,allocator,true); ++p.semaphore_creates; p.events.push_back("native:create");
    if (p.native_timeline) p.valid &= info->pNext == p.application_chain && vku::has_pnext(info->pNext,VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
    else p.valid &= !vku::has_pnext(info->pNext,VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) && info->pNext != p.application_chain;
    *semaphore = semaphore_handle; return p.fail_create ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_semaphore(VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device,allocator,true); ++p.semaphore_destroys; p.events.push_back("native:destroy"); p.valid &= semaphore == semaphore_handle;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL counter(VkDevice device, VkSemaphore semaphore, uint64_t* value) { auto& p = provider<N>(device); ++p.counter_calls; p.valid &= semaphore == semaphore_handle; *value = initial; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL wait(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout) { auto& p = provider<N>(device); ++p.wait_calls; p.valid &= timeout == 123456 && info->semaphoreCount == 1 && info->pValues[0] == initial; return VK_TIMEOUT; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL signal(VkDevice device, const VkSemaphoreSignalInfo* info) { auto& p = provider<N>(device); ++p.signal_calls; p.valid &= info->value == initial; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_sampler(VkDevice device, const VkSamplerCreateInfo* info, const VkAllocationCallbacks* allocator, VkSampler* sampler) { auto& p = provider<N>(device,allocator,true); ++p.sampler_creates; p.valid &= !info->anisotropyEnable && info->maxAnisotropy == 1; *sampler = sampler_handle; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_sampler(VkDevice device, VkSampler sampler, const VkAllocationCallbacks* allocator) { auto& p = provider<N>(device,allocator,true); ++p.sampler_destroys; p.valid &= sampler == sampler_handle; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_conversion(VkDevice device, const VkSamplerYcbcrConversionCreateInfo* info, const VkAllocationCallbacks* allocator, VkSamplerYcbcrConversion* conversion) { auto& p = provider<N>(device,allocator,true); ++p.conversion_creates; p.valid &= info->format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM; *conversion = (VkSamplerYcbcrConversion)uint64_t(0xc144); return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_conversion(VkDevice device, VkSamplerYcbcrConversion conversion, const VkAllocationCallbacks* allocator) { auto& p = provider<N>(device,allocator,true); ++p.conversion_destroys; p.valid &= conversion == (VkSamplerYcbcrConversion)uint64_t(0xc144); }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_fence(VkDevice device, const VkFenceCreateInfo* info, const VkAllocationCallbacks* allocator, VkFence* fence) { auto& p = provider<N>(device,allocator,true); ++p.fence_calls; p.valid &= info->flags == VK_FENCE_CREATE_SIGNALED_BIT; *fence = (VkFence)uint64_t(0xc166); return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL reset_fences(VkDevice device, uint32_t count, const VkFence* fences) { auto& p = provider<N>(device); ++p.fence_calls; p.valid &= count == 1 && fences[0] == (VkFence)uint64_t(0xc166); return VK_ERROR_DEVICE_LOST; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_fence(VkDevice device, VkFence fence, const VkAllocationCallbacks* allocator) { auto& p = provider<N>(device,allocator,true); ++p.fence_calls; p.valid &= fence == (VkFence)uint64_t(0xc166); }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_event(VkDevice device, const VkEventCreateInfo*, const VkAllocationCallbacks* allocator, VkEvent* event) { ++provider<N>(device,allocator,true).event_calls; *event = (VkEvent)uint64_t(0xc155); return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL event_status(VkDevice device, VkEvent event) { auto& p = provider<N>(device); ++p.event_calls; p.valid &= event == (VkEvent)uint64_t(0xc155); return VK_EVENT_SET; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL set_event(VkDevice device, VkEvent) { ++provider<N>(device).event_calls; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL reset_event(VkDevice device, VkEvent) { ++provider<N>(device).event_calls; return VK_ERROR_DEVICE_LOST; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_event(VkDevice device, VkEvent, const VkAllocationCallbacks* allocator) { ++provider<N>(device,allocator,true).event_calls; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_query(VkDevice device, const VkQueryPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkQueryPool* pool) { auto& p = provider<N>(device,allocator,true); ++p.query_calls; p.valid &= info->queryType == VK_QUERY_TYPE_TIMESTAMP && info->queryCount == 4; *pool = query_handle; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL reset_query(VkDevice device, VkQueryPool pool, uint32_t first, uint32_t count) { auto& p = provider<N>(device); ++p.query_resets; p.valid &= pool == query_handle && first == 1 && count == 2; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL query_results(VkDevice device, VkQueryPool pool, uint32_t first, uint32_t count, size_t bytes, void* data, VkDeviceSize stride, VkQueryResultFlags flags) { auto& p = provider<N>(device); ++p.query_calls; p.valid &= pool == query_handle && first == 1 && count == 2 && bytes == 32 && stride == 16 && flags == (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT); static_cast<uint64_t*>(data)[0] = initial; return VK_NOT_READY; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_query(VkDevice device, VkQueryPool pool, const VkAllocationCallbacks* allocator) { auto& p = provider<N>(device,allocator,true); ++p.query_calls; p.valid &= pool == query_handle; }
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CreateSemaphore = create_semaphore<N>; t.DestroySemaphore = destroy_semaphore<N>; t.GetSemaphoreCounterValue = counter<N>; t.WaitSemaphores = wait<N>; t.SignalSemaphore = signal<N>;
    t.CreateSampler = create_sampler<N>; t.DestroySampler = destroy_sampler<N>;
    t.CreateFence = create_fence<N>; t.ResetFences = reset_fences<N>; t.DestroyFence = destroy_fence<N>;
    t.CreateEvent = create_event<N>; t.GetEventStatus = event_status<N>; t.SetEvent = set_event<N>; t.ResetEvent = reset_event<N>; t.DestroyEvent = destroy_event<N>;
    t.CreateQueryPool = create_query<N>; t.ResetQueryPool = reset_query<N>; t.GetQueryPoolResults = query_results<N>; t.DestroyQueryPool = destroy_query<N>; return t;
}
void* resolve(void* owner, VkDevice device, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; p.names.emplace_back(name); bool first = device == providers[0].device;
#define CORE(vk, fn) if (!std::strcmp(name,vk)) return first ? (void*)fn<0> : (void*)fn<1>
    CORE("vkGetSemaphoreCounterValue",counter); CORE("vkWaitSemaphores",wait); CORE("vkSignalSemaphore",signal); CORE("vkResetQueryPoolEXT",reset_query);
    CORE("vkCreateSamplerYcbcrConversionKHR",create_conversion); CORE("vkDestroySamplerYcbcrConversionKHR",destroy_conversion);
#undef CORE
    return nullptr;
}
struct Observer : IVulkanLayerModule {
    Provider& p;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "auxiliary resource observer"; }
    bool is_device_native(VkDevice device) override { p.valid &= device == p.device; return p.native_timeline; }
    void on_pre_create_semaphore(VkDevice device, VkSemaphoreCreateInfo& info, void*& data) override {
        p.valid &= device == p.device; ++p.pre; p.events.push_back("module:pre"); data = &p;
        if (p.native_timeline) return;
        auto* type = vku::find_pnext_mut<VkSemaphoreTypeCreateInfo>(info.pNext,VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
        p.valid &= type && type->initialValue == initial && info.pNext != p.application_chain;
        vku::unlink_pnext(info.pNext,VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
    }
    void on_post_create_semaphore(VkDevice device, const VkSemaphoreCreateInfo* info, VkResult result, VkSemaphore semaphore, void* data) override {
        p.valid &= device == p.device && data == &p && info->pNext == p.application_chain &&
            (p.fail_create ? result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !semaphore : result == VK_SUCCESS && semaphore == semaphore_handle);
        ++p.post; p.events.push_back("module:post"); if (p.post_oom) throw std::bad_alloc();
    }
    void on_destroy_semaphore(VkDevice device, VkSemaphore semaphore) override { p.valid &= device == p.device && semaphore == semaphore_handle; p.events.push_back("module:destroy"); }
    bool on_get_semaphore_counter_value(VkDevice device, VkSemaphore, uint64_t* value, VkResult& result) override { p.valid &= device == p.device; if (!p.handled) return false; *value = initial + 1; result = VK_SUCCESS; return true; }
    bool on_wait_semaphores(VkDevice device, const VkSemaphoreWaitInfo*, uint64_t, VkResult& result) override { p.valid &= device == p.device; result = VK_TIMEOUT; return p.handled; }
    bool on_signal_semaphore(VkDevice device, const VkSemaphoreSignalInfo*, VkResult& result) override { p.valid &= device == p.device; result = VK_ERROR_DEVICE_LOST; return p.handled; }
    bool is_timeline_semaphore(VkDevice device, VkSemaphore semaphore) override { p.valid &= device == p.device; return semaphore == semaphore_handle; }
    void on_pre_create_sampler(VkDevice device, VkSamplerCreateInfo& info) override { p.valid &= device == p.device; info.anisotropyEnable = VK_FALSE; info.maxAnisotropy = 1; }
    bool on_reset_query_pool(VkDevice device, VkQueryPool, uint32_t, uint32_t) override { p.valid &= device == p.device; ++p.module_resets; return p.handled; }
};
}
void run_auxiliary_resource_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {};
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()}; VkAllocationCallbacks allocator{};
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xc101 + i)); p.allocator = i ? nullptr : &allocator; p.native = &native[i];
        Observer observer(p); HostSyncDevice host; host.device = p.device; host.timeline_module = &observer; host.resolve = resolve; host.resolver_context = &p;
        host.dispatch_owner = &p; host.lookup_dispatch = [](void* owner, VkDevice device) -> const vkfix::backend::DeviceDispatchTable* { auto& p = *static_cast<Provider*>(owner); p.valid &= p.device == device; ++p.dispatch_lookups; return p.native; };
        HostSyncResources sync(host);
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO}; type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE; type.initialValue = initial;
        VkExportSemaphoreCreateInfo exported{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO}; exported.pNext = &type; p.application_chain = &exported;
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; info.pNext = &exported; VkSemaphore semaphore{};
        check(sync.create_semaphore(&info,p.allocator,&semaphore) == VK_SUCCESS && semaphore == semaphore_handle && p.events == std::vector<std::string>{"module:pre","native:create","module:post"} && exported.pNext == &type && type.initialValue == initial,
            "auxiliary resource runtime gives timeline hooks an owned chain while post-hooks retain the original request and 64-bit initial value");
        p.events.clear(); sync.destroy_semaphore(semaphore,p.allocator);
        check(p.events == std::vector<std::string>{"module:destroy","native:destroy"},
            "auxiliary resource runtime retires timeline bookkeeping before native semaphore destruction");
        p.post_oom = true; const auto destroyed = p.semaphore_destroys;
        check(sync.create_semaphore(&info,p.allocator,&semaphore) == VK_ERROR_OUT_OF_HOST_MEMORY && !semaphore && p.semaphore_destroys == destroyed + 1 && exported.pNext == &type,
            "auxiliary resource runtime rolls back successful native semaphore creation with its allocator after a post-hook allocation failure");
        p.post_oom = false; p.fail_create = true;
        check(sync.create_semaphore(&info,p.allocator,&semaphore) == VK_ERROR_OUT_OF_DEVICE_MEMORY && p.semaphore_destroys == destroyed + 1,
            "auxiliary resource runtime never destroys undefined output from failed native semaphore creation");
        p.fail_create = false; p.native_timeline = true;
        check(sync.create_semaphore(&info,p.allocator,&semaphore) == VK_SUCCESS && sync.native_timeline() && sync.is_timeline(semaphore) && !sync.is_timeline(VK_NULL_HANDLE),
            "auxiliary resource runtime keeps native timeline input chains and device-specific timeline classification");
        sync.destroy_semaphore(semaphore,p.allocator);
        uint64_t value = 0; VkSemaphoreWaitInfo waits{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO}; waits.semaphoreCount = 1; waits.pSemaphores = &semaphore_handle; waits.pValues = &initial;
        VkSemaphoreSignalInfo signal_info{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO}; signal_info.semaphore = semaphore_handle; signal_info.value = initial;
        p.handled = true; const auto before_handled = p.dispatch_lookups;
        check(sync.counter(semaphore_handle,&value) == VK_SUCCESS && value == initial + 1 && sync.wait(&waits,123456) == VK_TIMEOUT && sync.signal(&signal_info) == VK_ERROR_DEVICE_LOST && !p.counter_calls && !p.wait_calls && !p.signal_calls && p.names.empty() && p.dispatch_lookups == before_handled,
            "auxiliary resource runtime returns handled timeline results without reaching native functions or the resolver");
        p.handled = false;
        check(sync.counter(semaphore_handle,&value) == VK_SUCCESS && value == initial && sync.wait(&waits,123456) == VK_TIMEOUT && sync.signal(&signal_info) == VK_SUCCESS && p.counter_calls == 1 && p.wait_calls == 1 && p.signal_calls == 1 && p.names.empty(),
            "auxiliary resource runtime uses cached native timeline routes with unchanged values and timeouts");
        native[i].GetSemaphoreCounterValue = nullptr; native[i].WaitSemaphores = nullptr; native[i].SignalSemaphore = nullptr;
        sync.counter(semaphore_handle,&value); sync.wait(&waits,123456); sync.signal(&signal_info);
        check(p.names == std::vector<std::string>{"vkGetSemaphoreCounterValueKHR","vkGetSemaphoreCounterValue","vkWaitSemaphoresKHR","vkWaitSemaphores","vkSignalSemaphoreKHR","vkSignalSemaphore"},
            "auxiliary resource runtime preserves KHR-to-core fallback order when native timeline table entries are absent");

        SamplerResourceDevice sampler_context; static_cast<DeviceContext&>(sampler_context) = host; sampler_context.native = &native[i]; sampler_context.anisotropy_module = &observer;
        SamplerResources sampler(sampler_context); VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; sampler_info.anisotropyEnable = VK_TRUE; sampler_info.maxAnisotropy = 16; VkSampler sampler_out{};
        check(sampler.create(&sampler_info,p.allocator,&sampler_out) == VK_SUCCESS && sampler_out == sampler_handle && sampler_info.anisotropyEnable && sampler_info.maxAnisotropy == 16,
            "auxiliary resource runtime applies sampler repair to a private create-info copy");
        sampler.destroy(VK_NULL_HANDLE,p.allocator); sampler.destroy(sampler_out,p.allocator);
        check(p.sampler_creates == 1 && p.sampler_destroys == 1,
            "auxiliary resource runtime preserves null-sampler retirement and matching allocator callbacks");
        p.names.clear(); VkSamplerYcbcrConversionCreateInfo conversion_info{VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO}; conversion_info.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM; VkSamplerYcbcrConversion conversion{};
        const auto conversion_result = sampler.create_conversion(&conversion_info,p.allocator,&conversion);
        sampler.destroy_conversion(conversion,p.allocator);
        check(conversion_result == VK_SUCCESS && p.conversion_creates == 1 && p.conversion_destroys == 1 && conversion_info.format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM && p.names == std::vector<std::string>{"vkCreateSamplerYcbcrConversion","vkCreateSamplerYcbcrConversionKHR","vkDestroySamplerYcbcrConversion","vkDestroySamplerYcbcrConversionKHR"},
            "auxiliary resource runtime retains YCbCr conversion tracking and core-to-KHR lifecycle routing with caller allocators");
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT; VkFence fence{};
        check(sync.create_fence(&fence_info,p.allocator,&fence) == VK_SUCCESS && sync.reset_fences(1,&fence) == VK_ERROR_DEVICE_LOST,
            "auxiliary resource runtime keeps fence creation flags and native reset failure semantics");
        sync.destroy_fence(fence,p.allocator);
        VkEventCreateInfo event_info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO}; VkEvent event{};
        check(sync.create_event(&event_info,p.allocator,&event) == VK_SUCCESS && sync.event_status(event) == VK_EVENT_SET && sync.set_event(event) == VK_SUCCESS && sync.reset_event(event) == VK_ERROR_DEVICE_LOST,
            "auxiliary resource runtime preserves event status and host operation results");
        sync.destroy_event(event,p.allocator);
        QueryResourceDevice query_context; static_cast<DeviceContext&>(query_context) = host; query_context.native = &native[i]; query_context.reset_module = &observer; QueryResources query(query_context);
        VkQueryPoolCreateInfo query_info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; query_info.queryType = VK_QUERY_TYPE_TIMESTAMP; query_info.queryCount = 4; VkQueryPool pool{}; uint64_t results[4]{};
        check(query.create(&query_info,p.allocator,&pool) == VK_SUCCESS && pool == query_handle && query.results(pool,1,2,sizeof results,results,16,VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_NOT_READY && results[0] == initial,
            "auxiliary resource runtime forwards query result strides, availability flags, partial payloads and status unchanged");
        p.handled = true; query.reset(pool,1,2); p.handled = false; query.reset(pool,1,2);
        native[i].ResetQueryPool = nullptr; p.names.clear(); query.reset(pool,1,2);
        check(p.module_resets == 3 && p.query_resets == 2 && p.names == std::vector<std::string>{"vkResetQueryPool","vkResetQueryPoolEXT"},
            "auxiliary resource runtime retains module-first query reset and the core-to-EXT native fallback");
        query.destroy(pool,p.allocator);
    }
    check(providers[0].valid && providers[1].valid && providers[0].fence_calls == 3 && providers[1].fence_calls == 3 && providers[0].event_calls == 5 && providers[1].event_calls == 5 && providers[0].query_calls == 3 && providers[1].query_calls == 3,
        "auxiliary resource runtime isolates equal object handles, providers and allocator identities across devices");
}
