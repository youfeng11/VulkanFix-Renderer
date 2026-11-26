#include "runtime/memory_resources.h"
#include "core/layer_module.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <type_traits>

namespace {
template<class T> T handle(uint64_t id) {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(static_cast<uintptr_t>(id));
    else return static_cast<T>(id);
}
const auto buffer_handle = handle<VkBuffer>(0xfc1100000055ull);
const auto memory_handle = handle<VkDeviceMemory>(0xfc2200000055ull);
const auto image_handle = handle<VkImage>(0xfc3300000055ull);
struct Provider {
    VkDevice device{};
    const VkAllocationCallbacks* allocator = nullptr;
    const void* allocation_chain = nullptr;
    const void* buffer_chain = nullptr;
    const void* image_chain = nullptr;
    unsigned allocations = 0, buffer_binds = 0, image_binds = 0, maps = 0, frees = 0, destroys = 0;
    bool valid = true;
    std::array<uint8_t,128> bytes{};
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkDevice device) {
    auto& p = providers[N]; p.valid &= p.device == device; return p;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* output) {
    auto& p = provider<N>(device); p.valid &= allocator == p.allocator && info->size == 128 && info->usage == VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    *output = buffer_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); ++p.destroys; p.valid &= buffer == buffer_handle && allocator == p.allocator;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* output) {
    auto& p = provider<N>(device); ++p.allocations;
    p.valid &= allocator == p.allocator && info->pNext == p.allocation_chain && info->allocationSize == 4096 && info->memoryTypeIndex == 1;
    *output = memory_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL release(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); ++p.frees; p.valid &= memory == memory_handle && allocator == p.allocator;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL map(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void** output) {
    auto& p = provider<N>(device); ++p.maps;
    p.valid &= memory == memory_handle && offset == 32 && size == 64 && !flags; *output = p.bytes.data(); return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL unmap(VkDevice device, VkDeviceMemory memory) { provider<N>(device).valid &= memory == memory_handle; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL bind_buffer(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
    auto& p = provider<N>(device); ++p.buffer_binds; p.valid &= buffer == buffer_handle && memory == memory_handle && offset == 64; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL bind_image(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset) {
    auto& p = provider<N>(device); ++p.image_binds; p.valid &= image == image_handle && memory == memory_handle && offset == 64; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL bind_buffers(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo* infos) {
    auto& p = provider<N>(device); p.valid &= count == 1 && infos[0].pNext == p.buffer_chain;
    return bind_buffer<N>(device,infos[0].buffer,infos[0].memory,infos[0].memoryOffset);
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL bind_images(VkDevice device, uint32_t count, const VkBindImageMemoryInfo* infos) {
    auto& p = provider<N>(device); p.valid &= count == 1 && infos[0].pNext == p.image_chain;
    return bind_image<N>(device,infos[0].image,infos[0].memory,infos[0].memoryOffset);
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL buffer_requirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements* output) {
    provider<N>(device).valid &= buffer == buffer_handle; *output = {1024u * (N+1),64,3};
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL image_requirements(VkDevice device, VkImage image, VkMemoryRequirements* output) {
    provider<N>(device).valid &= image == image_handle; *output = {2048u * (N+1),128,3};
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL buffer_requirements2(VkDevice device, const VkBufferMemoryRequirementsInfo2* info, VkMemoryRequirements2* output) {
    provider<N>(device).valid &= info->buffer == buffer_handle; output->memoryRequirements = {1,1,1};
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL image_requirements2(VkDevice device, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* output) {
    provider<N>(device).valid &= info->image == image_handle; output->memoryRequirements = {1,1,1};
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL sparse_requirements(VkDevice device, VkImage image, uint32_t* count, VkSparseImageMemoryRequirements* output) {
    provider<N>(device).valid &= image == image_handle;
    if (!output) { *count = 2; return; }
    const auto written = std::min(*count,2u);
    for (uint32_t i = 0; i < written; ++i) { output[i] = {}; output[i].imageMipTailSize = 64u * (N+1) + i; }
    *count = written;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CreateBuffer = create<N>; t.DestroyBuffer = destroy<N>; t.AllocateMemory = allocate<N>; t.FreeMemory = release<N>;
    t.MapMemory = map<N>; t.UnmapMemory = unmap<N>; t.BindBufferMemory = bind_buffer<N>; t.BindImageMemory = bind_image<N>;
    t.GetBufferMemoryRequirements = buffer_requirements<N>; t.GetImageMemoryRequirements = image_requirements<N>;
    t.GetImageSparseMemoryRequirements = sparse_requirements<N>;
    if constexpr (N) {
        t.BindBufferMemory2 = bind_buffers<N>; t.BindImageMemory2 = bind_images<N>;
        t.GetBufferMemoryRequirements2 = buffer_requirements2<N>; t.GetImageMemoryRequirements2 = image_requirements2<N>;
    }
    return t;
}
struct BindObserver : IVulkanLayerModule {
    unsigned calls = 0;
    const char* get_name() const override { return "memory-bind-observer"; }
    bool on_bind_buffer_memory2(VkDevice, uint32_t count, const VkBindBufferMemoryInfo* infos, VkResult& result) override {
        calls += count == 1 && !infos[0].pNext; result = VK_ERROR_DEVICE_LOST; return true;
    }
};
}
void run_memory_resource_runtime_regressions(void (*check)(bool,const char*)) {
    providers = {};
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    std::array<vkfix::runtime::MemoryResourceDevice,2> contexts{};
    std::array<VkAllocationCallbacks,2> allocators{};
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; buffer.size = 128; buffer.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; flags.flags = VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT; flags.deviceMask = 1;
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; allocation.pNext = &flags; allocation.allocationSize = 4096; allocation.memoryTypeIndex = 1;
    const uint32_t index = 0;
    VkBindBufferMemoryDeviceGroupInfo buffer_group{VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO}; buffer_group.deviceIndexCount = 1; buffer_group.pDeviceIndices = &index;
    VkBindImageMemoryDeviceGroupInfo image_group{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO}; image_group.deviceIndexCount = 1; image_group.pDeviceIndices = &index;
    VkBindBufferMemoryInfo buffer_binding{VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO}; buffer_binding.pNext = &buffer_group; buffer_binding.buffer = buffer_handle; buffer_binding.memory = memory_handle; buffer_binding.memoryOffset = 64;
    VkBindImageMemoryInfo image_binding{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO}; image_binding.pNext = &image_group; image_binding.image = image_handle; image_binding.memory = memory_handle; image_binding.memoryOffset = 64;
    const auto saved_flags = flags; const auto saved_buffer_binding = buffer_binding; const auto saved_image_binding = image_binding;
    for (uint32_t i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = handle<VkDevice>(0xfc5001 + i); p.allocator = &allocators[i];
        p.allocation_chain = i ? &flags : nullptr; p.buffer_chain = i ? &buffer_group : nullptr; p.image_chain = i ? &image_group : nullptr;
        auto& context = contexts[i]; context.device = p.device; context.native = &native[i];
        context.shader_routes = i ? vkfix::NativeDeviceGroup : 0;
        vkfix::runtime::MemoryResources resources(context);
        VkBuffer created{}; VkDeviceMemory memory{}; void* mapped{};
        check(resources.create_buffer(&buffer,p.allocator,&created) == VK_SUCCESS && created == buffer_handle &&
            resources.allocate(&allocation,p.allocator,&memory) == VK_SUCCESS && memory == memory_handle &&
            resources.map(memory,32,64,0,&mapped) == VK_SUCCESS && mapped == p.bytes.data(),
            "memory runtime: equal buffer/memory handles use each explicit backend's allocation and mapping functions");
        static_cast<uint8_t*>(mapped)[0] = uint8_t(0x50 + i); resources.unmap(memory);
        check(resources.bind_buffer(created,memory,64) == VK_SUCCESS && resources.bind_image(image_handle,memory,64) == VK_SUCCESS &&
            resources.bind_buffers(1,&buffer_binding) == VK_SUCCESS && resources.bind_images(1,&image_binding) == VK_SUCCESS && p.valid,
            "memory runtime: singleton fallback and enabled native bind2 preserve their own input-chain semantics");
        VkBufferMemoryRequirementsInfo2 bi{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2}; bi.buffer = created;
        VkImageMemoryRequirementsInfo2 ii{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2}; ii.image = image_handle;
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS}; dedicated.requiresDedicatedAllocation = dedicated.prefersDedicatedAllocation = VK_TRUE;
        VkMemoryRequirements2 output{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2}; output.pNext = &dedicated;
        resources.buffer_requirements2(&bi,&output);
        const bool buffer_ok = output.memoryRequirements.size == 1024u*(i+1) && output.memoryRequirements.alignment == 64 &&
            output.sType == VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 && output.pNext == &dedicated && !dedicated.requiresDedicatedAllocation;
        resources.image_requirements2(&ii,&output);
        check(buffer_ok && output.memoryRequirements.size == 2048u*(i+1) && output.memoryRequirements.alignment == 128 && p.valid,
            "memory runtime: legacy payloads and incorrect native requirements2 are resolved against the same backend without damaging output chains");
        VkImageSparseMemoryRequirementsInfo2 sparse_info{VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2}; sparse_info.image = image_handle;
        VkSparseImageMemoryRequirements2 sparse{VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2}; sparse.pNext = &dedicated; uint32_t count = 1;
        resources.sparse_image_requirements2(&sparse_info,&count,&sparse);
        check(count == 1 && sparse.sType == VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2 && sparse.pNext == &dedicated && sparse.memoryRequirements.imageMipTailSize == 64u*(i+1),
            "memory runtime: sparse legacy queries respect caller capacity and preserve extensible output headers");
        resources.free(memory,p.allocator); resources.destroy_buffer(created,p.allocator);
    }
    check(providers[0].valid && providers[1].valid && providers[0].bytes[0] == 0x50 && providers[1].bytes[0] == 0x51 &&
        providers[0].frees == 1 && providers[1].frees == 1 && providers[0].destroys == 1 && providers[1].destroys == 1,
        "memory runtime: mapping, unmapping and retirement never reuse another device's native function pointer");
    check(!std::memcmp(&flags,&saved_flags,sizeof flags) && !std::memcmp(&buffer_binding,&saved_buffer_binding,sizeof buffer_binding) &&
        !std::memcmp(&image_binding,&saved_image_binding,sizeof image_binding),"memory runtime: allocation and bind lowering never rewrites caller flags or chain links");
    vkfix::runtime::MemoryResources legacy(contexts[0]); const auto before = providers[0].allocations;
    flags.deviceMask = 2; VkDeviceMemory rejected = memory_handle;
    check(legacy.allocate(&allocation,providers[0].allocator,&rejected) == VK_ERROR_FEATURE_NOT_PRESENT && !rejected && providers[0].allocations == before,
        "memory runtime: unsupported multi-device allocations are rejected before any native allocation");
    BindObserver observer; auto observed = contexts[0]; observed.bind_module = &observer;
    const auto bound = providers[0].buffer_binds;
    check(vkfix::runtime::MemoryResources(observed).bind_buffers(1,&buffer_binding) == VK_ERROR_DEVICE_LOST && observer.calls == 1 && providers[0].buffer_binds == bound,
        "memory runtime: explicit compatibility observers see normalized bindings and retain control over native fallback");
}
