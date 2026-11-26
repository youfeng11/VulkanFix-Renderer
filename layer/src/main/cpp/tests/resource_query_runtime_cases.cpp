#include "runtime/memory_resources.h"
#include "runtime/descriptor_resources.h"
#include "core/layer_module.h"
#include <array>
#include <cstring>
#include <vector>
#include <string>
namespace {
struct Provider {
    VkDevice device{}; const VkAllocationCallbacks* allocator = nullptr;
    bool valid = true, fail_layout = false, handled = false;
    unsigned creates = 0, destroys = 0, queries = 0, probes = 0, probe_destroys = 0;
    std::vector<std::string> events;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkDevice device) { auto& p = providers[N]; p.valid &= device == p.device; return p; }
const auto view_handle = (VkBufferView)uint64_t(0xf17700000055ull);
const auto layout_handle = (VkDescriptorSetLayout)uint64_t(0xf18800000055ull);
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_view(VkDevice device, const VkBufferViewCreateInfo* info, const VkAllocationCallbacks* allocator, VkBufferView* out) { auto& p = provider<N>(device); ++p.creates; p.valid &= allocator == p.allocator && info->offset == 16 && info->range == 64; *out = view_handle; return VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_view(VkDevice device, VkBufferView view, const VkAllocationCallbacks* allocator) { auto& p = provider<N>(device); ++p.destroys; p.valid &= view == view_handle && allocator == p.allocator; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL flush(VkDevice device, uint32_t count, const VkMappedMemoryRange* ranges) { auto& p = provider<N>(device); ++p.queries; p.valid &= count == 1 && ranges[0].offset == 32 && ranges[0].size == VK_WHOLE_SIZE; return VK_ERROR_DEVICE_LOST; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL commitment(VkDevice device, VkDeviceMemory, VkDeviceSize* size) { ++provider<N>(device).queries; *size = 0xfedcba9876543210ull; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL layout(VkDevice device, VkImage, const VkImageSubresource* input, VkSubresourceLayout* output) { auto& p = provider<N>(device); ++p.queries; p.valid &= input->mipLevel == 2 && input->arrayLayer == 3; *output = {16,64,8,32,64}; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL sparse(VkDevice device, VkImage, uint32_t* count, VkSparseImageMemoryRequirements* output) { ++provider<N>(device).queries; if (!output) { *count = 1; return; } if (*count) { *output = {}; output->imageMipTailSize = 128; *count = 1; } }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_layout(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorSetLayout* output) { auto& p = provider<N>(device); ++p.probes; p.valid &= !allocator && !info->flags && info->bindingCount == 1 && info->pBindings[0].descriptorCount == 7; *output = layout_handle; return p.fail_layout ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_layout(VkDevice device, VkDescriptorSetLayout handle, const VkAllocationCallbacks* allocator) { auto& p = provider<N>(device); ++p.probe_destroys; p.valid &= handle == layout_handle && !allocator; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL query_layout(VkDevice device, const VkDescriptorSetLayoutCreateInfo*, VkDescriptorSetLayoutSupport* support) { ++provider<N>(device).queries; support->supported = VK_TRUE; }
template<unsigned N> vkfix::backend::DeviceDispatchTable table() { vkfix::backend::DeviceDispatchTable t; t.CreateBufferView = create_view<N>; t.DestroyBufferView = destroy_view<N>; t.FlushMappedMemoryRanges = flush<N>; t.InvalidateMappedMemoryRanges = flush<N>; t.GetDeviceMemoryCommitment = commitment<N>; t.GetImageSubresourceLayout = layout<N>; t.GetImageSparseMemoryRequirements = sparse<N>; t.CreateDescriptorSetLayout = create_layout<N>; t.DestroyDescriptorSetLayout = destroy_layout<N>; t.GetDescriptorSetLayoutSupport = query_layout<N>; return t; }
struct Observer : IVulkanLayerModule {
    Provider& p; explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "resource query observer"; }
    void on_pre_create_descriptor_set_layout(VkDevice device, VkDescriptorSetLayoutCreateInfo& info) override { p.valid &= device == p.device; p.events.push_back("lower"); info.flags &= ~VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR; }
    bool on_get_descriptor_set_layout_support(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info, VkDescriptorSetLayoutSupport* output) override { p.valid &= device == p.device && !info->flags; p.events.push_back("module"); output->supported = VK_FALSE; return p.handled; }
};
}
void run_resource_query_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {}; std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()}; VkAllocationCallbacks allocator{};
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xf301 + i)); p.allocator = i ? nullptr : &allocator;
        MemoryResourceDevice c; c.device = p.device; c.native = &native[i]; MemoryResources resources(c);
        VkBufferViewCreateInfo view_info{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO}; view_info.format = VK_FORMAT_R32_UINT; view_info.offset = 16; view_info.range = 64; VkBufferView view{};
        check(resources.create_view(&view_info,p.allocator,&view) == VK_SUCCESS && view == view_handle && view_info.offset == 16,
            "resource query runtime creates buffer views through the selected native device with caller allocation callbacks");
        resources.destroy_view(view,p.allocator);
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; range.offset = 32; range.size = VK_WHOLE_SIZE;
        check(resources.flush(1,&range) == VK_ERROR_DEVICE_LOST && resources.invalidate(1,&range) == VK_ERROR_DEVICE_LOST && range.offset == 32 && range.size == VK_WHOLE_SIZE,
            "resource query runtime retains native mapped-range errors and leaves caller flush/invalidate inputs unchanged");
        VkDeviceSize size = 0; resources.commitment(VK_NULL_HANDLE,&size); VkImageSubresource subresource{VK_IMAGE_ASPECT_COLOR_BIT,2,3}; VkSubresourceLayout image_layout{}; resources.subresource_layout(VK_NULL_HANDLE,&subresource,&image_layout);
        uint32_t count = 1; VkSparseImageMemoryRequirements sparse_requirements{}; resources.sparse_image_requirements(VK_NULL_HANDLE,&count,&sparse_requirements);
        check(size == 0xfedcba9876543210ull && image_layout.offset == 16 && image_layout.rowPitch == 8 && count == 1 && sparse_requirements.imageMipTailSize == 128,
            "resource query runtime preserves full-width commitment and native subresource or sparse requirement payloads");
        Observer observer(p); DescriptorResourceDevice d; d.device = p.device; d.native = &native[i]; d.push_module = d.maintenance_module = &observer; DescriptorResources descriptors(d);
        VkDescriptorSetLayoutBinding binding{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7,VK_SHADER_STAGE_VERTEX_BIT,nullptr}; VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR; info.bindingCount = 1; info.pBindings = &binding;
        VkDescriptorSetVariableDescriptorCountLayoutSupport variable{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT}; variable.maxVariableDescriptorCount = 99; VkDescriptorSetLayoutSupport support{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT}; support.pNext = &variable;
        p.handled = true; descriptors.layout_support(&info,&support);
        check(!support.supported && p.events == std::vector<std::string>{"lower","module"} && !p.probes && info.flags == VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
            "resource query runtime applies layout lowering before a handled support query without publishing temporary objects");
        p.handled = false; descriptors.layout_support(&info,&support);
        check(support.supported && !p.probes && variable.maxVariableDescriptorCount == 99,
            "resource query runtime retains the authorized native support-query route and caller extension chain");
        native[i].GetDescriptorSetLayoutSupport = nullptr; descriptors.layout_support(&info,&support);
        check(support.supported && p.probes == 1 && p.probe_destroys == 1 && !variable.maxVariableDescriptorCount && support.pNext == &variable && binding.stageFlags == VK_SHADER_STAGE_VERTEX_BIT,
            "resource query runtime falls back to an untracked native layout probe without altering caller bindings");
        p.fail_layout = true; descriptors.layout_support(&info,&support);
        check(!support.supported && p.probes == 2 && p.probe_destroys == 1,
            "resource query runtime reports native layout rejection without adopting or destroying a failed handle");
        VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT; VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO}; binding_flags.bindingCount = 1; binding_flags.pBindingFlags = &flags; info.pNext = &binding_flags; descriptors.layout_support(&info,&support);
        check(!support.supported && p.probes == 2 && info.pNext == &binding_flags && variable.maxVariableDescriptorCount == 0,
            "resource query runtime cannot invent variable-count support from a legacy create-layout probe");
    }
    check(providers[0].valid && providers[1].valid && providers[0].creates == providers[0].destroys && providers[1].creates == providers[1].destroys,
        "resource query runtime isolates providers and temporary native object lifetimes across devices");
}
