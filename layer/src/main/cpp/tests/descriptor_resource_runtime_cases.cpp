#include "runtime/descriptor_resources.h"
#include "core/layer_module.h"
#include "core/multiview_descriptors.h"
#include <array>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace {
template<class T> T handle(uint64_t id) {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(static_cast<uintptr_t>(id));
    else return static_cast<T>(id);
}
const auto set_layout = handle<VkDescriptorSetLayout>(0xfb1100000055ull);
const auto pipeline_layout = handle<VkPipelineLayout>(0xfb2200000055ull);
const auto template_handle = handle<VkDescriptorUpdateTemplate>(0xfb3300000055ull);
const auto pool_handle = handle<VkDescriptorPool>(0xfb4400000055ull);
const auto set_handle = handle<VkDescriptorSet>(0xfb5500000055ull);
struct Provider {
    VkDevice device{};
    const VkAllocationCallbacks* allocator = nullptr;
    bool valid = true, fail_layout = false, fail_reset = false, emulate_template = false;
    unsigned native_updates = 0, native_templates = 0, native_template_destroys = 0, emulated_updates = 0, frees = 0;
    VkDeviceSize written = 0;
    std::vector<std::string> events;
};
std::array<Provider,2> providers;
Provider& provider(VkDevice device) {
    for (auto& p : providers) if (p.device == device) return p;
    throw std::runtime_error("descriptor runtime used another device");
}
template<unsigned N> Provider& provider(VkDevice device) { providers[N].valid &= providers[N].device == device; return providers[N]; }
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_set(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorSetLayout* output) {
    auto& p = provider<N>(device); p.events.push_back("native:set:create");
    p.valid &= allocator == p.allocator && !info->flags && info->bindingCount == 1 && info->pBindings[0].binding == 0;
    *output = p.fail_layout ? handle<VkDescriptorSetLayout>(0xbad) : set_layout;
    return p.fail_layout ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_set(VkDevice device, VkDescriptorSetLayout layout, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); p.events.push_back("native:set:destroy"); p.valid &= layout == set_layout && allocator == p.allocator;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_pipeline(VkDevice device, const VkPipelineLayoutCreateInfo* info, const VkAllocationCallbacks* allocator, VkPipelineLayout* output) {
    auto& p = provider<N>(device); p.events.push_back("native:pipeline:create");
    p.valid &= allocator == p.allocator && info->setLayoutCount == 1 && info->pSetLayouts[0] == set_layout;
    *output = pipeline_layout; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_pipeline(VkDevice device, VkPipelineLayout layout, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); p.events.push_back("native:pipeline:destroy"); p.valid &= layout == pipeline_layout && allocator == p.allocator;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_template(VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorUpdateTemplate* output) {
    auto& p = provider<N>(device); ++p.native_templates;
    p.valid &= allocator == p.allocator && info->descriptorSetLayout == set_layout && info->descriptorUpdateEntryCount == 1;
    *output = template_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_template(VkDevice device, VkDescriptorUpdateTemplate value, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); ++p.native_template_destroys; p.valid &= value == template_handle && allocator == p.allocator;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL update_template(VkDevice device, VkDescriptorSet set, VkDescriptorUpdateTemplate value, const void* data) {
    auto& p = provider<N>(device); ++p.native_updates; p.written = static_cast<const VkDescriptorBufferInfo*>(data)->offset;
    p.valid &= set == set_handle && value == template_handle;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create_pool(VkDevice device, const VkDescriptorPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorPool* output) {
    auto& p = provider<N>(device); p.valid &= allocator == p.allocator && info->maxSets == 1; *output = pool_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy_pool(VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks* allocator) {
    auto& p = provider<N>(device); p.valid &= pool == pool_handle && allocator == p.allocator;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice device, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* output) {
    auto& p = provider<N>(device); p.valid &= info->descriptorPool == pool_handle && info->descriptorSetCount == 1 && info->pSetLayouts[0] == set_layout;
    *output = set_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL free_sets(VkDevice device, VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets) {
    auto& p = provider<N>(device); ++p.frees; p.valid &= pool == pool_handle && count == 1 && sets[0] == set_handle; return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL reset(VkDevice device, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
    auto& p = provider<N>(device); p.valid &= pool == pool_handle && !flags; return p.fail_reset ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL update(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes, uint32_t copies, const VkCopyDescriptorSet*) {
    auto& p = provider<N>(device); ++p.native_updates; p.valid &= count == 1 && !copies && writes[0].dstSet == set_handle;
    p.written = writes[0].pBufferInfo[0].offset;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CreateDescriptorSetLayout = create_set<N>; t.DestroyDescriptorSetLayout = destroy_set<N>;
    t.CreatePipelineLayout = create_pipeline<N>; t.DestroyPipelineLayout = destroy_pipeline<N>;
    t.CreateDescriptorUpdateTemplate = create_template<N>; t.DestroyDescriptorUpdateTemplate = destroy_template<N>; t.UpdateDescriptorSetWithTemplate = update_template<N>;
    t.CreateDescriptorPool = create_pool<N>; t.DestroyDescriptorPool = destroy_pool<N>; t.AllocateDescriptorSets = allocate<N>;
    t.FreeDescriptorSets = free_sets<N>; t.ResetDescriptorPool = reset<N>; t.UpdateDescriptorSets = update<N>; return t;
}
struct Observer : IVulkanLayerModule {
    const char* label;
    explicit Observer(const char* label) : label(label) {}
    const char* get_name() const override { return label; }
    void on_pre_create_descriptor_set_layout(VkDevice device, VkDescriptorSetLayoutCreateInfo& info) override {
        provider(device).events.push_back("push:set:pre"); info.flags &= ~VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    }
    void on_post_create_descriptor_set_layout(VkDevice device, const VkDescriptorSetLayoutCreateInfo* original, const VkDescriptorSetLayoutCreateInfo& native, VkResult result, VkDescriptorSetLayout output) override {
        auto& p = provider(device); p.events.push_back("push:set:post");
        p.valid &= (original->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) && !native.flags &&
            (result == VK_SUCCESS ? output == set_layout : output == VK_NULL_HANDLE);
    }
    void on_destroy_descriptor_set_layout(VkDevice device, VkDescriptorSetLayout) override { provider(device).events.push_back("push:set:destroy"); }
    void on_post_create_pipeline_layout(VkDevice device, const VkPipelineLayoutCreateInfo*, VkResult, VkPipelineLayout) override {
        provider(device).events.push_back(std::string(label) + ":pipeline:create");
    }
    void on_destroy_pipeline_layout(VkDevice device, VkPipelineLayout) override { provider(device).events.push_back(std::string(label) + ":pipeline:destroy"); }
};
struct Templates : IVulkanLayerModule {
    const char* get_name() const override { return "template-runtime-observer"; }
    bool on_create_descriptor_update_template(VkDevice device, const VkDescriptorUpdateTemplateCreateInfo*, const VkAllocationCallbacks* allocator, VkDescriptorUpdateTemplate* output, VkResult& result) override {
        auto& p = provider(device); if (!p.emulate_template) return false;
        p.valid &= allocator && allocator->pUserData == p.allocator->pUserData;
        *output = template_handle; result = VK_SUCCESS; return true;
    }
    bool on_update_descriptor_set_with_template(VkDevice device, VkDescriptorSet, VkDescriptorUpdateTemplate, const void* data) override {
        auto& p = provider(device); if (!p.emulate_template) return false;
        ++p.emulated_updates; p.written = static_cast<const VkDescriptorBufferInfo*>(data)->offset; return true;
    }
    bool on_destroy_descriptor_update_template(VkDevice device, VkDescriptorUpdateTemplate, const VkAllocationCallbacks*) override { return provider(device).emulate_template; }
};
}
void run_descriptor_resource_runtime_regressions(void (*check)(bool,const char*)) {
    providers = {}; Observer push("push"), dispatch("dispatch"); Templates templates;
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    std::array<VkAllocationCallbacks,2> allocators{};
    std::array<vkfix::runtime::DescriptorResourceDevice,2> contexts{};
    VkDescriptorSetLayoutBinding binding{0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR; layout_info.bindingCount = 1; layout_info.pBindings = &binding;
    const auto saved_layout = layout_info; const auto saved_binding = binding;
    VkPipelineLayoutCreateInfo pipeline_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pipeline_info.setLayoutCount = 1; pipeline_info.pSetLayouts = &set_layout;
    VkDescriptorUpdateTemplateEntry template_entry{0,0,1,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,0,sizeof(VkDescriptorBufferInfo)};
    VkDescriptorUpdateTemplateCreateInfo template_info{VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO};
    template_info.descriptorSetLayout = set_layout; template_info.descriptorUpdateEntryCount = 1; template_info.pDescriptorUpdateEntries = &template_entry;
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool_info.maxSets = 1; pool_info.poolSizeCount = 1; pool_info.pPoolSizes = &size;
    VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; allocation.descriptorPool = pool_handle; allocation.descriptorSetCount = 1; allocation.pSetLayouts = &set_layout;
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = handle<VkDevice>(0xfb6001 + i); allocators[i].pUserData = &p; p.allocator = &allocators[i]; native[i].allocationCallbacks = allocators[i];
        auto& context = contexts[i]; context.device = p.device; context.native = &native[i]; context.push_module = &push; context.dispatch_module = &dispatch; context.template_module = &templates;
        vkfix::runtime::DescriptorResources resources(context); VkDescriptorSetLayout layout{}; VkPipelineLayout pipeline{}; VkDescriptorUpdateTemplate value{}; VkDescriptorPool pool{}; VkDescriptorSet set{};
        check(resources.create_set_layout(&layout_info,p.allocator,&layout) == VK_SUCCESS && layout == set_layout &&
            resources.create_pipeline_layout(&pipeline_info,p.allocator,&pipeline) == VK_SUCCESS && pipeline == pipeline_layout && p.valid,
            "descriptor runtime: explicit backend and module hooks preserve logical/native layout separation on each device");
        check(resources.create_template(&template_info,p.allocator,&value) == VK_SUCCESS && value == template_handle &&
            resources.create_pool(&pool_info,p.allocator,&pool) == VK_SUCCESS && resources.allocate_sets(&allocation,&set) == VK_SUCCESS && p.valid,
            "descriptor runtime: equal template/pool/set handles remain bound to their own backend");
        VkDescriptorBufferInfo data{handle<VkBuffer>(0xfb7001),64u*(i+1),64};
        resources.update_template(set,value,&data); const auto offset = p.written;
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; write.dstSet = set; write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; write.descriptorCount = 1; write.pBufferInfo = &data;
        resources.update(1,&write,0,nullptr);
        check(offset == data.offset && p.written == data.offset && p.native_updates == 2 && p.valid,
            "descriptor runtime: ordinary and template updates use the selected native backend without cross-device cached pointers");
        p.fail_reset = true; const auto failed = resources.reset_pool(pool,0); p.fail_reset = false;
        check(failed == VK_ERROR_DEVICE_LOST && resources.free_sets(pool,1,&set) == VK_SUCCESS && resources.reset_pool(pool,0) == VK_SUCCESS &&
            resources.allocate_sets(&allocation,&set) == VK_SUCCESS && p.frees == 1,
            "descriptor runtime: reset failures propagate and successful explicit frees preserve native lifecycle semantics");
        resources.destroy_template(value,p.allocator); p.emulate_template = true;
        const auto updates = p.native_updates;
        check(resources.create_template(&template_info,nullptr,&value) == VK_SUCCESS && p.native_templates == 1,
            "descriptor runtime: emulated templates inherit the copied allocator without entering native creation");
        resources.update_template(set,value,&data); resources.destroy_template(value,nullptr);
        check(p.emulated_updates == 1 && p.native_updates == updates && p.native_template_destroys == 1 && p.valid,
            "descriptor runtime: emulated update/destruction remain wholly in the selected template implementation");
        resources.destroy_pool(pool,p.allocator); resources.destroy_set_layout(layout,p.allocator); resources.destroy_pipeline_layout(pipeline,p.allocator);
        const std::vector<std::string> expected{"push:set:pre","native:set:create","push:set:post","native:pipeline:create","dispatch:pipeline:create","push:pipeline:create",
            "push:set:destroy","native:set:destroy","dispatch:pipeline:destroy","push:pipeline:destroy","native:pipeline:destroy"};
        check(p.valid && p.events == expected,"descriptor runtime: module notifications retain their ordering before native layout destruction");
    }
    check(!std::memcmp(&layout_info,&saved_layout,sizeof layout_info) && !std::memcmp(&binding,&saved_binding,sizeof binding),
        "descriptor runtime: module layout lowering never changes application flags or binding memory");
    auto& p = providers[0]; p.fail_layout = true; p.events.clear(); VkDescriptorSetLayout failed{};
    check(vkfix::runtime::DescriptorResources(contexts[0]).create_set_layout(&layout_info,p.allocator,&failed) == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
        p.events == std::vector<std::string>{"push:set:pre","native:set:create","push:set:post"} && p.valid,
        "descriptor runtime: failed layout outputs are not destroyed or published to module post callbacks as live handles");
    for (const auto& context : contexts) vkfix::MultiviewDescriptors::get().forget_device(context.device);
}
