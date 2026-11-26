#include "runtime/shader_resources.h"
#include "core/shader_module_cache.h"
#include "shader/constant_input_lowering.h"
#include "tests/multiview_draw_shaders.h"
#include "diagnostics/driver_post_shaders.h"
#include <array>
#include <cstring>
#include <new>

namespace {
const auto shared_module = VkShaderModule(uint64_t(0xfc7700000055ull));
struct Provider {
    VkDevice device{};
    const VkAllocationCallbacks* allocator = nullptr;
    bool valid = true, fail = false, null_success = false, throw_oom = false;
    unsigned creates = 0, destroys = 0;
    std::vector<uint32_t> code;
};
std::array<Provider,2> providers;
template<unsigned N> VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice device,
    const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks* allocator, VkShaderModule* output) {
    auto& p = providers[N]; ++p.creates;
    p.valid &= device == p.device && allocator == p.allocator;
    if (p.throw_oom) throw std::bad_alloc();
    *output = p.null_success ? VK_NULL_HANDLE : shared_module;
    if (p.fail) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    p.code.assign(info->pCode,info->pCode + info->codeSize / sizeof(uint32_t));
    return VK_SUCCESS;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL destroy(VkDevice device,
    VkShaderModule module, const VkAllocationCallbacks* allocator) {
    auto& p = providers[N]; ++p.destroys;
    p.valid &= device == p.device && module == shared_module && allocator == p.allocator &&
        !vkfix::ShaderModuleCache::get().acquire(device,module);
}
void* resolve(void* context, VkDevice device, const char* name) {
    auto& p = *static_cast<Provider*>(context); p.valid &= device == p.device;
    if (!std::strcmp(name,"vkCreateShaderModule")) return reinterpret_cast<void*>(create<1>);
    if (!std::strcmp(name,"vkDestroyShaderModule")) return reinterpret_cast<void*>(destroy<1>);
    p.valid = false; return nullptr;
}
}
void run_shader_resource_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix;
    using namespace vkfix::runtime;
    providers = {};
    providers[0].device = reinterpret_cast<VkDevice>(uintptr_t(0xfc71));
    providers[1].device = reinterpret_cast<VkDevice>(uintptr_t(0xfc72));
    VkAllocationCallbacks allocator{}; providers[0].allocator = &allocator;
    backend::DeviceDispatchTable native;
    native.CreateShaderModule = create<0>; native.DestroyShaderModule = destroy<0>;
    ShaderResourceDevice a; a.device = providers[0].device; a.native = &native; a.max_spirv_version = 0x10300;
    ShaderResourceDevice b; b.device = providers[1].device; b.max_spirv_version = 0x10300;
    b.shader_routes = NativeMultiview; b.resolve = resolve; b.resolver_context = &providers[1];
    ShaderResources first(a), second(b);
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.pCode = multiview_draw_vert; info.codeSize = sizeof multiview_draw_vert;
    VkShaderModule out_a{}, out_b{};
    check(first.create(&info,&allocator,&out_a) == VK_SUCCESS &&
        !has_view_index(providers[0].code.data(),providers[0].code.size()),
        "shader runtime lowers software ViewIndex before native creation");
    check(second.create(&info,nullptr,&out_b) == VK_SUCCESS && out_a == out_b &&
        has_view_index(providers[1].code.data(),providers[1].code.size()),
        "shader runtime preserves native multiview using another explicit device and provider");
    auto deferred = ShaderModuleCache::get().acquire_view_deferred(a.device,out_a);
    auto native_source = ShaderModuleCache::get().acquire(b.device,out_b);
    check(deferred && *deferred == std::vector<uint32_t>(multiview_draw_vert,multiview_draw_vert + sizeof multiview_draw_vert / 4) &&
        native_source && *native_source == *deferred && !ShaderModuleCache::get().acquire_deferred(b.device,out_b),
        "shader runtime retains original view-specialization source without changing native device metadata");
    first.destroy(out_a,&allocator);
    check(!ShaderModuleCache::get().acquire(a.device,out_a) && ShaderModuleCache::get().acquire(b.device,out_b) &&
        deferred && has_view_index(deferred->data(),deferred->size()),
        "shader retirement preserves equal handles on other devices and outstanding source snapshots");
    second.destroy(out_b,nullptr);

    a.max_spirv_version = 0x10000; first = ShaderResources(a);
    std::vector<uint32_t> code(post_draw_vert,post_draw_vert + sizeof post_draw_vert / 4);
    code[1] = 0x10300; const auto original = code;
    info.pCode = code.data(); info.codeSize = code.size() * sizeof(uint32_t);
    check(first.create(&info,&allocator,&out_a) == VK_SUCCESS && providers[0].code[1] == 0x10000 && code == original,
        "shader runtime applies the supplied legacy SPIR-V limit without mutating caller code");
    check(second.create(&info,nullptr,&out_b) == VK_SUCCESS && providers[1].code == original,
        "shader runtime keeps another device's supported SPIR-V version intact");
    first.destroy(out_a,&allocator); second.destroy(out_b,nullptr);

    const auto before = providers[0].destroys;
    providers[0].fail = true;
    check(first.create(&info,&allocator,&out_a) == VK_ERROR_OUT_OF_DEVICE_MEMORY && !out_a &&
        !ShaderModuleCache::get().acquire(a.device,shared_module) && providers[0].destroys == before,
        "shader runtime never registers or destroys garbage output from a failed native create");
    providers[0].fail = false; providers[0].null_success = true;
    check(first.create(&info,&allocator,&out_a) == VK_ERROR_INITIALIZATION_FAILED && !out_a && providers[0].destroys == before,
        "shader runtime rejects successful native creation with a null handle");
    providers[0].null_success = false; providers[0].throw_oom = true;
    check(first.create(&info,&allocator,&out_a) == VK_ERROR_OUT_OF_HOST_MEMORY && !out_a && providers[0].destroys == before,
        "shader runtime translates allocation exceptions without retiring an unowned handle");
    check(providers[0].valid && providers[1].valid && providers[0].destroys == 2 && providers[1].destroys == 2,
        "shader runtime resolves only its supplied provider and retires registered shaders with their allocator");
}
