#include "runtime/device_addresses.h"
#include "core/layer_module.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
#include <string>
namespace {
template<class T> T handle(uint64_t value) {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(uintptr_t(value));
    else return T(value);
}
const auto buffer_handle = handle<VkBuffer>(0xfabc123400000055ull);
const auto memory_handle = handle<VkDeviceMemory>(0xfeed123400000066ull);
constexpr VkDeviceAddress native_address = 0xdeadbeef12345678ull;
struct Provider {
    VkDevice device{};
    vkfix::backend::DeviceDispatchTable* native = nullptr;
    bool valid = true, handled = false;
    unsigned lookups = 0, native_calls = 0;
};
std::array<Provider,2> providers;
template<unsigned N> VKAPI_ATTR VkDeviceAddress VKAPI_CALL address(VkDevice device, const VkBufferDeviceAddressInfo* info) {
    auto& p = providers[N]; p.valid &= device == p.device && info->buffer == buffer_handle; ++p.native_calls; return native_address + N;
}
template<unsigned N> VKAPI_ATTR uint64_t VKAPI_CALL memory_address(VkDevice device, const VkDeviceMemoryOpaqueCaptureAddressInfo* info) {
    auto& p = providers[N]; p.valid &= device == p.device && info->memory == memory_handle; return native_address + N;
}
const vkfix::backend::DeviceDispatchTable* lookup(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.lookups; return p.native; }
struct Observer : IVulkanLayerModule {
    Provider& p;
    explicit Observer(Provider& p) : p(p) {}
    const char* get_name() const override { return "device address runtime observer"; }
    bool on_get_buffer_device_address(VkDevice device, const VkBufferDeviceAddressInfo* info, VkDeviceAddress& value) override {
        p.valid &= device == p.device && info->buffer == buffer_handle; value = native_address - 1; return p.handled;
    }
};
}
void run_device_address_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    providers = {}; std::array<vkfix::backend::DeviceDispatchTable,2> native;
    native[0].GetBufferDeviceAddress = address<0>; native[1].GetBufferDeviceAddress = address<1>;
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = handle<VkDevice>(0xd201 + i); p.native = &native[i]; Observer observer(p);
        DeviceAddressContext context{p.device,&p,&observer,nullptr,lookup}; DeviceAddresses resources(context);
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; info.buffer = buffer_handle;
        p.handled = true;
        check(resources.buffer(&info) == native_address - 1 && !p.lookups,
            "device address runtime avoids backend resolution after handled emulation");
        p.handled = false;
        check(resources.buffer(&info) == native_address + i && p.lookups == 1 && p.native_calls == 1,
            "device address runtime uses the supplied device table and retains the full native address");
        native[i].GetBufferDeviceAddress = nullptr;
        check(resources.buffer(&info) == 0 && p.native_calls == 1,
            "missing device address route returns zero without probing unenabled aliases");
        VkDeviceMemoryOpaqueCaptureAddressInfo memory_info{VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO}; memory_info.memory = memory_handle;
        check(resources.buffer_capture(&info) == 0xfabc123400000055ull && resources.memory_capture(&memory_info) == 0xfeed123400000066ull && info.buffer == buffer_handle && memory_info.memory == memory_handle,
            "device address runtime keeps all 64 handle bits in legacy capture tokens on every ABI");
        check(!resources.buffer_capture(nullptr) && !resources.memory_capture(nullptr),
            "device address runtime retains null legacy capture-query behavior");
        native[i].GetBufferOpaqueCaptureAddress = i ? address<1> : address<0>;
        native[i].GetDeviceMemoryOpaqueCaptureAddress = i ? memory_address<1> : memory_address<0>;
        check(resources.buffer_capture(&info) == native_address + i && resources.memory_capture(&memory_info) == native_address + i,
            "both capture queries use the owning device's native entry points");
    }
    check(providers[0].valid && providers[1].valid,
        "device address runtime isolates providers and equal object handles across logical devices");
}
#ifdef VKFIX_ADDRESS_STANDALONE
namespace { unsigned failures = 0; void check(bool okay, const char* name) { std::printf("%s: %s\n",okay ? "PASS" : "FAIL",name); failures += !okay; } }
int main() { run_device_address_runtime_regressions(check); std::printf("Device address failures: %u; pointer bits: %zu\n",failures,sizeof(void*) * 8); return failures ? 1 : 0; }
#endif
