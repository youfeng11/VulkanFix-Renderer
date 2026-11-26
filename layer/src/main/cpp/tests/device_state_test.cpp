#include "state/device_state.h"
#include <cstdio>
#include <thread>
using vkfix::state::DeviceState;
namespace {
unsigned failures = 0;
template<class T> T handle(uintptr_t id) { return reinterpret_cast<T>(id); }
void check(bool ok, const char* text) { printf("%s: %s\n",ok ? "PASS" : "FAIL",text); failures += !ok; }
}
int main() {
    DeviceState state;
    const auto a = handle<VkDevice>(1), b = handle<VkDevice>(2);
    const auto pa = handle<VkPhysicalDevice>(3), pb = handle<VkPhysicalDevice>(4);
    check(state.empty() && !state.primary() && !state.physical(a) && !state.uses_compatibility(VK_NULL_HANDLE),
        "empty state exposes neither physical ownership nor compatibility for a null device");
    state.remember(a,pa); state.enable_compatibility(a);
    state.remember(b,pb); state.enable_compatibility(b);
    check(state.primary() == b && state.physical(a) == pa && state.physical(b) == pb &&
        state.uses_compatibility(a) && state.uses_compatibility(b),"each logical device retains its physical identity and compatibility membership");
    state.forget(b);
    check(!state.physical(b) && state.uses_compatibility(b) && state.physical(a) == pa,
        "physical retirement and compatibility cleanup remain separate lifecycle steps");
    state.disable_compatibility(b);
    check(state.primary() == a && !state.uses_compatibility(b) && state.uses_compatibility(a),
        "removing the primary restores the surviving logical device's hot membership path");
    state.remember(b,pb); state.enable_compatibility(b); state.forget(a); state.disable_compatibility(a);
    check(state.primary() == b && state.uses_compatibility(b) && state.physical(b) == pb,
        "retiring a non-primary cannot overwrite the current device or its physical identity");
    state.forget(b); state.disable_compatibility(b);
    check(state.empty() && !state.primary() && !state.uses_compatibility(b),"final retirement clears every logical device index");
    state.remember(a,pa); state.enable_compatibility(a);
    std::atomic<bool> ready{false}, stop{false}; std::atomic<unsigned> errors{0}, reads{0};
    std::thread reader([&] {
        ready.store(true,std::memory_order_release);
        while (!stop.load(std::memory_order_acquire)) {
            if (state.physical(a) != pa || !state.uses_compatibility(a)) ++errors;
            ++reads;
        }
    });
    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    for (unsigned i = 0; i < 512; ++i) {
        state.remember(b,pb); state.enable_compatibility(b); state.forget(b); state.disable_compatibility(b);
    }
    stop.store(true,std::memory_order_release); reader.join();
    check(reads && !errors,"concurrent creation and retirement preserve the surviving device's identity and membership");
    state.forget(a); state.disable_compatibility(a); state.remember(a,pb); state.enable_compatibility(a);
    check(state.physical(a) == pb && state.primary() == a,"handle reuse publishes the new physical identity");
    state.forget(a); state.disable_compatibility(a);
    printf("Device state failures: %u\n",failures); return failures ? 1 : 0;
}
