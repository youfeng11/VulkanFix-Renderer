#include "state/execution_state.h"
#include <algorithm>
#include <cstdio>
#include <thread>

using vkfix::state::ExecutionState;
namespace {
unsigned failures = 0;
template<class T> T handle(uint64_t n) {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(static_cast<uintptr_t>(n));
    else return static_cast<T>(n);
}
void check(bool ok, const char* text) { printf("%s: %s\n",ok ? "PASS" : "FAIL",text); failures += !ok; }
bool contains(const std::vector<VkCommandBuffer>& handles, VkCommandBuffer command) {
    return std::find(handles.begin(),handles.end(),command) != handles.end();
}
}
int main() {
    ExecutionState state;
    const auto a = handle<VkDevice>(1), b = handle<VkDevice>(2);
    const auto pool = handle<VkCommandPool>(0x111100000055ull), other_pool = handle<VkCommandPool>(0x222200000055ull);
    const VkCommandBuffer commands[] = {handle<VkCommandBuffer>(10),handle<VkCommandBuffer>(11)};
    const auto other = handle<VkCommandBuffer>(12);
    const auto qa = handle<VkQueue>(20), qb = handle<VkQueue>(21);
    check(!state.command_device(commands[0]) && !state.queue_device(qa) && !state.command(commands[0]),
        "an empty state has no invented command or queue owner");
    state.remember_device(a); state.remember_commands(a,pool,2,commands);
    state.remember_queue(a,qa,3); state.remember_pool(a,pool,3);
    const auto owner = state.command(commands[0]);
    check(owner && owner->device == a && owner->pool == pool && state.command_family(a,commands[0]) == 3,
        "allocated commands retain their exact device, full-width pool and queue family");
    check(state.command_device(commands[0]) == a && state.queue_device(qa) == a && state.device_queue(a)->handle == qa,
        "command and queue lookups share the logical device identity");
    state.remember_device(b); state.remember_commands(b,pool,1,&other); state.remember_queue(b,qb,5); state.remember_pool(b,pool,5);
    check(state.command_device(commands[0]) == a && state.command_device(other) == b && state.command_family(b,other) == 5 &&
        !state.command_family(a,other) && state.device_queue(a)->family == 3 && state.device_queue(b)->family == 5,
        "equal pool handles on different devices retain independent families and command lists");
    auto retired = state.reset_pool(a,pool,false);
    check(retired.size() == 2 && contains(retired,commands[0]) && contains(retired,commands[1]) &&
        state.command(commands[0]) && state.command_family(a,commands[0]) == 3,
        "pool reset returns recording owners for cleanup while preserving allocation ownership");
    retired = state.reset_pool(a,pool,true);
    check(retired.size() == 2 && !state.command(commands[0]) && !state.command_family(a,commands[0]) && state.command(other),
        "pool destruction retires its commands and family without touching another device's equal handle");
    state.remember_commands(a,other_pool,2,commands); state.remember_pool(a,other_pool,7);
    state.forget_commands(a,1,commands);
    check(state.counts().commands == 2 && state.counts().pools == 2 && state.command(commands[1]),
        "explicit free removes one command while preserving its live pool siblings");
    state.forget_commands(a,1,commands + 1);
    check(state.counts().commands == 1 && state.counts().pools == 1 && state.reset_pool(a,other_pool,true).empty(),
        "freeing a pool's final command removes its reverse index without inventing native frees");
    state.remember_commands(a,pool,1,commands); state.remember_commands(a,other_pool,1,commands);
    check(state.reset_pool(a,pool,true).empty() && state.command(commands[0])->pool == other_pool,
        "a reused command handle cannot remain in its old pool's retirement list");
    state.remember_pool(a,other_pool,7);
    retired = state.forget_device(b);
    check(retired.size() == 1 && retired[0] == other && !state.command(other) && !state.device_queue(b) && state.command(commands[0]) &&
        state.queue_device(qa) == a && state.command_family(a,commands[0]) == 7,
        "device retirement returns only its own commands and leaves the other device usable");
    state.forget_device(a);
    const auto empty = state.counts();
    check(!empty.commands && !empty.pools && !empty.families && !empty.queues && !empty.device_queues &&
        !state.command_device(commands[0]) && !state.queue_device(qa),"final device retirement clears every ownership index and fallback");
    state.remember_device(a); state.remember_commands(a,pool,1,commands); state.remember_pool(a,pool,3); state.remember_queue(a,qa,3);
    std::atomic<bool> ready{false}, stop{false}; std::atomic<unsigned> errors{0}, reads{0};
    std::thread reader([&] {
        ready.store(true,std::memory_order_release);
        while (!stop.load(std::memory_order_acquire)) {
            if (state.command_device(commands[0]) != a || state.queue_device(qa) != a || state.command_family(a,commands[0]) != 3) ++errors;
            ++reads;
        }
    });
    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    for (unsigned i = 0; i < 512; ++i) {
        state.remember_device(b); state.remember_pool(b,pool,5); state.remember_commands(b,pool,1,&other); state.remember_queue(b,qb,5);
        state.reset_pool(b,pool,false); state.forget_device(b);
    }
    stop.store(true,std::memory_order_release); reader.join();
    check(reads && !errors,"concurrent other-device churn cannot redirect live command, queue or pool-family lookups");
    bool bounded = true;
    for (unsigned i = 0; i < 512; ++i) {
        state.remember_commands(b,other_pool,1,&other); state.reset_pool(b,other_pool,true);
        const auto counts = state.counts(); bounded &= counts.commands == 1 && counts.pools == 1;
    }
    check(bounded,"transient pools leave no stale reverse indices on a persistent device");
    state.forget_device(a);
    printf("Execution state failures: %u\n",failures); return failures ? 1 : 0;
}
