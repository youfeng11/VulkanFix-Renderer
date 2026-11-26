#pragma once
#include "device_object_key.h"
#include <atomic>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vkfix::state {
// Logical handle ownership only. This layer never resolves/calls a driver or
// enters a compatibility module. Retirement returns handles to the coordinator,
// which runs resource cleanup after the ownership lock has been released.
class ExecutionState {
public:
    struct CommandOwner { VkDevice device{}; VkCommandPool pool{}; };
    struct Queue { VkQueue handle{}; uint32_t family = 0; };
    struct Counts { size_t commands, pools, families, queues, device_queues; };
    void remember_device(VkDevice device) { last_device_.store(device,std::memory_order_relaxed); }
    std::vector<VkCommandBuffer> forget_device(VkDevice);
    void remember_commands(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*);
    void forget_commands(VkDevice, uint32_t, const VkCommandBuffer*);
    std::optional<CommandOwner> command(VkCommandBuffer) const;
    VkDevice command_device(VkCommandBuffer) const;
    VkDevice queue_device(VkQueue) const;
    void remember_pool(VkDevice, VkCommandPool, uint32_t family);
    std::vector<VkCommandBuffer> reset_pool(VkDevice, VkCommandPool, bool destroyed);
    std::optional<uint32_t> command_family(VkDevice, VkCommandBuffer) const;
    void remember_queue(VkDevice, VkQueue, uint32_t family);
    std::optional<Queue> device_queue(VkDevice) const;
    Counts counts() const;
private:
    void erase_command_locked(std::unordered_map<uint64_t,CommandOwner>::iterator);
    mutable std::shared_mutex mutex_;
    std::unordered_map<uint64_t,CommandOwner> commands_;
    std::unordered_map<DeviceObjectKey,std::unordered_set<uint64_t>,DeviceObjectKeyHash> pools_;
    std::unordered_map<DeviceObjectKey,uint32_t,DeviceObjectKeyHash> families_;
    std::unordered_map<uint64_t,VkDevice> queues_;
    std::unordered_map<VkDevice,Queue> device_queues_;
    std::atomic<VkDevice> last_device_{VK_NULL_HANDLE};
};
}
