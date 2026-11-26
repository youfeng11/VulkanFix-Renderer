#include "execution_state.h"
#include <mutex>

namespace vkfix::state {
namespace {
template<class T> uint64_t key(T handle) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(handle)); }
VkCommandBuffer command_handle(uint64_t key) { return reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(key)); }
}
void ExecutionState::erase_command_locked(std::unordered_map<uint64_t,CommandOwner>::iterator command) {
    const auto pool = pools_.find(DeviceObjectKey::make(command->second.device,command->second.pool));
    if (pool != pools_.end()) {
        pool->second.erase(command->first);
        if (pool->second.empty()) pools_.erase(pool);
    }
    commands_.erase(command);
}
void ExecutionState::remember_commands(VkDevice device, VkCommandPool pool, uint32_t count, const VkCommandBuffer* commands) {
    if (!commands || !count) return;
    std::unique_lock lock(mutex_);
    const auto owner = DeviceObjectKey::make(device,pool);
    for (uint32_t i = 0; i < count; ++i) {
        const auto id = key(commands[i]);
        const auto previous = commands_.find(id);
        if (previous != commands_.end() && (previous->second.device != device || previous->second.pool != pool))
            erase_command_locked(previous);
        commands_.insert_or_assign(id,CommandOwner{device,pool}); pools_[owner].insert(id);
    }
}
void ExecutionState::forget_commands(VkDevice device, uint32_t count, const VkCommandBuffer* commands) {
    if (!commands) return;
    std::unique_lock lock(mutex_);
    for (uint32_t i = 0; i < count; ++i) {
        const auto found = commands_.find(key(commands[i]));
        if (found != commands_.end() && found->second.device == device) erase_command_locked(found);
    }
}
std::optional<ExecutionState::CommandOwner> ExecutionState::command(VkCommandBuffer command) const {
    std::shared_lock lock(mutex_); const auto found = commands_.find(key(command));
    return found == commands_.end() ? std::nullopt : std::optional<CommandOwner>(found->second);
}
VkDevice ExecutionState::command_device(VkCommandBuffer command) const {
    const auto owner = this->command(command);
    return owner ? owner->device : last_device_.load(std::memory_order_relaxed);
}
VkDevice ExecutionState::queue_device(VkQueue queue) const {
    std::shared_lock lock(mutex_); const auto found = queues_.find(key(queue));
    return found == queues_.end() ? last_device_.load(std::memory_order_relaxed) : found->second;
}
void ExecutionState::remember_pool(VkDevice device, VkCommandPool pool, uint32_t family) {
    std::unique_lock lock(mutex_); families_.insert_or_assign(DeviceObjectKey::make(device,pool),family);
}
std::optional<uint32_t> ExecutionState::command_family(VkDevice device, VkCommandBuffer command) const {
    std::shared_lock lock(mutex_); const auto found = commands_.find(key(command));
    if (found == commands_.end() || found->second.device != device) return {};
    const auto pool = families_.find(DeviceObjectKey::make(device,found->second.pool));
    return pool == families_.end() ? std::nullopt : std::optional<uint32_t>(pool->second);
}
std::vector<VkCommandBuffer> ExecutionState::reset_pool(VkDevice device, VkCommandPool pool, bool destroyed) {
    std::vector<VkCommandBuffer> commands;
    std::unique_lock lock(mutex_); const auto owner = DeviceObjectKey::make(device,pool);
    const auto found = pools_.find(owner);
    if (found != pools_.end()) {
        commands.reserve(found->second.size());
        for (auto id : found->second) commands.push_back(command_handle(id));
        if (destroyed) {
            for (auto id : found->second) commands_.erase(id);
            pools_.erase(found);
        }
    }
    if (destroyed) families_.erase(owner);
    return commands;
}
void ExecutionState::remember_queue(VkDevice device, VkQueue queue, uint32_t family) {
    if (!queue) return;
    std::unique_lock lock(mutex_); queues_.insert_or_assign(key(queue),device);
    device_queues_.insert_or_assign(device,Queue{queue,family});
}
std::optional<ExecutionState::Queue> ExecutionState::device_queue(VkDevice device) const {
    std::shared_lock lock(mutex_); const auto found = device_queues_.find(device);
    return found == device_queues_.end() ? std::nullopt : std::optional<Queue>(found->second);
}
std::vector<VkCommandBuffer> ExecutionState::forget_device(VkDevice device) {
    std::vector<VkCommandBuffer> commands;
    std::unique_lock lock(mutex_);
    for (const auto& command : commands_) if (command.second.device == device) commands.push_back(command_handle(command.first));
    for (auto command : commands) commands_.erase(key(command));
    const auto erase = [device](auto& objects) {
        for (auto it = objects.begin(); it != objects.end();)
            if (it->first.device == device) it = objects.erase(it); else ++it;
    };
    erase(pools_); erase(families_);
    for (auto it = queues_.begin(); it != queues_.end();) if (it->second == device) it = queues_.erase(it); else ++it;
    device_queues_.erase(device);
    auto last = device; last_device_.compare_exchange_strong(last,VK_NULL_HANDLE,std::memory_order_relaxed);
    return commands;
}
ExecutionState::Counts ExecutionState::counts() const {
    std::shared_lock lock(mutex_);
    return {commands_.size(),pools_.size(),families_.size(),queues_.size(),device_queues_.size()};
}
}
