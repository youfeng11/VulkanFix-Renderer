#pragma once
#include <vulkan/vulkan.h>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace vkfix::pipe {
using Replay = std::function<VkResult(VkCommandBuffer, uint32_t)>;

struct RecordedCommand {
    bool state;
    Replay replay;
    bool split = false;
    Replay within; // In-subpass equivalent when a query prevents a split.
    int query_delta = 0;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    uint32_t query_index = 0;
    Replay cleanup;
    int conditional_delta = 0;
    std::shared_ptr<VkBuffer> conditional_snapshot;
    bool requires_single_layer = false;
};

class ScopedConditionalPause {
public:
    ScopedConditionalPause(VkCommandBuffer command, const VkConditionalRenderingBeginInfoEXT* condition,
                           PFN_vkCmdBeginConditionalRenderingEXT begin, PFN_vkCmdEndConditionalRenderingEXT end)
        : command_(command), condition_(condition), begin_(begin), valid_(!condition || (begin && end)) {
        if (condition_ && valid_) end(command_);
    }
    ScopedConditionalPause(const ScopedConditionalPause&) = delete;
    ScopedConditionalPause& operator=(const ScopedConditionalPause&) = delete;
    ~ScopedConditionalPause() {
        if (condition_ && valid_) begin_(command_, condition_);
    }
    bool valid() const { return valid_; }
private:
    VkCommandBuffer command_;
    const VkConditionalRenderingBeginInfoEXT* condition_;
    PFN_vkCmdBeginConditionalRenderingEXT begin_;
    bool valid_;
};

class ReplayQueries {
public:
    ReplayQueries(VkCommandBuffer command, uint32_t view, std::size_t max_begins);
    ReplayQueries(const ReplayQueries&) = delete;
    ReplayQueries& operator=(const ReplayQueries&) = delete;
    ~ReplayQueries();
    void applied(const RecordedCommand& action);
    bool empty() const { return active_.empty(); }
    void close() noexcept;
private:
    VkCommandBuffer command_;
    uint32_t view_;
    std::vector<const RecordedCommand*> active_;
};

VkResult replay_segment(const std::vector<RecordedCommand>& actions, std::size_t begin,
                        std::size_t end, VkCommandBuffer command, uint32_t view, uint32_t attachment_layers = 1);
VkResult restore_replay_state(VkCommandBuffer command);
uint32_t replay_attachment_layers();
VkBuffer* replay_conditional_snapshot(VkCommandBuffer command);
}
