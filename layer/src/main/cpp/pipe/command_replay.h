#pragma once
#include <vulkan/vulkan.h>
#include <cstddef>
#include <functional>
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
                        std::size_t end, VkCommandBuffer command, uint32_t view);
}
