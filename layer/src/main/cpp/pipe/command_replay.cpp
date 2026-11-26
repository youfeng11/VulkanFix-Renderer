#include "command_replay.h"
#include <algorithm>

namespace vkfix::pipe {
ReplayQueries::ReplayQueries(VkCommandBuffer command, uint32_t view, std::size_t max_begins)
    : command_(command), view_(view) {
    // Allocate before issuing any native begin-query command.
    active_.reserve(max_begins);
}

ReplayQueries::~ReplayQueries() { close(); }

void ReplayQueries::applied(const RecordedCommand& action) {
    if (action.query_delta > 0) active_.push_back(&action);
    if (action.query_delta < 0) {
        const auto found = std::find_if(active_.begin(), active_.end(), [&](const auto* start) {
            return start->query_pool == action.query_pool && start->query_index == action.query_index;
        });
        if (found != active_.end()) active_.erase(found);
    }
}

void ReplayQueries::close() noexcept {
    for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
        try {
            if ((*it)->cleanup) (*it)->cleanup(command_, view_);
        } catch (...) {
            // Continue closing earlier queries if one cleanup fails.
        }
    }
    active_.clear();
}

VkResult replay_segment(const std::vector<RecordedCommand>& actions, std::size_t begin,
                        std::size_t end, VkCommandBuffer command, uint32_t view) {
    const auto begins = std::count_if(actions.begin() + begin, actions.begin() + end,
        [](const auto& action) { return action.query_delta > 0; });
    ReplayQueries queries(command, view, begins);
    for (std::size_t i = 0; i < end; ++i) {
        const auto& action = actions[i];
        // Restore the logical state at a continuation boundary for this view.
        if (i < begin && !action.state) continue;
        const auto& call = action.split ? action.within : action.replay;
        if (!call) return VK_ERROR_FEATURE_NOT_PRESENT;
        const auto status = call(command, view);
        if (status != VK_SUCCESS) return status;
        queries.applied(action);
    }
    return queries.empty() ? VK_SUCCESS : VK_ERROR_FEATURE_NOT_PRESENT;
}
}
