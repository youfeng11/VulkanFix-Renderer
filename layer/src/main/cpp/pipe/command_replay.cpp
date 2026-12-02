#include "command_replay.h"
#include <algorithm>

namespace vkfix::pipe {
namespace {
struct ReplayPosition;
thread_local ReplayPosition* current_replay = nullptr;
struct ReplayPosition {
    const std::vector<RecordedCommand>& actions;
    VkCommandBuffer command;
    uint32_t view;
    uint32_t attachment_layers;
    std::size_t index = 0;
    ReplayPosition* previous = current_replay;
    ReplayPosition(const std::vector<RecordedCommand>& commands, VkCommandBuffer buffer, uint32_t view_index,
                   uint32_t layers)
        : actions(commands), command(buffer), view(view_index), attachment_layers(layers) { current_replay = this; }
    ~ReplayPosition() { current_replay = previous; }
};
struct ReplayConditional {
    VkCommandBuffer command;
    uint32_t view;
    const RecordedCommand* active = nullptr;
    ~ReplayConditional() {
        if (!active || !active->cleanup) return;
        try { active->cleanup(command, view); } catch (...) {}
    }
};
}
uint32_t replay_attachment_layers() {
    return current_replay ? current_replay->attachment_layers : 1u;
}
VkBuffer* replay_conditional_snapshot(VkCommandBuffer command) {
    if (!current_replay || current_replay->command != command ||
        current_replay->index >= current_replay->actions.size()) return nullptr;
    return current_replay->actions[current_replay->index].conditional_snapshot.get();
}
VkResult restore_replay_state(VkCommandBuffer command) {
    const auto* position = current_replay;
    if (!position || position->command != command) return VK_ERROR_FEATURE_NOT_PRESENT;
    for (std::size_t i = 0; i < position->index; ++i) {
        const auto& action = position->actions[i];
        if (!action.state) continue;
        const auto& call = action.split ? action.within : action.replay;
        if (!call) return VK_ERROR_FEATURE_NOT_PRESENT;
        const auto status = call(command, position->view);
        if (status != VK_SUCCESS) return status;
    }
    return VK_SUCCESS;
}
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
                        std::size_t end, VkCommandBuffer command, uint32_t view, uint32_t attachment_layers) {
    const auto begins = std::count_if(actions.begin() + begin, actions.begin() + end,
        [](const auto& action) { return action.query_delta > 0; });
    ReplayQueries queries(command, view, begins);
    ReplayPosition position(actions, command, view, attachment_layers);
    ReplayConditional conditional{command, view};
    std::size_t pending = begin;
    for (std::size_t i = 0; i < begin; ++i) {
        if (actions[i].conditional_delta > 0) pending = i;
        else if (actions[i].conditional_delta < 0) pending = begin;
    }
    for (std::size_t i = 0; i < end; ++i) {
        if (i == begin && pending != begin) {
            position.index = pending;
            const auto& opening = actions[pending];
            if (!opening.replay || !opening.cleanup) return VK_ERROR_FEATURE_NOT_PRESENT;
            const auto status = opening.replay(command, view);
            if (status != VK_SUCCESS) return status;
            conditional.active = &opening;
        }
        const auto& action = actions[i];
        // Restore the logical state at a continuation boundary for this view.
        if (i < begin && !action.state) continue;
        const auto& call = action.split ? action.within : action.replay;
        if (!call) return VK_ERROR_FEATURE_NOT_PRESENT;
        if ((action.conditional_delta > 0 && (conditional.active || !action.cleanup)) ||
            (action.conditional_delta < 0 && !conditional.active)) return VK_ERROR_FEATURE_NOT_PRESENT;
        position.index = i;
        const auto status = call(command, view);
        if (status != VK_SUCCESS) return status;
        queries.applied(action);
        if (action.conditional_delta > 0) conditional.active = &action;
        else if (action.conditional_delta < 0) conditional.active = nullptr;
    }
    return queries.empty() ? VK_SUCCESS : VK_ERROR_FEATURE_NOT_PRESENT;
}
}
