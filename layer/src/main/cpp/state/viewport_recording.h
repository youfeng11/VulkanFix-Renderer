#pragma once
#include <vulkan/vulkan.h>
#include <map>

namespace vkfix::state {
// Dynamic viewport signs and the bound graphics pipeline for one recording.
// The module holds its state lock while accessing this record.
struct ViewportRecording {
    VkDevice device{};
    VkPipeline pipeline{};
    std::map<uint32_t, bool> flipped;
    uint32_t flipped_count = 0;

    void clear_viewports() {
        flipped.clear();
        flipped_count = 0;
    }

    bool would_mix(uint32_t first, uint32_t count, const VkViewport* replacements, bool replace_all = false) const {
        bool positive = false, negative = false;
        for (const auto& slot : flipped) {
            if (replace_all) break;
            if (slot.first >= first && slot.first - first < count) continue;
            if (slot.second) negative = true; else positive = true;
        }
        for (uint32_t i = 0; i < count; ++i) {
            if (replacements[i].height < 0) negative = true; else positive = true;
        }
        return negative && positive;
    }

    void update(uint32_t first, uint32_t count, const VkViewport* viewports, bool replace_all = false) {
        if (replace_all) clear_viewports();
        for (uint32_t i = 0; i < count; ++i) {
            auto& slot = flipped[first + i];
            const bool negative = viewports[i].height < 0;
            if (slot == negative) continue;
            if (negative) ++flipped_count;
            else --flipped_count;
            slot = negative;
        }
    }

    bool needs_flip(bool uses_index, uint32_t constant) const {
        if (uses_index && constant == UINT32_MAX) return flipped_count && flipped_count == flipped.size();
        const auto found = flipped.find(uses_index ? constant : 0);
        return found != flipped.end() && found->second;
    }
};
}
