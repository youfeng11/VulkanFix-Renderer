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
        if (replace_all) flipped.clear();
        for (uint32_t i = 0; i < count; ++i) flipped[first + i] = viewports[i].height < 0;
    }

    bool needs_flip(bool uses_index, uint32_t constant) const {
        if (uses_index && constant == UINT32_MAX) {
            for (const auto& slot : flipped) if (!slot.second) return false;
            return !flipped.empty();
        }
        const auto found = flipped.find(uses_index ? constant : 0);
        return found != flipped.end() && found->second;
    }
};
}
