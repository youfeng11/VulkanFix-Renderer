#pragma once
#include <vulkan/vulkan.h>
#include <cstdlib>
#include <vector>

namespace vkfix::runtime {
inline VkViewport positive_height_viewport(VkViewport viewport) {
    if (viewport.height < 0) {
        viewport.y += viewport.height;
        viewport.height = -viewport.height;
    }
    return viewport;
}

// The pipeline preparation owner releases both allocations with free().
inline VkPipelineViewportStateCreateInfo* copy_positive_height_viewports(
        const VkPipelineViewportStateCreateInfo& input, std::vector<void*>& allocations) {
    allocations.reserve(allocations.size() + 2);
    auto* state = static_cast<VkPipelineViewportStateCreateInfo*>(std::malloc(sizeof(input)));
    auto* values = static_cast<VkViewport*>(std::calloc(input.viewportCount, sizeof(VkViewport)));
    if (!state || !values) {
        std::free(state);
        std::free(values);
        return nullptr;
    }
    for (uint32_t i = 0; i < input.viewportCount; ++i)
        values[i] = positive_height_viewport(input.pViewports[i]);
    *state = input;
    state->pViewports = values;
    allocations.push_back(state);
    allocations.push_back(values);
    return state;
}
}
