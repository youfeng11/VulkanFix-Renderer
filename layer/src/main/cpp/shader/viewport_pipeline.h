#pragma once
#include "shader_rewriter.h"
#include <optional>
#include <spirv/unified1/spirv.hpp>
#include <vulkan/vulkan.h>

namespace vkfix::shader {
struct PositionStage {
    uint32_t index;
    spv::ExecutionModel model;
};

// Only the final pre-rasterization stage determines the rasterized position.
inline std::optional<PositionStage> viewport_position_stage(const VkGraphicsPipelineCreateInfo& pipeline) {
    std::optional<PositionStage> selected;
    for (uint32_t i = 0; i < pipeline.stageCount; ++i) {
        switch (pipeline.pStages[i].stage) {
        case VK_SHADER_STAGE_GEOMETRY_BIT: return PositionStage{i, spv::ExecutionModelGeometry};
        case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
            selected = PositionStage{i, spv::ExecutionModelTessellationEvaluation};
            break;
        case VK_SHADER_STAGE_VERTEX_BIT:
            if (!selected) selected = PositionStage{i, spv::ExecutionModelVertex};
            break;
        default: break;
        }
    }
    return selected;
}

enum class StaticViewportAction { FlipPosition, AdjustUnusedSlots, KeepOriginal };

inline StaticViewportAction static_viewport_action(const VkPipelineViewportStateCreateInfo& state,
                                                    const std::vector<uint32_t>& shader) {
    bool all_negative = true;
    for (uint32_t i = 0; i < state.viewportCount; ++i)
        if (state.pViewports[i].height >= 0) { all_negative = false; break; }
    if (all_negative) return StaticViewportAction::FlipPosition;
    uint32_t index = 0;
    if (ShaderRewriter::uses_viewport_index(shader) &&
        (!ShaderRewriter::constant_viewport_index(shader, index) || index >= state.viewportCount))
        return StaticViewportAction::KeepOriginal;
    return state.pViewports[index].height < 0 ? StaticViewportAction::FlipPosition
                                              : StaticViewportAction::AdjustUnusedSlots;
}
}
