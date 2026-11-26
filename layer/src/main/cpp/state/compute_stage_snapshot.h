#pragma once
#include <vulkan/vulkan.h>
#include <optional>
#include <string>
#include <vector>

namespace vkfix::state {
// Owns the stage parameters needed when compiling a dispatch-base variant
// after the application has released its pipeline creation inputs.
struct ComputeStageSnapshot {
    VkPipelineShaderStageCreateFlags flags{};
    std::string entry = "main";
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    std::optional<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> subgroup_size;
    std::optional<VkPipelineRobustnessCreateInfo> robustness;
    bool has_specialization = false;

    explicit ComputeStageSnapshot(const VkPipelineShaderStageCreateInfo& stage) : flags(stage.flags) {
        if (stage.pName) entry = stage.pName;
        if (const auto* spec = stage.pSpecializationInfo) {
            has_specialization = true;
            if (spec->mapEntryCount) entries.assign(spec->pMapEntries, spec->pMapEntries + spec->mapEntryCount);
            if (spec->dataSize) {
                const auto* bytes = static_cast<const uint8_t*>(spec->pData);
                data.assign(bytes, bytes + spec->dataSize);
            }
        }
        for (auto* node = static_cast<const VkBaseInStructure*>(stage.pNext); node; node = node->pNext) {
            if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
                subgroup_size = *reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(node);
                subgroup_size->pNext = nullptr;
            } else if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO) {
                robustness = *reinterpret_cast<const VkPipelineRobustnessCreateInfo*>(node);
                robustness->pNext = nullptr;
            }
        }
    }

    VkPipelineShaderStageCreateInfo describe(VkShaderModule module, VkSpecializationInfo& spec,
                                             VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& subgroup) const {
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.flags = flags;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = module;
        stage.pName = entry.c_str();
        if (robustness) stage.pNext = &*robustness;
        if (subgroup_size) {
            subgroup = *subgroup_size;
            subgroup.pNext = stage.pNext;
            stage.pNext = &subgroup;
        }
        if (has_specialization) {
            spec = {uint32_t(entries.size()), entries.data(), data.size(), data.data()};
            stage.pSpecializationInfo = &spec;
        }
        return stage;
    }
};
}
