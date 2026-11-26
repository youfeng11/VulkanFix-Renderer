#pragma once
#include <vulkan/vulkan.h>

namespace vkfix::backend {
VkPipelineStageFlags legacy_stage_mask(VkPipelineStageFlags2);
// Output arrays have the corresponding barrier counts. Stage masks accumulate across dependencies.
void lower_dependency(const VkDependencyInfo& dep, VkMemoryBarrier* memory,
                      VkBufferMemoryBarrier* buffers, VkImageMemoryBarrier* images,
                      VkPipelineStageFlags& source_stages, VkPipelineStageFlags& destination_stages);
}
