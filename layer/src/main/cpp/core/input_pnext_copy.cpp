#include "input_pnext_copy.h"
#include <new>
#include <set>
namespace vkfix {
namespace {
#include "input_pnext_metadata.inc"
} // namespace
VkResult InputPNextCopy::copy(const void *source, InputChainKind kind, bool deep, VkStructureType omitted) {
    nodes.clear();
    payloads.clear();
    std::set<const void *> seen;
    try {
        for (auto node = static_cast<const VkBaseInStructure *>(source); node; node = node->pNext) {
            if (!seen.insert(node).second) {
                nodes.clear();
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (node->sType == omitted) continue;
            auto owned = clone_input_node(node, int(kind), *this, deep);
            if (!owned) {
                nodes.clear();
                return VK_ERROR_EXTENSION_NOT_PRESENT;
            }
            nodes.push_back(std::move(owned));
        }
        for (size_t i = 0; i < nodes.size(); ++i)
            nodes[i]->pNext = i + 1 < nodes.size() ? nodes[i + 1].get() : nullptr;
        return VK_SUCCESS;
    } catch (const std::bad_alloc &) {
        nodes.clear();
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
}
VkResult InputPNextCopy::private_graphics_chain(const void* source, const void*& output) {
    return pipeline_chain(source, output, InputChainKind::GraphicsPipeline, VK_PIPELINE_CREATE_2_DERIVATIVE_BIT, true);
}
VkResult InputPNextCopy::compute_dispatch_chain(const void* source, const void*& output) {
    return pipeline_chain(source, output, InputChainKind::ComputePipeline, VK_PIPELINE_CREATE_2_DISPATCH_BASE_BIT, false);
}
VkResult InputPNextCopy::pipeline_chain(const void* source, const void*& output, InputChainKind kind,
                                        VkPipelineCreateFlags2 clear_flags, bool omit_feedback) {
    nodes.clear();
    payloads.clear();
    output = nullptr;
    const auto* first = static_cast<const VkBaseInStructure*>(source);
    const VkBaseInStructure* last_edit = nullptr;
    auto* fast = first;
    for (auto* node = first; node; node = node->pNext) {
        if (fast && fast->pNext) {
            fast = fast->pNext->pNext;
            if (fast == node->pNext) return VK_ERROR_INITIALIZATION_FAILED;
        } else fast = nullptr;
        if ((omit_feedback && node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) ||
            (node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO &&
             (reinterpret_cast<const VkPipelineCreateFlags2CreateInfo*>(node)->flags & clear_flags)))
            last_edit = node;
    }
    if (!last_edit) { output = source; return VK_SUCCESS; }
    const auto* tail = last_edit->pNext;
    try {
        for (auto* node = first; node != tail; node = node->pNext) {
            if (omit_feedback && node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) continue;
            auto owned = clone_input_node(node, int(kind), *this, false);
            if (!owned) return VK_ERROR_EXTENSION_NOT_PRESENT;
            if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO)
                reinterpret_cast<VkPipelineCreateFlags2CreateInfo*>(owned.get())->flags &= ~clear_flags;
            if (!nodes.empty()) nodes.back()->pNext = owned.get();
            nodes.push_back(std::move(owned));
        }
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    if (nodes.empty()) output = tail;
    else {
        nodes.back()->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<VkBaseInStructure*>(tail));
        output = head();
    }
    return VK_SUCCESS;
}
} // namespace vkfix
