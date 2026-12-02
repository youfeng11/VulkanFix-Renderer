#include "multiview_render_pass.h"
#include "driver_loader.h"
#include "layout_compat.h"
#include "backend/shader_capabilities.h"
#include <algorithm>
#include <set>
#include <stdexcept>

namespace vkfix {
namespace {
template<class T> std::vector<T> copy(uint32_t count, const T* data) {
    if (!count) return {};
    if (!data) throw std::invalid_argument("missing render-pass array");
    return {data, data + count};
}
template<class F> void references(const MultiviewPassPlan::Subpass& subpass, bool resolves, F visit) {
    for (const auto& ref : subpass.inputs) visit(ref);
    for (const auto& ref : subpass.colors) visit(ref);
    if (subpass.depth) visit(*subpass.depth);
    if (resolves) {
        for (const auto& ref : subpass.resolves) visit(ref);
        if (subpass.depth_resolve) {
            const auto& ref = subpass.depth_resolve->attachment;
            visit(VkAttachmentReference{ref.attachment, ref.layout});
        }
    }
}
bool used(const MultiviewPassPlan::Subpass& subpass, uint32_t attachment, bool resolves = true) {
    bool result = false;
    references(subpass, resolves, [&](const VkAttachmentReference& ref) { result |= ref.attachment == attachment; });
    return result;
}
VkImageLayout layout(const MultiviewPassPlan::Subpass& subpass, uint32_t attachment) {
    VkImageLayout result = VK_IMAGE_LAYOUT_UNDEFINED;
    references(subpass, true, [&](const VkAttachmentReference& ref) {
        if (ref.attachment == attachment) result = ref.layout;
    });
    return result;
}
VkImageLayout stencil_layout(VkImageLayout layout) {
    switch (layout) {
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
        return VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL;
    default:
        return layout;
    }
}
bool has_stencil(VkFormat format) {
    return format == VK_FORMAT_S8_UINT || format == VK_FORMAT_D16_UNORM_S8_UINT ||
        format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}
void synchronize_attachment_loads(std::vector<VkSubpassDependency>& dependencies,
                                  const std::vector<VkAttachmentDescription>& attachments) {
    VkPipelineStageFlags stages = 0;
    VkAccessFlags accesses = 0;
    for (const auto& attachment : attachments) {
        const auto format = attachment.format;
        const bool depth_stencil = has_stencil(format) || format == VK_FORMAT_D16_UNORM ||
            format == VK_FORMAT_X8_D24_UNORM_PACK32 || format == VK_FORMAT_D32_SFLOAT;
        if (depth_stencil) {
            const bool depth_load = format != VK_FORMAT_S8_UINT && attachment.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
            const bool stencil_load = has_stencil(format) && attachment.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
            if (depth_load || stencil_load) {
                stages |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
                accesses |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
            }
        } else if (attachment.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
            stages |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            accesses |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
        }
    }
    // A physical pass may reload an attachment whose original dependency
    // covered only the logical subpass's shader read.
    for (auto& dependency : dependencies)
        if (dependency.srcSubpass == VK_SUBPASS_EXTERNAL && dependency.dstSubpass == 0) {
            dependency.dstStageMask |= stages;
            dependency.dstAccessMask |= accesses;
        }
}
bool depth_only_layout(VkImageLayout layout) {
    return layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL || layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
}
VkImageLayout stencil_layout(const MultiviewPassPlan::Subpass& subpass, uint32_t attachment) {
    const auto main = layout(subpass, attachment);
    if (!depth_only_layout(main)) return stencil_layout(main);
    if (subpass.depth && subpass.depth->attachment == attachment && subpass.stencil)
        return subpass.stencil->stencilLayout;
    if (subpass.depth_resolve && subpass.depth_resolve->attachment.attachment == attachment && subpass.depth_resolve->stencil)
        return subpass.depth_resolve->stencil->stencilLayout;
    return VK_IMAGE_LAYOUT_UNDEFINED;
}
void sanitize(MultiviewPassPlan::Chunk& chunk) {
    for (auto& attachment : chunk.attachments) {
        attachment.initialLayout = LayoutCompat::sanitize(attachment.initialLayout);
        attachment.finalLayout = LayoutCompat::sanitize(attachment.finalLayout);
    }
    for (auto& ref : chunk.inputs) ref.layout = LayoutCompat::sanitize(ref.layout);
    for (auto& ref : chunk.colors) ref.layout = LayoutCompat::sanitize(ref.layout);
    for (auto& ref : chunk.resolves) ref.layout = LayoutCompat::sanitize(ref.layout);
    if (chunk.depth) chunk.depth->layout = LayoutCompat::sanitize(chunk.depth->layout);
}
}

template<class Invoke>
static VkResult with_single_subpass_render_pass2(const VkRenderPassCreateInfo& info,
    uint32_t view_mask, const VkSubpassDescriptionDepthStencilResolve* resolve,
    const std::vector<VkImageAspectFlags>& input_aspects,
    const std::vector<VkAttachmentDescriptionStencilLayout>& stencil_attachments,
    const VkAttachmentReferenceStencilLayout* stencil_reference, Invoke&& invoke) {
    std::vector<VkAttachmentDescription2> attachments;
    attachments.reserve(info.attachmentCount);
    for (uint32_t i = 0; i < info.attachmentCount; ++i) {
        const auto& a = info.pAttachments[i];
        const auto* stencil = !stencil_attachments.empty() && stencil_attachments[i].sType ?
            &stencil_attachments[i] : nullptr;
        attachments.push_back({VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, stencil, a.flags,
            a.format, a.samples, a.loadOp, a.storeOp, a.stencilLoadOp, a.stencilStoreOp,
            a.initialLayout, a.finalLayout});
    }
    const auto ref2 = [](const VkAttachmentReference& ref, VkImageAspectFlags aspects) {
        return VkAttachmentReference2{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr,
            ref.attachment, ref.layout, aspects};
    };
    const auto& source = info.pSubpasses[0];
    std::vector<VkAttachmentReference2> inputs, colors, resolves;
    inputs.reserve(source.inputAttachmentCount);
    for (uint32_t i = 0; i < source.inputAttachmentCount; ++i)
        inputs.push_back(ref2(source.pInputAttachments[i], input_aspects.at(i)));
    colors.reserve(source.colorAttachmentCount);
    if (source.pResolveAttachments) resolves.reserve(source.colorAttachmentCount);
    for (uint32_t i = 0; i < source.colorAttachmentCount; ++i) {
        colors.push_back(ref2(source.pColorAttachments[i], VK_IMAGE_ASPECT_COLOR_BIT));
        if (source.pResolveAttachments)
            resolves.push_back(ref2(source.pResolveAttachments[i], VK_IMAGE_ASPECT_COLOR_BIT));
    }
    auto depth = source.pDepthStencilAttachment ? ref2(*source.pDepthStencilAttachment, 0) : VkAttachmentReference2{};
    depth.pNext = stencil_reference;
    VkSubpassDescription2 subpass{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, resolve};
    subpass.pipelineBindPoint = source.pipelineBindPoint;
    subpass.viewMask = view_mask;
    subpass.inputAttachmentCount = source.inputAttachmentCount;
    subpass.pInputAttachments = inputs.empty() ? nullptr : inputs.data();
    subpass.colorAttachmentCount = source.colorAttachmentCount;
    subpass.pColorAttachments = colors.empty() ? nullptr : colors.data();
    subpass.pResolveAttachments = resolves.empty() ? nullptr : resolves.data();
    subpass.pDepthStencilAttachment = source.pDepthStencilAttachment ? &depth : nullptr;
    std::vector<VkSubpassDependency2> dependencies;
    dependencies.reserve(info.dependencyCount);
    for (uint32_t i = 0; i < info.dependencyCount; ++i) {
        const auto& d = info.pDependencies[i];
        dependencies.push_back({VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2, nullptr, d.srcSubpass, d.dstSubpass,
            d.srcStageMask, d.dstStageMask, d.srcAccessMask, d.dstAccessMask, d.dependencyFlags, 0});
    }
    VkRenderPassCreateInfo2 create{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2};
    create.attachmentCount = uint32_t(attachments.size());
    create.pAttachments = attachments.data();
    create.subpassCount = 1;
    create.pSubpasses = &subpass;
    create.dependencyCount = uint32_t(dependencies.size());
    create.pDependencies = dependencies.empty() ? nullptr : dependencies.data();
    return invoke(create);
}

VkResult create_single_subpass_render_pass2(PFN_vkCreateRenderPass2 create_pass, VkDevice device,
    const VkRenderPassCreateInfo& info,
    uint32_t view_mask, const VkSubpassDescriptionDepthStencilResolve* resolve, VkRenderPass& pass,
    const std::vector<VkImageAspectFlags>& input_aspects,
    const std::vector<VkAttachmentDescriptionStencilLayout>& stencil_attachments,
    const VkAttachmentReferenceStencilLayout* stencil_reference, std::optional<uint32_t> replay_routes) {
    if (!create_pass) return VK_ERROR_FEATURE_NOT_PRESENT;
    return with_single_subpass_render_pass2(info, view_mask, resolve, input_aspects, stencil_attachments,
        stencil_reference, [&](const auto& native) {
            if (!replay_routes) return create_pass(device, &native, nullptr, &pass);
            VkResult result = VK_ERROR_FEATURE_NOT_PRESENT;
            const auto routes = *replay_routes;
            MultiviewRenderPasses::get().create_fallback(device, &native, nullptr, &pass,
                (routes & NativeInputAttachmentAspects) != 0, result, (routes & NativeDeviceGroup) != 0,
                false, false, create_pass, (routes & NativeMultiview) != 0);
            return result;
        });
}

std::shared_ptr<const MultiviewPassPlan> MultiviewPassPlan::capture(const VkRenderPassCreateInfo* info, bool include_ordinary) {
    if (!info || !info->subpassCount) return {};
    const VkRenderPassMultiviewCreateInfo* multiview = nullptr;
    const VkRenderPassInputAttachmentAspectCreateInfo* aspects = nullptr;
    bool core = true;
    std::set<const void*> visited;
    for (auto node = static_cast<const VkBaseInStructure*>(info->pNext); node; node = node->pNext) {
        if (!visited.insert(node).second) throw std::invalid_argument("cyclic render-pass pNext chain");
        if (node->sType == VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO)
            multiview = reinterpret_cast<const VkRenderPassMultiviewCreateInfo*>(node);
        else if (node->sType == VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO)
            aspects = reinterpret_cast<const VkRenderPassInputAttachmentAspectCreateInfo*>(node);
        else core = false;
    }
    uint32_t all_views = 0;
    if (multiview && multiview->subpassCount) {
        if (!multiview->pViewMasks || multiview->subpassCount != info->subpassCount)
            throw std::invalid_argument("invalid multiview subpass masks");
        for (uint32_t i = 0; i < multiview->subpassCount; ++i) all_views |= multiview->pViewMasks[i];
    }
    if (!all_views && !include_ordinary) return {};
    auto plan = std::make_shared<MultiviewPassPlan>();
    plan->multiview = all_views != 0;
    plan->flags = info->flags; plan->core_only = core && !info->flags;
    plan->attachments = copy(info->attachmentCount, info->pAttachments);
    if (!info->pSubpasses) throw std::invalid_argument("missing subpass descriptions");
    for (uint32_t i = 0; i < info->subpassCount; ++i) {
        const auto& src = info->pSubpasses[i];
        Subpass dst;
        dst.flags = src.flags; dst.bind_point = src.pipelineBindPoint;
        dst.view_mask = multiview && multiview->subpassCount ? multiview->pViewMasks[i] : 0;
        dst.inputs = copy(src.inputAttachmentCount, src.pInputAttachments);
        dst.colors = copy(src.colorAttachmentCount, src.pColorAttachments);
        if (src.pResolveAttachments) dst.resolves = copy(src.colorAttachmentCount, src.pResolveAttachments);
        if (src.pDepthStencilAttachment) dst.depth = *src.pDepthStencilAttachment;
        dst.preserves = copy(src.preserveAttachmentCount, src.pPreserveAttachments);
        dst.input_aspects.resize(src.inputAttachmentCount, 0);
        plan->core_only &= !src.flags;
        plan->subpasses.push_back(std::move(dst));
    }
    if (multiview && multiview->dependencyCount && (multiview->dependencyCount != info->dependencyCount || !multiview->pViewOffsets))
        throw std::invalid_argument("invalid multiview dependency offsets");
    const auto deps = copy(info->dependencyCount, info->pDependencies);
    for (uint32_t i = 0; i < deps.size(); ++i)
        plan->dependencies.push_back({deps[i], multiview && multiview->dependencyCount ? multiview->pViewOffsets[i] : 0});
    if (multiview) plan->correlation_masks = copy(multiview->correlationMaskCount, multiview->pCorrelationMasks);
    if (aspects) for (const auto& ref : copy(aspects->aspectReferenceCount, aspects->pAspectReferences)) {
        if (ref.subpass >= plan->subpasses.size() || ref.inputAttachmentIndex >= plan->subpasses[ref.subpass].inputs.size())
            throw std::invalid_argument("input attachment aspect reference is out of range");
        plan->subpasses[ref.subpass].input_aspects[ref.inputAttachmentIndex] = ref.aspectMask;
    }
    plan->finish(); return plan;
}

std::shared_ptr<const MultiviewPassPlan> MultiviewPassPlan::capture(const VkRenderPassCreateInfo2* info, bool include_ordinary) {
    if (!info || !info->subpassCount || !info->pSubpasses) return {};
    uint32_t views = 0;
    for (uint32_t i = 0; i < info->subpassCount; ++i) views |= info->pSubpasses[i].viewMask;
    if (!views && !include_ordinary) return {};
    auto plan = std::make_shared<MultiviewPassPlan>();
    plan->multiview = views != 0;
    plan->flags = info->flags; plan->core_only = !info->pNext && !info->flags;
    if (info->attachmentCount && !info->pAttachments) throw std::invalid_argument("missing attachments");
    for (uint32_t i = 0; i < info->attachmentCount; ++i) {
        const auto& a = info->pAttachments[i];
        if (const auto* node = static_cast<const VkBaseInStructure*>(a.pNext)) {
            if (node->sType != VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT || node->pNext) {
                plan->core_only = false;
            } else if (has_stencil(a.format)) {
                if (plan->stencil_attachments.empty())
                    plan->stencil_attachments.resize(info->attachmentCount);
                plan->stencil_attachments[i] = *reinterpret_cast<const VkAttachmentDescriptionStencilLayout*>(node);
                plan->requires_render_pass2 = true;
            }
        }
        plan->attachments.push_back({a.flags, a.format, a.samples, a.loadOp, a.storeOp,
            a.stencilLoadOp, a.stencilStoreOp, a.initialLayout, a.finalLayout});
    }
    for (uint32_t i = 0; i < info->subpassCount; ++i) {
        const auto& src = info->pSubpasses[i];
        Subpass dst;
        dst.flags = src.flags; dst.bind_point = src.pipelineBindPoint; dst.view_mask = src.viewMask;
        auto refs = [&](uint32_t count, const VkAttachmentReference2* data, std::vector<VkImageAspectFlags>* aspects = nullptr) {
            std::vector<VkAttachmentReference> result;
            if (count && !data) throw std::invalid_argument("missing attachment references");
            for (uint32_t r = 0; r < count; ++r) {
                plan->core_only &= !data[r].pNext;
                result.push_back({data[r].attachment, data[r].layout});
                if (aspects) aspects->push_back(data[r].aspectMask);
            }
            return result;
        };
        dst.inputs = refs(src.inputAttachmentCount, src.pInputAttachments, &dst.input_aspects);
        dst.colors = refs(src.colorAttachmentCount, src.pColorAttachments);
        if (src.pResolveAttachments) dst.resolves = refs(src.colorAttachmentCount, src.pResolveAttachments);
        const auto capture_stencil = [&](const VkAttachmentReference2& ref,
                                         std::optional<VkAttachmentReferenceStencilLayout>& stencil) {
            const auto* node = static_cast<const VkBaseInStructure*>(ref.pNext);
            if (!node) return;
            if (node->sType != VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT || node->pNext) {
                plan->core_only = false;
                return;
            }
            stencil = *reinterpret_cast<const VkAttachmentReferenceStencilLayout*>(node);
            plan->requires_render_pass2 = true;
        };
        if (const auto* depth = src.pDepthStencilAttachment) {
            dst.depth = VkAttachmentReference{depth->attachment, depth->layout};
            capture_stencil(*depth, dst.stencil);
        }
        dst.preserves = copy(src.preserveAttachmentCount, src.pPreserveAttachments);
        plan->core_only &= !src.flags;
        if (const auto* node = static_cast<const VkBaseInStructure*>(src.pNext)) {
            if (node->sType != VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE || node->pNext) {
                plan->core_only = false;
            } else {
                const auto& resolve = *reinterpret_cast<const VkSubpassDescriptionDepthStencilResolve*>(node);
                if (const auto* attachment = resolve.pDepthStencilResolveAttachment;
                    attachment && attachment->attachment != VK_ATTACHMENT_UNUSED) {
                    dst.depth_resolve = Subpass::DepthResolve{*attachment, resolve.depthResolveMode, resolve.stencilResolveMode};
                    dst.depth_resolve->attachment.pNext = nullptr;
                    capture_stencil(*attachment, dst.depth_resolve->stencil);
                    plan->requires_render_pass2 = true;
                }
            }
        }
        plan->subpasses.push_back(std::move(dst));
    }
    if (info->dependencyCount && !info->pDependencies) throw std::invalid_argument("missing dependencies");
    for (uint32_t i = 0; i < info->dependencyCount; ++i) {
        const auto& d = info->pDependencies[i];
        plan->core_only &= !d.pNext;
        plan->dependencies.push_back({{d.srcSubpass, d.dstSubpass, d.srcStageMask, d.dstStageMask,
            d.srcAccessMask, d.dstAccessMask, d.dependencyFlags}, d.viewOffset});
    }
    plan->correlation_masks = copy(info->correlatedViewMaskCount, info->pCorrelatedViewMasks);
    plan->finish(); return plan;
}

void MultiviewPassPlan::finish() {
    lifetimes.resize(attachments.size());
    const auto ensure_stencil = [&](uint32_t index) {
        if (index >= attachments.size() || !has_stencil(attachments[index].format)) return;
        if (stencil_attachments.empty()) stencil_attachments.resize(attachments.size());
        auto& stencil = stencil_attachments[index];
        if (!stencil.sType) {
            const auto& description = attachments[index];
            stencil = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT, nullptr,
                stencil_layout(description.initialLayout), stencil_layout(description.finalLayout)};
        }
    };
    for (uint32_t s = 0; s < subpasses.size(); ++s) {
        const auto& subpass = subpasses[s];
        if (subpass.depth && subpass.stencil) ensure_stencil(subpass.depth->attachment);
        if (subpass.depth_resolve && subpass.depth_resolve->stencil)
            ensure_stencil(subpass.depth_resolve->attachment.attachment);
        const auto mask = replay_mask(s); all_views |= mask;
        if (multiview && !subpass.view_mask) throw std::invalid_argument("mixed multiview and ordinary subpasses");
        references(subpass, true, [&](const VkAttachmentReference& ref) {
            if (ref.attachment == VK_ATTACHMENT_UNUSED) return;
            if (ref.attachment >= attachments.size()) throw std::invalid_argument("attachment index is out of range");
            auto& life = lifetimes[ref.attachment];
            for (uint32_t v = 0; v < 32; ++v) if (mask & (uint32_t(1) << v)) {
                if (life.first[v] == VK_SUBPASS_EXTERNAL) life.first[v] = s;
                life.last[v] = s;
            }
        });
    }
}

uint32_t MultiviewPassPlan::source_views(const Dependency& dependency, uint32_t view) const {
    const auto& d = dependency.info;
    if (view >= 32 || d.srcSubpass == VK_SUBPASS_EXTERNAL || d.dstSubpass == VK_SUBPASS_EXTERNAL ||
        d.srcSubpass >= subpasses.size() || d.dstSubpass >= subpasses.size() ||
        !(replay_mask(d.dstSubpass) & (uint32_t(1) << view))) return 0;
    const auto mask = replay_mask(d.srcSubpass);
    if (!(d.dependencyFlags & VK_DEPENDENCY_VIEW_LOCAL_BIT)) return mask;
    const int64_t source = int64_t(view) + dependency.view_offset;
    return source >= 0 && source < 32 ? mask & (uint32_t(1) << uint32_t(source)) : 0;
}

VkImageLayout MultiviewPassPlan::previous_layout(uint32_t attachment, uint32_t subpass, uint32_t view, bool stencil) const {
    while (subpass) {
        const auto& previous = subpasses[--subpass];
        if (!(replay_mask(subpass) & (uint32_t(1) << view)) || !used(previous, attachment)) continue;
        if (!stencil) return layout(previous, attachment);
        const auto previous_stencil = stencil_layout(previous, attachment);
        if (previous_stencil != VK_IMAGE_LAYOUT_UNDEFINED) return previous_stencil;
    }
    return stencil ? stencil_attachments.at(attachment).stencilInitialLayout : attachments.at(attachment).initialLayout;
}

VkImageLayout MultiviewPassPlan::attachment_layout(uint32_t attachment, uint32_t subpass) const {
    return layout(subpasses.at(subpass), attachment);
}
MultiviewPassPlan::InitialScope MultiviewPassPlan::initial_alias_scope(uint32_t attachment, uint32_t first) const {
    const bool aliases = attachments.at(attachment).flags & VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT;
    auto relevant = [&](uint32_t subpass) {
        if (subpass >= subpasses.size()) return false;
        if (used(subpasses[subpass],attachment)) return true;
        if (aliases) for (uint32_t a = 0; a < attachments.size(); ++a)
            if ((attachments[a].flags & VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT) && used(subpasses[subpass],a)) return true;
        return false;
    };
    InitialScope result; bool external_first = false;
    for (const auto& dependency : dependencies) {
        const auto& d = dependency.info;
        if (d.srcSubpass == d.dstSubpass) continue; // Self dependencies only authorize barriers.
        const bool incoming = d.dstSubpass == first && relevant(first);
        const bool external = d.srcSubpass == VK_SUBPASS_EXTERNAL && relevant(d.dstSubpass);
        if (!incoming && !external) continue;
        // ALL_COMMANDS in a subpass dependency denotes ALL_GRAPHICS. Do not
        // accidentally add unrelated transfer/compute work to its scope.
        result.stages |= dependency_stages(d.srcStageMask); result.access |= d.srcAccessMask;
        external_first |= d.srcSubpass == VK_SUBPASS_EXTERNAL && d.dstSubpass == first;
    }
    if (!external_first || !result.stages) result.stages |= VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    return result;
}
MultiviewPassPlan::Chunk MultiviewPassPlan::chunk(uint32_t subpass, uint32_t view, bool first, bool last,
    const std::vector<uint32_t>& manual_layouts, const std::vector<uint32_t>& general_attachments,
    const std::vector<uint32_t>& linear_attachments) const {
    if (!core_only) throw std::invalid_argument("extended multiview semantics require an additional lowering");
    const auto& src = subpasses.at(subpass);
    if (view >= 32 || !(replay_mask(subpass) & (uint32_t(1) << view))) throw std::invalid_argument("inactive replay view");
    Chunk result;
    std::map<uint32_t, uint32_t> indices;
    const uint32_t depth_resolve_index = src.depth_resolve ? src.depth_resolve->attachment.attachment : VK_ATTACHMENT_UNUSED;
    const auto append = [&](const VkAttachmentReference& ref) {
        if (ref.attachment == VK_ATTACHMENT_UNUSED || indices.count(ref.attachment)) return;
        const uint32_t attachment = ref.attachment;
        const auto& life = lifetimes[attachment];
        const bool resolve_only = !used(src, attachment, false);
        const bool starts = life.first[view] == subpass;
        const bool ends = life.last[view] == subpass;
        auto desc = attachments[attachment];
        const bool first_attachment_chunk = first || (resolve_only && attachment != depth_resolve_index);
        desc.initialLayout = first_attachment_chunk
            ? (starts ? desc.initialLayout : previous_layout(attachment, subpass, view)) : layout(src, attachment);
        desc.finalLayout = last && ends ? desc.finalLayout : layout(src, attachment);
        // A 2D view of a 3D image changes the layout of the entire mip in Core
        // 1.1. Its transitions are emitted once around all views, not per slice.
        if (std::find(manual_layouts.begin(), manual_layouts.end(), attachment) != manual_layouts.end())
            desc.initialLayout = desc.finalLayout = layout(src, attachment);
        if (std::find(general_attachments.begin(),general_attachments.end(),attachment) != general_attachments.end() ||
            std::find(linear_attachments.begin(),linear_attachments.end(),attachment) != linear_attachments.end())
            desc.initialLayout = desc.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        if (!(first && starts) || resolve_only) {
            desc.loadOp = resolve_only ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
            desc.stencilLoadOp = resolve_only ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
        }
        if (!(last && ends)) { desc.storeOp = VK_ATTACHMENT_STORE_OP_STORE; desc.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE; }
        indices[attachment] = uint32_t(result.attachments.size());
        result.attachments.push_back(desc); result.original_attachments.push_back(attachment);
        if (!stencil_attachments.empty() && stencil_attachments[attachment].sType) {
            if (std::find(manual_layouts.begin(), manual_layouts.end(), attachment) != manual_layouts.end() ||
                std::find(general_attachments.begin(), general_attachments.end(), attachment) != general_attachments.end() ||
                std::find(linear_attachments.begin(), linear_attachments.end(), attachment) != linear_attachments.end())
                throw std::invalid_argument("separate stencil layouts on an attachment with a shared backing");
            auto stencil = stencil_attachments[attachment];
            const auto previous = first_attachment_chunk && !starts ? previous_layout(attachment, subpass, view, true) :
                stencil.stencilInitialLayout;
            auto body = stencil_layout(src, attachment);
            if (body == VK_IMAGE_LAYOUT_UNDEFINED) body = previous_layout(attachment, subpass, view, true);
            if (body == VK_IMAGE_LAYOUT_UNDEFINED) body = stencil.stencilFinalLayout;
            stencil.stencilInitialLayout = first_attachment_chunk ? previous : body;
            stencil.stencilFinalLayout = last && ends ? stencil.stencilFinalLayout : body;
            result.stencil_attachments.resize(result.attachments.size());
            result.stencil_attachments.back() = stencil;
        }
    };
    references(src, last, append);
    if (!last && src.depth_resolve)
        append({depth_resolve_index, src.depth_resolve->attachment.layout});
    auto refs = [&](const std::vector<VkAttachmentReference>& source) {
        auto mapped = source;
        for (auto& ref : mapped) if (ref.attachment != VK_ATTACHMENT_UNUSED) {
            // Host-accessible aliases must stay GENERAL during attachment
            // accesses too, not only at the physical pass boundaries.
            if (std::find(linear_attachments.begin(),linear_attachments.end(),ref.attachment) != linear_attachments.end())
                ref.layout = VK_IMAGE_LAYOUT_GENERAL;
            ref.attachment = indices.at(ref.attachment);
        }
        return mapped;
    };
    result.inputs = refs(src.inputs); result.colors = refs(src.colors);
    if (last) result.resolves = refs(src.resolves);
    if (src.depth) {
        auto ref = *src.depth;
        if (ref.attachment != VK_ATTACHMENT_UNUSED) ref.attachment = indices.at(ref.attachment);
        result.depth = ref;
    }
    result.input_aspect_masks = src.input_aspects;
    result.stencil = src.stencil;
    if (!result.stencil_attachments.empty()) result.stencil_attachments.resize(result.attachments.size());
    if (src.depth_resolve) {
        result.depth_resolve = src.depth_resolve;
        result.depth_resolve->attachment.attachment = indices.at(depth_resolve_index);
    }
    for (uint32_t i = 0; i < src.input_aspects.size(); ++i)
        if (src.input_aspects[i] && src.inputs[i].attachment != VK_ATTACHMENT_UNUSED)
            result.input_aspects.push_back({0, i, src.input_aspects[i]});
    for (const auto& dependency : dependencies) {
        auto d = dependency.info;
        if (d.srcSubpass != subpass && d.dstSubpass != subpass) continue;
        bool affects = true;
        if (d.dependencyFlags & VK_DEPENDENCY_VIEW_LOCAL_BIT) {
            if (d.dstSubpass == subpass) affects = source_views(dependency, view) != 0;
            else {
                const int64_t destination = int64_t(view) - dependency.view_offset;
                affects = destination >= 0 && destination < 32 &&
                    (source_views(dependency, uint32_t(destination)) & (uint32_t(1) << view));
            }
        }
        if (!affects) continue;
        d.srcSubpass = d.srcSubpass == subpass ? 0 : VK_SUBPASS_EXTERNAL;
        d.dstSubpass = d.dstSubpass == subpass ? 0 : VK_SUBPASS_EXTERNAL;
        d.dependencyFlags &= ~VK_DEPENDENCY_VIEW_LOCAL_BIT;
        result.dependencies.push_back(d);
    }
    synchronize_attachment_loads(result.dependencies, result.attachments);
    result.subpass.pipelineBindPoint = src.bind_point;
    return result;
}

VkRenderPassCreateInfo MultiviewPassPlan::Chunk::info(bool native_input_aspects) {
    subpass.inputAttachmentCount = uint32_t(inputs.size()); subpass.pInputAttachments = inputs.data();
    subpass.colorAttachmentCount = uint32_t(colors.size()); subpass.pColorAttachments = colors.data();
    subpass.pResolveAttachments = resolves.empty() ? nullptr : resolves.data();
    subpass.pDepthStencilAttachment = depth ? &*depth : nullptr;
    aspects.aspectReferenceCount = uint32_t(input_aspects.size()); aspects.pAspectReferences = input_aspects.data();
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.pNext = native_input_aspects && !input_aspects.empty() ? &aspects : nullptr;
    ci.attachmentCount = uint32_t(attachments.size()); ci.pAttachments = attachments.data();
    ci.subpassCount = 1; ci.pSubpasses = &subpass;
    ci.dependencyCount = uint32_t(dependencies.size()); ci.pDependencies = dependencies.data();
    return ci;
}

std::vector<VkClearValue> MultiviewPassPlan::Chunk::clear_values(uint32_t count, const VkClearValue* original) const {
    std::vector<VkClearValue> result(attachments.size());
    if (original) for (uint32_t i = 0; i < original_attachments.size(); ++i)
        if (original_attachments[i] < count) result[i] = original[original_attachments[i]];
    return result;
}

MultiviewPassResources::MultiviewPassResources(VkDevice device, std::shared_ptr<const MultiviewPassPlan> plan, bool emulated,
                                             bool native_device_group, PFN_vkCreateRenderPass2 create_pass2,
                                             bool native_multiview, uint32_t native_view_mask)
    : device_(device), plan_(std::move(plan)), emulated_(emulated), native_device_group_(native_device_group),
      native_multiview_(native_multiview), native_view_mask_(native_view_mask), create_pass2_(create_pass2) {
    create_ = reinterpret_cast<PFN_vkCreateRenderPass>(get_real_proc(get_last_instance(), device, "vkCreateRenderPass"));
    destroy_ = reinterpret_cast<PFN_vkDestroyRenderPass>(get_real_proc(get_last_instance(), device, "vkDestroyRenderPass"));
}
uint32_t MultiviewPassResources::native_view_mask(uint32_t subpass, uint32_t view) const {
    if (!emulated_ || !view || !plan_->multiview || !native_multiview_ || !create_pass2_) return 0;
    const auto& depth = plan_->subpasses.at(subpass).depth;
    // Keep a two-layer framebuffer view on the native path when sampling the
    // nonzero depth layer. Resolving a nonzero source through a single-layer
    // view does not write the destination on some Mali drivers.
    return depth && depth->attachment != VK_ATTACHMENT_UNUSED &&
        plan_->attachments[depth->attachment].samples != VK_SAMPLE_COUNT_1_BIT ? 0b10u : 0u;
}
MultiviewPassResources::~MultiviewPassResources() { release(); }
void MultiviewPassResources::release() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (device_ && destroy_) {
        for (const auto& pass : native_) destroy_(device_, pass.second.handle, nullptr);
        for (auto pass : {vertex_store_passes_.start, vertex_store_passes_.resume, vertex_store_passes_.finish})
            if (pass) destroy_(device_, pass, nullptr);
    }
    vertex_store_passes_ = {};
    native_.clear(); device_ = VK_NULL_HANDLE;
}
VkResult MultiviewPassResources::vertex_store_passes(VertexStorePasses& result, bool native_input_aspects,
                                                     PFN_vkCreateRenderPass2 create_pass2,
                                                     bool native_depth_stencil_resolve) {
    result = {};
    std::lock_guard<std::mutex> lock(mutex_);
    if (!device_ || !create_ || !destroy_ || !plan_->core_only || (plan_->multiview && !native_view_mask_) ||
        plan_->subpasses.size() != 1)
        return VK_ERROR_FEATURE_NOT_PRESENT;
    if (vertex_store_passes_.resume) {
        result = vertex_store_passes_;
        return VK_SUCCESS;
    }
    const auto& source = plan_->subpasses.front();
    if (source.bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS || !source.preserves.empty())
        return VK_ERROR_FEATURE_NOT_PRESENT;
    if ((source.depth_resolve && !native_depth_stencil_resolve) ||
        ((!plan_->stencil_attachments.empty() || source.stencil ||
          (source.depth_resolve && source.depth_resolve->stencil)) && LayoutCompat::get().is_emulated(device_)))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    try {
        const uint32_t depth_resolve_index = source.depth_resolve ?
            source.depth_resolve->attachment.attachment : VK_ATTACHMENT_UNUSED;
        std::vector<VkInputAttachmentAspectReference> input_aspects;
        for (uint32_t i = 0; i < source.inputs.size(); ++i) {
            const auto index = source.inputs[i].attachment;
            if (index == VK_ATTACHMENT_UNUSED) continue;
            // A simultaneous input and output is a feedback loop. Splitting
            // can move its reads across framebuffer-local synchronization.
            if ((source.depth && source.depth->attachment == index) || index == depth_resolve_index ||
                std::any_of(source.colors.begin(), source.colors.end(),
                    [index](const auto& color) { return color.attachment == index; }))
                return VK_ERROR_FEATURE_NOT_PRESENT;
            if (native_input_aspects && source.input_aspects[i])
                input_aspects.push_back({0, i, source.input_aspects[i]});
        }
        auto start = plan_->attachments;
        auto resume = start;
        auto finish = start;
        auto start_stencil = plan_->stencil_attachments;
        if (source.stencil && start_stencil.empty())
            start_stencil.resize(start.size());
        auto resume_stencil = start_stencil;
        auto finish_stencil = start_stencil;
        bool separate_finish = !native_view_mask_ && std::any_of(source.resolves.begin(), source.resolves.end(),
            [](const auto& ref) { return ref.attachment != VK_ATTACHMENT_UNUSED; });
        for (uint32_t i = 0; i < start.size(); ++i) {
            const auto& original = plan_->attachments[i];
            if (original.flags) return VK_ERROR_FEATURE_NOT_PRESENT;
            if (!used(source, i, false)) continue;
            const auto rendering_layout = layout(source, i);
            if (rendering_layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
                return VK_ERROR_FEATURE_NOT_PRESENT;
            const bool depth_or_color = original.format != VK_FORMAT_S8_UINT;
            const bool stencil = has_stencil(original.format);
            if ((depth_or_color && original.storeOp == VK_ATTACHMENT_STORE_OP_NONE) ||
                (stencil && original.stencilStoreOp == VK_ATTACHMENT_STORE_OP_NONE))
                return VK_ERROR_FEATURE_NOT_PRESENT;
            separate_finish |= (depth_or_color && original.storeOp != VK_ATTACHMENT_STORE_OP_STORE) ||
                               (stencil && original.stencilStoreOp != VK_ATTACHMENT_STORE_OP_STORE);
            start[i].finalLayout = rendering_layout;
            if (depth_or_color) start[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            if (stencil) start[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
            resume[i] = start[i];
            resume[i].initialLayout = rendering_layout;
            resume[i].loadOp = depth_or_color ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            resume[i].stencilLoadOp = stencil ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            finish[i].initialLayout = rendering_layout;
            finish[i].loadOp = resume[i].loadOp;
            finish[i].stencilLoadOp = resume[i].stencilLoadOp;
            if (stencil && !start_stencil.empty()) {
                const auto* reference = depth_only_layout(rendering_layout) && source.depth && source.depth->attachment == i &&
                    source.stencil ? &*source.stencil : nullptr;
                if (reference || start_stencil[i].sType) {
                    auto original_stencil = start_stencil[i];
                    if (!original_stencil.sType) {
                        original_stencil = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT, nullptr,
                            stencil_layout(original.initialLayout), stencil_layout(original.finalLayout)};
                    }
                    auto body_layout = stencil_layout(source, i);
                    if (body_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        body_layout = original_stencil.stencilInitialLayout != VK_IMAGE_LAYOUT_UNDEFINED ?
                            original_stencil.stencilInitialLayout : original_stencil.stencilFinalLayout;
                    }
                    start_stencil[i] = resume_stencil[i] = finish_stencil[i] = original_stencil;
                    start_stencil[i].stencilFinalLayout = body_layout;
                    resume_stencil[i].stencilInitialLayout = resume_stencil[i].stencilFinalLayout = body_layout;
                    finish_stencil[i].stencilInitialLayout = body_layout;
                }
            }
        }
        for (uint32_t i = 0; i < start.size(); ++i) {
            const bool color_resolved_in_body = native_view_mask_ &&
                std::any_of(source.resolves.begin(), source.resolves.end(),
                    [i](const auto& ref) { return ref.attachment == i; });
            if (i == depth_resolve_index || color_resolved_in_body) {
                // Preserve the last physical resolve across the empty finish
                // pass. Resolve destinations are already in their final layout.
                resume[i].initialLayout = resume[i].finalLayout;
                resume[i].loadOp = resume[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                finish[i] = resume[i];
                if (!resume_stencil.empty() && resume_stencil[i].sType) {
                    resume_stencil[i].stencilInitialLayout = resume_stencil[i].stencilFinalLayout;
                    finish_stencil[i] = resume_stencil[i];
                }
                continue;
            }
            if (!separate_finish) {
                resume[i].initialLayout = resume[i].finalLayout = plan_->attachments[i].finalLayout;
                if (!resume_stencil.empty() && resume_stencil[i].sType)
                    resume_stencil[i].stencilInitialLayout = resume_stencil[i].stencilFinalLayout =
                        finish_stencil[i].stencilFinalLayout;
                if (!used(source, i, false))
                    resume[i].loadOp = resume[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            } else if (!used(source, i, false)) {
                // An unresolved destination retains its original contents and
                // layout until the final pass (UNDEFINED may always be discarded).
                auto& attachment = start[i];
                if (attachment.initialLayout == VK_IMAGE_LAYOUT_PREINITIALIZED)
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (attachment.initialLayout != VK_IMAGE_LAYOUT_UNDEFINED)
                    attachment.finalLayout = attachment.initialLayout;
                attachment.loadOp = attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                attachment.storeOp = attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                resume[i] = attachment;
            }
        }
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = source.bind_point;
        subpass.inputAttachmentCount = uint32_t(source.inputs.size());
        subpass.pInputAttachments = source.inputs.data();
        subpass.colorAttachmentCount = uint32_t(source.colors.size());
        subpass.pColorAttachments = source.colors.data();
        subpass.pDepthStencilAttachment = source.depth ? &*source.depth : nullptr;
        std::vector<VkSubpassDependency> dependencies;
        for (const auto& dependency : plan_->dependencies) {
            if (dependency.view_offset || (dependency.info.dependencyFlags &
                (VK_DEPENDENCY_DEVICE_GROUP_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT)))
                return VK_ERROR_FEATURE_NOT_PRESENT;
            dependencies.push_back(dependency.info);
        }
        synchronize_attachment_loads(dependencies, resume);
        VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        VkRenderPassInputAttachmentAspectCreateInfo aspects{VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO};
        if (!input_aspects.empty()) {
            aspects.aspectReferenceCount = uint32_t(input_aspects.size());
            aspects.pAspectReferences = input_aspects.data();
            info.pNext = &aspects;
        }
        info.attachmentCount = uint32_t(start.size());
        info.subpassCount = 1;
        info.pSubpasses = &subpass;
        info.dependencyCount = uint32_t(dependencies.size());
        info.pDependencies = dependencies.data();
        const auto create = [&](const auto& attachments, const auto& stencils, VkRenderPass& out, bool finishing = false) {
            info.pAttachments = attachments.data();
            const bool resolve_color = native_view_mask_ ? !finishing : finishing;
            subpass.pResolveAttachments = resolve_color && !source.resolves.empty() ? source.resolves.data() : nullptr;
            if (plan_->requires_render_pass2 || native_view_mask_) {
                VkAttachmentReference2 resolve_attachment{};
                VkSubpassDescriptionDepthStencilResolve resolve{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE};
                if (!finishing && source.depth_resolve) {
                    const auto& saved = *source.depth_resolve;
                    resolve_attachment = saved.attachment;
                    resolve_attachment.pNext = saved.stencil ? &*saved.stencil : nullptr;
                    resolve.depthResolveMode = saved.depth_mode;
                    resolve.stencilResolveMode = saved.stencil_mode;
                    resolve.pDepthStencilResolveAttachment = &resolve_attachment;
                }
                return create_single_subpass_render_pass2(create_pass2, device_, info, native_view_mask_,
                    resolve.pDepthStencilResolveAttachment ? &resolve : nullptr, out, source.input_aspects,
                    stencils, source.stencil ? &*source.stencil : nullptr);
            }
            return create_(device_, &info, nullptr, &out);
        };
        VertexStorePasses passes;
        auto status = create(resume, resume_stencil, passes.resume);
        if (status == VK_SUCCESS && separate_finish) status = create(start, start_stencil, passes.start);
        if (status == VK_SUCCESS && separate_finish) status = create(finish, finish_stencil, passes.finish, true);
        if (status == VK_SUCCESS) {
            result = vertex_store_passes_ = passes;
        } else {
            for (auto pass : {passes.start, passes.resume, passes.finish})
                if (pass) destroy_(device_, pass, nullptr);
        }
        return status;
    } catch (const std::bad_alloc&) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
}
VkResult MultiviewPassResources::create_base(const VkAllocationCallbacks* allocator,
                                            bool native_input_aspects, VkRenderPass& result) {
    result = VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!device_ || !create_ || !plan_->can_lower_to_render_pass1()) return VK_ERROR_FEATURE_NOT_PRESENT;
    try {
        auto subpasses = plan_->subpasses;
        auto attachments = plan_->attachments;
        std::vector<VkSubpassDescription> native(subpasses.size());
        std::vector<VkInputAttachmentAspectReference> input_aspects;
        const bool layouts = LayoutCompat::get().is_emulated(device_);
        if (layouts) for (auto& a : attachments) {
            a.initialLayout = LayoutCompat::sanitize(a.initialLayout);
            a.finalLayout = LayoutCompat::sanitize(a.finalLayout);
        }
        for (uint32_t i = 0; i < subpasses.size(); ++i) {
            auto& s = subpasses[i]; auto& n = native[i];
            auto refs = [&](std::vector<VkAttachmentReference>& values) {
                if (layouts) for (auto& ref : values) ref.layout = LayoutCompat::sanitize(ref.layout);
                return values.empty() ? nullptr : values.data();
            };
            n.pipelineBindPoint = s.bind_point;
            n.inputAttachmentCount = uint32_t(s.inputs.size()); n.pInputAttachments = refs(s.inputs);
            n.colorAttachmentCount = uint32_t(s.colors.size()); n.pColorAttachments = refs(s.colors);
            n.pResolveAttachments = refs(s.resolves);
            if (s.depth) {
                if (layouts) s.depth->layout = LayoutCompat::sanitize(s.depth->layout);
                n.pDepthStencilAttachment = &*s.depth;
            }
            n.preserveAttachmentCount = uint32_t(s.preserves.size()); n.pPreserveAttachments = s.preserves.data();
            for (uint32_t a = 0; a < s.input_aspects.size(); ++a)
                if (s.input_aspects[a] && s.inputs[a].attachment != VK_ATTACHMENT_UNUSED)
                    input_aspects.push_back({i, a, s.input_aspects[a]});
        }
        std::vector<VkSubpassDependency> dependencies;
        for (const auto& d : plan_->dependencies) {
            auto native = d.info; native.dependencyFlags &= ~VK_DEPENDENCY_VIEW_LOCAL_BIT;
            // The no-native route exposes singleton groups. Device-local and
            // non-device-local dependencies coincide there, but a 1.0 driver
            // must not receive a flag whose device extension is not enabled.
            if (!native_device_group_) native.dependencyFlags &= ~VK_DEPENDENCY_DEVICE_GROUP_BIT;
            dependencies.push_back(native);
        }
        VkRenderPassInputAttachmentAspectCreateInfo aspects{VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO};
        aspects.aspectReferenceCount = uint32_t(input_aspects.size()); aspects.pAspectReferences = input_aspects.data();
        VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        info.pNext = native_input_aspects && !input_aspects.empty() ? &aspects : nullptr;
        info.attachmentCount = uint32_t(attachments.size()); info.pAttachments = attachments.data();
        info.subpassCount = uint32_t(native.size()); info.pSubpasses = native.data();
        info.dependencyCount = uint32_t(dependencies.size()); info.pDependencies = dependencies.data();
        // Public representative: the caller, rather than this resource cache,
        // owns its lifetime and allocation callbacks.
        return create_(device_, &info, allocator, &result);
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
}
VkResult MultiviewPassResources::native_pass(uint32_t subpass, uint32_t view, bool first, bool last,
                                           bool native_input_aspects, VkRenderPass& result, const std::vector<uint32_t>& manual_layouts,
                                           const std::vector<uint32_t>& general_attachments, const std::vector<uint32_t>& linear_attachments,
                                           std::shared_ptr<MultiviewPassResources>* vertex_store, bool staged_depth) {
    result = VK_NULL_HANDLE;
    if (vertex_store) vertex_store->reset();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!device_ || !create_ || !destroy_ || !plan_->core_only) return VK_ERROR_FEATURE_NOT_PRESENT;
    try {
        const auto physical_view_mask = staged_depth ? 0u : native_view_mask(subpass, view);
        const auto key = std::make_tuple(subpass, view, physical_view_mask, first, last, native_input_aspects,
            manual_layouts, general_attachments, linear_attachments);
        const auto cached = native_.find(key);
        if (cached != native_.end() && (!vertex_store || cached->second.vertex_store)) {
            result = cached->second.handle;
            if (vertex_store) *vertex_store = cached->second.vertex_store;
            return VK_SUCCESS;
        }
        auto chunk = plan_->chunk(subpass, view, first, last, manual_layouts,general_attachments,linear_attachments);
        if (!native_device_group_) for (auto& dependency : chunk.dependencies)
            dependency.dependencyFlags &= ~VK_DEPENDENCY_DEVICE_GROUP_BIT;
        if (LayoutCompat::get().is_emulated(device_)) sanitize(chunk);
        auto info = chunk.info(native_input_aspects);
        VkRenderPass pass{};
        VkResult status = VK_SUCCESS;
        if (chunk.depth_resolve || physical_view_mask || chunk.stencil || !chunk.stencil_attachments.empty()) {
            if (!create_pass2_) return VK_ERROR_FEATURE_NOT_PRESENT;
            VkAttachmentReference2 resolve_reference{};
            VkSubpassDescriptionDepthStencilResolve resolve{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE};
            if (const auto& saved = chunk.depth_resolve) {
                resolve.depthResolveMode = saved->depth_mode;
                resolve.stencilResolveMode = saved->stencil_mode;
                resolve_reference = saved->attachment;
                resolve_reference.pNext = saved->stencil ? &*saved->stencil : nullptr;
                resolve.pDepthStencilResolveAttachment = &resolve_reference;
            }
            status = with_single_subpass_render_pass2(info, physical_view_mask, chunk.depth_resolve ? &resolve : nullptr,
                chunk.input_aspect_masks, chunk.stencil_attachments, chunk.stencil ? &*chunk.stencil : nullptr,
                [&](const auto& native) {
                    if (vertex_store)
                        *vertex_store = std::make_shared<MultiviewPassResources>(
                            device_, MultiviewPassPlan::capture(&native, true), false, native_device_group_,
                            create_pass2_, native_multiview_, physical_view_mask);
                    return cached == native_.end() ? create_pass2_(device_, &native, nullptr, &pass) : VK_SUCCESS;
                });
        } else {
            if (vertex_store)
                *vertex_store = std::make_shared<MultiviewPassResources>(device_, MultiviewPassPlan::capture(&info, true));
            if (cached == native_.end()) status = create_(device_, &info, nullptr, &pass);
        }
        if (status != VK_SUCCESS) return status;
        if (cached != native_.end()) {
            cached->second.vertex_store = *vertex_store;
            result = cached->second.handle;
            return VK_SUCCESS;
        }
        try { native_.emplace(key, NativePass{pass, vertex_store ? *vertex_store : nullptr}); }
        catch (...) { destroy_(device_, pass, nullptr); throw; }
        result = pass; return VK_SUCCESS;
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    catch (const std::invalid_argument&) { return VK_ERROR_FEATURE_NOT_PRESENT; }
    catch (const std::out_of_range&) { return VK_ERROR_FEATURE_NOT_PRESENT; }
}

thread_local const ScopedVertexStorePass* ScopedVertexStorePass::current_ = nullptr;

ScopedVertexStorePass::ScopedVertexStorePass(VkDevice device, VkRenderPass handle,
    const std::shared_ptr<MultiviewPassResources>& pass)
    : device_(device), handle_(handle), pass_(pass), previous_(current_) {
    if (pass_) current_ = this;
}
ScopedVertexStorePass::~ScopedVertexStorePass() { current_ = previous_; }

std::shared_ptr<MultiviewPassResources> ScopedVertexStorePass::acquire(VkDevice device, VkRenderPass handle) {
    return current_ && device == current_->device_ && handle == current_->handle_ ? current_->pass_ : nullptr;
}

MultiviewRenderPasses& MultiviewRenderPasses::get() { static MultiviewRenderPasses registry; return registry; }
void MultiviewRenderPasses::remember(VkDevice device, VkRenderPass pass, const VkRenderPassCreateInfo* info,
                                    bool include_ordinary) {
    remember(device, pass, MultiviewPassPlan::capture(info, include_ordinary));
}
void MultiviewRenderPasses::remember(VkDevice device, VkRenderPass pass, const VkRenderPassCreateInfo2* info,
                                    bool include_ordinary) {
    remember(device, pass, MultiviewPassPlan::capture(info, include_ordinary));
}
void MultiviewRenderPasses::remember(VkDevice device, VkRenderPass pass, std::shared_ptr<const MultiviewPassPlan> plan) {
    if (!plan) return;
    auto resources = std::make_shared<MultiviewPassResources>(device, std::move(plan));
    remember_resources(device, pass, std::move(resources));
}
void MultiviewRenderPasses::remember_resources(VkDevice device, VkRenderPass pass, std::shared_ptr<MultiviewPassResources> resources) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& live = live_[device];
    live.erase(std::remove_if(live.begin(), live.end(), [](const auto& ref) { return ref.expired(); }), live.end());
    live.push_back(resources);
    passes_[DeviceObjectKey::make(device, pass)] = std::move(resources);
}
bool MultiviewRenderPasses::create_fallback(VkDevice device, const VkRenderPassCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkRenderPass* pass, bool aspects, VkResult& result,
    bool native_device_group, bool include_ordinary, bool vertex_store, PFN_vkCreateRenderPass2 create_pass2,
    bool native_multiview) {
    try {
        const bool ordinary_subpasses = vertex_store && info && info->subpassCount > 1;
        auto plan = MultiviewPassPlan::capture(info, include_ordinary || ordinary_subpasses);
        if (vertex_store && (!plan || !plan->can_lower_to_render_pass1() || (!plan->multiview && !ordinary_subpasses)))
            return false;
        return create_fallback(device, std::move(plan), allocator, pass, aspects, result, native_device_group,
            create_pass2, nullptr, native_multiview);
    }
    catch (const std::bad_alloc&) { result = VK_ERROR_OUT_OF_HOST_MEMORY; }
    catch (const std::invalid_argument&) { result = VK_ERROR_UNKNOWN; }
    if (pass) *pass = VK_NULL_HANDLE;
    return true;
}
bool MultiviewRenderPasses::create_fallback(VkDevice device, const VkRenderPassCreateInfo2* info,
    const VkAllocationCallbacks* allocator, VkRenderPass* pass, bool aspects, VkResult& result,
    bool native_device_group, bool include_ordinary, bool vertex_store, PFN_vkCreateRenderPass2 create_pass2,
    bool native_multiview) {
    try {
        const bool ordinary_subpasses = vertex_store && info && info->subpassCount > 1;
        auto plan = MultiviewPassPlan::capture(info, include_ordinary || ordinary_subpasses);
        if (vertex_store && (!plan || !plan->core_only || (!plan->multiview && !ordinary_subpasses)))
            return false;
        if (plan && plan->requires_render_pass2) {
            if (!plan->core_only || !create_pass2 || LayoutCompat::get().is_emulated(device)) {
                if (vertex_store) return false;
                result = VK_ERROR_FEATURE_NOT_PRESENT;
                if (pass) *pass = VK_NULL_HANDLE;
                return true;
            }
            auto base = *info;
            auto subpasses = copy(info->subpassCount, info->pSubpasses);
            auto dependencies = copy(info->dependencyCount, info->pDependencies);
            for (auto& subpass : subpasses) subpass.viewMask = 0;
            for (auto& dependency : dependencies) {
                dependency.viewOffset = 0;
                dependency.dependencyFlags &= ~VK_DEPENDENCY_VIEW_LOCAL_BIT;
                if (!native_device_group) dependency.dependencyFlags &= ~VK_DEPENDENCY_DEVICE_GROUP_BIT;
            }
            base.pSubpasses = subpasses.data();
            base.pDependencies = dependencies.data();
            base.correlatedViewMaskCount = 0;
            base.pCorrelatedViewMasks = nullptr;
            return create_fallback(device, std::move(plan), allocator, pass, aspects, result, native_device_group,
                create_pass2, &base, native_multiview);
        }
        return create_fallback(device, std::move(plan), allocator, pass, aspects, result, native_device_group,
            create_pass2, nullptr, native_multiview);
    }
    catch (const std::bad_alloc&) { result = VK_ERROR_OUT_OF_HOST_MEMORY; }
    catch (const std::invalid_argument&) { result = VK_ERROR_UNKNOWN; }
    if (pass) *pass = VK_NULL_HANDLE;
    return true;
}
bool MultiviewRenderPasses::create_fallback(VkDevice device, std::shared_ptr<const MultiviewPassPlan> plan,
    const VkAllocationCallbacks* allocator, VkRenderPass* pass, bool aspects, VkResult& result, bool native_device_group,
    PFN_vkCreateRenderPass2 create_pass2, const VkRenderPassCreateInfo2* base2, bool native_multiview) {
    if (!plan) return false;
    result = VK_ERROR_INITIALIZATION_FAILED;
    if (!pass) return true;
    *pass = VK_NULL_HANDLE;
    auto resources = std::make_shared<MultiviewPassResources>(device, std::move(plan), true, native_device_group,
        create_pass2, native_multiview);
    result = base2 ? create_pass2(device, base2, allocator, pass) : resources->create_base(allocator, aspects, *pass);
    if (result == VK_SUCCESS && !*pass) result = VK_ERROR_INITIALIZATION_FAILED;
    if (result != VK_SUCCESS || !*pass) return true;
    try { remember_resources(device, *pass, std::move(resources)); }
    catch (...) {
        forget(device, *pass);
        auto destroy = (PFN_vkDestroyRenderPass)get_real_proc(get_last_instance(), device, "vkDestroyRenderPass");
        if (destroy) destroy(device, *pass, allocator);
        *pass = VK_NULL_HANDLE; throw;
    }
    return true;
}
std::shared_ptr<MultiviewPassResources> MultiviewRenderPasses::acquire(VkDevice device, VkRenderPass pass) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = passes_.find(DeviceObjectKey::make(device, pass));
    return found == passes_.end() ? nullptr : found->second;
}
void MultiviewRenderPasses::forget(VkDevice device, VkRenderPass pass) {
    std::lock_guard<std::mutex> lock(mutex_);
    passes_.erase(DeviceObjectKey::make(device, pass));
    const auto found = live_.find(device);
    if (found != live_.end()) {
        auto& live = found->second;
        live.erase(std::remove_if(live.begin(), live.end(), [](const auto& ref) { return ref.expired(); }), live.end());
        if (live.empty()) live_.erase(found);
    }
}
void MultiviewRenderPasses::forget_device(VkDevice device) {
    // Release while holding the registry lock so device teardown cannot race
    // publication of another resource record. No resource calls the registry.
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = live_.find(device);
    if (found != live_.end()) {
        for (auto& weak : found->second) if (auto resources = weak.lock()) resources->release();
        live_.erase(found);
    }
    for (auto it = passes_.begin(); it != passes_.end();)
        if (it->first.device == device) it = passes_.erase(it); else ++it;
}
}
