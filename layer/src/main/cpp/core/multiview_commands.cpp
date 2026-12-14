#include "multiview_commands.h"
#include "pipe/command_replay.h"
#include "multiview_pipeline_layouts.h"
#include "layout_compat.h"
#include "volume_attachment.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace vkfix {
namespace {
thread_local unsigned replay_depth = 0;
thread_local bool ordinary_replay = false;
struct ReplayGuard { ReplayGuard() { ++replay_depth; } ~ReplayGuard() { --replay_depth; } };
struct PassReplayGuard {
    bool previous = ordinary_replay;
    explicit PassReplayGuard(bool ordinary) { ordinary_replay = ordinary; }
    ~PassReplayGuard() { ordinary_replay = previous; }
};
}
struct MultiviewCommands::Recording {
    struct VolumePass {
        std::vector<std::unique_ptr<VolumeAttachment>> backings;
        MultiviewFramebufferResources::Views native_attachments;
        AttachmentReplayScope::Bindings bindings;
        std::vector<uint32_t> indices;
        std::shared_ptr<MultiviewFramebufferResources> framebuffer;
        ~VolumePass() {
            if (framebuffer) framebuffer->release();
            for (const auto& binding : bindings) binding.second->release();
        }
    };
    struct DepthStaging {
        std::shared_ptr<MultiviewViewResources> source;
        std::unique_ptr<VolumeAttachment> image;
        std::shared_ptr<MultiviewViewResources> replacement;
        MultiviewFramebufferResources::Views views;
        std::shared_ptr<MultiviewFramebufferResources> framebuffer;
        std::shared_ptr<MultiviewFramebufferResources> original_framebuffer;
        uint32_t index = VK_ATTACHMENT_UNUSED;
        bool transient = false;
    };
    struct TransientFramebuffer {
        std::vector<std::unique_ptr<DepthStaging>> stages;
        MultiviewFramebufferResources::Views views;
        AttachmentReplayScope::Bindings bindings;
        std::shared_ptr<MultiviewFramebufferResources> framebuffer;
        std::vector<std::shared_ptr<MultiviewFramebufferResources>> prior_framebuffers;
    };
    using Action = pipe::RecordedCommand;
    std::mutex mutex;
    VkDevice device;
    VkCommandPool pool;
    Callbacks callbacks;
    bool native_aspects, alive = true, scope = false, inherited = false;
    bool dynamic_inheritance = false, dynamic_secondary = false;
    bool conditional_open = false, inherits_conditional = false;
    VkResult error = VK_SUCCESS;
    uint32_t subpass = 0;
    std::shared_ptr<MultiviewPassResources> pass;
    std::shared_ptr<MultiviewFramebufferResources> framebuffer;
    MultiviewFramebufferResources::Views attachments;
    VkRect2D area{};
    std::vector<VkClearValue> clears;
    std::vector<VkImageMemoryBarrier> final_transitions;
    std::vector<std::vector<VkImageMemoryBarrier>> subpass_transitions;
    std::vector<std::vector<VkImageMemoryBarrier>> post_subpass_transitions;
    std::vector<uint32_t> manual_layouts;
    std::vector<uint32_t> linear_attachments;
    struct AliasInitialization {
        MultiviewPassPlan::InitialScope source;
        std::vector<VkImageMemoryBarrier> barriers;
    };
    std::vector<std::vector<AliasInitialization>> alias_initializations;
    struct AliasDependency {
        VkPipelineStageFlags src, dst;
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    };
    std::vector<std::vector<AliasDependency>> alias_incoming, alias_outgoing;
    bool alias_dependencies = false;
    std::optional<VkDeviceGroupRenderPassBeginInfo> group;
    std::vector<VkRect2D> device_areas;
    std::vector<Action> actions;
    // State set outside a logical pass still applies to every replayed view.
    // Keep the ordered history to preserve partial/overlapping state writes.
    std::vector<Action> state_actions;
    MultiviewDescriptorArena arena;
    std::vector<std::unique_ptr<VolumePass>> volumes;
    std::vector<std::unique_ptr<DepthStaging>> depth_staging;
    std::vector<std::unique_ptr<TransientFramebuffer>> transient_framebuffers;
    std::array<TransientFramebuffer*, 32> transient_views{};
    VolumePass* volume = nullptr;
    void fail(VkResult status) { if (error == VK_SUCCESS) error = status; }
    bool needs_depth_staging(const MultiviewViewResources& source, uint32_t stage, uint32_t view, bool plain = false) const {
        const auto base = source.info().subresourceRange.baseArrayLayer;
        return base || (view && (plain || view >= 3 || !pass->native_view_mask(stage, view)));
    }
    static VkImageAspectFlags depth_aspects(const VkImageViewCreateInfo& info) {
        if (info.format == VK_FORMAT_D16_UNORM_S8_UINT || info.format == VK_FORMAT_D24_UNORM_S8_UINT ||
            info.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        return info.subresourceRange.aspectMask;
    }
    std::unique_ptr<DepthStaging> create_depth_staging(const std::shared_ptr<MultiviewViewResources>& source,
                                                       uint32_t index, bool transient) {
        auto staged = std::make_unique<DepthStaging>();
        staged->source = source;
        staged->index = index;
        staged->transient = transient;
        VolumeAttachmentPlan allocation;
        allocation.volume = *source->image();
        allocation.extent = framebuffer->extent();
        allocation.format = source->info().format;
        allocation.layers = 1;
        allocation.aspects = depth_aspects(source->info());
        const auto status = VolumeAttachment::create(device, callbacks.physical, allocation, staged->image, callbacks.requirements2);
        if (status != VK_SUCCESS) { fail(status); return nullptr; }

        auto staged_image = std::make_shared<MultiviewImage>(staged->image->image());
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = staged_image->handle;
        vi.format = allocation.format;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.subresourceRange = {allocation.aspects, 0, 1, 0, 1};
        staged->replacement = std::make_shared<MultiviewViewResources>(device, vi, staged_image, nullptr);
        return staged;
    }
    std::shared_ptr<MultiviewFramebufferResources> create_staged_framebuffer(const MultiviewFramebufferResources::Views& views) {
        VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.width = framebuffer->extent().width;
        fb.height = framebuffer->extent().height;
        fb.layers = framebuffer->layers(); fb.attachmentCount = uint32_t(views.size());
        return std::make_shared<MultiviewFramebufferResources>(device, fb, views);
    }
    void prepare_transient_staging(bool force_single_layer = false) {
        if (!force_single_layer) transient_views.fill(nullptr);
        const auto plan = pass->plan();
        if (!plan->multiview) return;
        const auto end = force_single_layer ? subpass + 1 : plan->subpasses.size();
        for (uint32_t s = force_single_layer ? subpass : 0; s < end; ++s) {
            const auto& sub = plan->subpasses[s];
            if (!sub.depth || !sub.depth_resolve || sub.depth->attachment == VK_ATTACHMENT_UNUSED) continue;
            const auto index = sub.depth->attachment;
            const auto& source = attachments.at(index);
            if (!source || !source->image() || !(source->image()->native_usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT))
                continue;
            for (uint32_t view = 0; view < 32; ++view) {
                if (!(sub.view_mask & (uint32_t(1) << view)) || !needs_depth_staging(*source, s, view, force_single_layer)) continue;
                auto*& group = transient_views[view];
                if (group && group->views[index] != source) continue;
                // A transient surface first used by an earlier subpass has no
                // transferable contents unless it already used a replacement.
                if (force_single_layer && plan->lifetimes[index].first[view] != s) {
                    fail(VK_ERROR_FEATURE_NOT_PRESENT);
                    return;
                }
                const auto aspects = depth_aspects(source->info());
                const auto& desc = plan->attachments[index];
                const bool retain_depth = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) &&
                    (desc.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || desc.storeOp == VK_ATTACHMENT_STORE_OP_STORE);
                const bool retain_stencil = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) &&
                    (desc.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD || desc.stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE);
                if (retain_depth || retain_stencil || volume || desc.flags || !callbacks.barrier || !callbacks.physical ||
                    source->info().format != source->image()->format) {
                    fail(VK_ERROR_FEATURE_NOT_PRESENT);
                    return;
                }
                if (!group) {
                    auto owned = std::make_unique<TransientFramebuffer>();
                    owned->views = attachments;
                    group = owned.get();
                    transient_framebuffers.push_back(std::move(owned));
                } else if (group->framebuffer) {
                    group->prior_framebuffers.push_back(std::move(group->framebuffer));
                }
                auto staged = create_depth_staging(source, index, true);
                if (!staged) return;
                group->views[index] = staged->replacement;
                group->bindings.emplace_back(source, staged->replacement);
                group->stages.push_back(std::move(staged));
            }
        }
        for (auto* group : transient_views)
            if (group && !group->framebuffer) group->framebuffer = create_staged_framebuffer(group->views);
    }
    DepthStaging* prepare_depth_staging(const MultiviewFramebufferResources::Views& views,
        const MultiviewPassPlan::Chunk& chunk, uint32_t view, const TransientFramebuffer* transient, bool single_layer) {
        if (!pass->plan()->multiview || !chunk.depth_resolve || !chunk.depth || volume ||
            chunk.depth->attachment == VK_ATTACHMENT_UNUSED) return nullptr;
        const auto index = chunk.original_attachments.at(chunk.depth->attachment);
        const auto& source = attachments.at(index);
        if (!source || !source->image() || views[index] != source || !needs_depth_staging(*source, subpass, view, transient || single_layer))
            return nullptr;
        if (!source->image()->depth_staging_transfer || source->info().format != source->image()->format ||
            !callbacks.copy_image || !callbacks.barrier || !callbacks.physical) {
            fail(VK_ERROR_FEATURE_NOT_PRESENT);
            return nullptr;
        }
        const auto& original_fb = transient ? transient->framebuffer : framebuffer;
        for (const auto& backing : depth_staging)
            if (backing->source == source && backing->original_framebuffer == original_fb && backing->index == index)
                return backing.get();
        auto staged = create_depth_staging(source, index, false);
        if (!staged) return nullptr;
        staged->original_framebuffer = original_fb;
        staged->views = views;
        staged->views[index] = staged->replacement;
        staged->framebuffer = create_staged_framebuffer(staged->views);
        auto* result = staged.get();
        depth_staging.push_back(std::move(staged));
        return result;
    }
    void transfer_depth_staging(VkCommandBuffer cmd, const DepthStaging& staged, const MultiviewPassPlan::Chunk& chunk,
                                uint32_t view, bool first, bool importing) {
        const auto entry = std::find(chunk.original_attachments.begin(), chunk.original_attachments.end(), staged.index);
        if (entry == chunk.original_attachments.end()) return;
        const auto index = uint32_t(entry - chunk.original_attachments.begin());
        const auto& desc = chunk.attachments[index];
        const auto* stencil = !chunk.stencil_attachments.empty() && chunk.stencil_attachments[index].sType ?
            &chunk.stencil_attachments[index] : nullptr;
        const auto& source = *staged.source->image();
        const auto scratch = staged.image->image().handle;
        const auto& range = staged.source->info().subresourceRange;
        const auto source_layer = range.baseArrayLayer + view;
        const auto aspects = staged.image->plan().aspects;
        const auto transition = [&](VkImage image, VkImageAspectFlags mask, uint32_t mip, uint32_t layer,
                                    VkImageLayout old_layout, VkImageLayout new_layout) {
            if (new_layout == VK_IMAGE_LAYOUT_UNDEFINED || new_layout == VK_IMAGE_LAYOUT_PREINITIALIZED) return;
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.image = image; b.subresourceRange = {mask, mip, 1, layer, 1};
            b.oldLayout = old_layout; b.newLayout = new_layout;
            b.srcAccessMask = b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            callbacks.barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);
        };
        VkImageAspectFlags copies = 0;
        if (importing ? desc.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD : desc.storeOp == VK_ATTACHMENT_STORE_OP_STORE)
            copies |= VK_IMAGE_ASPECT_DEPTH_BIT;
        if (importing ? desc.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD : desc.stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE)
            copies |= VK_IMAGE_ASPECT_STENCIL_BIT;
        const auto transfer_aspects = [&](VkImageAspectFlags mask, VkImageLayout initial, VkImageLayout final) {
            if (staged.transient) {
                // The replacement retains this view's contents across chunks.
                // A discardable transient source must never be used in a copy.
                if (importing && first) transition(scratch, mask, 0, 0, VK_IMAGE_LAYOUT_UNDEFINED, initial);
                if (!importing && initial != final)
                    transition(source.handle, mask, range.baseMipLevel, source_layer, initial, final);
                return;
            }
            const auto copy_aspects = copies & mask;
            if (copy_aspects) {
                const auto src_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                const auto dst_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                transition(source.handle, mask, range.baseMipLevel, source_layer, initial, importing ? src_layout : dst_layout);
                transition(scratch, mask, 0, 0, importing ? VK_IMAGE_LAYOUT_UNDEFINED : final, importing ? dst_layout : src_layout);
                VkImageCopy regions[2]{};
                uint32_t count = 0;
                for (const auto bit : {VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT}) {
                    if (!(copy_aspects & bit)) continue;
                    auto& region = regions[count++];
                    region.srcSubresource = {bit, range.baseMipLevel, source_layer, 1};
                    region.dstSubresource = {bit, 0, 0, 1};
                    if (!importing) std::swap(region.srcSubresource, region.dstSubresource);
                    region.srcOffset = region.dstOffset = {area.offset.x, area.offset.y, 0};
                    region.extent = {area.extent.width, area.extent.height, 1};
                }
                callbacks.copy_image(cmd, importing ? source.handle : scratch, src_layout,
                    importing ? scratch : source.handle, dst_layout, count, regions);
                transition(source.handle, mask, range.baseMipLevel, source_layer, importing ? src_layout : dst_layout,
                    importing ? initial : final);
                if (importing) transition(scratch, mask, 0, 0, dst_layout, initial);
            } else if (importing) {
                transition(scratch, mask, 0, 0, VK_IMAGE_LAYOUT_UNDEFINED, initial);
            } else if (initial != final) {
                transition(source.handle, mask, range.baseMipLevel, source_layer, initial, final);
            }
        };
        if (stencil) {
            if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) transfer_aspects(VK_IMAGE_ASPECT_DEPTH_BIT, desc.initialLayout, desc.finalLayout);
            transfer_aspects(VK_IMAGE_ASPECT_STENCIL_BIT, stencil->stencilInitialLayout, stencil->stencilFinalLayout);
        } else {
            transfer_aspects(aspects, desc.initialLayout, desc.finalLayout);
        }
    }
    void prepare_volumes(VkCommandBuffer cmd) {
        if (std::none_of(attachments.begin(),attachments.end(),[](const auto& source) {
            return source && source->image() && source->image()->emulated_attachment;
        })) return;
        auto owned = std::make_unique<VolumePass>();
        const auto plan = pass->plan(); owned->native_attachments = attachments;
        const uint32_t layers = plan->multiview ? 32u - uint32_t(__builtin_clz(plan->all_views)) : framebuffer->layers();
        for (uint32_t a = 0; a < attachments.size(); ++a) {
            const auto& source = attachments[a];
            if (!source || !source->image() || !source->image()->emulated_attachment) continue;
            if (std::all_of(plan->lifetimes[a].first.begin(),plan->lifetimes[a].first.end(),[](uint32_t first) { return first == VK_SUBPASS_EXTERNAL; })) continue;
            if (!callbacks.physical) { fail(VK_ERROR_INITIALIZATION_FAILED); return; }
            VolumeAttachmentPlan backing_plan;
            auto status = VolumeAttachmentPlan::capture(*source->image(),source->info(),framebuffer->extent(),layers,backing_plan);
            if (status != VK_SUCCESS) { fail(status); return; }
            std::unique_ptr<VolumeAttachment> backing;
            status = VolumeAttachment::create(device,callbacks.physical,backing_plan,backing,callbacks.requirements2);
            if (status != VK_SUCCESS) { fail(status); return; }
            VkImageView view{};
            status = backing->view(0,layers,source->info().subresourceRange.aspectMask,
                layers == 1 ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY,view);
            if (status != VK_SUCCESS) { fail(status); return; }
            auto image = std::make_shared<MultiviewImage>(backing->image());
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; info.image = image->handle;
            info.viewType = layers == 1 ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY; info.format = image->format;
            info.subresourceRange = {source->info().subresourceRange.aspectMask,0,1,0,layers};
            auto native = std::make_shared<MultiviewViewResources>(device,info,image,nullptr);
            owned->native_attachments[a] = native;
            owned->bindings.emplace_back(source,native); owned->indices.push_back(a); owned->backings.push_back(std::move(backing));
        }
        if (owned->indices.empty()) return;
        VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO}; info.width = framebuffer->extent().width;
        info.height = framebuffer->extent().height; info.layers = framebuffer->layers(); info.attachmentCount = uint32_t(attachments.size());
        owned->framebuffer = std::make_shared<MultiviewFramebufferResources>(device,info,owned->native_attachments);
        volume = owned.get(); volumes.push_back(std::move(owned));
        framebuffer = volume->framebuffer;
        for (auto& backing : volume->backings) {
            const auto status = backing->initialize(cmd); if (status != VK_SUCCESS) { fail(status); return; }
        }
    }
    VkResult transfer_volumes(VkCommandBuffer cmd, uint32_t view, const MultiviewPassPlan::Chunk& chunk, bool importing) {
        if (!volume) return VK_SUCCESS;
        const auto plan = pass->plan();
        for (uint32_t i = 0; i < volume->indices.size(); ++i) {
            const auto original = volume->indices[i];
            const auto found = std::find(chunk.original_attachments.begin(),chunk.original_attachments.end(),original);
            if (found == chunk.original_attachments.end()) continue;
            const uint32_t local = uint32_t(found - chunk.original_attachments.begin());
            auto& backing = *volume->backings[i]; const auto& desc = chunk.attachments[local];
            const auto layout = volume_native_layout(plan->attachment_layout(original,subpass));
            const uint32_t first = plan->multiview ? view : 0, count = plan->multiview ? 1 : backing.plan().layers;
            auto aspects = backing.plan().aspects;
            if (importing) {
                if (desc.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD) aspects &= VK_IMAGE_ASPECT_STENCIL_BIT;
                if (desc.stencilLoadOp != VK_ATTACHMENT_LOAD_OP_LOAD) aspects &= ~VK_IMAGE_ASPECT_STENCIL_BIT;
            } else {
                const auto writes = [&](const auto& refs) { return std::any_of(refs.begin(),refs.end(),[&](const auto& ref) { return ref.attachment == local; }); };
                const bool output = writes(chunk.colors) || writes(chunk.resolves) || (chunk.depth && chunk.depth->attachment == local);
                // Read-only LOAD inputs must not overwrite an alias with an
                // old snapshot. CLEAR load operations also modify inputs.
                if (!output) {
                    if (desc.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) aspects &= VK_IMAGE_ASPECT_STENCIL_BIT;
                    if (desc.stencilLoadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) aspects &= ~VK_IMAGE_ASPECT_STENCIL_BIT;
                }
            }
            if (!aspects) continue;
            const auto status = importing ? backing.import(cmd,layout,area,first,count,aspects) : backing.store(cmd,layout,area,first,count,aspects);
            if (status != VK_SUCCESS) return status;
        }
        return VK_SUCCESS;
    }
    void prepare_transitions() {
        const auto plan = pass->plan();
        if (attachments.size() != plan->attachments.size()) { fail(VK_ERROR_FEATURE_NOT_PRESENT); return; }
        for (uint32_t a = 0; a < attachments.size(); ++a) {
            alias_dependencies |= (plan->attachments[a].flags & VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT) != 0;
            uint32_t used = 0;
            uint32_t last_usage = 0;
            for (uint32_t view = 0; view < 32; ++view)
                if (plan->lifetimes[a].first[view] != VK_SUBPASS_EXTERNAL) {
                    used |= uint32_t(1) << view;
                    last_usage = std::max(last_usage, plan->lifetimes[a].last[view]);
                }
            auto initial = plan->attachments[a].initialLayout, final = plan->attachments[a].finalLayout;
            if (LayoutCompat::get().is_emulated(device)) {
                initial = LayoutCompat::sanitize(initial); final = LayoutCompat::sanitize(final);
            }
            const auto mask = plan->all_views & ~used;
            const auto image = attachments[a] ? attachments[a]->image() : nullptr;
            const auto* stencil = !plan->stencil_attachments.empty() && plan->stencil_attachments[a].sType ?
                &plan->stencil_attachments[a] : nullptr;
            if (stencil && image && (image->type == VK_IMAGE_TYPE_3D || image->linear_aliases)) {
                fail(VK_ERROR_FEATURE_NOT_PRESENT);
                return;
            }
            if (image && image->linear_aliases) {
                linear_attachments.push_back(a);
                // Once initialized, every backing stays GENERAL. Logical
                // attachment layout changes add no native transition; their
                // declared subpass dependencies already supply availability.
                if (initial != VK_IMAGE_LAYOUT_UNDEFINED && initial != VK_IMAGE_LAYOUT_PREINITIALIZED) continue;
                alias_initializations.resize(plan->subpasses.size());
                for (uint32_t s = 0; s < plan->subpasses.size(); ++s) {
                    uint32_t first_views = s == 0 ? mask : 0;
                    for (uint32_t view = 0; view < 32; ++view)
                        if (plan->lifetimes[a].first[view] == s) first_views |= uint32_t(1) << view;
                    if (!first_views) continue;
                    AliasInitialization init; init.source = plan->initial_alias_scope(a,s);
                    if (initial == VK_IMAGE_LAYOUT_PREINITIALIZED) {
                        init.source.stages |= VK_PIPELINE_STAGE_HOST_BIT; init.source.access |= VK_ACCESS_HOST_WRITE_BIT;
                    }
                    const auto status = attachments[a]->layout_barriers(first_views,false,initial,VK_IMAGE_LAYOUT_GENERAL,
                        init.barriers,plan->multiview ? 0 : framebuffer->layers());
                    if (status != VK_SUCCESS) { fail(status); return; }
                    for (auto& barrier : init.barriers) barrier.srcAccessMask = init.source.access;
                    alias_initializations[s].push_back(std::move(init));
                }
                continue;
            }
            if (image && image->type == VK_IMAGE_TYPE_3D && used) {
                manual_layouts.push_back(a);
                subpass_transitions.resize(plan->subpasses.size());
                post_subpass_transitions.resize(plan->subpasses.size());
                auto previous = initial;
                for (uint32_t s = 0; s < plan->subpasses.size(); ++s) {
                    auto next = plan->attachment_layout(a, s);
                    if (next == VK_IMAGE_LAYOUT_UNDEFINED) continue;
                    if (LayoutCompat::get().is_emulated(device)) next = LayoutCompat::sanitize(next);
                    const auto status = attachments[a]->layout_barriers(plan->all_views, false, previous, next, subpass_transitions[s],
                        plan->multiview ? 0 : framebuffer->layers());
                    if (status != VK_SUCCESS) { fail(status); return; }
                    previous = next;
                }
                // Finish before a later subpass can reuse an alias. Deferring
                // this transition to logical pass end would overwrite the
                // later alias's layout using this attachment's stale layout.
                const auto status = attachments[a]->layout_barriers(plan->all_views, false, previous, final, post_subpass_transitions[last_usage],
                    plan->multiview ? 0 : framebuffer->layers());
                if (status != VK_SUCCESS) { fail(status); return; }
                continue;
            }
            if (!mask || (initial == final && (!stencil || stencil->stencilInitialLayout == stencil->stencilFinalLayout)))
                continue;
            if (!attachments[a]) { fail(VK_ERROR_FEATURE_NOT_PRESENT); return; }
            const auto layers = plan->multiview ? 0u : framebuffer->layers();
            VkResult status = VK_SUCCESS;
            if (!stencil || plan->attachments[a].format != VK_FORMAT_S8_UINT) {
                status = attachments[a]->layout_barriers(mask, used != 0, initial, final, final_transitions,
                    layers, stencil ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u);
            }
            if (status == VK_SUCCESS && stencil) {
                status = attachments[a]->layout_barriers(mask, used != 0, stencil->stencilInitialLayout,
                    stencil->stencilFinalLayout, final_transitions, layers, VK_IMAGE_ASPECT_STENCIL_BIT);
            }
            if (status != VK_SUCCESS) { fail(status); return; }
        }
        if (!linear_attachments.empty()) prepare_alias_dependencies();
        const auto any = [](const auto& batches) {
            return std::any_of(batches.begin(), batches.end(), [](const auto& barriers) { return !barriers.empty(); });
        };
        if (!callbacks.barrier && (alias_dependencies || any(alias_initializations) || any(alias_incoming) || any(alias_outgoing) ||
            !final_transitions.empty() || any(subpass_transitions) || any(post_subpass_transitions)))
            fail(VK_ERROR_INITIALIZATION_FAILED);
    }
    void prepare_alias_dependencies() {
        const auto plan = pass->plan();
        alias_incoming.resize(plan->subpasses.size()); alias_outgoing.resize(plan->subpasses.size());
        auto append = [](auto& batch, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags src_access, VkAccessFlags dst_access) {
            if (!src_access && !dst_access) return;
            src = MultiviewPassPlan::dependency_stages(src); dst = MultiviewPassPlan::dependency_stages(dst);
            for (const auto& existing : batch) if (existing.src == src && existing.dst == dst &&
                existing.memory.srcAccessMask == src_access && existing.memory.dstAccessMask == dst_access) return;
            AliasDependency dependency{src ? src : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,dst ? dst : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT};
            dependency.memory.srcAccessMask = src_access; dependency.memory.dstAccessMask = dst_access; batch.push_back(dependency);
        };
        // A native subpass dependency treats attachment accesses as image
        // dependencies. Logical views may use different native aliases, so
        // also express its memory scopes globally without inventing stages.
        for (const auto& dependency : plan->dependencies) {
            const auto& d = dependency.info; if (d.srcSubpass == d.dstSubpass) continue;
            auto& batch = d.dstSubpass == VK_SUBPASS_EXTERNAL ? alias_outgoing.at(d.srcSubpass) : alias_incoming.at(d.dstSubpass);
            append(batch,d.srcStageMask,d.dstStageMask,d.srcAccessMask,d.dstAccessMask);
        }
        for (auto attachment : linear_attachments) for (uint32_t view = 0; view < 32; ++view) {
            const auto first = plan->lifetimes[attachment].first[view], last = plan->lifetimes[attachment].last[view];
            if (first == VK_SUBPASS_EXTERNAL) continue;
            const auto& description = plan->attachments[attachment];
            const auto external = [&](bool incoming, uint32_t s) {
                return std::any_of(plan->dependencies.begin(),plan->dependencies.end(),[&](const auto& dependency) {
                    const auto& d = dependency.info;
                    return incoming ? d.srcSubpass == VK_SUBPASS_EXTERNAL && d.dstSubpass == s :
                        d.srcSubpass == s && d.dstSubpass == VK_SUBPASS_EXTERNAL;
                });
            };
            // These implicit dependencies disappear from the native pass
            // when every layout is GENERAL; retain their memory operations.
            if (description.initialLayout != plan->attachment_layout(attachment,first) && !external(true,first))
                append(alias_incoming[first],VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,0,
                    VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            if (description.finalLayout != plan->attachment_layout(attachment,last) && !external(false,last))
                append(alias_outgoing[last],VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0);
        }
    }
    void emit_alias_dependencies(VkCommandBuffer cmd, const std::vector<std::vector<AliasDependency>>& batches) {
        if (batches.empty()) return;
        for (const auto& dependency : batches.at(subpass))
            callbacks.barrier(cmd,dependency.src,dependency.dst,0,1,&dependency.memory,0,nullptr,0,nullptr);
    }
    void emit_transitions(VkCommandBuffer cmd, const std::vector<VkImageMemoryBarrier>& barriers) {
        if (error != VK_SUCCESS || barriers.empty()) return;
        ReplayGuard guard;
        // Strengthen external synchronization to cover automatic transitions
        // of attachments absent from the compact physical render passes.
        callbacks.barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 0, nullptr, 0, nullptr, uint32_t(barriers.size()), barriers.data());
    }
    void finish_subpass(VkCommandBuffer cmd) {
        if (error != VK_SUCCESS) return;
        emit_alias_dependencies(cmd,alias_outgoing);
        if (!post_subpass_transitions.empty()) emit_transitions(cmd, post_subpass_transitions.at(subpass));
        if (alias_dependencies) {
            // Distinct images may alias the same bound device memory. A global
            // dependency covers that case without relying on image identity
            // or on framebuffer-local synchronization between native chunks.
            VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            memory.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            callbacks.barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0, 1, &memory, 0, nullptr, 0, nullptr);
        }
    }
    VkResult replay(VkCommandBuffer cmd, uint32_t view, size_t begin, size_t end, uint32_t layers) {
        if (!alive) return VK_ERROR_FEATURE_NOT_PRESENT;
        if (error != VK_SUCCESS) return error;
        return pipe::replay_segment(actions, begin, end, cmd, view, layers);
    }
    void repair_resolves(VkCommandBuffer cmd, uint32_t view, const MultiviewPassPlan::Chunk& chunk) {
        if (!callbacks.repair_resolve || !callbacks.barrier || chunk.resolves.empty()) return;
        auto rect = area;
        if (group) {
            // The software device-group fallback is singleton. Do not issue a
            // transfer on a different native physical-device mask.
            if (group->deviceMask != 1 || group->deviceRenderAreaCount > 1) return;
            if (group->deviceRenderAreaCount) {
                const auto& device_area = device_areas.at(0);
                const int64_t x = std::max<int64_t>(rect.offset.x, device_area.offset.x);
                const int64_t y = std::max<int64_t>(rect.offset.y, device_area.offset.y);
                const int64_t right = std::min(int64_t(rect.offset.x) + rect.extent.width,
                    int64_t(device_area.offset.x) + device_area.extent.width);
                const int64_t bottom = std::min(int64_t(rect.offset.y) + rect.extent.height,
                    int64_t(device_area.offset.y) + device_area.extent.height);
                if (right <= x || bottom <= y) return;
                rect = {{int32_t(x),int32_t(y)},{uint32_t(right-x),uint32_t(bottom-y)}};
            }
        }
        if (!rect.extent.width || !rect.extent.height) return;
        for (uint32_t i = 0; i < chunk.colors.size(); ++i) {
            const auto source = chunk.colors[i].attachment;
            const auto target = chunk.resolves[i].attachment;
            if (source == VK_ATTACHMENT_UNUSED || target == VK_ATTACHMENT_UNUSED) continue;
            const auto& source_desc = chunk.attachments.at(source);
            if (source_desc.storeOp != VK_ATTACHMENT_STORE_OP_STORE ||
                source_desc.format != VK_FORMAT_R32G32B32A32_SFLOAT || source_desc.samples != VK_SAMPLE_COUNT_4_BIT) continue;
            const auto& src = attachments.at(chunk.original_attachments.at(source));
            const auto& dst = attachments.at(chunk.original_attachments.at(target));
            if (!src || !dst || !src->image() || !dst->image()) continue;
            const auto& source_image = *src->image(); const auto& target_image = *dst->image();
            // Transfer permissions belong to the images, not the attachment
            // views. Never synthesize usage bits at command-recording time.
            // Images lacking them still need another source-preserving route.
            if (source_image.layers <= 1 || source_image.format != source_desc.format ||
                source_image.samples != VK_SAMPLE_COUNT_4_BIT || target_image.format != source_image.format ||
                target_image.samples != VK_SAMPLE_COUNT_1_BIT ||
                !(source_image.native_usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
                !(target_image.native_usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) continue;
            VkImageResolve region{};
            if (!src->transfer_subresource(view,region.srcSubresource) ||
                !dst->transfer_subresource(view,region.dstSubresource)) continue;
            region.srcOffset = region.dstOffset = {rect.offset.x,rect.offset.y,0};
            region.extent = {rect.extent.width,rect.extent.height,1};
            VkImageMemoryBarrier barriers[2]{};
            const bool sanitize = LayoutCompat::get().is_emulated(device);
            const auto src_layout = sanitize ? LayoutCompat::sanitize(source_desc.finalLayout) : source_desc.finalLayout;
            const auto target_layout = chunk.attachments.at(target).finalLayout;
            const auto dst_layout = sanitize ? LayoutCompat::sanitize(target_layout) : target_layout;
            const VkImageLayout transfer_layouts[]{VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
            const VkImageLayout original_layouts[]{src_layout,dst_layout};
            for (unsigned b = 0; b < 2; ++b) {
                auto& barrier = barriers[b]; barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                barrier.srcAccessMask = barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.image = b ? target_image.handle : source_image.handle;
                const auto& subresource = b ? region.dstSubresource : region.srcSubresource;
                barrier.subresourceRange = {subresource.aspectMask,subresource.mipLevel,1,subresource.baseArrayLayer,1};
                barrier.oldLayout = original_layouts[b]; barrier.newLayout = transfer_layouts[b];
            }
            // Strong scopes also make the transfer result available to an
            // application's subsequent color-attachment dependencies.
            callbacks.barrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0,0,nullptr,0,nullptr,2,barriers);
            callbacks.repair_resolve(cmd,source_image.handle,transfer_layouts[0],target_image.handle,transfer_layouts[1],1,&region);
            for (auto& barrier : barriers) std::swap(barrier.oldLayout,barrier.newLayout);
            callbacks.barrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0,0,nullptr,0,nullptr,2,barriers);
        }
    }
    void flush(VkCommandBuffer cmd) {
        if (error != VK_SUCCESS || !alive || inherited) return;
        if (!callbacks.begin || !callbacks.end || !pass || !framebuffer) { fail(VK_ERROR_INITIALIZATION_FAILED); return; }
        ReplayGuard guard;
        PassReplayGuard pass_guard(!pass->plan()->multiview);
        AttachmentReplayScope attachment_scope(volume ? &volume->bindings : nullptr);
        try {
            const bool single_layer = std::any_of(actions.begin(), actions.end(),
                [](const auto& action) { return action.requires_single_layer; });
            if (single_layer) {
                prepare_transient_staging(true);
                if (error != VK_SUCCESS) return;
            }
            const auto begins = std::count_if(actions.begin(), actions.end(), [](const auto& action) {
                return action.split && action.query_delta > 0;
            });
            pipe::ReplayQueries outside_queries(cmd, 0, begins);
            emit_alias_dependencies(cmd,alias_incoming);
            if (!alias_initializations.empty()) for (const auto& init : alias_initializations.at(subpass)) {
                callbacks.barrier(cmd,init.source.stages,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,0,nullptr,0,nullptr,
                    uint32_t(init.barriers.size()),init.barriers.data());
            }
            if (!subpass_transitions.empty()) emit_transitions(cmd, subpass_transitions.at(subpass));
            const auto mask = pass->plan()->replay_mask(subpass);
            size_t begin = 0;
            for (;;) {
                size_t end = begin;
                int queries = 0;
                while (end < actions.size()) {
                    const auto& action = actions[end];
                    if (action.split && !queries) break;
                    queries += action.query_delta;
                    if (queries < 0) { fail(VK_ERROR_FEATURE_NOT_PRESENT); return; }
                    ++end;
                }
                if (queries) { fail(VK_ERROR_FEATURE_NOT_PRESENT); return; }
                const bool first = begin == 0, last = end == actions.size();
                for (uint32_t view = 0; view < 32; ++view) if (mask & (uint32_t(1) << view)) {
                VkRenderPass native_pass{}; VkFramebuffer native_fb{};
                const std::vector<uint32_t> no_proxies;
                const auto& proxies = volume ? volume->indices : no_proxies;
                const auto chunk = pass->plan()->chunk(subpass, view, first, last, manual_layouts,proxies,linear_attachments);
                auto* transient = transient_views[view];
                std::vector<uint32_t> staged_indices;
                if (transient) {
                    for (const auto& stage : transient->stages)
                        if (std::find(chunk.original_attachments.begin(), chunk.original_attachments.end(), stage->index) !=
                            chunk.original_attachments.end()) staged_indices.push_back(stage->index);
                    if (staged_indices.empty()) transient = nullptr;
                }
                const auto& views = transient ? transient->views : volume ? volume->native_attachments : attachments;
                auto* staged = prepare_depth_staging(views, chunk, view, transient, single_layer);
                if (error != VK_SUCCESS) break;
                if (staged) staged_indices.push_back(staged->index);
                const bool storable = callbacks.vertex_store_replay &&
                    std::all_of(chunk.original_attachments.begin(), chunk.original_attachments.end(), [&](uint32_t index) {
                        const auto& attachment = views.at(index);
                        return attachment && attachment->image();
                    });
                std::shared_ptr<MultiviewPassResources> vertex_pass;
                auto status = pass->native_pass(subpass, view, first, last, native_aspects, native_pass,
                    manual_layouts,proxies,linear_attachments,storable ? &vertex_pass : nullptr, single_layer || !staged_indices.empty());
                if (status != VK_SUCCESS) { fail(status); break; }
                const auto& backing = staged ? staged->framebuffer : transient ? transient->framebuffer : framebuffer;
                status = backing->native_framebuffer(pass, subpass, view, first, last, native_aspects,
                    staged ? staged->views : views, native_fb, manual_layouts, proxies, linear_attachments,
                    staged_indices, single_layer);
                if (status != VK_SUCCESS) { fail(status); break; }
                if (staged) transfer_depth_staging(cmd, *staged, chunk, view, first, true);
                if (transient) {
                    for (const auto& stage : transient->stages) {
                        const bool first_use = pass->plan()->lifetimes[stage->index].first[view] == subpass;
                        transfer_depth_staging(cmd, *stage, chunk, view, first && first_use, true);
                    }
                }
                status = transfer_volumes(cmd,view,chunk,true);
                if (status != VK_SUCCESS) { fail(status); break; }
                auto values = chunk.clear_values(uint32_t(clears.size()), clears.data());
                VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                VkDeviceGroupRenderPassBeginInfo devices{};
                if (group) { devices = *group; devices.pDeviceRenderAreas = device_areas.data(); info.pNext = &devices; }
                info.renderPass = native_pass; info.framebuffer = native_fb; info.renderArea = area;
                info.clearValueCount = uint32_t(values.size()); info.pClearValues = values.data();
                ScopedVertexStorePass vertex_scope(device, native_pass, vertex_pass);
                AttachmentReplayScope input_views(transient ? &transient->bindings : AttachmentReplayScope::current());
                const bool use_pass2 = !single_layer && staged_indices.empty() && pass->native_view_mask(subpass, view) != 0;
                if (use_pass2 && (!callbacks.begin2 || !callbacks.end2)) { fail(VK_ERROR_INITIALIZATION_FAILED); break; }
                const VkSubpassBeginInfo begin_info{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO, nullptr, VK_SUBPASS_CONTENTS_INLINE};
                const VkSubpassEndInfo end_info{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
                if (use_pass2) callbacks.begin2(cmd, &info, &begin_info);
                else callbacks.begin(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
                const auto close = [&] {
                    if (use_pass2) callbacks.end2(cmd, &end_info);
                    else callbacks.end(cmd);
                };
                // Always close the physical pass, including descriptor/pipeline
                // preparation failures, so the real EndCommandBuffer can run.
                try { status = replay(cmd, view, begin, end, use_pass2 ? 2u : 1u); }
                catch (...) { close(); throw; }
                close();
                if (status != VK_SUCCESS) { fail(status); break; }
                if (staged) transfer_depth_staging(cmd, *staged, chunk, view, first, false);
                if (transient)
                    for (const auto& stage : transient->stages)
                        transfer_depth_staging(cmd, *stage, chunk, view, first, false);
                status = transfer_volumes(cmd,view,chunk,false);
                if (status != VK_SUCCESS) { fail(status); break; }
                repair_resolves(cmd,view,chunk);
                }
                if (error != VK_SUCCESS || last) break;
                // All views finish this segment before any view enters the
                // next one. The native barrier is outside physical passes.
                const auto status = actions[end].replay(cmd, 0);
                if (status != VK_SUCCESS) { fail(status); break; }
                const auto& action = actions[end];
                outside_queries.applied(action);
                begin = end + 1;
            }
            if (!outside_queries.empty() && error == VK_SUCCESS) fail(VK_ERROR_FEATURE_NOT_PRESENT);
            outside_queries.close();
            finish_subpass(cmd);
        } catch (const std::bad_alloc&) { fail(VK_ERROR_OUT_OF_HOST_MEMORY); }
        catch (const std::exception&) { fail(VK_ERROR_FEATURE_NOT_PRESENT); }
    }
};
MultiviewCommands& MultiviewCommands::get() { static MultiviewCommands registry; return registry; }
bool MultiviewCommands::replaying() { return replay_depth != 0; }
bool MultiviewCommands::replaying_multiview() { return replay_depth != 0 && !ordinary_replay; }
bool MultiviewCommands::record_error(VkCommandBuffer cmd, VkResult error) {
    auto record = acquire(cmd);
    if (!record) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    record->fail(error);
    if (!record->scope) { record->scope = true; active_.fetch_add(1, std::memory_order_release); }
    return true;
}
std::shared_ptr<MultiviewCommands::Recording> MultiviewCommands::acquire(VkCommandBuffer cmd) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = recordings_.find(cmd); return found == recordings_.end() ? nullptr : found->second;
}
void MultiviewCommands::retire(const std::shared_ptr<Recording>& record, RecordingStorage* storage) {
    std::lock_guard<std::mutex> lock(record->mutex);
    if (record->scope) { record->scope = false; active_.fetch_sub(1, std::memory_order_release); }
    if (record->dynamic_secondary) {
        record->dynamic_secondary = false;
        active_.fetch_sub(1, std::memory_order_release);
    }
    record->alive = false; record->actions.clear(); record->state_actions.clear(); record->arena.release();
    if (storage) {
        storage->device = record->device;
        storage->pool = record->pool;
        // Secondary references retain this retired Recording, never its next incarnation.
        storage->actions.swap(record->actions);
        storage->state_actions.swap(record->state_actions);
    }
    record->pass.reset(); record->framebuffer.reset(); record->attachments.clear();
    record->final_transitions.clear(); record->subpass_transitions.clear(); record->post_subpass_transitions.clear(); record->manual_layouts.clear(); record->linear_attachments.clear(); record->alias_initializations.clear(); record->alias_incoming.clear(); record->alias_outgoing.clear();
    record->volume = nullptr; record->volumes.clear();
    record->depth_staging.clear();
    record->transient_views.fill(nullptr);
    record->transient_framebuffers.clear();
}
VkResult MultiviewCommands::begin(VkDevice device, VkCommandBuffer cmd, VkCommandPool pool,
    const VkCommandBufferBeginInfo& info, bool aspects, Callbacks callbacks, bool dynamic_inheritance) {
    auto storage = detach(cmd, true);
    try {
        auto record = std::make_shared<Recording>();
        record->device = device; record->pool = pool; record->native_aspects = aspects; record->callbacks = callbacks;
        if (storage.device == device && storage.pool == pool) {
            record->actions.swap(storage.actions);
            record->state_actions.swap(storage.state_actions);
        }
        if (info.pInheritanceInfo &&
            (dynamic_inheritance || (info.flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT))) {
            for (auto node = static_cast<const VkBaseInStructure*>(info.pInheritanceInfo->pNext); node; node = node->pNext) {
                if (node->sType == VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT) {
                    record->inherits_conditional =
                        reinterpret_cast<const VkCommandBufferInheritanceConditionalRenderingInfoEXT*>(node)->conditionalRenderingEnable;
                    break;
                }
            }
        }
        if (dynamic_inheritance) {
            record->dynamic_inheritance = record->inherited = record->scope = true;
        } else if ((info.flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) && info.pInheritanceInfo) {
            record->pass = MultiviewRenderPasses::get().acquire(device, info.pInheritanceInfo->renderPass);
            if (record->pass && (record->pass->emulated() ||
                (callbacks.vertex_store_replay && record->pass->supports_secondary_replay()))) {
                record->inherited = record->scope = true; record->subpass = info.pInheritanceInfo->subpass;
                for (auto node = static_cast<const VkBaseInStructure*>(info.pInheritanceInfo->pNext); node; node = node->pNext)
                    if (node->sType != VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT)
                        record->fail(VK_ERROR_FEATURE_NOT_PRESENT);
            } else record->pass.reset();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        auto& live = live_[device];
        live.erase(std::remove_if(live.begin(), live.end(), [](const auto& r) { return r.expired(); }), live.end());
        live.push_back(record); recordings_[cmd] = record;
        tracked_.store(uint32_t(recordings_.size()), std::memory_order_release);
        if (record->scope) active_.fetch_add(1, std::memory_order_release);
        return VK_SUCCESS;
    } catch (const std::bad_alloc&) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
}
bool MultiviewCommands::begin_dynamic_secondary(VkCommandBuffer cmd, const VkRenderingInfo& info) {
    if (replaying() || info.flags != VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT ||
        info.viewMask || info.pNext) return false;
    auto record = acquire(cmd);
    if (!record || !record->callbacks.vertex_store_replay || record->callbacks.vertex_store_secondary) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    if (!record->alive || record->scope || record->dynamic_secondary) return false;
    record->dynamic_secondary = true;
    active_.fetch_add(1, std::memory_order_release);
    return true;
}
void MultiviewCommands::end_dynamic_secondary(VkCommandBuffer cmd) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return;
    auto record = acquire(cmd);
    if (!record) return;
    std::lock_guard<std::mutex> lock(record->mutex);
    if (record->dynamic_secondary) {
        record->dynamic_secondary = false;
        active_.fetch_sub(1, std::memory_order_release);
    }
}
bool MultiviewCommands::begin_pass(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info, VkSubpassContents contents,
    std::shared_ptr<MultiviewPassResources>* native_pass) {
    if (replaying() || !info) return false;
    auto record = acquire(cmd); if (!record) return false;
    auto pass = MultiviewRenderPasses::get().acquire(record->device, info->renderPass);
    const bool secondary = contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS ||
                           contents == VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR;
    if (!pass || (!pass->emulated() &&
        !(secondary && record->callbacks.vertex_store_replay && pass->supports_secondary_replay()))) {
        if (native_pass && record->callbacks.vertex_store_replay)
            *native_pass = std::move(pass);
        return false;
    }
    std::lock_guard<std::mutex> lock(record->mutex);
    if (!record->scope) { record->scope = true; active_.fetch_add(1, std::memory_order_release); }
    record->pass = std::move(pass); record->subpass = 0; record->area = info->renderArea; record->actions.clear();
    record->conditional_open = false;
    record->clears.clear(); record->group.reset(); record->device_areas.clear();
    record->final_transitions.clear(); record->subpass_transitions.clear(); record->post_subpass_transitions.clear(); record->manual_layouts.clear(); record->linear_attachments.clear(); record->alias_initializations.clear(); record->alias_incoming.clear(); record->alias_outgoing.clear();
    record->alias_dependencies = false;
    record->volume = nullptr;
    try {
        record->actions = record->state_actions;
        if (info->clearValueCount) record->clears.assign(info->pClearValues, info->pClearValues + info->clearValueCount);
        for (auto p = static_cast<const VkBaseInStructure*>(info->pNext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO) {
                record->group = *reinterpret_cast<const VkDeviceGroupRenderPassBeginInfo*>(p);
                auto& group = *record->group;
                if (group.deviceRenderAreaCount) record->device_areas.assign(group.pDeviceRenderAreas, group.pDeviceRenderAreas + group.deviceRenderAreaCount);
                group.pNext = nullptr; group.pDeviceRenderAreas = nullptr;
            } else if (p->sType != VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) record->fail(VK_ERROR_FEATURE_NOT_PRESENT);
        }
        if (record->group && !record->pass->native_device_group()) {
            // Singleton fallback has one implicit device. Honor its explicit
            // render area before removing the unsupported native pNext node.
            const auto& group = *record->group;
            if (group.deviceMask != 1 || group.deviceRenderAreaCount > 1) record->fail(VK_ERROR_FEATURE_NOT_PRESENT);
            else if (group.deviceRenderAreaCount == 1) record->area = record->device_areas.front();
            record->group.reset(); record->device_areas.clear();
        }
        record->fail(MultiviewAttachments::get().capture_framebuffer(record->device, *info, record->framebuffer, record->attachments));
        if (record->error == VK_SUCCESS) record->prepare_transitions();
        if (record->error == VK_SUCCESS) record->prepare_volumes(cmd);
        if (record->error == VK_SUCCESS) record->prepare_transient_staging();
    } catch (const std::bad_alloc&) { record->fail(VK_ERROR_OUT_OF_HOST_MEMORY); }
    return true;
}
bool MultiviewCommands::next_subpass(VkCommandBuffer cmd, VkSubpassContents) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return false;
    auto record = acquire(cmd); if (!record) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    if (!record->scope || record->inherited) return false;
    if (record->conditional_open) record->fail(VK_ERROR_FEATURE_NOT_PRESENT);
    record->flush(cmd); record->actions.clear(); ++record->subpass;
    try { record->actions = record->state_actions; }
    catch (const std::bad_alloc&) { record->fail(VK_ERROR_OUT_OF_HOST_MEMORY); }
    return true;
}
bool MultiviewCommands::end_pass(VkCommandBuffer cmd) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return false;
    auto record = acquire(cmd); if (!record) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    if (!record->scope || record->inherited) return false;
    if (record->conditional_open) record->fail(VK_ERROR_FEATURE_NOT_PRESENT);
    record->flush(cmd); record->emit_transitions(cmd, record->final_transitions); record->actions.clear(); record->scope = false;
    record->pass.reset(); record->framebuffer.reset(); record->attachments.clear();
    record->final_transitions.clear(); record->subpass_transitions.clear(); record->post_subpass_transitions.clear(); record->manual_layouts.clear(); record->linear_attachments.clear(); record->alias_initializations.clear(); record->alias_incoming.clear(); record->alias_outgoing.clear();
    record->alias_dependencies = false;
    active_.fetch_sub(1, std::memory_order_release); return true;
}
bool MultiviewCommands::capture_impl(VkCommandBuffer cmd, bool state, void* data,
    Replay(*factory)(void*, MultiviewDescriptorArena&, bool&, VkDevice), bool split, int query_delta) {
    if (replaying() || !(state ? tracked_ : active_).load(std::memory_order_acquire)) return false;
    auto record = acquire(cmd); if (!record) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    const bool capturing = record->scope;
    if ((!capturing && !state) || !record->alive) return false;
    if (record->error != VK_SUCCESS) return capturing;
    try {
        bool single_layer = false;
        Recording::Action action{state, factory(data, record->arena, single_layer, record->device), split, {}, query_delta};
        action.requires_single_layer = single_layer;
        if (capturing) {
            if (state) record->state_actions.push_back(action);
            record->actions.push_back(std::move(action));
        } else {
            record->state_actions.push_back(std::move(action));
        }
    }
    catch (const std::bad_alloc&) { record->fail(VK_ERROR_OUT_OF_HOST_MEMORY); }
    catch (const std::exception& failure) {
        LOGE("Software multiview command capture %p: %s", VK_HANDLE(cmd), failure.what());
        record->fail(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    return capturing;
}
bool MultiviewCommands::unsupported(VkCommandBuffer cmd) {
    return capture(cmd, false, [] { throw std::runtime_error("multiview command requires an additional lowering"); return Replay{}; });
}
bool MultiviewCommands::capture_conditional(VkCommandBuffer cmd, bool begin, Replay action, Replay cleanup) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return false;
    auto record = acquire(cmd);
    if (!record) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    if (!record->scope || !record->alive) return false;
    if (record->error != VK_SUCCESS) return true;
    if (!action || (begin && !cleanup) || begin == record->conditional_open) {
        record->fail(VK_ERROR_FEATURE_NOT_PRESENT);
        return true;
    }
    try {
        Recording::Action entry{false, std::move(action)};
        entry.conditional_delta = begin ? 1 : -1;
        if (begin) {
            entry.cleanup = std::move(cleanup);
            entry.conditional_snapshot = std::make_shared<VkBuffer>(VK_NULL_HANDLE);
        }
        record->actions.push_back(std::move(entry));
        record->conditional_open = begin;
    } catch (const std::bad_alloc&) { record->fail(VK_ERROR_OUT_OF_HOST_MEMORY); }
    return true;
}
bool MultiviewCommands::execute(VkCommandBuffer cmd, uint32_t count, const VkCommandBuffer* children, const Replay& after_secondary) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return false;
    auto parent = acquire(cmd); if (!parent) return false;
    bool capturing, dynamic, conditional;
    {
        std::lock_guard<std::mutex> lock(parent->mutex);
        capturing = parent->scope;
        dynamic = parent->dynamic_secondary;
        conditional = capturing && parent->conditional_open;
    }
    if (!capturing && !dynamic) {
        // A captured secondary has no native draws. A parent that cannot
        // replay it must report a recording error instead of executing it empty.
        for (uint32_t i = 0; i < count; ++i) {
            auto child = acquire(children[i]);
            if (!child || child == parent) continue;
            bool inherited;
            { std::lock_guard<std::mutex> lock(child->mutex); inherited = child->inherited; }
            if (inherited) {
                std::lock_guard<std::mutex> lock(parent->mutex);
                parent->fail(VK_ERROR_FEATURE_NOT_PRESENT);
                return true;
            }
        }
        return false;
    }
    if (parent->callbacks.conditional_active)
        conditional |= parent->callbacks.conditional_active(cmd);
    try {
        std::vector<Recording::Action> expanded;
        for (uint32_t i = 0; i < count; ++i) {
            auto child = acquire(children[i]);
            if (!child || child == parent) throw std::runtime_error("untracked multiview secondary");
            std::lock_guard<std::mutex> lock(child->mutex);
            if (!child->inherited || !child->alive || child->dynamic_inheritance != dynamic)
                throw std::runtime_error("incompatible inherited secondary");
            if (conditional && !child->inherits_conditional)
                throw std::runtime_error("secondary does not inherit conditional rendering");
            // Also retain/validate empty secondary streams. Each wrapper owns
            // the source identity and serializes access to its descriptor arena.
            expanded.push_back({true, [child](VkCommandBuffer, uint32_t) {
                std::lock_guard<std::mutex> lock(child->mutex);
                return child->alive ? child->error : VK_ERROR_FEATURE_NOT_PRESENT;
            }});
            for (const auto& action : child->actions) {
                auto wrap = [child](Replay replay) -> Replay {
                    if (!replay) return {};
                    return [child, replay = std::move(replay)](VkCommandBuffer target, uint32_t view) {
                        std::lock_guard<std::mutex> lock(child->mutex);
                        if (!child->alive) return VK_ERROR_FEATURE_NOT_PRESENT;
                        if (child->error != VK_SUCCESS) return child->error;
                        return replay(target, view);
                    };
                };
                if (conditional && action.conditional_delta)
                    throw std::runtime_error("secondary cannot replace an inherited conditional scope");
                auto copy = action;
                copy.replay = wrap(action.replay);
                copy.within = wrap(action.within);
                if (copy.conditional_snapshot) copy.conditional_snapshot = std::make_shared<VkBuffer>(VK_NULL_HANDLE);
                expanded.push_back(std::move(copy));
            }
            if (after_secondary) expanded.push_back({true, after_secondary});
        }
        if (dynamic) {
            ReplayGuard replay_guard;
            PassReplayGuard pass_guard(true);
            const auto status = pipe::replay_segment(expanded, 0, expanded.size(), cmd, 0);
            std::lock_guard<std::mutex> lock(parent->mutex);
            parent->state_actions.clear();
            parent->fail(status);
            return true;
        }
        std::lock_guard<std::mutex> lock(parent->mutex);
        if (parent->inherited) { parent->fail(VK_ERROR_FEATURE_NOT_PRESENT); return true; }
        parent->actions.reserve(parent->actions.size() + expanded.size());
        for (auto& action : expanded) parent->actions.push_back(std::move(action));
    } catch (const std::bad_alloc&) {
        std::lock_guard<std::mutex> lock(parent->mutex); parent->fail(VK_ERROR_OUT_OF_HOST_MEMORY);
    } catch (const std::exception&) {
        std::lock_guard<std::mutex> lock(parent->mutex); parent->fail(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    return true;
}
bool MultiviewCommands::pipeline_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags flags,
    uint32_t mc, const VkMemoryBarrier* memory, uint32_t bc, const VkBufferMemoryBarrier*,
    uint32_t ic, const VkImageMemoryBarrier* images, bool native_group, PFN_vkCmdPipelineBarrier callback) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return false;
    auto record = acquire(cmd); if (!record) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    if (!record->scope || !record->alive) return false;
    if (record->error != VK_SUCCESS) return true;
    try {
        if (!callback || bc || (flags & ~(VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT | VK_DEPENDENCY_DEVICE_GROUP_BIT)))
            throw std::runtime_error("extended multiview barrier requires an additional lowering");
        for (uint32_t i = 0; i < mc; ++i) if (memory[i].pNext) throw std::runtime_error("extended memory barrier");
        for (uint32_t i = 0; i < ic; ++i)
            if (images[i].pNext || images[i].oldLayout != images[i].newLayout || images[i].srcQueueFamilyIndex != images[i].dstQueueFamilyIndex)
                throw std::runtime_error("image transitions/ownership transfers are not Core in-subpass barriers");
        const auto native_flags = native_group ? flags & VK_DEPENDENCY_DEVICE_GROUP_BIT : 0;
        // Closing/reopening a physical pass introduces attachment STORE/LOAD
        // accesses. Include them as well as the original shader memory scopes.
        // Global synchronization is a permitted strengthening of VIEW_LOCAL
        // and BY_REGION dependencies; neither flag is forwarded outside a pass.
        Replay outside = [callback, native_flags](VkCommandBuffer target, uint32_t) {
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            callback(target, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                native_flags, 1, &barrier, 0, nullptr, 0, nullptr);
            return VK_SUCCESS;
        };
        std::vector<VkMemoryBarrier> owned_memory;
        std::vector<VkImageMemoryBarrier> owned_images;
        if (mc) owned_memory.assign(memory, memory + mc);
        if (ic) owned_images.assign(images, images + ic);
        const auto local_flags = (flags & VK_DEPENDENCY_BY_REGION_BIT) | native_flags;
        Replay within = [callback, src, dst, local_flags, memory = std::move(owned_memory), images = std::move(owned_images)](VkCommandBuffer target, uint32_t) {
            callback(target, src, dst, local_flags, uint32_t(memory.size()), memory.data(), 0, nullptr, uint32_t(images.size()), images.data());
            return VK_SUCCESS;
        };
        record->actions.push_back({false, std::move(outside), true, std::move(within)});
    } catch (const std::bad_alloc&) { record->fail(VK_ERROR_OUT_OF_HOST_MEMORY); }
    catch (const std::exception&) { record->fail(VK_ERROR_FEATURE_NOT_PRESENT); }
    return true;
}
bool MultiviewCommands::capture_query(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags,
    PFN_vkCmdBeginQuery start, PFN_vkCmdEndQuery finish, bool beginning) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return false;
    auto record = acquire(cmd); if (!record) return false;
    std::lock_guard<std::mutex> lock(record->mutex);
    if (!record->scope || !record->alive) return false;
    if (record->error != VK_SUCCESS) return true;
    try {
        if (!finish || (beginning && !start)) throw std::runtime_error("missing query callback");
        const auto mask = record->pass ? record->pass->plan()->replay_mask(record->subpass) : 1u;
        auto index = [=](uint32_t view) { return query + uint32_t(__builtin_popcount(mask & ((uint32_t(1) << view) - 1))); };
        Replay cleanup = [=](VkCommandBuffer target, uint32_t view) { finish(target, pool, index(view)); return VK_SUCCESS; };
        Replay replay = beginning ? Replay([=](VkCommandBuffer target, uint32_t view) { start(target, pool, index(view), flags); return VK_SUCCESS; }) : cleanup;
        // Ordinary layered replay has one query slot. Start/end it outside
        // native passes so the same query can span transfer-backed attachment
        // synchronization between physical chunks without restarting/count loss.
        // Multiview retains independent, in-pass query scopes for each view.
        const bool outside = record->pass && !record->pass->plan()->multiview;
        record->actions.push_back({false, std::move(replay), outside, {}, beginning ? 1 : -1, pool, query, beginning ? cleanup : Replay{}});
    } catch (const std::bad_alloc&) { record->fail(VK_ERROR_OUT_OF_HOST_MEMORY); }
    catch (const std::exception&) { record->fail(VK_ERROR_FEATURE_NOT_PRESENT); }
    return true;
}
bool MultiviewCommands::begin_query(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags, PFN_vkCmdBeginQuery callback, PFN_vkCmdEndQuery end) {
    return capture_query(cmd, pool, query, flags, callback, end, true);
}
bool MultiviewCommands::end_query(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, PFN_vkCmdEndQuery callback) {
    return capture_query(cmd, pool, query, 0, nullptr, callback, false);
}
bool MultiviewCommands::timestamp(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, VkQueryPool pool, uint32_t query, PFN_vkCmdWriteTimestamp callback) {
    if (replaying() || !active_.load(std::memory_order_acquire)) return false;
    auto record = acquire(cmd); if (!record) return false;
    return capture(cmd, false, [&] {
        if (!callback) throw std::runtime_error("missing timestamp callback");
        const auto mask = record->pass ? record->pass->plan()->replay_mask(record->subpass) : 1u;
        return [=](VkCommandBuffer target, uint32_t view) {
            callback(target, stage, pool, query + uint32_t(__builtin_popcount(mask & ((uint32_t(1) << view) - 1))));
            return VK_SUCCESS;
        };
    });
}
VkResult MultiviewCommands::error(VkCommandBuffer cmd) {
    auto record = acquire(cmd); if (!record) return VK_SUCCESS;
    std::lock_guard<std::mutex> lock(record->mutex); return record->error;
}
MultiviewCommands::RecordingStorage MultiviewCommands::detach(VkCommandBuffer cmd, bool keep_storage) {
    std::shared_ptr<Recording> record;
    RecordingStorage storage;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto found = recordings_.find(cmd);
        if (found != recordings_.end()) {
            record = std::move(found->second);
            recordings_.erase(found);
            tracked_.store(uint32_t(recordings_.size()), std::memory_order_release);
        }
        const auto cached = storage_.find(cmd);
        if (cached != storage_.end()) {
            if (keep_storage) storage = std::move(cached->second);
            storage_.erase(cached);
        }
    }
    if (record) retire(record, keep_storage ? &storage : nullptr);
    return storage;
}

void MultiviewCommands::save_storage(VkCommandBuffer cmd, RecordingStorage&& storage) {
    // Called with mutex_ held. Dropping spare capacity leaves the recording valid.
    if (!storage.pool || (!storage.actions.capacity() && !storage.state_actions.capacity())) return;
    try {
        storage_.insert_or_assign(cmd, std::move(storage));
    } catch (const std::bad_alloc&) {}
}

void MultiviewCommands::forget(VkCommandBuffer cmd) {
    detach(cmd, false);
}

void MultiviewCommands::reset(VkCommandBuffer cmd, bool release_resources) {
    auto storage = detach(cmd, !release_resources);
    if (release_resources) return;
    std::lock_guard<std::mutex> lock(mutex_);
    save_storage(cmd, std::move(storage));
}

void MultiviewCommands::forget_pool(VkDevice device, VkCommandPool pool, bool keep_storage) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = recordings_.begin(); it != recordings_.end();) {
        if (it->second->device == device && it->second->pool == pool) {
            RecordingStorage storage;
            retire(it->second, keep_storage ? &storage : nullptr);
            if (keep_storage) save_storage(it->first, std::move(storage));
            it = recordings_.erase(it);
        } else {
            ++it;
        }
    }
    if (!keep_storage) {
        for (auto it = storage_.begin(); it != storage_.end();) {
            if (it->second.device == device && it->second.pool == pool) it = storage_.erase(it);
            else ++it;
        }
    }
    tracked_.store(uint32_t(recordings_.size()), std::memory_order_release);
}
void MultiviewCommands::forget_device(VkDevice device) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = live_.find(device);
    if (found != live_.end()) {
        for (const auto& weak : found->second) if (auto record = weak.lock()) retire(record);
        live_.erase(found);
    }
    for (auto it = recordings_.begin(); it != recordings_.end();) if (it->second->device == device) it = recordings_.erase(it); else ++it;
    for (auto it = storage_.begin(); it != storage_.end();) {
        if (it->second.device == device) it = storage_.erase(it);
        else ++it;
    }
    tracked_.store(uint32_t(recordings_.size()), std::memory_order_release);
}
bool MultiviewCommands::bind_descriptors(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout,
    uint32_t first, uint32_t count, const VkDescriptorSet* sets, uint32_t dynamic_count, const uint32_t* offsets,
    PFN_vkCmdBindDescriptorSets callback) {
    return capture(cmd, true, [&](MultiviewDescriptorArena& arena, VkDevice device) -> Replay {
        auto owned = MultiviewPipelineLayouts::get().acquire(device, layout);
        if (!owned || !callback) throw std::runtime_error("missing multiview binding layout");
        if (count == 1 && dynamic_count <= 1) {
            auto bind = [owned = std::move(owned), set = sets[0], device, point, first, callback,
                         arena = &arena](VkCommandBuffer target, uint32_t view,
                                         uint32_t offset_count, const uint32_t* dynamic_offsets) {
                const auto native = owned->native();
                if (!native) return VK_ERROR_FEATURE_NOT_PRESENT;
                VkDescriptorSet selected{};
                const auto status = arena->select_all(device, set, view, selected, !replaying_multiview());
                if (status != VK_SUCCESS) return status;
                callback(target, point, native, first, 1, &selected, offset_count, dynamic_offsets);
                return VK_SUCCESS;
            };
            if (!dynamic_count)
                return [bind = std::move(bind)](VkCommandBuffer target, uint32_t view) {
                    return bind(target, view, 0, nullptr);
                };
            return [bind = std::move(bind), offset = offsets[0]](VkCommandBuffer target, uint32_t view) {
                return bind(target, view, 1, &offset);
            };
        }
        std::vector<VkDescriptorSet> source;
        std::vector<uint32_t> dynamic;
        if (count) source.assign(sets, sets + count);
        if (dynamic_count) dynamic.assign(offsets, offsets + dynamic_count);
        auto selected = source;
        return [owned = std::move(owned), source = std::move(source), selected = std::move(selected),
                dynamic = std::move(dynamic), device, point, first, callback, arena = &arena](VkCommandBuffer target, uint32_t view) mutable {
            const auto native = owned->native(); if (!native) return VK_ERROR_FEATURE_NOT_PRESENT;
            for (uint32_t i = 0; i < source.size(); ++i) {
                const auto status = arena->select_all(device, source[i], view, selected[i],!MultiviewCommands::replaying_multiview());
                if (status != VK_SUCCESS) return status;
            }
            callback(target, point, native, first, uint32_t(selected.size()), selected.data(), uint32_t(dynamic.size()), dynamic.data());
            return VK_SUCCESS;
        };
    });
}
bool MultiviewCommands::push_constants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages,
    uint32_t offset, uint32_t size, const void* data, PFN_vkCmdPushConstants callback) {
    return capture(cmd, true, [&](MultiviewDescriptorArena&, VkDevice device) {
        auto owned = MultiviewPipelineLayouts::get().acquire(device, layout);
        if (!owned || !callback) throw std::runtime_error("missing multiview push-constant layout");
        std::vector<uint8_t> bytes(size);
        if (size) std::memcpy(bytes.data(), data, size);
        return [owned = std::move(owned), bytes = std::move(bytes), stages, offset, callback](VkCommandBuffer target, uint32_t) {
            const auto native = owned->native(); if (!native) return VK_ERROR_FEATURE_NOT_PRESENT;
            callback(target, native, stages, offset, uint32_t(bytes.size()), bytes.data()); return VK_SUCCESS;
        };
    });
}
}
