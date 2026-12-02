#pragma once
#include "vk_common.h"
#include "device_object_key.h"
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace vkfix {
VkResult create_single_subpass_render_pass2(PFN_vkCreateRenderPass2, VkDevice,
    const VkRenderPassCreateInfo&, uint32_t view_mask,
    const VkSubpassDescriptionDepthStencilResolve*, VkRenderPass&,
    const std::vector<VkImageAspectFlags>& input_aspects = {},
    const std::vector<VkAttachmentDescriptionStencilLayout>& stencil_attachments = {},
    const VkAttachmentReferenceStencilLayout* stencil_reference = nullptr,
    std::optional<uint32_t> replay_routes = std::nullopt);

// Immutable application render-pass state. No pointer in this snapshot refers
// to application memory; pipelines/command buffers may retain it independently
// of the application's VkRenderPass handle.
struct MultiviewPassPlan {
    struct Subpass {
        VkSubpassDescriptionFlags flags = 0;
        VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
        uint32_t view_mask = 0;
        std::vector<VkAttachmentReference> inputs, colors, resolves;
        std::optional<VkAttachmentReference> depth;
        std::optional<VkAttachmentReferenceStencilLayout> stencil;
        struct DepthResolve {
            VkAttachmentReference2 attachment;
            VkResolveModeFlagBits depth_mode, stencil_mode;
            std::optional<VkAttachmentReferenceStencilLayout> stencil;
        };
        std::optional<DepthResolve> depth_resolve;
        std::vector<uint32_t> preserves;
        std::vector<VkImageAspectFlags> input_aspects;
    };
    struct Dependency {
        VkSubpassDependency info{};
        int32_t view_offset = 0;
    };
    struct Lifetime {
        std::array<uint32_t, 32> first, last;
        Lifetime() { first.fill(VK_SUBPASS_EXTERNAL); last.fill(VK_SUBPASS_EXTERNAL); }
    };
    // One native, non-multiview subpass. Original attachment indices map the
    // framebuffer views and clear values to this compact attachment list.
    struct Chunk {
        std::vector<VkAttachmentDescription> attachments;
        std::vector<uint32_t> original_attachments;
        std::vector<VkAttachmentReference> inputs, colors, resolves;
        std::optional<VkAttachmentReference> depth;
        std::optional<Subpass::DepthResolve> depth_resolve;
        std::optional<VkAttachmentReferenceStencilLayout> stencil;
        std::vector<VkAttachmentDescriptionStencilLayout> stencil_attachments;
        std::vector<VkImageAspectFlags> input_aspect_masks;
        std::vector<VkSubpassDependency> dependencies;
        std::vector<VkInputAttachmentAspectReference> input_aspects;
        VkSubpassDescription subpass{};
        VkRenderPassInputAttachmentAspectCreateInfo aspects{VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO};
        VkRenderPassCreateInfo info(bool native_input_aspects);
        std::vector<VkClearValue> clear_values(uint32_t count, const VkClearValue* original) const;
    };
    VkRenderPassCreateFlags flags = 0;
    bool multiview = false;
    // Replay groups: ordinary layered passes execute once (bit0), without
    // changing their native framebuffer layers or logical viewMask==0.
    uint32_t all_views = 0;
    bool core_only = true;
    bool requires_render_pass2 = false;
    bool can_lower_to_render_pass1() const { return core_only && !requires_render_pass2; }
    std::vector<VkAttachmentDescription> attachments;
    std::vector<VkAttachmentDescriptionStencilLayout> stencil_attachments;
    std::vector<Subpass> subpasses;
    std::vector<Dependency> dependencies;
    std::vector<uint32_t> correlation_masks;
    std::vector<Lifetime> lifetimes;

    static std::shared_ptr<const MultiviewPassPlan> capture(const VkRenderPassCreateInfo* info, bool include_ordinary = false);
    static std::shared_ptr<const MultiviewPassPlan> capture(const VkRenderPassCreateInfo2* info, bool include_ordinary = false);
    uint32_t replay_mask(uint32_t subpass) const { return multiview ? subpasses.at(subpass).view_mask : 1u; }
    uint32_t source_views(const Dependency& dependency, uint32_t destination_view) const;
    // first/last refer to chunks of one logical subpass, not the entire pass.
    // Color resolves execute in the last chunk. Depth/stencil resolves run
    // with the draw chunks. Non-final chunks preserve attachment contents.
    Chunk chunk(uint32_t subpass, uint32_t view, bool first, bool last,
        const std::vector<uint32_t>& manual_layouts = {}, const std::vector<uint32_t>& general_attachments = {},
        const std::vector<uint32_t>& linear_attachments = {}) const;
    VkImageLayout attachment_layout(uint32_t attachment, uint32_t subpass) const;
    struct InitialScope { VkPipelineStageFlags stages = 0; VkAccessFlags access = 0; };
    static VkPipelineStageFlags dependency_stages(VkPipelineStageFlags stages) {
        return stages & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT ?
            (stages & ~VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT : stages;
    }
    // Source availability which an automatic initial transition must follow,
    // including incoming dependencies and external uses of MAY_ALIAS peers.
    InitialScope initial_alias_scope(uint32_t attachment, uint32_t first_subpass) const;
private:
    void finish();
    VkImageLayout previous_layout(uint32_t attachment, uint32_t subpass, uint32_t view, bool stencil = false) const;
};

// Owns the internal native render passes independently of the public handle.
// Native resources are lazy: tracking native multiview alone creates none.
class MultiviewPassResources {
public:
    struct VertexStorePasses {
        VkRenderPass start{}, resume{}, finish{};
    };
    MultiviewPassResources(VkDevice device, std::shared_ptr<const MultiviewPassPlan> plan, bool emulated = false,
                          bool native_device_group = false, PFN_vkCreateRenderPass2 create_pass2 = nullptr,
                          bool native_multiview = false, uint32_t native_view_mask = 0);
    ~MultiviewPassResources();
    std::shared_ptr<const MultiviewPassPlan> plan() const { return plan_; }
    bool emulated() const { return emulated_; }
    bool supports_secondary_replay() const {
        return plan_->can_lower_to_render_pass1() && !plan_->multiview && plan_->subpasses.size() == 1;
    }
    bool native_device_group() const { return native_device_group_; }
    uint32_t native_view_mask() const { return native_view_mask_; }
    uint32_t native_view_mask(uint32_t subpass, uint32_t view) const;
    VkResult create_base(const VkAllocationCallbacks* allocator, bool native_input_aspects, VkRenderPass& result);
    VkResult native_pass(uint32_t subpass, uint32_t view, bool first, bool last,
                         bool native_input_aspects, VkRenderPass& result, const std::vector<uint32_t>& manual_layouts = {},
                         const std::vector<uint32_t>& general_attachments = {}, const std::vector<uint32_t>& linear_attachments = {},
                         std::shared_ptr<MultiviewPassResources>* vertex_store = nullptr, bool staged_depth = false);
    VkResult vertex_store_passes(VertexStorePasses& result, bool native_input_aspects, PFN_vkCreateRenderPass2,
                                bool native_depth_stencil_resolve);
    void release();
private:
    std::mutex mutex_;
    VkDevice device_;
    std::shared_ptr<const MultiviewPassPlan> plan_;
    bool emulated_, native_device_group_;
    bool native_multiview_;
    uint32_t native_view_mask_;
    PFN_vkCreateRenderPass create_ = nullptr;
    PFN_vkCreateRenderPass2 create_pass2_ = nullptr;
    PFN_vkDestroyRenderPass destroy_ = nullptr;
    VertexStorePasses vertex_store_passes_;
    struct NativePass {
        VkRenderPass handle{};
        std::shared_ptr<MultiviewPassResources> vertex_store;
    };
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, bool, bool, bool, std::vector<uint32_t>,
        std::vector<uint32_t>, std::vector<uint32_t>>, NativePass> native_;
};

// Private physical passes are owned by the logical pass rather than published
// as application handles. The immediate compilation/replay call can use them.
class ScopedVertexStorePass {
public:
    ScopedVertexStorePass(VkDevice, VkRenderPass, const std::shared_ptr<MultiviewPassResources>&);
    ~ScopedVertexStorePass();
    ScopedVertexStorePass(const ScopedVertexStorePass&) = delete;
    ScopedVertexStorePass& operator=(const ScopedVertexStorePass&) = delete;
    static std::shared_ptr<MultiviewPassResources> acquire(VkDevice, VkRenderPass);
private:
    VkDevice device_;
    VkRenderPass handle_;
    std::shared_ptr<MultiviewPassResources> pass_;
    const ScopedVertexStorePass* previous_;
    static thread_local const ScopedVertexStorePass* current_;
};

class MultiviewRenderPasses {
public:
    static MultiviewRenderPasses& get();
    void remember(VkDevice device, VkRenderPass pass, const VkRenderPassCreateInfo* info,
        bool include_ordinary = false);
    void remember(VkDevice device, VkRenderPass pass, const VkRenderPassCreateInfo2* info,
        bool include_ordinary = false);
    bool create_fallback(VkDevice device, const VkRenderPassCreateInfo* info,
        const VkAllocationCallbacks* allocator, VkRenderPass* pass, bool native_input_aspects, VkResult& result,
        bool native_device_group = false, bool include_ordinary = false, bool vertex_store = false,
        PFN_vkCreateRenderPass2 create_pass2 = nullptr, bool native_multiview = false);
    bool create_fallback(VkDevice device, const VkRenderPassCreateInfo2* info,
        const VkAllocationCallbacks* allocator, VkRenderPass* pass, bool native_input_aspects, VkResult& result,
        bool native_device_group = false, bool include_ordinary = false, bool vertex_store = false,
        PFN_vkCreateRenderPass2 create_pass2 = nullptr, bool native_multiview = false);
    std::shared_ptr<MultiviewPassResources> acquire(VkDevice device, VkRenderPass pass);
    void forget(VkDevice device, VkRenderPass pass);
    // Also releases resources retained by a pipeline/command buffer whose
    // application render-pass handle was already destroyed.
    void forget_device(VkDevice device);
private:
    bool create_fallback(VkDevice device, std::shared_ptr<const MultiviewPassPlan> plan,
        const VkAllocationCallbacks* allocator, VkRenderPass* pass, bool native_input_aspects, VkResult& result,
        bool native_device_group, PFN_vkCreateRenderPass2 create_pass2 = nullptr,
        const VkRenderPassCreateInfo2* base2 = nullptr, bool native_multiview = false);
    void remember_resources(VkDevice device, VkRenderPass pass, std::shared_ptr<MultiviewPassResources> resources);
    void remember(VkDevice device, VkRenderPass pass, std::shared_ptr<const MultiviewPassPlan> plan);
    std::mutex mutex_;
    std::unordered_map<DeviceObjectKey, std::shared_ptr<MultiviewPassResources>, DeviceObjectKeyHash> passes_;
    std::map<VkDevice, std::vector<std::weak_ptr<MultiviewPassResources>>> live_;
};
}
