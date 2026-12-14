#ifndef DYNAMIC_RENDERING_H
#define DYNAMIC_RENDERING_H

#include "core/layer_module.h"
#include "core/mali_tiler_budget.h"
#include "core/device_object_key.h"
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <array>
#include <mutex>
#include <shared_mutex>
#include <atomic>

namespace vkfix::runtime { class PipelinePreparation; }
class DynamicRenderingModule : public IVulkanLayerModule {
public:
    DynamicRenderingModule();
    virtual ~DynamicRenderingModule() = default;

    const char* get_name() const override { return "VK_KHR_dynamic_rendering"; }

    // 1. Device Extensions:
    void on_enumerate_device_extensions(
        VkPhysicalDevice physicalDevice,
        std::vector<VkExtensionProperties>& extensions) override;

    // 2. Features:
    void on_pre_get_features2(
        VkPhysicalDevice physicalDevice,
        VkPhysicalDeviceFeatures2* pFeatures,
        void*& pUserData) override;

    void on_post_get_features2(
        VkPhysicalDevice physicalDevice,
        VkPhysicalDeviceFeatures2* pFeatures,
        void* pUserData) override;

    // 3. Logical Device:
    void on_pre_create_device(
        VkPhysicalDevice physicalDevice,
        VkDeviceCreateInfo* pCreateInfo,
        VkPhysicalDeviceFeatures* pEnabledFeatures,
        std::vector<const char*>& enabledExtensions,
        void*& pUserData) override;

    void on_post_create_device(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkResult result,
        void* pUserData) override;

    void on_destroy_device(VkDevice device) override;

    // 4. Graphics Pipeline Creation:
    bool needs_pipeline_interception(
        VkDevice device,
        uint32_t createInfoCount,
        const VkGraphicsPipelineCreateInfo* pCreateInfos) override;

    void on_modify_pipeline_create_info(
        VkDevice device,
        uint32_t index,
        VkGraphicsPipelineCreateInfo& createInfo,
        VkPipelineVertexInputStateCreateInfo& viState,
        std::vector<void*>& allocationsToFree) override;

    // 5. Command Buffers:
    void on_post_allocate_command_buffers(
        VkDevice device,
        const VkCommandBufferAllocateInfo* pAllocateInfo,
        VkResult result,
        VkCommandBuffer* pCommandBuffers) override;

    void on_free_command_buffers(
        VkDevice device,
        uint32_t count,
        const VkCommandBuffer* pCommandBuffers) override;

    void on_begin_command_buffer(
        VkCommandBuffer commandBuffer,
        const VkCommandBufferBeginInfo* pBeginInfo) override;

    void on_reset_command_buffer(
        VkCommandBuffer commandBuffer,
        VkCommandBufferResetFlags flags) override;

    void on_pre_begin_command_buffer(
        VkCommandBuffer commandBuffer,
        const VkCommandBufferBeginInfo* pBeginInfo,
        VkCommandBufferBeginInfo& modBeginInfo,
        VkCommandBufferInheritanceInfo& modInheritanceInfo,
        bool& modifiedInheritance) override;

    // 6. Image & ImageView Tracking:
    void on_post_create_image(
        VkDevice device,
        const VkImageCreateInfo* pCreateInfo,
        VkResult result,
        VkImage image) override;

    void on_destroy_image(
        VkDevice device,
        VkImage image) override;

    void on_post_create_image_view(
        VkDevice device,
        const VkImageViewCreateInfo* pCreateInfo,
        VkResult result,
        VkImageView imageView) override;

    void on_destroy_image_view(
        VkDevice device,
        VkImageView imageView) override;

    void on_post_get_swapchain_images(
        VkDevice device,
        VkSwapchainKHR swapchain,
        VkFormat format,
        VkExtent2D extent,
        VkImageUsageFlags usage,
        uint32_t count,
        const VkImage* pImages) override;

    // 7. Dynamic Rendering Commands:
    bool on_cmd_begin_rendering(
        VkCommandBuffer commandBuffer,
        const VkRenderingInfo* pRenderingInfo) override;

    bool on_cmd_end_rendering(
        VkCommandBuffer commandBuffer) override;

    bool is_device_native(VkDevice device) override;
    void before_draw(VkCommandBuffer commandBuffer, uint64_t vertices, uint32_t indirectDraws = 0) override;
    void block_tiler_split(VkCommandBuffer commandBuffer, bool begin) override;
    bool needs_tiler_tracking(VkDevice device) override;
    void track_render_pass(VkDevice device, const VkRenderPassCreateInfo* info,
                           VkRenderPass pass) override;
    void track_render_pass2(VkDevice device, const VkRenderPassCreateInfo2* info,
                            VkRenderPass pass) override;
    void forget_render_pass(VkDevice device, VkRenderPass pass) override;
    void begin_legacy_rendering(VkCommandBuffer commandBuffer,
        const VkRenderPassBeginInfo* info, VkSubpassContents contents) override;
    void end_legacy_rendering(VkCommandBuffer commandBuffer) override;

private:
    friend struct DynamicRenderingTestAccess;
    friend class LayerManager;
    friend class vkfix::runtime::PipelinePreparation;
    VkResult prepare_software_multiview_pipeline(VkDevice, const VkGraphicsPipelineCreateInfo&, VkRenderPass&);
    bool is_phys_device_native(VkPhysicalDevice physDev);
    VkDevice get_device_for_cmd(VkCommandBuffer cmd);

    VkRenderPass get_or_create_pipeline_render_pass(
        VkDevice device,
        uint32_t colorAttachmentCount,
        const VkFormat* pColorAttachmentFormats,
        VkFormat depthAttachmentFormat,
        VkFormat stencilAttachmentFormat,
        VkSampleCountFlagBits samples,
        uint32_t viewMask,
        VkResult* result = nullptr
    );

    struct ImageMeta {
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        VkExtent3D extent = {0, 0, 0};
        VkImageUsageFlags usage = 0;
    };

    struct ImageViewMeta {
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        VkExtent2D extent = {0, 0};
        VkImage image = VK_NULL_HANDLE;
        VkImageUsageFlags usage = 0;
    };

    struct PipelineRenderPassKey {
        VkDevice device{};
        std::vector<VkFormat> colorFormats;
        uint32_t colorAttachmentCount = 0;
        VkFormat depthFormat = VK_FORMAT_UNDEFINED;
        VkFormat stencilFormat = VK_FORMAT_UNDEFINED;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        uint32_t viewMask = 0;

        bool operator==(const PipelineRenderPassKey& o) const {
            if (device != o.device || colorAttachmentCount != o.colorAttachmentCount ||
                depthFormat != o.depthFormat ||
                stencilFormat != o.stencilFormat ||
                samples != o.samples ||
                viewMask != o.viewMask) return false;
            for (uint32_t i = 0; i < colorAttachmentCount; ++i) {
                if (colorFormats[i] != o.colorFormats[i]) return false;
            }
            return true;
        }
    };

    struct PipelineRenderPassKeyHash {
        size_t operator()(const PipelineRenderPassKey& k) const;
    };

    struct DynamicRenderPassKey {
        VkDevice device{};
        uint32_t viewMask = 0;
        struct AttachmentDesc {
            VkFormat format = VK_FORMAT_UNDEFINED;
            VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
            VkAttachmentLoadOp loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            VkAttachmentStoreOp storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            VkAttachmentLoadOp stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            VkAttachmentStoreOp stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            VkImageLayout initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImageLayout finalLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImageLayout refLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            bool operator==(const AttachmentDesc& o) const {
                return format == o.format &&
                       samples == o.samples &&
                       loadOp == o.loadOp &&
                       storeOp == o.storeOp &&
                       stencilLoadOp == o.stencilLoadOp &&
                       stencilStoreOp == o.stencilStoreOp &&
                       initialLayout == o.initialLayout &&
                       finalLayout == o.finalLayout &&
                       refLayout == o.refLayout;
            }
        };

        std::vector<AttachmentDesc> colorAttachments;
        uint32_t colorAttachmentCount = 0;
        bool has_depth_stencil = false;
        AttachmentDesc depthStencilAttachment{};
        AttachmentDesc depthStencilResolveAttachment{};
        VkImageLayout stencilLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImageLayout stencilResolveLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkResolveModeFlagBits depthResolveMode = VK_RESOLVE_MODE_NONE;
        VkResolveModeFlagBits stencilResolveMode = VK_RESOLVE_MODE_NONE;
        bool has_depth_stencil_resolve() const { return depthResolveMode || stencilResolveMode; }
        bool uses_render_pass2() const {
            return has_depth_stencil_resolve() || stencilLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
                stencilResolveLayout != VK_IMAGE_LAYOUT_UNDEFINED;
        }
        std::vector<AttachmentDesc> resolveAttachments;
        uint32_t resolveAttachmentCount = 0;

        std::vector<VkAttachmentDescription> native_attachments(std::vector<VkAttachmentReference>& colors,
            VkAttachmentReference& depth, std::vector<VkAttachmentReference>& resolves) const;

        bool operator==(const DynamicRenderPassKey& o) const {
            if (device != o.device || viewMask != o.viewMask || colorAttachmentCount != o.colorAttachmentCount ||
                resolveAttachmentCount != o.resolveAttachmentCount ||
                has_depth_stencil != o.has_depth_stencil) return false;
            if (has_depth_stencil && !(depthStencilAttachment == o.depthStencilAttachment)) return false;
            if (depthResolveMode != o.depthResolveMode || stencilResolveMode != o.stencilResolveMode ||
                stencilLayout != o.stencilLayout || stencilResolveLayout != o.stencilResolveLayout ||
                !(depthStencilResolveAttachment == o.depthStencilResolveAttachment)) return false;
            for (uint32_t i = 0; i < colorAttachmentCount; ++i) {
                if (!(colorAttachments[i] == o.colorAttachments[i])) return false;
            }
            for (uint32_t i = 0; i < resolveAttachmentCount; ++i) {
                if (!(resolveAttachments[i] == o.resolveAttachments[i])) return false;
            }
            return true;
        }
    };

    struct DynamicRenderPassKeyHash {
        size_t operator()(const DynamicRenderPassKey& k) const;
    };

    struct FramebufferKey {
        VkDevice device{};
        VkRenderPass renderPass = VK_NULL_HANDLE;
        std::vector<VkImageView> views;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;

        bool operator==(const FramebufferKey& o) const {
            return device == o.device && renderPass == o.renderPass &&
                   width == o.width && height == o.height && layers == o.layers &&
                   views == o.views;
        }
    };

    struct FramebufferKeyHash {
        size_t operator()(const FramebufferKey& k) const;
    };

    struct CmdRenderingState {
        VkDevice device = VK_NULL_HANDLE;
        bool is_rendering = false;
        bool legacy = false;
        bool renderPass2 = false;
        VkRenderPass activeRenderPass = VK_NULL_HANDLE;
        VkFramebuffer activeFramebuffer = VK_NULL_HANDLE;
        VkRenderPass continuation = VK_NULL_HANDLE;
        VkRect2D renderArea{};
        std::vector<VkImageView> attachmentViews;
        vkfix::MaliTilerBudget budget;
    };

    VkRenderPass continuation_render_pass(VkDevice device, const DynamicRenderPassKey& originalKey,
        const VkRenderingInfo& rendering);

    struct DeviceResources {
        std::vector<VkRenderPass> renderPasses;
        std::unordered_set<VkFramebuffer> framebuffers;
    };

    mutable std::shared_mutex m_rw_mutex;
    std::mutex m_cmd_mutex;
    std::atomic<VkDevice> m_primary_dev{VK_NULL_HANDLE};
    std::atomic<bool> m_primary_native{false};
    std::atomic<bool> m_has_tiler_guard{false};
    std::atomic<uint64_t> m_tiler_splits{0};
    std::unordered_map<uint64_t, bool> m_phys_native_support;
    std::unordered_map<uint64_t, bool> m_device_native_support;
    std::unordered_set<uint64_t> m_tiler_devices;
    std::unordered_map<vkfix::DeviceObjectKey, VkRenderPass,
        vkfix::DeviceObjectKeyHash> m_legacy_continuations;
    std::unordered_set<uint64_t> m_primary_commands;
    std::unordered_map<uint64_t, uint32_t> m_split_blockers;
    std::unordered_map<uint64_t, VkDevice> m_cmd_devices;

    std::unordered_map<vkfix::DeviceObjectKey, ImageMeta, vkfix::DeviceObjectKeyHash> m_images;
    std::unordered_map<vkfix::DeviceObjectKey, ImageViewMeta, vkfix::DeviceObjectKeyHash> m_image_views;

    std::unordered_map<PipelineRenderPassKey, VkRenderPass, PipelineRenderPassKeyHash> m_pipeline_rp_cache;
    std::unordered_map<DynamicRenderPassKey, VkRenderPass, DynamicRenderPassKeyHash> m_dynamic_rp_cache;
    std::unordered_map<FramebufferKey, VkFramebuffer, FramebufferKeyHash> m_framebuffer_cache;
    std::unordered_map<vkfix::DeviceObjectKey,
        std::unordered_set<FramebufferKey, FramebufferKeyHash>,
        vkfix::DeviceObjectKeyHash> m_image_view_to_framebuffers;

    std::unordered_map<uint64_t, CmdRenderingState> m_cmd_rendering_states;
    std::unordered_map<uint64_t, DeviceResources> m_device_resources;
};

#endif // DYNAMIC_RENDERING_H
