#pragma once
#include "core/vk_common.h"
#include "backend/framebuffer_dispatch.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace vkfix { class InputPNextCopy; }

// Lowers imageless framebuffers to deferred native framebuffers. Metadata is
// protected by mutex_; native creation and destruction run after releasing it.
class ImagelessFramebufferManager {
public:
    static ImagelessFramebufferManager& get();
    void set_device_emulated(VkDevice, bool);
    bool is_emulated(VkDevice) const;
    void remove_device(VkDevice);
    bool is_imageless(VkFramebuffer) const;
    VkResult create(const vkfix::backend::FramebufferDispatch&, const VkFramebufferCreateInfo*, VkFramebuffer*);
    bool destroy(VkDevice, VkFramebuffer);
    enum class ResolveResult { NotImageless, Resolved, Failed };
    ResolveResult resolve(const VkRenderPassBeginInfo*, VkRenderPassBeginInfo&, vkfix::InputPNextCopy&);
    void on_destroy_image_view(VkDevice, VkImageView);
private:
    ImagelessFramebufferManager() = default;
    ImagelessFramebufferManager(const ImagelessFramebufferManager&) = delete;
    ImagelessFramebufferManager& operator=(const ImagelessFramebufferManager&) = delete;
    struct Record {
        vkfix::backend::FramebufferDispatch native;
        VkRenderPass pass{};
        uint32_t width = 0, height = 0, layers = 0;
    };
    struct Key {
        // A synthetic framebuffer owns its native variants. Equal render-pass
        // and view handles on another device/owner never share those variants.
        uint64_t owner = 0;
        std::vector<VkImageView> views;
        bool operator==(const Key& other) const { return owner == other.owner && views == other.views; }
    };
    struct KeyHash { size_t operator()(const Key&) const; };
    struct NativeFramebuffer {
        vkfix::backend::FramebufferDispatch native;
        VkFramebuffer handle{};
        ~NativeFramebuffer();
    };
    using Retired = std::vector<std::shared_ptr<NativeFramebuffer>>;
    void retire_owner_locked(uint64_t, Retired&);
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, std::shared_ptr<const Record>> records_;
    std::unordered_map<Key, std::shared_ptr<NativeFramebuffer>, KeyHash> real_;
    std::unordered_set<uint64_t> emulated_devices_;
    std::atomic<uint64_t> next_handle_{0x1A000000ull};
    std::atomic<uint32_t> record_count_{0};
};
