#include "imageless_framebuffer_manager.h"
#include "core/vk_pnext.h"
#include "core/input_pnext_copy.h"
#include "core/multiview_attachments.h"
#include <algorithm>
#include <new>
#include <type_traits>

namespace {
template<class T> uint64_t bits(T handle) {
    if constexpr (std::is_pointer_v<T>) return uint64_t(reinterpret_cast<uintptr_t>(handle));
    else return uint64_t(handle);
}
template<class T> T handle(uint64_t value) {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(uintptr_t(value));
    else return T(value);
}
}
ImagelessFramebufferManager& ImagelessFramebufferManager::get() {
    static ImagelessFramebufferManager manager;
    return manager;
}
ImagelessFramebufferManager::NativeFramebuffer::~NativeFramebuffer() {
    if (handle && native.destroy) native.destroy(native.device, handle, nullptr);
}
size_t ImagelessFramebufferManager::KeyHash::operator()(const Key& key) const {
    size_t seed = std::hash<uint64_t>{}(key.owner);
    for (auto view : key.views)
        seed ^= std::hash<uint64_t>{}(bits(view)) + 0x9e3779b9u + (seed << 6) + (seed >> 2);
    return seed;
}
void ImagelessFramebufferManager::set_device_emulated(VkDevice device, bool emulated) {
    if (!device) return;
    std::lock_guard lock(mutex_);
    if (emulated) emulated_devices_.insert(bits(device));
    else emulated_devices_.erase(bits(device));
}
bool ImagelessFramebufferManager::is_emulated(VkDevice device) const {
    if (!device) return false;
    std::lock_guard lock(mutex_);
    return emulated_devices_.count(bits(device)) != 0;
}
bool ImagelessFramebufferManager::is_imageless(VkFramebuffer framebuffer) const {
    if (!framebuffer || !record_count_.load(std::memory_order_relaxed)) return false;
    std::lock_guard lock(mutex_);
    return records_.count(bits(framebuffer)) != 0;
}
VkResult ImagelessFramebufferManager::create(const vkfix::backend::FramebufferDispatch& native,
    const VkFramebufferCreateInfo* info, VkFramebuffer* out) {
    if (!native.device || !native.create || !native.destroy || !info || !out)
        return VK_ERROR_INITIALIZATION_FAILED;
    try {
        auto record = std::make_shared<Record>();
        record->native = native;
        record->pass = info->renderPass;
        record->width = info->width; record->height = info->height; record->layers = info->layers;
        const auto id = next_handle_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        records_.emplace(id, std::move(record));
        record_count_.fetch_add(1, std::memory_order_relaxed);
        *out = handle<VkFramebuffer>(id);
        return VK_SUCCESS;
    } catch (const std::bad_alloc&) { *out = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
}
void ImagelessFramebufferManager::retire_owner_locked(uint64_t owner, Retired& retired) {
    for (auto it = real_.begin(); it != real_.end();) {
        if (it->first.owner == owner) {
            retired.push_back(it->second);
            it = real_.erase(it);
        } else ++it;
    }
}
bool ImagelessFramebufferManager::destroy(VkDevice device, VkFramebuffer framebuffer) {
    if (!framebuffer || !record_count_.load(std::memory_order_relaxed)) return false;
    Retired retired;
    {
        std::lock_guard lock(mutex_);
        const auto found = records_.find(bits(framebuffer));
        if (found == records_.end() || found->second->native.device != device) return false;
        retire_owner_locked(found->first, retired);
        records_.erase(found);
        record_count_.fetch_sub(1, std::memory_order_relaxed);
    }
    return true;
}
ImagelessFramebufferManager::ResolveResult ImagelessFramebufferManager::resolve(
    const VkRenderPassBeginInfo* begin, VkRenderPassBeginInfo& out, vkfix::InputPNextCopy& chain) {
    if (!begin || !begin->framebuffer || !record_count_.load(std::memory_order_relaxed))
        return ResolveResult::NotImageless;
    try {
        Key key;
        key.owner = bits(begin->framebuffer);
        std::shared_ptr<const Record> record;
        {
            std::lock_guard lock(mutex_);
            const auto found = records_.find(key.owner);
            if (found == records_.end()) return ResolveResult::NotImageless;
            record = found->second;
        }
        const auto* attachments = vku::find_pnext<VkRenderPassAttachmentBeginInfo>(
            begin->pNext, VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO);
        if (!attachments || !attachments->attachmentCount || !attachments->pAttachments) {
            LOGE("ImagelessFramebuffer: begin without attachment views");
            return ResolveResult::Failed;
        }
        const void* native_next = attachments->pNext;
        if (begin->pNext != attachments) {
            const auto status = chain.copy(begin->pNext, vkfix::InputChainKind::RenderPassBegin, false,
                VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO);
            if (status != VK_SUCCESS) return ResolveResult::Failed;
            native_next = chain.head();
        }
        key.views.assign(attachments->pAttachments, attachments->pAttachments + attachments->attachmentCount);
        {
            std::lock_guard lock(mutex_);
            const auto found = real_.find(key);
            if (found != real_.end()) {
                out = *begin; out.framebuffer = found->second->handle; out.pNext = native_next;
                return ResolveResult::Resolved;
            }
        }
        auto created = std::make_shared<NativeFramebuffer>();
        created->native = record->native;
        VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        info.renderPass = record->pass;
        info.attachmentCount = uint32_t(key.views.size()); info.pAttachments = key.views.data();
        info.width = record->width; info.height = record->height; info.layers = record->layers;
        std::vector<VkImageView> native_views;
        const auto view_status = vkfix::MultiviewAttachments::get().lower_single_layer_depth_views(
            record->native.device, info, native_views);
        if (view_status != VK_SUCCESS) return ResolveResult::Failed;
        if (!native_views.empty()) info.pAttachments = native_views.data();
        VkFramebuffer framebuffer{};
        const auto status = created->native.create(created->native.device, &info, nullptr, &framebuffer);
        if (status != VK_SUCCESS) {
            LOGE("ImagelessFramebuffer: native framebuffer creation failed (%d)", status);
            return ResolveResult::Failed;
        }
        created->handle = framebuffer;
        {
            std::lock_guard lock(mutex_);
            const auto owner = records_.find(key.owner);
            if (owner == records_.end() || owner->second != record) return ResolveResult::Failed;
            // A simultaneous resolve may have published an equivalent native
            // object. Its unused duplicate is destroyed after leaving the lock.
            const auto chosen = real_.emplace(std::move(key), created).first->second;
            out = *begin; out.framebuffer = chosen->handle; out.pNext = native_next;
        }
        return ResolveResult::Resolved;
    } catch (const std::bad_alloc&) {
        LOGE("ImagelessFramebuffer: allocation failed while resolving framebuffer");
        return ResolveResult::Failed;
    }
}
void ImagelessFramebufferManager::on_destroy_image_view(VkDevice device, VkImageView view) {
    if (!view || !record_count_.load(std::memory_order_relaxed)) return;
    Retired retired;
    {
        std::lock_guard lock(mutex_);
        for (auto it = real_.begin(); it != real_.end();) {
            if (it->second->native.device == device &&
                std::find(it->first.views.begin(), it->first.views.end(), view) != it->first.views.end()) {
                retired.push_back(it->second);
                it = real_.erase(it);
            } else ++it;
        }
    }
}
void ImagelessFramebufferManager::remove_device(VkDevice device) {
    if (!device) return;
    Retired retired;
    {
        std::lock_guard lock(mutex_);
        emulated_devices_.erase(bits(device));
        for (auto it = real_.begin(); it != real_.end();) {
            if (it->second->native.device == device) {
                retired.push_back(it->second);
                it = real_.erase(it);
            } else ++it;
        }
        for (auto it = records_.begin(); it != records_.end();) {
            if (it->second->native.device == device) {
                it = records_.erase(it);
                record_count_.fetch_sub(1, std::memory_order_relaxed);
            } else ++it;
        }
    }
}
