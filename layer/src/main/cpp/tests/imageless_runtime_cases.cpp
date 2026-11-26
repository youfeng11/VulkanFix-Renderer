#include "runtime/imageless_framebuffer_manager.h"
#include <array>
#include <condition_variable>
#include <thread>
#include <unordered_set>

namespace {
const auto pass = VkRenderPass(uint64_t(0xabcd00000055ull));
const VkImageView views[]{VkImageView(uint64_t(0x111100000055ull)), VkImageView(uint64_t(0x222200000055ull)),
    VkImageView(uint64_t(0x333300000055ull)), VkImageView(uint64_t(0x444400000055ull))};
struct Provider {
    VkDevice device{};
    std::mutex mutex;
    std::condition_variable cv;
    bool valid = true, fail = false, concurrent = false;
    unsigned creates = 0, destroys = 0, reentries = 0, arrivals = 0;
    std::unordered_set<VkFramebuffer> live;
};
std::array<Provider,2> providers;
template<unsigned I>
VkResult VKAPI_CALL create(VkDevice device, const VkFramebufferCreateInfo* info,
                          const VkAllocationCallbacks* allocator, VkFramebuffer* out) {
    auto& p = providers[I];
    // Reenter metadata inspection from the native boundary. The manager must
    // release its registry lock before either native operation.
    ImagelessFramebufferManager::get().is_emulated(device);
    std::unique_lock lock(p.mutex);
    const auto serial = ++p.creates; ++p.reentries;
    p.valid &= device == p.device && !allocator && !info->pNext && !info->flags && info->renderPass == pass &&
        info->width == 16 && info->height == 8 && info->layers == 1 && info->attachmentCount == 1 && info->pAttachments;
    if (p.concurrent) {
        ++p.arrivals; p.cv.notify_all();
        p.cv.wait(lock, [&] { return p.arrivals == 2; });
    }
    *out = VkFramebuffer((uint64_t(I + 1) << 48) | serial);
    if (p.fail) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    p.valid &= p.live.insert(*out).second;
    return VK_SUCCESS;
}
template<unsigned I>
void VKAPI_CALL destroy(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
    auto& p = providers[I];
    ImagelessFramebufferManager::get().is_emulated(device);
    std::lock_guard lock(p.mutex);
    ++p.destroys; ++p.reentries;
    p.valid &= device == p.device && !allocator && p.live.erase(framebuffer) == 1;
}
}
void run_imageless_runtime_regressions(void (*check)(bool,const char*)) {
    auto& manager = ImagelessFramebufferManager::get();
    providers[0].device = reinterpret_cast<VkDevice>(uintptr_t(0xaa01));
    providers[1].device = reinterpret_cast<VkDevice>(uintptr_t(0xbb01));
    vkfix::backend::FramebufferDispatch native[]{
        {providers[0].device,create<0>,destroy<0>}, {providers[1].device,create<1>,destroy<1>}};
    VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    info.flags = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT; info.renderPass = pass;
    info.width = 16; info.height = 8; info.layers = 1; info.attachmentCount = 1;
    VkFramebuffer owners[3]{};
    for (unsigned i = 0; i < 2; ++i) {
        manager.set_device_emulated(native[i].device,true);
        check(manager.create(native[i],&info,&owners[i]) == VK_SUCCESS,
              "imageless runtime creates device-owned synthetic framebuffers without native allocation");
    }
    check(manager.create(native[0],&info,&owners[2]) == VK_SUCCESS && !providers[0].creates && !providers[1].creates,
          "equal framebuffer definitions retain independent deferred owners");
    native[0] = {}; native[1] = {};
    auto resolve = [&](VkFramebuffer owner, VkImageView view, VkRenderPassBeginInfo& out) {
        VkRenderPassAttachmentBeginInfo attachments{VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO};
        attachments.attachmentCount = 1; attachments.pAttachments = &view;
        VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        begin.pNext = &attachments; begin.renderPass = pass; begin.framebuffer = owner;
        const auto result = manager.resolve(&begin,out);
        if (result == ImagelessFramebufferManager::ResolveResult::Resolved) out.pNext = nullptr;
        return result == ImagelessFramebufferManager::ResolveResult::Resolved;
    };
    VkRenderPassBeginInfo a{}, b{}, sibling{}, cached{};
    check(resolve(owners[0],views[0],a) && resolve(owners[1],views[0],b) && a.framebuffer != b.framebuffer &&
        providers[0].creates == 1 && providers[1].creates == 1,
        "equal native render-pass and image-view handles on two devices never share an imageless variant");
    check(resolve(owners[0],views[0],cached) && cached.framebuffer == a.framebuffer && providers[0].creates == 1,
          "repeated begins reuse the owning synthetic framebuffer's variant");
    check(resolve(owners[2],views[0],sibling) && sibling.framebuffer != a.framebuffer && providers[0].creates == 2,
          "separate synthetic owners retain independent native framebuffer lifetimes");
    check(!manager.destroy(providers[1].device,owners[2]) && manager.is_imageless(owners[2]),
          "a foreign device cannot retire another device's synthetic framebuffer");
    check(manager.destroy(providers[0].device,owners[0]) && providers[0].destroys == 1 &&
        resolve(owners[2],views[0],cached) && cached.framebuffer == sibling.framebuffer,
        "destroying one equal-definition owner preserves its sibling's live native cache");
    manager.on_destroy_image_view(providers[0].device,views[0]);
    check(providers[0].destroys == 2 && !providers[1].destroys && resolve(owners[1],views[0],cached) && cached.framebuffer == b.framebuffer,
          "image-view retirement invalidates only variants on the owning device");
    check(resolve(owners[2],views[0],a) && resolve(owners[2],views[1],sibling) && a.framebuffer != sibling.framebuffer,
          "view keys preserve all 64 bits when low handle bits are identical");
    manager.on_destroy_image_view(providers[0].device,views[0]);
    check(resolve(owners[2],views[1],cached) && cached.framebuffer == sibling.framebuffer,
          "retiring a view preserves cached variants using another full-width handle");
    providers[0].fail = true;
    const auto destroys_before = providers[0].destroys;
    cached.framebuffer = VkFramebuffer(uint64_t(0xdead));
    check(!resolve(owners[2],views[2],cached) && cached.framebuffer == VkFramebuffer(uint64_t(0xdead)) &&
        providers[0].destroys == destroys_before,
        "failed deferred creation publishes no framebuffer and never destroys undefined native output");
    providers[0].fail = false;
    check(resolve(owners[2],views[2],cached), "a failed deferred creation can be retried successfully");
    providers[0].concurrent = true;
    const auto creates_before = providers[0].creates, retired_before = providers[0].destroys;
    VkRenderPassBeginInfo concurrent[2]{}; bool resolved[2]{};
    std::thread first([&] { resolved[0] = resolve(owners[2],views[3],concurrent[0]); });
    std::thread second([&] { resolved[1] = resolve(owners[2],views[3],concurrent[1]); });
    first.join(); second.join(); providers[0].concurrent = false;
    check(resolved[0] && resolved[1] && concurrent[0].framebuffer == concurrent[1].framebuffer &&
        providers[0].creates == creates_before + 2 && providers[0].destroys == retired_before + 1,
        "simultaneous lazy creates publish one variant and retire the unused duplicate outside the registry lock");
    manager.remove_device(providers[0].device);
    check(providers[0].live.empty() && !manager.is_imageless(owners[2]) && resolve(owners[1],views[0],cached) && cached.framebuffer == b.framebuffer,
          "device retirement releases its native variants and leaves other devices usable");
    manager.remove_device(providers[1].device);
    check(providers[0].valid && providers[1].valid && providers[1].live.empty() &&
        providers[0].reentries == providers[0].creates + providers[0].destroys &&
        providers[1].reentries == providers[1].creates + providers[1].destroys,
        "owned framebuffer snapshots preserve providers and permit native callbacks to inspect metadata without deadlock");
    vkfix::backend::FramebufferDispatch incomplete{providers[0].device,create<0>,nullptr};
    VkFramebuffer missing{};
    check(manager.create(incomplete,&info,&missing) == VK_ERROR_INITIALIZATION_FAILED && !missing,
          "a missing native destruction route cannot publish a deferred framebuffer");
}
