#include "runtime/transfer_commands.h"
#include "backend/legacy_synchronization.h"
#include "runtime/synchronization_commands.h"
#include "state/execution_state.h"
#include "core/layer_module.h"
#include "core/layout_compat.h"
#include "core/tbdr_barrier_optimizer.h"
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct Provider {
    VkDevice device{};
    VkCommandBuffer command{};
    vkfix::backend::DeviceDispatchTable* native = nullptr;
    vkfix::policy::ImageCommandPolicy policy;
    bool valid = true;
    unsigned backends = 0, policies = 0, physicals = 0, copies = 0, fills = 0, updates = 0, images = 0, barriers = 0, barriers2 = 0, timestamps = 0;
    VkPipelineStageFlags source = 0, target = 0, event_stage = 0;
    VkPipelineStageFlags2 event_stage2 = 0;
    VkDependencyFlags flags = 0;
    VkImageLayout old_layout{}, new_layout{};
    std::vector<std::string> names;
};
std::array<Provider,2> providers;
template<unsigned N> Provider& provider(VkCommandBuffer command) { auto& p = providers[N]; p.valid &= command == p.command; return p; }
VkDevice device(void* owner, VkCommandBuffer command) { auto& p = *static_cast<Provider*>(owner); p.valid &= command == p.command; return p.device; }
const vkfix::backend::DeviceDispatchTable* device_backend(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.backends; return p.native; }
vkfix::runtime::CommandBackend backend(void* owner, VkCommandBuffer command) { const auto d = device(owner,command); return {d,device_backend(owner,d)}; }
vkfix::policy::ImageCommandPolicy policy(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.policies; return p.policy; }
VkPhysicalDevice physical(void* owner, VkDevice device) { auto& p = *static_cast<Provider*>(owner); p.valid &= device == p.device; ++p.physicals; return VK_NULL_HANDLE; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL copy_buffer(VkCommandBuffer command, VkBuffer, VkBuffer, uint32_t count, const VkBufferCopy* regions) {
    auto& p = provider<N>(command); ++p.copies; p.valid &= count == 1 && regions[0].srcOffset == 16 && regions[0].dstOffset == 32 && regions[0].size == 64;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL fill(VkCommandBuffer command, VkBuffer, VkDeviceSize offset, VkDeviceSize size, uint32_t value) {
    auto& p = provider<N>(command); ++p.fills; p.valid &= offset == 32 && size == 64 && value == 0xabcd1234;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL update(VkCommandBuffer command, VkBuffer, VkDeviceSize offset, VkDeviceSize size, const void* data) {
    auto& p = provider<N>(command); ++p.updates; p.valid &= offset == 32 && size == 4 && *static_cast<const uint32_t*>(data) == 0xabcd1234;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL copy_image(VkCommandBuffer command, VkImage, VkImageLayout source, VkImage, VkImageLayout target, uint32_t count, const VkImageCopy* regions) {
    auto& p = provider<N>(command); ++p.images;
    p.valid &= source == VK_IMAGE_LAYOUT_GENERAL && target == VK_IMAGE_LAYOUT_GENERAL && count == 1 && regions[0].extent.width == 8 && regions[0].extent.depth == 1;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL buffer_to_image(VkCommandBuffer command, VkBuffer, VkImage, VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions) {
    auto& p = provider<N>(command); ++p.images; p.valid &= layout == VK_IMAGE_LAYOUT_GENERAL && count == 1 && regions[0].bufferOffset == 32;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL image_to_buffer(VkCommandBuffer command, VkImage, VkImageLayout layout, VkBuffer, uint32_t count, const VkBufferImageCopy* regions) {
    buffer_to_image<N>(command,VK_NULL_HANDLE,VK_NULL_HANDLE,layout,count,regions);
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL barrier(VkCommandBuffer command, VkPipelineStageFlags source, VkPipelineStageFlags target, VkDependencyFlags flags, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t count, const VkImageMemoryBarrier* images) {
    auto& p = provider<N>(command); ++p.barriers; p.source = source; p.target = target; p.flags = flags;
    if (count) { p.old_layout = images[0].oldLayout; p.new_layout = images[0].newLayout; }
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL barrier2(VkCommandBuffer command, const VkDependencyInfo*) { ++provider<N>(command).barriers2; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL set_event(VkCommandBuffer command, VkEvent, VkPipelineStageFlags stage) { provider<N>(command).event_stage = stage; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL reset_event2(VkCommandBuffer command, VkEvent, VkPipelineStageFlags2 stage) { provider<N>(command).event_stage2 = stage; }
template<unsigned N> VKAPI_ATTR void VKAPI_CALL wait_events(VkCommandBuffer command, uint32_t count, const VkEvent*, VkPipelineStageFlags source, VkPipelineStageFlags target, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {
    auto& p = provider<N>(command); p.valid &= count == 1; p.source = source; p.target = target;
}
template<unsigned N> VKAPI_ATTR void VKAPI_CALL timestamp(VkCommandBuffer command, VkPipelineStageFlagBits stage, VkQueryPool, uint32_t query) {
    auto& p = provider<N>(command); ++p.timestamps; p.valid &= stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && query == 3;
}
void* resolve(void* owner, VkDevice target, const char* name) {
    auto& p = *static_cast<Provider*>(owner); p.valid &= target == p.device; p.names.emplace_back(name);
    const bool first = target == providers[0].device;
    if (!std::strcmp(name,"vkCmdSetEvent") || !std::strcmp(name,"vkCmdResetEvent")) return first ? (void*)set_event<0> : (void*)set_event<1>;
    if (!std::strcmp(name,"vkCmdWaitEvents")) return first ? (void*)wait_events<0> : (void*)wait_events<1>;
    if (!std::strcmp(name,"vkCmdResetEvent2KHR")) return nullptr;
    if (!std::strcmp(name,"vkCmdResetEvent2")) return first ? (void*)reset_event2<0> : (void*)reset_event2<1>;
    p.valid = false; return nullptr;
}
template<unsigned N> vkfix::backend::DeviceDispatchTable table() {
    vkfix::backend::DeviceDispatchTable t;
    t.CmdCopyBuffer = copy_buffer<N>; t.CmdFillBuffer = fill<N>; t.CmdUpdateBuffer = update<N>;
    t.CmdCopyImage = copy_image<N>; t.CmdCopyBufferToImage = buffer_to_image<N>; t.CmdCopyImageToBuffer = image_to_buffer<N>;
    t.CmdPipelineBarrier = barrier<N>; t.CmdPipelineBarrier2 = barrier2<N>; t.CmdWriteTimestamp = timestamp<N>;
    return t;
}
struct Observer : IVulkanLayerModule {
    bool handled = false;
    unsigned calls = 0;
    const VkDependencyInfo* observed = nullptr;
    VkDevice device{};
    vkfix::policy::ImageCommandPolicy policy{};
    std::vector<VkImageLayout> new_layouts;
    const char* get_name() const override { return "image command observer"; }
    bool on_cmd_pipeline_barrier2(VkCommandBuffer, const VkDependencyInfo* info, VkDevice owner,
                                  const vkfix::policy::ImageCommandPolicy& attachments) override {
        ++calls; observed = info;
        device = owner;
        policy = attachments;
        new_layouts.clear();
        for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i)
            new_layouts.push_back(info->pImageMemoryBarriers[i].newLayout);
        return handled;
    }
};
}
void run_image_command_runtime_regressions(void (*check)(bool,const char*)) {
    using namespace vkfix::runtime;
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    memory.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    memory.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    VkMemoryBarrier legacy_memory{};
    VkPipelineStageFlags source = 0, destination = 0;
    vkfix::backend::lower_dependency(dependency, &legacy_memory, nullptr, nullptr, source, destination);
    VkImageMemoryBarrier2 image_barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    image_barrier.srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
    image_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    image_barrier.oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    image_barrier.newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
    image_barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    dependency.memoryBarrierCount = 0;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &image_barrier;
    VkImageMemoryBarrier legacy_image{};
    vkfix::backend::lower_dependency(dependency, nullptr, nullptr, &legacy_image, source, destination);
    check(source == (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT) &&
          destination == (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) &&
          legacy_memory.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT &&
          legacy_memory.dstAccessMask == VK_ACCESS_SHADER_READ_BIT &&
          legacy_image.oldLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
          legacy_image.newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
          "legacy synchronization accumulates stages across dependencies and translates access masks and depth layouts");
    check(vkfix::backend::legacy_stage_mask(VK_PIPELINE_STAGE_2_COPY_BIT |
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) ==
              (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) &&
          vkfix::backend::legacy_stage_mask(VK_PIPELINE_STAGE_2_COPY_BIT |
              VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR) ==
              (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
          "copy stage lowering retains concurrent scopes and widens only for unmapped stages");
    providers = {};
    std::array<vkfix::backend::DeviceDispatchTable,2> native{table<0>(),table<1>()};
    vkfix::state::ExecutionState execution;
    auto& optimizer = TBDRBarrierOptimizer::get(); const bool enabled = optimizer.is_enabled(); optimizer.set_enabled(false);
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = providers[i]; p.device = reinterpret_cast<VkDevice>(uintptr_t(0xf201 + i)); p.command = reinterpret_cast<VkCommandBuffer>(uintptr_t(0xf211 + i)); p.native = &native[i];
        const auto routes = vkfix::NativeMaintenance1 | (i ? vkfix::NativeDeviceGroup | vkfix::NativeInputAttachmentAspects : 0u);
        p.policy = vkfix::policy::image_command_policy(0x10000, routes, false);
        ImageCommandContext context; context.owner = &p; context.backend_for_command = backend; context.device_for_command = device; context.backend_for_device = device_backend;
        context.resolve_proc = resolve; context.policy_for_device = policy; context.physical_for_device = physical; context.execution = &execution;
        TransferCommands transfer(context); SynchronizationCommandsContext sync_context; static_cast<ImageCommandContext&>(sync_context) = context;
        Observer observer; sync_context.synchronization_module = &observer; SynchronizationCommands sync(sync_context);
        const auto buffer = (VkBuffer)uint64_t(0xf222); const auto image = (VkImage)uint64_t(0xf233); const auto other = (VkImage)uint64_t(0xf244);
        VkBufferCopy region{16,32,64}; uint32_t value = 0xabcd1234;
        transfer.copy_buffer(p.command,buffer,buffer,1,&region); transfer.fill_buffer(p.command,buffer,32,64,value); transfer.update_buffer(p.command,buffer,32,4,&value);
        check(p.copies == 1 && p.fills == 1 && p.updates == 1 && p.backends == 3 && !p.policies && !p.physicals && p.names.empty(),
            "image command runtime keeps buffer-only transfers on cached native routes without image policy queries");
        VkImageCopy copy{}; copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,0,0,1}; copy.extent = {8,8,1};
        const auto original_copy = copy;
        transfer.copy_image(p.command,image,VK_IMAGE_LAYOUT_GENERAL,other,VK_IMAGE_LAYOUT_GENERAL,1,&copy);
        VkBufferImageCopy buffer_region{}; buffer_region.bufferOffset = 32; buffer_region.imageSubresource = copy.srcSubresource; buffer_region.imageExtent = copy.extent;
        transfer.buffer_to_image(p.command,buffer,image,VK_IMAGE_LAYOUT_GENERAL,1,&buffer_region);
        transfer.image_to_buffer(p.command,image,VK_IMAGE_LAYOUT_GENERAL,buffer,1,&buffer_region);
        check(p.images == 3 && p.policies == 1 && !p.physicals && !std::memcmp(&copy,&original_copy,sizeof copy) && buffer_region.bufferOffset == 32,
            "GENERAL buffer-image transfers preserve caller regions and bypass layout policy queries in both directions");

        if (!i) p.policy.native_routes = 0;
        VkImageMemoryBarrier image_barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; image_barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL; image_barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        image_barrier.srcQueueFamilyIndex = image_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; image_barrier.image = image; image_barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
        const auto original_barrier = image_barrier;
        const VkPipelineStageFlags source = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_HOST_BIT, target = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_HOST_BIT;
        sync.barrier(p.command,source,target,VK_DEPENDENCY_DEVICE_GROUP_BIT,0,nullptr,0,nullptr,1,&image_barrier,nullptr);
        check(p.source == (i ? source : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT) && p.target == (i ? target : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT) &&
            p.flags == (i ? VK_DEPENDENCY_DEVICE_GROUP_BIT : 0u) && p.old_layout == (i ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) &&
            p.new_layout == (i ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) && !std::memcmp(&image_barrier,&original_barrier,sizeof image_barrier),
            "image command runtime preserves native scopes while lowering legacy image layouts and retaining HOST access scope");
        const auto event = (VkEvent)uint64_t(0xf255);
        sync.set_event(p.command,event,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        check(p.event_stage == (i ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
            "image command runtime strengthens GPU-set events only for volume attachment replay");
        sync.wait_events(p.command,1,&event,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,nullptr,0,nullptr,0,nullptr);
        check(p.source == VK_PIPELINE_STAGE_HOST_BIT && p.target == (i ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
            "image command runtime preserves HOST-only event sources instead of adding an unsupported GPU source scope");
        sync.wait_events(p.command,1,&event,source,target,0,nullptr,0,nullptr,0,nullptr);
        check(p.source == (i ? source : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT) && p.target == (i ? target : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT),
            "image command runtime retains mixed HOST bits when strengthening legacy event waits");
        p.names.clear(); const VkPipelineStageFlags2 event_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | (1ull << 36);
        sync.reset_event2(p.command,event,event_stage);
        check(p.event_stage2 == event_stage && p.names == std::vector<std::string>{"vkCmdResetEvent2KHR","vkCmdResetEvent2"},
            "image command runtime preserves the KHR-to-core event2 resolver order and full 64-bit stage mask");
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; observer.handled = !i; const auto backends = p.backends;
        const auto policies = p.policies;
        sync.barrier2(p.command,&dependency);
        check(observer.calls == 1 && observer.observed == &dependency && p.barriers2 == i && p.backends == backends + i &&
              p.policies == policies + 1 && observer.device == p.device &&
              observer.policy.native_routes == p.policy.native_routes &&
              observer.policy.legacy_layouts == p.policy.legacy_layouts &&
              observer.policy.replay_attachments == p.policy.replay_attachments,
            "image command runtime shares one device policy lookup with barrier2 emulation and preserves the native fallback");
        if (!p.policy.legacy_layouts) {
            LayoutCompat::get().set_device_emulated(p.device,true);
            VkImageMemoryBarrier2 common{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            common.oldLayout = common.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            std::array<VkImageMemoryBarrier2,3> images{common,common,common};
            dependency.imageMemoryBarrierCount = uint32_t(images.size());
            dependency.pImageMemoryBarriers = images.data();
            sync.barrier2(p.command,&dependency);
            check(observer.observed == &dependency,
                "already compatible image barriers retain the caller's dependency info");
            images[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
            images[2].newLayout = VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;
            sync.barrier2(p.command,&dependency);
            check(observer.new_layouts == std::vector<VkImageLayout>{VK_IMAGE_LAYOUT_GENERAL,
                      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL} &&
                  images[1].newLayout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL &&
                  images[2].newLayout == VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
                "mixed barrier batches preserve the prefix and translate each changed layout without editing the input");
            LayoutCompat::get().remove_device(p.device);
        }
        sync.timestamp2(p.command,event_stage,(VkQueryPool)uint64_t(0xf266),3);
        check(p.timestamps == 1,"image command runtime retains the legacy timestamp stage fallback when native timestamp2 is absent");

        optimizer.set_enabled(true); optimizer.on_cmd_begin(p.command);
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        auto repeat = [&] { sync.barrier(p.command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,1,&memory,0,nullptr,0,nullptr,nullptr); };
        const auto before = p.barriers; repeat(); const auto after_backend = p.backends; repeat();
        const bool duplicate_dropped = p.barriers == before + 1 && p.backends == after_backend;
        transfer.fill_buffer(p.command,buffer,32,64,value); repeat();
        check(duplicate_dropped && p.barriers == before + 2 && memory.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT,
            "image command runtime drops only exact adjacent barriers and reopens execution dependency after a transfer action");
        optimizer.on_cmd_free(p.command); optimizer.set_enabled(false);
    }
    optimizer.set_enabled(enabled);
    check(providers[0].valid && providers[1].valid,
        "image command runtime keeps command ownership, raw backend calls and layout policy isolated across devices");
}
