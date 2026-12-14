#include "command_resources.h"
#include "state/execution_state.h"
#include "core/layer_module.h"
#include "core/vertex_store_emulator.h"
#include "core/input_pnext_copy.h"
#include "core/singleton_device_group.h"
#include "core/image_type_copy.h"
#include "core/tbdr_barrier_optimizer.h"
#include "core/discard_state_repair.h"
#include "core/vk_pnext.h"
#include <new>

namespace vkfix::runtime {
VkResult CommandResources::allocate(
    const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkCommandBuffer* pCommandBuffers
) {
    const auto device = context_.device;
    const auto& dt = *context_.native;
    PFN_vkAllocateCommandBuffers real_fn = dt.AllocateCommandBuffers;
    if (!real_fn) {
        real_fn = (PFN_vkAllocateCommandBuffers) context_.proc<PFN_vkAllocateCommandBuffers>(device, "vkAllocateCommandBuffers");
    }
    if (!real_fn) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = real_fn(device, pAllocateInfo, pCommandBuffers);
    if (res == VK_SUCCESS) VertexStoreEmulator::get().allocate_commands(device, pAllocateInfo, pCommandBuffers);

    if (res == VK_SUCCESS && pAllocateInfo && pCommandBuffers) {
        context_.execution->remember_commands(device,pAllocateInfo->commandPool,pAllocateInfo->commandBufferCount,pCommandBuffers);
        for (auto& module : *context_.observers)
            if (module->is_enabled())
                module->on_post_allocate_command_buffers(device, pAllocateInfo, res, pCommandBuffers);
    }

    return res;
}

void CommandResources::free(
    VkCommandPool commandPool,
    uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers
) {
    const auto device = context_.device;
    VertexStoreEmulator::get().free_commands(device, commandBufferCount, pCommandBuffers);

    context_.execution->forget_commands(device,commandBufferCount,pCommandBuffers);
    retired_buffers(commandBufferCount, pCommandBuffers);

    const auto& dt = *context_.native;
    if (dt.FreeCommandBuffers) {
        dt.FreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
    } else {
        PFN_vkFreeCommandBuffers real_fn =
            (PFN_vkFreeCommandBuffers) context_.proc<PFN_vkFreeCommandBuffers>(device, "vkFreeCommandBuffers");
        if (real_fn) {
            real_fn(device, commandPool, commandBufferCount, pCommandBuffers);
        }
    }
}

void CommandResources::retired_buffers(uint32_t count,
                                                const VkCommandBuffer* commands) {
    const auto device = context_.device;
    if (!commands || count == 0) return;
    for (uint32_t i = 0; i < count; ++i) vkfix::MultiviewCommands::get().forget(commands[i]);
    for (uint32_t i = 0; i < count; ++i) vkfix::ImageTypeCopy::get().forget(commands[i]);
    for (uint32_t i = 0; i < count; ++i) TBDRBarrierOptimizer::get().on_cmd_free(commands[i]);
    for (uint32_t i = 0; i < count; ++i) vkfix::DiscardStateRepair::get().forget_command(commands[i]);
    for (auto& module : *context_.observers)
        if (module->is_enabled()) module->on_free_command_buffers(device, count, commands);
}

VkResult CommandResources::begin(
    VkCommandBuffer commandBuffer,
    const VkCommandBufferBeginInfo* pBeginInfo
) {
    VertexStoreEmulator::get().clear_commands(commandBuffer);
    vkfix::DiscardStateRepair::get().forget_command(commandBuffer);

    TBDRBarrierOptimizer::get().on_cmd_begin(commandBuffer, context_.device);

    const auto device = context_.device;
    const auto& dt = *context_.native;
    if (!dt.BeginCommandBuffer) return VK_ERROR_INITIALIZATION_FAILED;

    if (!pBeginInfo) {
        return dt.BeginCommandBuffer(commandBuffer, pBeginInfo);
    }

    VkCommandBufferBeginInfo modBeginInfo = *pBeginInfo;
    VkCommandBufferInheritanceInfo modInheritanceInfo{};
    bool has_mod_inheritance = false;
    VkCommandBufferBeginInfo ownedBeginInfo = *pBeginInfo;
    VkCommandBufferInheritanceInfo ownedInheritance{};
    vkfix::InputPNextCopy inheritanceChain;
    const auto* input = pBeginInfo;
    auto& vertex_store = VertexStoreEmulator::get();
    const bool vertex_stores = vertex_store.enabled(device);
    const bool vertex_store_secondary = vertex_stores && vertex_store.secondary_command_buffer(commandBuffer);
    const auto* inheritance = vertex_store_secondary &&
        (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) ?
        pBeginInfo->pInheritanceInfo : nullptr;
    const VkCommandBufferInheritanceRenderingInfo* dynamic = nullptr;
    for (auto node = inheritance ? static_cast<const VkBaseInStructure*>(inheritance->pNext) : nullptr;
        node; node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO) {
            dynamic = reinterpret_cast<const VkCommandBufferInheritanceRenderingInfo*>(node);
        } else if (node->sType != VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT) {
            dynamic = nullptr;
            break;
        }
    }
    const bool dynamic_scope = dynamic && !inheritance->renderPass &&
        !(dynamic->flags & ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    const bool dynamic_secondary = dynamic_scope && !dynamic->viewMask;
    if ((context_.replay_attachments || dynamic_scope) && pBeginInfo->pInheritanceInfo &&
        vku::has_pnext(pBeginInfo->pInheritanceInfo->pNext, VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO)) {
        const auto result = inheritanceChain.copy(pBeginInfo->pInheritanceInfo->pNext,
            vkfix::InputChainKind::CommandInheritance);
        if (result != VK_SUCCESS) { vkfix::MultiviewCommands::get().forget(commandBuffer); return result; }
        ownedInheritance = *pBeginInfo->pInheritanceInfo;
        ownedInheritance.pNext = inheritanceChain.head();
        ownedBeginInfo.pInheritanceInfo = &ownedInheritance;
        input = &ownedBeginInfo;
    }

    for (auto& module : *context_.observers)
        if (module->is_enabled()) module->on_begin_command_buffer(commandBuffer, pBeginInfo);
    if (context_.rendering_module && context_.rendering_module->is_enabled()) {
        context_.rendering_module->on_pre_begin_command_buffer(commandBuffer, input, modBeginInfo, modInheritanceInfo, has_mod_inheritance);
    }

    const auto* begin = has_mod_inheritance ? &modBeginInfo : input;
    VkCommandPool pool{};
    const bool emulate_copy = !(context_.shader_routes & vkfix::NativeMaintenance1);
    const bool track_replay = context_.replay_attachments || vertex_stores;
    if (track_replay || emulate_copy) {
        const auto owner = context_.execution->command(commandBuffer);
        if (owner) pool = owner->pool;
    }
    if (track_replay) {
        auto callbacks = context_.replay;
        callbacks.vertex_store_replay = vertex_stores;
        callbacks.vertex_store_secondary = vertex_store_secondary;
        if (vertex_stores)
            callbacks.conditional_active = [](VkCommandBuffer command) {
                return VertexStoreEmulator::get().conditional_active(command);
            };
        const auto status = vkfix::MultiviewCommands::get().begin(device, commandBuffer, pool, *begin,
            (context_.shader_routes & vkfix::NativeInputAttachmentAspects) != 0,
            callbacks, dynamic_secondary);
        if (status != VK_SUCCESS) return status;
    }
    VkCommandBufferBeginInfo replay_begin{};
    VkCommandBufferInheritanceInfo replay_inheritance{};
    if (track_replay && (begin->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) && begin->pInheritanceInfo) {
        const auto pass = MultiviewRenderPasses::get().acquire(device, begin->pInheritanceInfo->renderPass);
        if (context_.replay_attachments || (pass && pass->emulated())) {
            replay_begin = *begin; replay_inheritance = *begin->pInheritanceInfo;
            replay_inheritance.framebuffer = VK_NULL_HANDLE;
            replay_begin.pInheritanceInfo = &replay_inheritance; begin = &replay_begin;
        }
    }
    VkCommandBufferBeginInfo native_begin{}; vkfix::InputPNextCopy group_chain;
    if (!(context_.shader_routes & vkfix::NativeDeviceGroup)) {
        const auto status = vkfix::lower_singleton_group(*begin,native_begin,group_chain);
        if (status != VK_SUCCESS) { vkfix::MultiviewCommands::get().forget(commandBuffer); return status; }
        begin = &native_begin;
    }
    if (emulate_copy) {
        const auto status = vkfix::ImageTypeCopy::get().begin(device,commandBuffer,pool);
        if (status != VK_SUCCESS) { vkfix::MultiviewCommands::get().forget(commandBuffer); return status; }
    }
    const auto result = dt.BeginCommandBuffer(commandBuffer, begin);
    if (result != VK_SUCCESS) {
        vkfix::MultiviewCommands::get().forget(commandBuffer);
        vkfix::ImageTypeCopy::get().forget(commandBuffer);
    }
    return result;
}

VkResult CommandResources::reset(
    VkCommandBuffer commandBuffer,
    VkCommandBufferResetFlags flags
) {
    VertexStoreEmulator::get().clear_commands(commandBuffer);
    vkfix::DiscardStateRepair::get().forget_command(commandBuffer);

    TBDRBarrierOptimizer::get().on_cmd_reset(commandBuffer);

    for (auto& module : *context_.observers)
        if (module->is_enabled()) module->on_reset_command_buffer(commandBuffer, flags);

    const auto device = context_.device;
    const auto& dt = *context_.native;
    if (dt.ResetCommandBuffer) {
        const auto result = dt.ResetCommandBuffer(commandBuffer, flags);
        if (result == VK_SUCCESS) {
            vkfix::MultiviewCommands::get().reset(commandBuffer, flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT);
            vkfix::ImageTypeCopy::get().forget(commandBuffer);
        }
        return result;
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VkResult CommandResources::recording_error(VkCommandBuffer cmd) {
    const auto copy = vkfix::ImageTypeCopy::get().error(cmd);
    if (copy != VK_SUCCESS) return copy;
    const auto multiview = vkfix::MultiviewCommands::get().error(cmd);
    if (multiview != VK_SUCCESS) return multiview;
    if (context_.dispatch_module && context_.dispatch_module->is_enabled()) {
        const auto result = context_.dispatch_module->command_recording_error(cmd);
        if (result != VK_SUCCESS) return result;
    }
    return context_.push_module && context_.push_module->is_enabled() ?
        context_.push_module->command_recording_error(cmd) : VK_SUCCESS;
}

void CommandResources::remember_pool(VkCommandPool pool, uint32_t family) {
    const auto device = context_.device;
    try {
        context_.execution->remember_pool(device,pool,family);
    } catch (const std::bad_alloc &) {
        // Unknown pool families leave copy commands on the native path.
    }
}

void CommandResources::retire_pool(VkCommandPool pool, bool destroyed, bool release_resources) {
    const auto device = context_.device;
    vkfix::ImageTypeCopy::get().forget_pool(device,pool);
    vkfix::MultiviewCommands::get().forget_pool(device, pool, !destroyed && !release_resources);
    const auto commands = context_.execution->reset_pool(device,pool,destroyed);
    // Never hold the ownership lock while entering module/native resource
    // cleanup. The caller externally synchronizes access to this pool.
    if (destroyed) {
        retired_buffers(uint32_t(commands.size()), commands.data());
    } else {
        for (auto cmd : commands) {
            vkfix::DiscardStateRepair::get().forget_command(cmd);
            TBDRBarrierOptimizer::get().on_cmd_reset(cmd);
            for (auto& module : *context_.observers)
                if (module->is_enabled()) module->on_reset_command_buffer(cmd, 0);
        }
    }
}

void CommandResources::trim_pool(
    VkCommandPool commandPool,
    VkCommandPoolTrimFlags flags
) {
    const auto device = context_.device;
    if (context_.maintenance_module && context_.maintenance_module->is_enabled()) {
        if (context_.maintenance_module->on_trim_command_pool(device, commandPool, flags)) return;
    }

    const auto real_fn = context_.native->TrimCommandPool;
    if (real_fn) {
        real_fn(device, commandPool, flags);
    }
}

VkResult CommandResources::create_pool(const VkCommandPoolCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkCommandPool* pool) {
    auto native = context_.native->CreateCommandPool;
    if (!native) native = context_.proc<PFN_vkCreateCommandPool>(context_.device,"vkCreateCommandPool");
    if (!native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = native(context_.device,info,allocator,pool);
    if (result == VK_SUCCESS && pool && info) {
        remember_pool(*pool,info->queueFamilyIndex);
        VertexStoreEmulator::get().pool(context_.device,*pool,info->queueFamilyIndex);
    }
    return result;
}
void CommandResources::destroy_pool(VkCommandPool pool, const VkAllocationCallbacks* allocator) {
    retire_pool(pool,true);
    VertexStoreEmulator::get().destroy_pool(context_.device,pool);
    auto native = context_.native->DestroyCommandPool;
    if (!native) native = context_.proc<PFN_vkDestroyCommandPool>(context_.device,"vkDestroyCommandPool");
    if (native) native(context_.device,pool,allocator);
}
VkResult CommandResources::reset_pool(VkCommandPool pool, VkCommandPoolResetFlags flags) {
    auto native = context_.native->ResetCommandPool;
    if (!native) native = context_.proc<PFN_vkResetCommandPool>(context_.device,"vkResetCommandPool");
    if (!native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = native(context_.device,pool,flags);
    if (result == VK_SUCCESS) {
        VertexStoreEmulator::get().clear_pool(context_.device,pool);
        retire_pool(pool, false, flags & VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);
    }
    return result;
}
VkResult CommandResources::end(VkCommandBuffer command) {
    TBDRBarrierOptimizer::get().on_cmd_action(command);
    auto native = context_.native->EndCommandBuffer;
    if (!native) native = context_.proc<PFN_vkEndCommandBuffer>(context_.device,"vkEndCommandBuffer");
    if (!native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = native(command);
    if (result != VK_SUCCESS) return result;
    const auto recorded = recording_error(command);
    return recorded != VK_SUCCESS ? recorded : VertexStoreEmulator::get().recording_error(command);
}
}
