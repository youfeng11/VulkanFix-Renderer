#include "memory_resources.h"
#include "core/layer_module.h"
#include "core/vertex_store_emulator.h"
#include "core/multiview_attachments.h"
#include "core/singleton_device_group.h"
#include "core/memory_requirements_repair.h"
#include "core/legacy_query_array.h"
#include "core/tbdr_barrier_optimizer.h"
#include "core/vk_pnext.h"
namespace vkfix::runtime {
VkResult MemoryResources::create_buffer(const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto create = entry(context_.native->CreateBuffer,"vkCreateBuffer");
    if (!create) return VK_ERROR_INITIALIZATION_FAILED;
    const auto modified = info ? VertexStoreEmulator::get().buffer_info(context_.device,*info) : VkBufferCreateInfo{};
    const auto result = create(context_.device,info ? &modified : info,allocator,buffer);
    if (result == VK_SUCCESS && buffer) VertexStoreEmulator::get().buffer(context_.device,*buffer,info ? &modified : info);
    return result;
}
void MemoryResources::destroy_buffer(VkBuffer buffer, const VkAllocationCallbacks* allocator) {
    TBDRBarrierOptimizer::get().forget_transfer_buffer(context_.device, buffer);
    VertexStoreEmulator::get().erase_buffer(context_.device,buffer);
    if (!context_.native) return;
    if (const auto destroy = entry(context_.native->DestroyBuffer,"vkDestroyBuffer")) destroy(context_.device,buffer,allocator);
}
VkResult MemoryResources::allocate(const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto allocate = entry(context_.native->AllocateMemory,"vkAllocateMemory");
    if (!allocate) return VK_ERROR_INITIALIZATION_FAILED;
    VkMemoryAllocateInfo lowered{}; vkfix::InputPNextCopy chain;
    if (info && !(context_.shader_routes & vkfix::NativeDeviceGroup)) {
        const auto status = vkfix::lower_singleton_group(*info,lowered,chain);
        if (status != VK_SUCCESS) { if (memory) *memory = VK_NULL_HANDLE; return status; }
        info = &lowered;
    }
    VkMemoryAllocateInfo shared{}; vkfix::InputPNextCopy shared_chain;
    const auto* dedicated = info ? vku::find_pnext<VkMemoryDedicatedAllocateInfo>(info->pNext,
        VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) : nullptr;
    const auto image = dedicated && dedicated->image ? vkfix::MultiviewAttachments::get().acquire_image(context_.device,dedicated->image) : nullptr;
    if (image && image->linear_aliases) {
        const auto status = shared_chain.copy(info->pNext,vkfix::InputChainKind::MemoryAllocate,false,
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO);
        if (status != VK_SUCCESS) { if (memory) *memory = VK_NULL_HANDLE; return status; }
        shared = *info; shared.pNext = shared_chain.head(); info = &shared;
    }
    const auto result = allocate(context_.device,info,allocator,memory);
    if (result == VK_SUCCESS && memory)
        TBDRBarrierOptimizer::get().remember_transfer_memory(context_.device, *memory, info);
    return result;
}
void MemoryResources::free(VkDeviceMemory memory, const VkAllocationCallbacks* allocator) {
    TBDRBarrierOptimizer::get().forget_transfer_memory(context_.device, memory);
    if (!context_.native) return;
    if (const auto release = entry(context_.native->FreeMemory,"vkFreeMemory")) release(context_.device,memory,allocator);
}
VkResult MemoryResources::map(VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void** data) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto map = entry(context_.native->MapMemory,"vkMapMemory");
    return map ? map(context_.device,memory,offset,size,flags,data) : VK_ERROR_INITIALIZATION_FAILED;
}
void MemoryResources::unmap(VkDeviceMemory memory) {
    if (!context_.native) return;
    if (const auto unmap = entry(context_.native->UnmapMemory,"vkUnmapMemory")) unmap(context_.device,memory);
}
VkResult MemoryResources::bind_buffer(VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto bind = entry(context_.native->BindBufferMemory,"vkBindBufferMemory");
    if (!bind) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = bind(context_.device,buffer,memory,offset);
    if (result == VK_SUCCESS) {
        const VkBindBufferMemoryInfo info{VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, nullptr, buffer, memory, offset};
        TBDRBarrierOptimizer::get().remember_transfer_bindings(context_.device, 1, &info);
    }
    return result;
}
VkResult MemoryResources::bind_image(VkImage image, VkDeviceMemory memory, VkDeviceSize offset) {
    const auto info = vkfix::MultiviewAttachments::get().acquire_image(context_.device,image);
    if (info && info->linear_aliases) return info->linear_aliases->bind(memory,offset);
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    const auto bind = entry(context_.native->BindImageMemory,"vkBindImageMemory");
    if (!bind) return VK_ERROR_INITIALIZATION_FAILED;
    const auto result = bind(context_.device,image,memory,offset);
    if (result == VK_SUCCESS) {
        const VkBindImageMemoryInfo binding{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, nullptr, image, memory, offset};
        remember_image_bindings(1, &binding);
    }
    return result;
}
void MemoryResources::remember_image_bindings(uint32_t count, const VkBindImageMemoryInfo* infos) {
    auto& optimizer = TBDRBarrierOptimizer::get();
    const auto query = context_.native->GetImageMemoryRequirements;
    if (!infos || !count || !query || !optimizer.tracks_transfers(context_.device)) return;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& info = infos[i];
        if (info.pNext || !info.memory) continue;
        VkMemoryRequirements requirements{};
        query(context_.device, info.image, &requirements);
        optimizer.remember_transfer_image(context_.device, info, requirements.size);
    }
}
void MemoryResources::buffer_requirements(VkBuffer buffer, VkMemoryRequirements* output) {
    if (!context_.native) return;
    if (const auto query = entry(context_.native->GetBufferMemoryRequirements,"vkGetBufferMemoryRequirements")) query(context_.device,buffer,output);
}
void MemoryResources::image_requirements(VkImage image, VkMemoryRequirements* output) {
    const auto info = vkfix::MultiviewAttachments::get().acquire_image(context_.device,image);
    if (info && info->linear_aliases) { if (output) *output = info->linear_aliases->requirements(); return; }
    if (!context_.native) return;
    if (const auto query = entry(context_.native->GetImageMemoryRequirements,"vkGetImageMemoryRequirements")) query(context_.device,image,output);
}
VkResult MemoryResources::bind_buffers(
    uint32_t bindInfoCount,
    const VkBindBufferMemoryInfo* pBindInfos
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    vkfix::SingletonGroupBatch group_batch;
    if (!(context_.shader_routes & vkfix::NativeDeviceGroup)) {
        const auto status = group_batch.buffers(bindInfoCount,pBindInfos,pBindInfos);
        if (status != VK_SUCCESS) return status;
    }
    VkResult res = VK_SUCCESS;
    if (context_.bind_module && context_.bind_module->is_enabled()) {
        if (context_.bind_module->on_bind_buffer_memory2(device, bindInfoCount, pBindInfos, res)) {
            if (res == VK_SUCCESS)
                TBDRBarrierOptimizer::get().remember_transfer_bindings(device, bindInfoCount, pBindInfos);
            return res;
        }
    }

    const auto real_fn = context_.native->BindBufferMemory2;
    if (real_fn) {
        res = real_fn(device, bindInfoCount, pBindInfos);
        if (res == VK_SUCCESS)
            TBDRBarrierOptimizer::get().remember_transfer_bindings(device, bindInfoCount, pBindInfos);
        return res;
    }

    if (bindInfoCount == 0 || !pBindInfos) return VK_SUCCESS;
    PFN_vkBindBufferMemory real_bind =
        entry(context_.native->BindBufferMemory,"vkBindBufferMemory");
    if (!real_bind) return VK_ERROR_INITIALIZATION_FAILED;

    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const auto* group = vku::find_pnext<VkBindBufferMemoryDeviceGroupInfo>(
            pBindInfos[i].pNext, VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO);
        if (group != nullptr &&
            (group->deviceIndexCount > 1 ||
             (group->deviceIndexCount == 1 && group->pDeviceIndices != nullptr &&
              group->pDeviceIndices[0] != 0))) {
            LOGW("vkBindBufferMemory2: multi-device binding is not supported on this driver");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        VkResult r = real_bind(device, pBindInfos[i].buffer, pBindInfos[i].memory, pBindInfos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    TBDRBarrierOptimizer::get().remember_transfer_bindings(device, bindInfoCount, pBindInfos);
    return VK_SUCCESS;
}

VkResult MemoryResources::bind_images(
    uint32_t bindInfoCount,
    const VkBindImageMemoryInfo* pBindInfos
) {
    const auto device = context_.device;
    if (!context_.native) return VK_ERROR_INITIALIZATION_FAILED;
    vkfix::SingletonGroupBatch group_batch;
    if (!(context_.shader_routes & vkfix::NativeDeviceGroup)) {
        const auto status = group_batch.images(bindInfoCount,pBindInfos,pBindInfos);
        if (status != VK_SUCCESS) return status;
    }
    // A native bind2 batch would bind only the public root, leaving the view
    // aliases unbound. Ordinary entries retain their authorized native route.
    bool aliases = false;
    for (uint32_t i = 0; pBindInfos && i < bindInfoCount; ++i) {
        const auto image = vkfix::MultiviewAttachments::get().acquire_image(device,pBindInfos[i].image);
        aliases |= image && image->linear_aliases;
        if (image && image->linear_aliases && pBindInfos[i].pNext) {
            vkfix::SingletonGroupBatch singleton;
            const auto* normalized = &pBindInfos[i];
            const auto status = singleton.images(1,normalized,normalized);
            if (status != VK_SUCCESS) return status;
            if (normalized->pNext) return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (aliases) for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const auto& binding = pBindInfos[i];
        const auto image = vkfix::MultiviewAttachments::get().acquire_image(device,binding.image);
        const auto status = image && image->linear_aliases ? image->linear_aliases->bind(binding.memory,binding.memoryOffset) :
            bind_images(1,&binding);
        if (status != VK_SUCCESS) return status;
    }
    if (aliases) return VK_SUCCESS;
    VkResult res = VK_SUCCESS;
    if (context_.bind_module && context_.bind_module->is_enabled()) {
        if (context_.bind_module->on_bind_image_memory2(device, bindInfoCount, pBindInfos, res)) {
            if (res == VK_SUCCESS) remember_image_bindings(bindInfoCount, pBindInfos);
            return res;
        }
    }

    const auto real_fn = context_.native->BindImageMemory2;
    if (real_fn) {
        res = real_fn(device, bindInfoCount, pBindInfos);
        if (res == VK_SUCCESS) remember_image_bindings(bindInfoCount, pBindInfos);
        return res;
    }

    if (bindInfoCount == 0 || !pBindInfos) return VK_SUCCESS;
    PFN_vkBindImageMemory real_bind =
        entry(context_.native->BindImageMemory,"vkBindImageMemory");
    if (!real_bind) return VK_ERROR_INITIALIZATION_FAILED;

    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const auto* group = vku::find_pnext<VkBindImageMemoryDeviceGroupInfo>(
            pBindInfos[i].pNext, VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO);
        if (group != nullptr &&
            (group->deviceIndexCount > 1 || group->splitInstanceBindRegionCount > 1 ||
             (group->deviceIndexCount == 1 && group->pDeviceIndices != nullptr &&
              group->pDeviceIndices[0] != 0))) {
            LOGW("vkBindImageMemory2: multi-device binding is not supported on this driver");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        VkResult r = real_bind(device, pBindInfos[i].image, pBindInfos[i].memory, pBindInfos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    remember_image_bindings(bindInfoCount, pBindInfos);
    return VK_SUCCESS;
}

void MemoryResources::buffer_requirements2(
    const VkBufferMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements
) {
    const auto device = context_.device;
    if (!context_.native) return;
    if (context_.requirements_module && context_.requirements_module->is_enabled()) {
        if (context_.requirements_module->on_get_buffer_memory_requirements2(device, pInfo, pMemoryRequirements)) {
            return;
        }
    }

    if (pMemoryRequirements)
        if (auto dedicated = vku::find_pnext_mut<VkMemoryDedicatedRequirements>(pMemoryRequirements->pNext, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS))
            dedicated->prefersDedicatedAllocation = dedicated->requiresDedicatedAllocation = VK_FALSE;
    const auto real_fn = context_.native->GetBufferMemoryRequirements2;
    if (real_fn) {
        real_fn(device, pInfo, pMemoryRequirements);
        if (pInfo && pInfo->pNext == nullptr)
            vkfix::repair_buffer_memory_requirements(device,pInfo->buffer,pMemoryRequirements,entry(context_.native->GetBufferMemoryRequirements,"vkGetBufferMemoryRequirements"));
        return;
    }

    if (pInfo && pMemoryRequirements) {
        PFN_vkGetBufferMemoryRequirements real_gmr =
            entry(context_.native->GetBufferMemoryRequirements,"vkGetBufferMemoryRequirements");
        if (real_gmr) {
            real_gmr(device, pInfo->buffer, &pMemoryRequirements->memoryRequirements);
        }
        // A 1.0 driver has no dedicated-allocation support; never leave the
        // application reading uninitialised pNext memory.
        if (auto* dedicated = vku::find_pnext_mut<VkMemoryDedicatedRequirements>(
                pMemoryRequirements->pNext, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS)) {
            dedicated->prefersDedicatedAllocation = VK_FALSE;
            dedicated->requiresDedicatedAllocation = VK_FALSE;
        }
    }
}

void MemoryResources::image_requirements2(
    const VkImageMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements
) {
    const auto device = context_.device;
    if (!context_.native) return;
    if (pInfo && pMemoryRequirements) {
        const auto image = vkfix::MultiviewAttachments::get().acquire_image(device,pInfo->image);
        if (image && image->linear_aliases) {
            pMemoryRequirements->memoryRequirements = image->linear_aliases->requirements();
            if (auto* dedicated = vku::find_pnext_mut<VkMemoryDedicatedRequirements>(pMemoryRequirements->pNext,
                    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS))
                dedicated->prefersDedicatedAllocation = dedicated->requiresDedicatedAllocation = VK_FALSE;
            return;
        }
    }
    if (context_.requirements_module && context_.requirements_module->is_enabled()) {
        if (context_.requirements_module->on_get_image_memory_requirements2(device, pInfo, pMemoryRequirements)) {
            return;
        }
    }

    if (pMemoryRequirements)
        if (auto dedicated = vku::find_pnext_mut<VkMemoryDedicatedRequirements>(pMemoryRequirements->pNext, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS))
            dedicated->prefersDedicatedAllocation = dedicated->requiresDedicatedAllocation = VK_FALSE;
    const auto real_fn = context_.native->GetImageMemoryRequirements2;
    if (real_fn) {
        real_fn(device, pInfo, pMemoryRequirements);
        if (pInfo && pInfo->pNext == nullptr)
            vkfix::repair_image_memory_requirements(device,pInfo->image,pMemoryRequirements,entry(context_.native->GetImageMemoryRequirements,"vkGetImageMemoryRequirements"));
        return;
    }

    if (pInfo && pMemoryRequirements) {
        PFN_vkGetImageMemoryRequirements real_gmr =
            entry(context_.native->GetImageMemoryRequirements,"vkGetImageMemoryRequirements");
        if (real_gmr) {
            real_gmr(device, pInfo->image, &pMemoryRequirements->memoryRequirements);
        }
        if (auto* dedicated = vku::find_pnext_mut<VkMemoryDedicatedRequirements>(
                pMemoryRequirements->pNext, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS)) {
            dedicated->prefersDedicatedAllocation = VK_FALSE;
            dedicated->requiresDedicatedAllocation = VK_FALSE;
        }
    }
}

void MemoryResources::sparse_image_requirements2(
    const VkImageSparseMemoryRequirementsInfo2* pInfo,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements2* pSparseMemoryRequirements
) {
    const auto device = context_.device;
    if (!context_.native) return;
    if (context_.requirements_module && context_.requirements_module->is_enabled()) {
        if (context_.requirements_module->on_get_image_sparse_memory_requirements2(
                device, pInfo, pSparseMemoryRequirementCount, pSparseMemoryRequirements)) {
            return;
        }
    }

    const auto real_fn = context_.native->GetImageSparseMemoryRequirements2;
    if (real_fn) {
        real_fn(device, pInfo, pSparseMemoryRequirementCount, pSparseMemoryRequirements);
        return;
    }

    if (!pInfo || !pSparseMemoryRequirementCount) return;
    auto legacy = entry(context_.native->GetImageSparseMemoryRequirements,"vkGetImageSparseMemoryRequirements");
    if (!legacy) {
        *pSparseMemoryRequirementCount = 0;
        return;
    }
    vkfix::query_legacy_array<VkSparseImageMemoryRequirements>(
        pSparseMemoryRequirementCount, pSparseMemoryRequirements,
        [&](uint32_t* count, VkSparseImageMemoryRequirements* values) {
            legacy(device, pInfo->image, count, values);
        },
        [](VkSparseImageMemoryRequirements2& output,
           const VkSparseImageMemoryRequirements& payload) {
            output.memoryRequirements = payload;
        });
}

VkResult MemoryResources::create_view(const VkBufferViewCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkBufferView* pView) {
    const auto device = context_.device;
    auto fn = entry(context_.native->CreateBufferView,"vkCreateBufferView");
    return fn ? fn(device, pCreateInfo, pAllocator, pView) : VK_ERROR_INITIALIZATION_FAILED;
}

void MemoryResources::destroy_view(VkBufferView bufferView, const VkAllocationCallbacks* pAllocator) {
    const auto device = context_.device;
    auto fn = entry(context_.native->DestroyBufferView,"vkDestroyBufferView");
    if (fn) fn(device, bufferView, pAllocator);
}

VkResult MemoryResources::flush(uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges) {
    const auto device = context_.device;
    auto fn = entry(context_.native->FlushMappedMemoryRanges,"vkFlushMappedMemoryRanges");
    return fn ? fn(device, memoryRangeCount, pMemoryRanges) : VK_ERROR_INITIALIZATION_FAILED;
}

VkResult MemoryResources::invalidate(uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges) {
    const auto device = context_.device;
    auto fn = entry(context_.native->InvalidateMappedMemoryRanges,"vkInvalidateMappedMemoryRanges");
    return fn ? fn(device, memoryRangeCount, pMemoryRanges) : VK_ERROR_INITIALIZATION_FAILED;
}

void MemoryResources::commitment(VkDeviceMemory memory, VkDeviceSize* pCommittedMemoryInBytes) {
    const auto device = context_.device;
    auto fn = entry(context_.native->GetDeviceMemoryCommitment,"vkGetDeviceMemoryCommitment");
    if (fn) fn(device, memory, pCommittedMemoryInBytes);
}

void MemoryResources::subresource_layout(VkImage image, const VkImageSubresource* pSubresource, VkSubresourceLayout* pLayout) {
    const auto device = context_.device;
    auto fn = entry(context_.native->GetImageSubresourceLayout,"vkGetImageSubresourceLayout");
    if (fn) fn(device, image, pSubresource, pLayout);
}

void MemoryResources::sparse_image_requirements(VkImage image, uint32_t* pSparseMemoryRequirementCount, VkSparseImageMemoryRequirements* pSparseMemoryRequirements) {
    const auto device = context_.device;
    auto fn = entry(context_.native->GetImageSparseMemoryRequirements,"vkGetImageSparseMemoryRequirements");
    if (fn) fn(device, image, pSparseMemoryRequirementCount, pSparseMemoryRequirements);
}
}
