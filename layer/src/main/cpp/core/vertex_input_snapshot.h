#pragma once
#include "shader/vertex_store_lowering.h"
#include <algorithm>
#include <array>
#include <cstdint>

namespace vkfix {
// One snapshot per draw: different draws must observe intervening GPU writes.
class VertexInputSnapshot {
public:
    struct Copy {
        VkBuffer source;
        VkDeviceSize offset, size, destination;
    };
    explicit VertexInputSnapshot(VkDeviceSize max_range)
        : limit(std::min<VkDeviceSize>(max_range, UINT32_MAX)) {}

    bool append(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize bytes, uint32_t& address) {
        if (!buffer || !bytes || bytes > UINT64_MAX - offset || size > limit) return false;
        for (uint32_t i = 0; i < copy_count; ++i) {
            const auto& copy = copies[i];
            if (copy.source == buffer && offset >= copy.offset && offset - copy.offset <= copy.size &&
                bytes <= copy.size - (offset - copy.offset)) {
                address = uint32_t(copy.destination + (offset - copy.offset));
                return true;
            }
        }
        // Check before addition/alignment; shader byte addresses are 32-bit.
        if (copy_count == copies.size() || bytes > limit - size) return false;
        const VkDeviceSize aligned_size = (bytes + 3) & ~VkDeviceSize(3);
        if (aligned_size > limit - size) return false;
        address = uint32_t(size);
        copies[copy_count++] = {buffer, offset, bytes, size};
        size += aligned_size;
        return true;
    }

    std::array<Copy, kVertexStoreBindings + 1> copies{};
    uint32_t copy_count = 0;
    VkDeviceSize size = kVertexStoreHeaderWords * sizeof(uint32_t);
private:
    VkDeviceSize limit;
};
}
