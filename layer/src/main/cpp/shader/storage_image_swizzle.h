#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace vkfix {
struct StorageImageSwizzle {
    uint32_t set = 0, binding = 0;
    // One immutable recording snapshot; arrays may mix ordinary and RB views.
    std::vector<bool> swap_rb;
};
enum class StorageImageSwizzleResult { Unchanged, Changed, Invalid };
// Specialize array lengths before calling this pass. The per-element flags
// become private constants, consuming neither descriptor nor push-constant
// capacity. Image dimensions, coordinates, queries and residency are preserved.
// Sampled images and input attachments retain their original view formats.
StorageImageSwizzleResult swizzle_storage_images(std::vector<uint32_t>&,
    const std::vector<StorageImageSwizzle>&, std::string& error);
}
