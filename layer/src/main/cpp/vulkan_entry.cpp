#include "core/vk_common.h"
#include "core/driver_loader.h"
#include "core/layer_manager.h"

__attribute__((constructor))
static void init_vulkan_layer() {
    LOGI("Initializing Vulkan Layer (Modular Extension & Feature Supplement)...");
    init_real_vulkan();

    auto& manager = LayerManager::get();
    manager.init_registered_modules();

    register_vulkan_ptr();
    LOGI("Vulkan Layer initialization completed successfully");
}
