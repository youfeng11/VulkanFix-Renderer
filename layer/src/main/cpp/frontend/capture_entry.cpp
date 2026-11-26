#include "capture_entry.h"
#include "core/renderdoc_manager.h"
extern "C" {
VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL vulkan_fix_trigger_capture(uint32_t num_frames) {
    RenderDocManager::get().trigger_capture(num_frames);
}

VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL vulkan_fix_start_capture(VkDevice device) {
    RenderDocManager::get().start_capture(device);
}

VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL vulkan_fix_end_capture(VkDevice device) {
    RenderDocManager::get().end_capture(device);
}

VK_LAYER_EXPORT VKAPI_ATTR uint32_t VKAPI_CALL vulkan_fix_is_renderdoc_attached() {
    return RenderDocManager::get().is_available() ? 1 : 0;
}

VK_LAYER_EXPORT uint32_t VKAPI_CALL vulkan_fix_start_capture_checked(VkDevice device) {
    return RenderDocManager::get().start_capture(device) ? 1 : 0;
}

VK_LAYER_EXPORT uint32_t VKAPI_CALL vulkan_fix_end_capture_checked(VkDevice device) {
    return RenderDocManager::get().end_capture(device) ? 1 : 0;
}
}
