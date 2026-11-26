#pragma once
#include <vulkan/vulkan.h>
extern "C" {
VKAPI_ATTR void VKAPI_CALL vulkan_fix_trigger_capture(uint32_t);
VKAPI_ATTR void VKAPI_CALL vulkan_fix_start_capture(VkDevice);
VKAPI_ATTR void VKAPI_CALL vulkan_fix_end_capture(VkDevice);
VKAPI_ATTR uint32_t VKAPI_CALL vulkan_fix_is_renderdoc_attached();
uint32_t VKAPI_CALL vulkan_fix_start_capture_checked(VkDevice);
uint32_t VKAPI_CALL vulkan_fix_end_capture_checked(VkDevice);
}
