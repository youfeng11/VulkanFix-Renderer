#include "debug_tools.h"
namespace vkfix::runtime {
void DebugTools::begin_label(
    VkCommandBuffer commandBuffer,
    const VkDebugUtilsLabelEXT* pLabelInfo
) {
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdBeginDebugUtilsLabelEXT) {
        dt.CmdBeginDebugUtilsLabelEXT(commandBuffer, pLabelInfo);
    }
}

void DebugTools::end_label(
    VkCommandBuffer commandBuffer
) {
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdEndDebugUtilsLabelEXT) {
        dt.CmdEndDebugUtilsLabelEXT(commandBuffer);
    }
}

void DebugTools::insert_label(
    VkCommandBuffer commandBuffer,
    const VkDebugUtilsLabelEXT* pLabelInfo
) {
    const auto backend = context_.backend_for_command(context_.owner,commandBuffer);
    const auto& dt = *backend.native;
    if (dt.CmdInsertDebugUtilsLabelEXT) {
        dt.CmdInsertDebugUtilsLabelEXT(commandBuffer, pLabelInfo);
    }
}

VkResult DebugTools::object_name(
    VkDevice device,
    const VkDebugUtilsObjectNameInfoEXT* pNameInfo
) {
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.SetDebugUtilsObjectNameEXT) {
        return dt.SetDebugUtilsObjectNameEXT(device, pNameInfo);
    }
    return VK_SUCCESS;
}

VkResult DebugTools::object_tag(
    VkDevice device,
    const VkDebugUtilsObjectTagInfoEXT* pTagInfo
) {
    const auto& dt = *context_.backend_for_device(context_.owner,device);
    if (dt.SetDebugUtilsObjectTagEXT) {
        return dt.SetDebugUtilsObjectTagEXT(device, pTagInfo);
    }
    return VK_SUCCESS;
}

VkResult DebugTools::create_messenger(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* info, const VkAllocationCallbacks* allocator, VkDebugUtilsMessengerEXT* messenger) {
    const auto native = context_.instance_function<PFN_vkCreateDebugUtilsMessengerEXT>(instance,"vkCreateDebugUtilsMessengerEXT");
    return native ? native(instance,info,allocator,messenger) : VK_SUCCESS;
}

void DebugTools::destroy_messenger(VkInstance instance, VkDebugUtilsMessengerEXT messenger, const VkAllocationCallbacks* allocator) {
    const auto native = context_.instance_function<PFN_vkDestroyDebugUtilsMessengerEXT>(instance,"vkDestroyDebugUtilsMessengerEXT");
    if (native) native(instance,messenger,allocator);
}

void DebugTools::submit_message(VkInstance instance, VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types, const VkDebugUtilsMessengerCallbackDataEXT* data) {
    const auto native = context_.instance_function<PFN_vkSubmitDebugUtilsMessageEXT>(instance,"vkSubmitDebugUtilsMessageEXT");
    if (native) native(instance,severity,types,data);
}
}
