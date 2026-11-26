#pragma once
#include "command_context.h"
namespace vkfix::runtime {
struct DebugToolsContext : CommandContext {
    const backend::DeviceDispatchTable* (*backend_for_device)(void*, VkDevice) = nullptr;
    backend::InstanceProcResolver resolve_instance = nullptr;
    template<class T> T instance_function(VkInstance instance, const char* name) const {
        return resolve_instance ? reinterpret_cast<T>(resolve_instance(owner,instance,name)) : nullptr;
    }
};
class DebugTools {
public:
    explicit DebugTools(DebugToolsContext context) : context_(context) {}
    void begin_label(VkCommandBuffer, const VkDebugUtilsLabelEXT*);
    void end_label(VkCommandBuffer);
    void insert_label(VkCommandBuffer, const VkDebugUtilsLabelEXT*);
    VkResult object_name(VkDevice, const VkDebugUtilsObjectNameInfoEXT*);
    VkResult object_tag(VkDevice, const VkDebugUtilsObjectTagInfoEXT*);
    VkResult create_messenger(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks*, VkDebugUtilsMessengerEXT*);
    void destroy_messenger(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*);
    void submit_message(VkInstance, VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT*);
private:
    DebugToolsContext context_;
};
}
