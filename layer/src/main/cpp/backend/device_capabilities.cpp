#include "device_capabilities.h"

namespace vkfix::backend {
DeviceCapabilities::DeviceCapabilities(uint32_t api, const std::vector<const char*>& enabled)
    : api_(api ? api : VK_API_VERSION_1_0) {
    for (const auto* name : enabled) if (name) extensions_.emplace(name);
    const auto route = [&](uint32_t version, const char* extension, uint32_t flag) {
        if (supports(version,extension)) shader_routes_ |= flag;
    };
    route(VK_API_VERSION_1_1,VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME,NativeStorageBufferClass);
    route(VK_API_VERSION_1_1,VK_KHR_MULTIVIEW_EXTENSION_NAME,NativeMultiview);
    route(VK_API_VERSION_1_1,VK_KHR_DEVICE_GROUP_EXTENSION_NAME,NativeDeviceGroup);
    route(VK_API_VERSION_1_1,VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME,NativeDrawParameters);
    route(VK_API_VERSION_1_1,VK_KHR_16BIT_STORAGE_EXTENSION_NAME,Native16BitStorage);
    route(VK_API_VERSION_1_1,VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME,NativeVariablePointers);
    route(VK_API_VERSION_1_1,VK_KHR_RELAXED_BLOCK_LAYOUT_EXTENSION_NAME,NativeRelaxedBlockLayout);
    route(VK_API_VERSION_1_1,VK_KHR_MAINTENANCE_2_EXTENSION_NAME,NativeInputAttachmentAspects);
    route(VK_API_VERSION_1_1,VK_KHR_MAINTENANCE_1_EXTENSION_NAME,NativeMaintenance1);
    route(VK_API_VERSION_1_2,VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME,NativeVulkanMemoryModel);
}
bool DeviceCapabilities::extension_enabled(const char* name) const {
    return name && extensions_.count(name) != 0;
}
}
