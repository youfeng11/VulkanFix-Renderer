#pragma once
#include "extension_module_base.h"

class DrawIndirectCountModule : public ExtensionModuleBase {
public:
    DrawIndirectCountModule();
    // Counted draws have no in-render-pass software implementation. Preserve
    // the native inventory and let device creation validate explicit requests.
    void on_enumerate_device_extensions(VkPhysicalDevice, std::vector<VkExtensionProperties>&) override {}
    void on_pre_create_device(VkPhysicalDevice, VkDeviceCreateInfo*, VkPhysicalDeviceFeatures*,
                              std::vector<const char*>&, void*& data) override { data = nullptr; }
};
