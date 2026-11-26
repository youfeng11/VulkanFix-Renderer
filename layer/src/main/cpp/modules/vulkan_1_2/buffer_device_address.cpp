#include "buffer_device_address.h"
#include "core/layer_manager.h"

REGISTER_LAYER_MODULE(BufferDeviceAddressModule);

BufferDeviceAddressModule::BufferDeviceAddressModule()
    : ExtensionModuleBase(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME, VK_KHR_BUFFER_DEVICE_ADDRESS_SPEC_VERSION, VK_API_VERSION_1_2) {
    LOGI("BufferDeviceAddressModule initialized");
}

void BufferDeviceAddressModule::on_enumerate_device_extensions(
    VkPhysicalDevice physicalDevice,
    std::vector<VkExtensionProperties>& extensions
) {
    // There is no software address emulation. Preserve the driver's extension
    // list, including the distinction between the EXT and KHR variants.
    (void)physicalDevice;
    (void)extensions;
}
