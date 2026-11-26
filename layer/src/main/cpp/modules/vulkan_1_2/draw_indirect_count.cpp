#include "draw_indirect_count.h"
#include "core/layer_manager.h"

REGISTER_LAYER_MODULE(DrawIndirectCountModule);

DrawIndirectCountModule::DrawIndirectCountModule()
    : ExtensionModuleBase(VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME,
                          VK_KHR_DRAW_INDIRECT_COUNT_SPEC_VERSION, VK_API_VERSION_1_2) {}
