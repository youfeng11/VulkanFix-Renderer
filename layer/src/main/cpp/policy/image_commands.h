#pragma once
#include "backend/shader_capabilities.h"

namespace vkfix::policy {
struct ImageCommandPolicy {
    uint32_t native_routes = 0;
    bool legacy_layouts = false;
    bool replay_attachments = false;
    constexpr bool volume_sync() const { return replay_attachments && !(native_routes & NativeMaintenance1); }
};
constexpr ImageCommandPolicy image_command_policy(uint32_t version, uint32_t routes, bool software_multiview) {
    constexpr auto attachment_routes = NativeMaintenance1 | NativeInputAttachmentAspects;
    const bool legacy = version && (routes & attachment_routes) != attachment_routes;
    return {routes,legacy,legacy || software_multiview};
}
}
