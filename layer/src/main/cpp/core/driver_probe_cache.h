#pragma once
#include "driver_trust.h"
#include <optional>

namespace vkfix {
// The private app cache is shared by POST and renderer. Object handles and
// function addresses are excluded from persistent driver/probe identity.
std::string driver_probe_cache_key(const DriverIdentity&, DriverProbe, const std::string& provider);
std::string driver_probe_provider_identity(PFN_vkGetInstanceProcAddr);
std::optional<DriverProbeAssessment> read_driver_probe_cache(const std::string& directory, const std::string& key);
void write_driver_probe_cache(const std::string& directory, const std::string& key, const DriverProbeAssessment&);
}
