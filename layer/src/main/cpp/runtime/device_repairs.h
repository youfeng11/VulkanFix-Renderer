#pragma once
#include "policy/driver_repairs.h"
#include <vulkan/vulkan.h>
#include <functional>
#include <shared_mutex>
#include <unordered_map>

namespace vkfix::runtime {
struct StartupRepairOverrides { const char* sampler_aliases = nullptr; const char* uniform_members = nullptr; };
struct StartupRepairPolicy { RepairDecision sampler_aliases, uniform_members, msaa_array_resolve; };
struct StartupRepairPlan {
    DriverProbeAssessment sampler_aliases, large_uniform, msaa_array_resolve;
    StartupRepairPolicy policy;
};
using ProbeReader = std::function<DriverProbeAssessment(DriverProbe)>;
// Startup requests only its three existing measurements. Optional module
// measurements stay lazy and retain their own native-path prerequisites.
StartupRepairPlan prepare_startup_repairs(const ProbeReader&, StartupRepairOverrides);
class DeviceRepairs {
public:
    void remember(VkDevice, StartupRepairPolicy);
    StartupRepairPolicy get(VkDevice) const;
    void forget(VkDevice);
    bool empty() const;
private:
    mutable std::shared_mutex mutex_;
    std::unordered_map<VkDevice,StartupRepairPolicy> devices_;
};
}
