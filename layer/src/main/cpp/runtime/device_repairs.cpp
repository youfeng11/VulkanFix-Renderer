#include "device_repairs.h"
#include <mutex>

namespace vkfix::runtime {
StartupRepairPlan prepare_startup_repairs(const ProbeReader& measure, StartupRepairOverrides overrides) {
    StartupRepairPlan plan;
    plan.sampler_aliases = measure(DriverProbe::SamplerAliases);
    plan.large_uniform = measure(DriverProbe::LargeUniform);
    plan.msaa_array_resolve = measure(DriverProbe::MsaaArrayResolve);
    plan.policy.sampler_aliases = select_driver_repair(plan.sampler_aliases,AutomaticRepair::ConfirmedRepair,overrides.sampler_aliases);
    plan.policy.uniform_members = select_driver_repair(plan.large_uniform,AutomaticRepair::ConfirmedRepair,overrides.uniform_members);
    plan.policy.msaa_array_resolve = select_driver_repair(plan.msaa_array_resolve,AutomaticRepair::ConfirmedRepair);
    return plan;
}
void DeviceRepairs::remember(VkDevice device, StartupRepairPolicy policy) {
    std::unique_lock lock(mutex_); devices_.insert_or_assign(device,policy);
}
StartupRepairPolicy DeviceRepairs::get(VkDevice device) const {
    std::shared_lock lock(mutex_); const auto found = devices_.find(device);
    return found == devices_.end() ? StartupRepairPolicy{} : found->second;
}
void DeviceRepairs::forget(VkDevice device) {
    std::unique_lock lock(mutex_); devices_.erase(device);
}
bool DeviceRepairs::empty() const {
    std::shared_lock lock(mutex_); return devices_.empty();
}
}
