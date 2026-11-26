#pragma once
#include "diagnostics/driver_probe_types.h"

namespace vkfix {
enum class AutomaticRepair { ConfirmedRepair, ObservedDefect, UntilNativeHealthy };
enum class RepairReason { ForcedOn, ForcedOff, ConfirmedRepair, ObservedDefect, NativeHealthy,
                          NotSelected, Inconclusive };
struct RepairDecision {
    bool enabled = false;
    RepairReason reason = RepairReason::Inconclusive;
};
// No environment reads, probing, caching or driver calls. Callers supply the
// measurement and the selected diagnostic override at their lifecycle boundary.
RepairDecision select_driver_repair(const DriverProbeAssessment&, AutomaticRepair, const char* override_value = nullptr);
bool use_measured_repair(const DriverProbeAssessment&, const char* override_value);
bool use_bounded_tiler_guard(const DriverProbeAssessment&, const char* override_value);
}
