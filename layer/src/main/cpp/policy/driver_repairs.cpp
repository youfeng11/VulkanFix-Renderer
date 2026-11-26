#include "driver_repairs.h"
#include <cstring>

namespace vkfix {
RepairDecision select_driver_repair(const DriverProbeAssessment& assessment, AutomaticRepair rule, const char* value) {
    if (value && !std::strcmp(value,"0")) return {false,RepairReason::ForcedOff};
    if (value && !std::strcmp(value,"1")) return {true,RepairReason::ForcedOn};
    bool enabled = false;
    switch (rule) {
    case AutomaticRepair::ConfirmedRepair: enabled = assessment.verdict == DriverProbeVerdict::RepairConfirmed; break;
    case AutomaticRepair::ObservedDefect: enabled = assessment.verdict == DriverProbeVerdict::DefectObserved; break;
    case AutomaticRepair::UntilNativeHealthy: enabled = assessment.verdict != DriverProbeVerdict::Healthy; break;
    }
    RepairReason reason = RepairReason::NotSelected;
    if (assessment.verdict == DriverProbeVerdict::Healthy) reason = RepairReason::NativeHealthy;
    else if (assessment.verdict == DriverProbeVerdict::Inconclusive) reason = RepairReason::Inconclusive;
    else if (enabled && assessment.verdict == DriverProbeVerdict::RepairConfirmed) reason = RepairReason::ConfirmedRepair;
    else if (enabled && assessment.verdict == DriverProbeVerdict::DefectObserved) reason = RepairReason::ObservedDefect;
    return {enabled,reason};
}
bool use_measured_repair(const DriverProbeAssessment& assessment, const char* value) {
    return select_driver_repair(assessment,AutomaticRepair::ConfirmedRepair,value).enabled;
}
bool use_bounded_tiler_guard(const DriverProbeAssessment& assessment, const char* value) {
    return select_driver_repair(assessment,AutomaticRepair::UntilNativeHealthy,value).enabled;
}
}
