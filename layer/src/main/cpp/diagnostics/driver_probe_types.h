#pragma once
#include <string>

namespace vkfix {
// Measurement evidence, independent of the renderer, worker transport and
// policy. A defect observation and a demonstrated repair are different facts.
enum class DriverProbeVerdict { Healthy, RepairConfirmed, DefectObserved, Inconclusive };
struct DriverProbeAssessment {
    DriverProbeVerdict verdict = DriverProbeVerdict::Inconclusive;
    std::string detail = "not measured";
    bool cached = false;
};
enum class DriverProbe { SamplerAliases, LargeUniform, PushDescriptor, TilerBudget, MsaaArrayResolve,
                         CrossFormatImageSlices, RasterizerDiscardState, StorageArrayStatic, StorageArrayDynamic,
                         DepthStencilResolve, E5BufferTransfer, E5ImageTransfer, Queue2,
                         TimelineQueue, Sync2Events, Sync2Submit, TimestampQueries, HostQueryReset, Count };
}
