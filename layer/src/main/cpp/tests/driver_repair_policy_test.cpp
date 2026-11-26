#include "runtime/device_repairs.h"
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

using namespace vkfix;
namespace {
unsigned failures = 0;
void check(bool ok, const char* text) { printf("%s: %s\n",ok ? "PASS" : "FAIL",text); failures += !ok; }
}
int main() {
    bool matrix = true, overrides = true, reasons = true, cache = true;
    for (auto verdict : {DriverProbeVerdict::Healthy,DriverProbeVerdict::RepairConfirmed,DriverProbeVerdict::DefectObserved,DriverProbeVerdict::Inconclusive}) {
        DriverProbeAssessment evidence{verdict,"original evidence",false};
        for (auto rule : {AutomaticRepair::ConfirmedRepair,AutomaticRepair::ObservedDefect,AutomaticRepair::UntilNativeHealthy}) {
            const bool expected = rule == AutomaticRepair::ConfirmedRepair ? verdict == DriverProbeVerdict::RepairConfirmed :
                rule == AutomaticRepair::ObservedDefect ? verdict == DriverProbeVerdict::DefectObserved : verdict != DriverProbeVerdict::Healthy;
            const auto automatic = select_driver_repair(evidence,rule);
            matrix &= automatic.enabled == expected;
            const auto force = select_driver_repair(evidence,rule,"1"), disable = select_driver_repair(evidence,rule,"0");
            overrides &= force.enabled && force.reason == RepairReason::ForcedOn && !disable.enabled && disable.reason == RepairReason::ForcedOff;
            for (const char* value : {"", "auto", "false", "true", "01", "1x", "-1"})
                overrides &= select_driver_repair(evidence,rule,value).enabled == expected;
            if (verdict == DriverProbeVerdict::Healthy) reasons &= automatic.reason == RepairReason::NativeHealthy;
            if (verdict == DriverProbeVerdict::Inconclusive) reasons &= automatic.reason == RepairReason::Inconclusive;
            evidence.cached = true;
            const auto cached = select_driver_repair(evidence,rule);
            cache &= cached.enabled == automatic.enabled && cached.reason == automatic.reason;
            evidence.cached = false;
        }
        overrides &= evidence.verdict == verdict && evidence.detail == "original evidence" && !evidence.cached;
    }
    check(matrix,"confirmed repair, observed defect and bounded-until-healthy rules preserve their distinct truth tables");
    check(overrides,"only exact 0/1 diagnostic overrides change selection and never rewrite measurement evidence");
    check(reasons,"inconclusive evidence stays distinct from healthy native behavior in policy results");
    check(cache,"cached and fresh copies of the same evidence produce identical policy decisions");
    check(!use_measured_repair({DriverProbeVerdict::DefectObserved,"control failed"},nullptr) &&
        use_bounded_tiler_guard({DriverProbeVerdict::Inconclusive,"not measured"},nullptr),
        "an unconfirmed fix stays off while missing pressure evidence retains bounded rendering");
    std::vector<DriverProbe> requested;
    const auto measure = [&](DriverProbe probe) {
        requested.push_back(probe);
        return DriverProbeAssessment{probe == DriverProbe::SamplerAliases ? DriverProbeVerdict::RepairConfirmed :
            probe == DriverProbe::LargeUniform ? DriverProbeVerdict::Healthy : DriverProbeVerdict::DefectObserved,"saved evidence",true};
    };
    const auto plan = runtime::prepare_startup_repairs(measure,{});
    check(requested == std::vector<DriverProbe>{DriverProbe::SamplerAliases,DriverProbe::LargeUniform,DriverProbe::MsaaArrayResolve},
        "startup requests exactly its existing three probes and leaves optional module probes lazy");
    check(plan.policy.sampler_aliases.enabled && !plan.policy.uniform_members.enabled && !plan.policy.msaa_array_resolve.enabled &&
        plan.sampler_aliases.cached && plan.sampler_aliases.detail == "saved evidence" && plan.msaa_array_resolve.verdict == DriverProbeVerdict::DefectObserved,
        "startup retains the real evidence while selecting only demonstrated repairs");
    const auto forced = runtime::prepare_startup_repairs(measure,{"0","1"});
    check(!forced.policy.sampler_aliases.enabled && forced.policy.uniform_members.enabled && !forced.policy.msaa_array_resolve.enabled &&
        forced.sampler_aliases.verdict == DriverProbeVerdict::RepairConfirmed && forced.large_uniform.verdict == DriverProbeVerdict::Healthy,
        "startup overrides affect the requested repair independently without relabeling native measurements");
    runtime::DeviceRepairs devices;
    const auto a = reinterpret_cast<VkDevice>(uintptr_t(1)), b = reinterpret_cast<VkDevice>(uintptr_t(2));
    devices.remember(a,plan.policy); devices.remember(b,forced.policy);
    check(devices.get(a).sampler_aliases.enabled && !devices.get(a).uniform_members.enabled &&
        !devices.get(b).sampler_aliases.enabled && devices.get(b).uniform_members.enabled,
        "logical devices retain independent immutable startup policy values");
    devices.forget(b);
    check(!devices.get(b).sampler_aliases.enabled && !devices.get(b).uniform_members.enabled && devices.get(a).sampler_aliases.enabled,
        "device destruction clears its repair choices without changing the survivor");
    std::atomic<bool> ready{false}, stop{false}; std::atomic<unsigned> errors{0}, reads{0};
    std::thread reader([&] {
        ready.store(true,std::memory_order_release);
        while (!stop.load(std::memory_order_acquire)) {
            const auto policy = devices.get(a);
            if (!policy.sampler_aliases.enabled || policy.uniform_members.enabled || policy.msaa_array_resolve.enabled) ++errors;
            ++reads;
        }
    });
    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    for (unsigned i = 0; i < 512; ++i) { devices.remember(b,forced.policy); devices.forget(b); }
    stop.store(true,std::memory_order_release); reader.join();
    check(reads && !errors,"concurrent other-device churn cannot alter live shader or resolve repair choices");
    devices.forget(a); devices.remember(a,forced.policy);
    check(!devices.get(a).sampler_aliases.enabled && devices.get(a).uniform_members.enabled,"reused device handles receive the new policy snapshot");
    devices.forget(a); check(devices.empty(),"last device retirement releases all runtime repair metadata");
    printf("Driver repair policy failures: %u\n",failures); return failures ? 1 : 0;
}
