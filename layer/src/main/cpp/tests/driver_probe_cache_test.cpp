#include "core/driver_probe_cache.h"
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <future>
#include <unistd.h>
using namespace vkfix;
namespace {
unsigned failures = 0;
void check(bool ok, const char* message) { printf("%s: %s\n",ok ? "PASS" : "FAIL",message); failures += !ok; }
}
int main() {
    char directory[] = "/data/local/tmp/vulkanfix-probe-cache-XXXXXX";
    if (!mkdtemp(directory)) return 2;
    DriverIdentity id; id.vendor = 0x13b5; id.device = 7; id.api = VK_API_VERSION_1_1; id.driver = 8; id.probe_revision = 9;
    const auto key = driver_probe_cache_key(id,DriverProbe::LargeUniform,"loader:123:456");
    check(!read_driver_probe_cache(directory,key),"missing measurement has no cached verdict");
    const DriverProbeAssessment healthy{DriverProbeVerdict::Healthy,"readback \"matched\"\nwith guards"};
    write_driver_probe_cache(directory,key,healthy);
    auto loaded = read_driver_probe_cache(directory,key);
    check(loaded && loaded->cached && loaded->verdict == healthy.verdict && loaded->detail == healthy.detail,
        "a separate reader restores a complete verdict and escaped diagnostic text");
    auto changed = id; ++changed.driver;
    check(!read_driver_probe_cache(directory,driver_probe_cache_key(changed,DriverProbe::LargeUniform,"loader:123:456")),"driver update invalidates reuse");
    changed = id; ++changed.probe_revision;
    check(!read_driver_probe_cache(directory,driver_probe_cache_key(changed,DriverProbe::LargeUniform,"loader:123:456")),"probe revision invalidates reuse");
    check(!read_driver_probe_cache(directory,driver_probe_cache_key(id,DriverProbe::SamplerAliases,"loader:123:456")) &&
        !read_driver_probe_cache(directory,driver_probe_cache_key(id,DriverProbe::LargeUniform,"other-loader:123:456")),"probe and provider identities cannot share verdicts");
    changed = id; changed.physical_cookie = 123; changed.provider_cookie = 456;
    check(driver_probe_cache_key(changed,DriverProbe::LargeUniform,"loader:123:456") == key,"ephemeral process addresses do not invalidate the same driver");
    const DriverProbeAssessment repaired{DriverProbeVerdict::RepairConfirmed,"controls before/after passed"};
    write_driver_probe_cache(directory,key,repaired); loaded = read_driver_probe_cache(directory,key);
    check(loaded && loaded->verdict == repaired.verdict,"fresh diagnosis atomically replaces a prior verdict");
    const auto uncertain_key = driver_probe_cache_key(id,DriverProbe::TilerBudget,"loader:123:456");
    write_driver_probe_cache(directory,uncertain_key,{DriverProbeVerdict::Inconclusive,"timeout before controls completed"});
    check(!read_driver_probe_cache(directory,uncertain_key),"inconclusive and interrupted probes are never persisted");
    write_driver_probe_cache(directory,key,{DriverProbeVerdict::Inconclusive,"fresh controls failed"});
    check(!read_driver_probe_cache(directory,key),"an inconclusive refresh retires the previous disk verdict instead of silently reusing it");
    write_driver_probe_cache(directory,key,healthy);
    DIR* entries = opendir(directory); std::string record;
    while (auto* entry = readdir(entries)) if (std::string(entry->d_name).find(".probe") != std::string::npos) record = std::string(directory) + '/' + entry->d_name;
    closedir(entries);
    { std::ofstream corrupt(record,std::ios::trunc); corrupt << "VulkanFixProbe 1\n\"wrong identity\"\n0\n\"healthy\"\n"; }
    check(!read_driver_probe_cache(directory,key),"a file-name collision or wrong payload identity cannot become a cache hit");
    { std::ofstream corrupt(record,std::ios::trunc); corrupt << "VulkanFixProbe 1\n\"" << key << "\"\n0\n\"truncated"; }
    check(!read_driver_probe_cache(directory,key),"partial records do not authorize reuse");
    DriverTrustCache memory; unsigned executions = 0;
    auto measure = [&] { ++executions; return healthy; };
    memory.get(id,measure); memory.get(id,measure);
    check(executions == 1,"ordinary calls retain in-process single-flight caching");
    memory.get(id,measure,true); memory.get(id,measure);
    check(executions == 2,"explicit full refresh replaces a completed in-process result");
    std::remove(record.c_str()); rmdir(directory);
    printf("Driver probe cache failures: %u\n",failures); return failures ? 1 : 0;
}
