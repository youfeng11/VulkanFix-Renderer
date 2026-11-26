#include "driver_probe_cache.h"
#include <atomic>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace vkfix {
namespace {
bool reusable(DriverProbeVerdict verdict) {
    return verdict == DriverProbeVerdict::Healthy || verdict == DriverProbeVerdict::RepairConfirmed ||
        verdict == DriverProbeVerdict::DefectObserved;
}
std::string filename(const std::string& directory, const std::string& key) {
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char byte : key) hash = (hash ^ byte) * 1099511628211ull;
    char name[40]; std::snprintf(name,sizeof name,"/%016llx.probe",static_cast<unsigned long long>(hash));
    return directory + name;
}
}
std::string driver_probe_cache_key(const DriverIdentity& id, DriverProbe probe, const std::string& provider) {
    if (provider.empty()) return {};
    std::ostringstream out;
    out << id.vendor << ':' << id.device << ':' << id.driver << ':' << id.api << ':' << id.probe_revision << ':' << unsigned(probe) << ':';
    for (auto byte : id.pipeline_uuid) out << std::hex << std::setw(2) << std::setfill('0') << unsigned(byte);
    out << ':' << provider; return out.str();
}
std::string driver_probe_provider_identity(PFN_vkGetInstanceProcAddr gipa) {
#ifdef _WIN32
    return {};
#else
    Dl_info library{}; struct stat info{};
    if (!gipa || !dladdr(reinterpret_cast<void*>(gipa),&library) || !library.dli_fname || stat(library.dli_fname,&info)) return {};
    return std::string(library.dli_fname) + ':' + std::to_string(info.st_size) + ':' + std::to_string(info.st_mtime);
#endif
}
std::optional<DriverProbeAssessment> read_driver_probe_cache(const std::string& directory, const std::string& key) {
    if (directory.empty() || key.empty()) return {};
    std::ifstream input(filename(directory,key),std::ios::binary | std::ios::ate);
    const auto size = input.tellg(); if (!input || size <= 0 || size > 16384) return {};
    input.seekg(0);
    std::string marker, saved_key, detail; unsigned version = 0, verdict = 0;
    if (!(input >> marker >> version >> std::quoted(saved_key) >> verdict >> std::quoted(detail)) ||
        marker != "VulkanFixProbe" || version != 1 || saved_key != key || detail.size() > 4096 || verdict > unsigned(DriverProbeVerdict::Inconclusive)) return {};
    input >> std::ws; if (!input.eof()) return {};
    const auto value = static_cast<DriverProbeVerdict>(verdict); if (!reusable(value)) return {};
    return DriverProbeAssessment{value,std::move(detail),true};
}
void write_driver_probe_cache(const std::string& directory, const std::string& key, const DriverProbeAssessment& result) {
    if (directory.empty() || key.empty()) return;
    if (!reusable(result.verdict)) { std::remove(filename(directory,key).c_str()); return; }
    if (result.detail.size() > 4096) return;
    static std::atomic<unsigned> serial{0};
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    const auto destination = filename(directory,key);
    const auto temporary = destination + '.' + std::to_string(pid) + '.' + std::to_string(++serial) + ".tmp";
    {
        std::ofstream output(temporary,std::ios::binary | std::ios::trunc);
        if (!output) return;
        output << "VulkanFixProbe 1\n" << std::quoted(key) << '\n' << unsigned(result.verdict) << '\n' << std::quoted(result.detail) << '\n';
        output.flush(); if (!output) { output.close(); std::remove(temporary.c_str()); return; }
    }
#ifdef _WIN32
    if (!MoveFileExA(temporary.c_str(),destination.c_str(),MOVEFILE_REPLACE_EXISTING)) std::remove(temporary.c_str());
#else
    if (std::rename(temporary.c_str(),destination.c_str())) std::remove(temporary.c_str());
#endif
}
}
