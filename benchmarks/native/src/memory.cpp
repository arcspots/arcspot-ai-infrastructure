#include "memory.hpp"

#if defined(_WIN32)
#include <windows.h>
// windows.h has to come first.
#include <psapi.h>
#else
#include <sys/resource.h>
#include <unistd.h>

#include <fstream>
#endif

namespace arcspot {

#if defined(_WIN32)

ProcessMemory process_memory() {
    ProcessMemory memory;
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        memory.resident_bytes = counters.WorkingSetSize;
        memory.peak_resident_bytes = counters.PeakWorkingSetSize;
    }
    return memory;
}

#else

ProcessMemory process_memory() {
    ProcessMemory memory;

    std::ifstream statm("/proc/self/statm");
    std::uint64_t total_pages = 0;
    std::uint64_t resident_pages = 0;
    if (statm >> total_pages >> resident_pages) {
        memory.resident_bytes = resident_pages * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    }

    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        memory.peak_resident_bytes = static_cast<std::uint64_t>(usage.ru_maxrss);
#else
        memory.peak_resident_bytes = static_cast<std::uint64_t>(usage.ru_maxrss) * 1024;
#endif
    }
    return memory;
}

#endif

}  // namespace arcspot
