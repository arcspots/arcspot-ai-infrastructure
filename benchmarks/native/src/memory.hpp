#pragma once

#include <cstdint>

namespace arcspot {

struct ProcessMemory {
    std::uint64_t resident_bytes = 0;
    std::uint64_t peak_resident_bytes = 0;  // since the process started
};

// Zeroes mean that the platform does not report the value.
ProcessMemory process_memory();

}  // namespace arcspot
