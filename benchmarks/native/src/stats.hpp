#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace arcspot {

struct Summary {
    std::size_t count = 0;
    double min = 0, mean = 0, stddev = 0, p50 = 0, p95 = 0, p99 = 0, max = 0;
};

// Nearest-rank percentile, the same definition scripts/benchmark.py uses, so
// native and gateway percentiles can be compared directly.
inline double percentile(const std::vector<double> & sorted, double p) {
    const auto n = static_cast<double>(sorted.size());
    const auto rank = std::max(1.0, std::ceil(p / 100.0 * n));
    return sorted[static_cast<std::size_t>(rank) - 1];
}

inline Summary summarize(std::vector<double> values) {
    Summary s;
    s.count = values.size();
    if (values.empty()) {
        return s;
    }
    std::sort(values.begin(), values.end());

    double sum = 0;
    for (const double v : values) {
        sum += v;
    }
    s.mean = sum / static_cast<double>(values.size());

    if (values.size() > 1) {
        double squares = 0;
        for (const double v : values) {
            squares += (v - s.mean) * (v - s.mean);
        }
        s.stddev = std::sqrt(squares / static_cast<double>(values.size() - 1));
    }

    s.min = values.front();
    s.max = values.back();
    s.p50 = percentile(values, 50);
    s.p95 = percentile(values, 95);
    s.p99 = percentile(values, 99);
    return s;
}

}  // namespace arcspot
