#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "llama.h"
#include "memory.hpp"
#include "options.hpp"

namespace arcspot {

struct Repetition {
    double prefill_seconds = 0;
    double decode_seconds = 0;
    std::vector<double> ttft_seconds;         // one per sequence
    std::vector<double> step_seconds;         // one per decode step
    std::vector<double> cached_ttft_seconds;  // one per sequence, empty if unsupported
};

struct CaseResult {
    Case config;
    std::uint32_t context_per_sequence = 0;
    std::uint64_t kv_state_bytes = 0;
    ProcessMemory memory;
    std::vector<Repetition> repetitions;
};

struct ModelInfo {
    std::string file;
    std::string description;
    std::uint64_t parameters = 0;
    std::uint64_t size_bytes = 0;
    int layers = 0;
    int trained_context = 0;
    double load_seconds = 0;
    ProcessMemory memory_after_load;
};

struct ModelDeleter {
    void operator()(llama_model * model) const { llama_model_free(model); }
};

class Runner {
public:
    explicit Runner(const Options & options);

    CaseResult run(const Case & config);
    const ModelInfo & model_info() const { return info_; }
    int threads() const { return threads_; }

private:
    std::vector<std::vector<llama_token>> make_prompts(const Case & config) const;

    std::unique_ptr<llama_model, ModelDeleter> model_;
    std::vector<llama_token> usable_tokens_;
    ModelInfo info_;
    int threads_ = 0;
    int warmup_ = 0;
    int repetitions_ = 0;
};

}  // namespace arcspot
