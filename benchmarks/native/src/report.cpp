#include "report.hpp"

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <thread>

#include "json.hpp"
#include "llama.h"

namespace arcspot {
namespace {

std::string utc_timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return text;
}

std::string compiler() {
#if defined(__clang__)
    return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__;
#elif defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_FULL_VER);
#else
    return "unknown";
#endif
}

const char * operating_system() {
#if defined(_WIN32)
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#elif defined(__linux__)
    return "Linux";
#else
    return "unknown";
#endif
}

void write_summary(JsonWriter & json, const char * name, const Summary & s) {
    json.key(name);
    if (s.count == 0) {
        json.null();
        return;
    }
    json.begin_object();
    json.field("count", s.count);
    json.field("min", s.min);
    json.field("mean", s.mean);
    json.field("stddev", s.stddev);
    json.field("p50", s.p50);
    json.field("p95", s.p95);
    json.field("p99", s.p99);
    json.field("max", s.max);
    json.end_object();
}

void write_memory(JsonWriter & json, const char * name, const ProcessMemory & memory) {
    json.key(name);
    json.begin_object();
    json.field("resident_bytes", memory.resident_bytes);
    json.field("process_peak_resident_bytes", memory.peak_resident_bytes);
    json.end_object();
}

void write_case(JsonWriter & json, const CaseResult & result) {
    const auto summary = summarize_case(result);

    json.begin_object();
    json.key("configuration");
    json.begin_object();
    json.field("prompt_tokens", result.config.prompt_tokens);
    json.field("gen_tokens", result.config.gen_tokens);
    json.field("parallel", result.config.parallel);
    json.field("ubatch", result.config.ubatch);
    json.field("kv_type", result.config.kv_type);
    json.field("context_per_sequence", result.context_per_sequence);
    json.end_object();

    json.key("summary");
    json.begin_object();
    write_summary(json, "prompt_tokens_per_second", summary.prompt_tokens_per_second);
    write_summary(json, "generation_tokens_per_second", summary.generation_tokens_per_second);
    write_summary(json, "ttft_seconds", summary.ttft_seconds);
    write_summary(json, "inter_token_seconds", summary.inter_token_seconds);
    write_summary(json, "cached_ttft_seconds", summary.cached_ttft_seconds);
    json.end_object();

    json.field("kv_state_bytes", result.kv_state_bytes);
    write_memory(json, "memory", result.memory);

    json.key("repetitions");
    json.begin_array();
    for (const auto & repetition : result.repetitions) {
        json.begin_object();
        json.field("prefill_seconds", repetition.prefill_seconds);
        json.field("decode_seconds", repetition.decode_seconds);
        json.field("ttft_seconds", repetition.ttft_seconds);
        json.field("step_seconds", repetition.step_seconds);
        json.field("cached_ttft_seconds", repetition.cached_ttft_seconds);
        json.end_object();
    }
    json.end_array();
    json.end_object();
}

}  // namespace

CaseSummary summarize_case(const CaseResult & result) {
    const double sequences = result.config.parallel;
    const double prompt = sequences * result.config.prompt_tokens;
    // The first token of each sequence comes from the prefill.
    const double generated = sequences * (result.config.gen_tokens - 1);

    std::vector<double> prompt_rates, generation_rates, ttft, steps, cached;
    for (const auto & r : result.repetitions) {
        prompt_rates.push_back(prompt / r.prefill_seconds);
        generation_rates.push_back(generated / r.decode_seconds);
        ttft.insert(ttft.end(), r.ttft_seconds.begin(), r.ttft_seconds.end());
        steps.insert(steps.end(), r.step_seconds.begin(), r.step_seconds.end());
        cached.insert(cached.end(), r.cached_ttft_seconds.begin(), r.cached_ttft_seconds.end());
    }
    return {summarize(prompt_rates), summarize(generation_rates), summarize(ttft),
            summarize(steps), summarize(cached)};
}

std::string json_report(const Options & options, const ModelInfo & model, int threads,
                        const std::vector<CaseResult> & results) {
    JsonWriter json;
    json.begin_object();
    json.field("schema_version", "1.0");
    json.field("benchmark", "ARCSPOT native llama.cpp");
    json.field("timestamp_utc", utc_timestamp());

    json.key("environment");
    json.begin_object();
    json.field("hardware_label", options.hardware);
    json.field("operating_system", operating_system());
    json.field("hardware_threads", std::thread::hardware_concurrency());
    json.field("compiler", compiler());
    json.field("build_type", ARCSPOT_BUILD_TYPE);
    json.field("llama_cpp_version", llama_version());
    json.field("llama_cpp_commit", ARCSPOT_LLAMA_COMMIT);
    json.field("llama_cpp_system_info", llama_print_system_info());
    json.end_object();

    json.key("model");
    json.begin_object();
    json.field("file", model.file);
    json.field("description", model.description);
    json.field("parameters", model.parameters);
    json.field("size_bytes", model.size_bytes);
    json.field("layers", model.layers);
    json.field("trained_context", model.trained_context);
    json.field("load_seconds", model.load_seconds);
    write_memory(json, "memory_after_load", model.memory_after_load);
    json.end_object();

    json.key("settings");
    json.begin_object();
    json.field("threads", threads);
    json.field("gpu_layers", options.gpu_layers);
    json.field("warmup_repetitions", options.warmup);
    json.field("measured_repetitions", options.repetitions);
    json.field("sampling", "greedy, end-of-text ignored");
    json.field("prompt_source", "random vocabulary tokens, mt19937 seed 42");
    json.end_object();

    json.key("cases");
    json.begin_array();
    for (const auto & result : results) {
        write_case(json, result);
    }
    json.end_array();
    json.end_object();
    return json.str() + "\n";
}

std::string table_header() {
    return "| KV | ubatch | prompt | parallel | prompt tok/s | gen tok/s | TTFT P50 ms "
           "| ITL P50 ms | ITL P95 ms | cached TTFT P50 ms | KV MiB |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
}

std::string table_row(const CaseResult & result) {
    const auto s = summarize_case(result);
    char cached[32] = "n/a";
    if (s.cached_ttft_seconds.count > 0) {
        std::snprintf(cached, sizeof(cached), "%.1f", s.cached_ttft_seconds.p50 * 1e3);
    }
    char row[256];
    std::snprintf(row, sizeof(row),
                  "| %s | %d | %d | %d | %.1f | %.1f | %.1f | %.1f | %.1f | %s | %.1f |\n",
                  result.config.kv_type.c_str(), result.config.ubatch, result.config.prompt_tokens,
                  result.config.parallel, s.prompt_tokens_per_second.p50,
                  s.generation_tokens_per_second.p50, s.ttft_seconds.p50 * 1e3,
                  s.inter_token_seconds.p50 * 1e3, s.inter_token_seconds.p95 * 1e3, cached,
                  static_cast<double>(result.kv_state_bytes) / (1024.0 * 1024.0));
    return row;
}

}  // namespace arcspot
