#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "json.hpp"
#include "memory.hpp"
#include "options.hpp"
#include "report.hpp"
#include "stats.hpp"

namespace {

int failures = 0;

void check(bool condition, const char * text, int line) {
    if (!condition) {
        std::fprintf(stderr, "line %d: check failed: %s\n", line, text);
        ++failures;
    }
}
#define CHECK(condition) check((condition), #condition, __LINE__)

// "near" is a macro in the Windows headers.
bool close_to(double a, double b) { return std::fabs(a - b) < 1e-9; }

bool rejected(const std::vector<std::string> & args) {
    try {
        arcspot::parse_options(args);
    } catch (const arcspot::UsageError &) {
        return true;
    }
    return false;
}

void test_summary() {
    std::vector<double> values;
    for (int i = 100; i >= 1; --i) {
        values.push_back(i);
    }
    const auto s = arcspot::summarize(values);
    CHECK(s.count == 100);
    CHECK(close_to(s.min, 1) && close_to(s.max, 100) && close_to(s.mean, 50.5));
    CHECK(close_to(s.p50, 50) && close_to(s.p95, 95) && close_to(s.p99, 99));

    const auto spread = arcspot::summarize({2, 4, 4, 4, 5, 5, 7, 9});
    CHECK(close_to(spread.stddev, std::sqrt(32.0 / 7.0)));
    // Nearest rank never interpolates: P95 of a small sample is its maximum.
    CHECK(close_to(spread.p95, 9));

    const auto single = arcspot::summarize({3});
    CHECK(close_to(single.p50, 3) && close_to(single.p99, 3) && close_to(single.stddev, 0));
    CHECK(arcspot::summarize({}).count == 0);
}

void test_options() {
    const auto options = arcspot::parse_options(
        {"--model", "m.gguf", "--prompt-tokens", "16,32", "--parallel", "1,2,4", "--kv-type",
         "f16,q8_0", "--ubatch", "64", "--gen-tokens", "8"});
    CHECK(options.model_path == "m.gguf");
    CHECK((options.prompt_tokens == std::vector<int>{16, 32}));

    const auto cases = arcspot::expand_cases(options);
    CHECK(cases.size() == 12);
    CHECK(cases.front().kv_type == "f16" && cases.back().kv_type == "q8_0");
    CHECK(cases.back().prompt_tokens == 32 && cases.back().parallel == 4);

    CHECK(arcspot::parse_options({"--help"}).help);
    CHECK(rejected({}));
    CHECK(rejected({"--model"}));
    CHECK(rejected({"--model", "m", "--unknown", "1"}));
    CHECK(rejected({"--model", "m", "--prompt-tokens", "16,"}));
    CHECK(rejected({"--model", "m", "--prompt-tokens", "0"}));
    CHECK(rejected({"--model", "m", "--parallel", "2x"}));
    CHECK(rejected({"--model", "m", "--gen-tokens", "1"}));
    CHECK(rejected({"--model", "m", "--kv-type", "q9"}));
    CHECK(rejected({"--model", "m", "--parallel", "8", "--ubatch", "4"}));
}

void test_json() {
    CHECK(arcspot::JsonWriter::quote("a\"b\\c\n") == "\"a\\\"b\\\\c\\u000a\"");

    arcspot::JsonWriter json;
    json.begin_object();
    json.field("number", 0.5);
    json.field("invalid", std::numeric_limits<double>::infinity());
    json.field("samples", std::vector<double>{1, 2.5});
    json.key("empty");
    json.begin_array();
    json.end_array();
    json.end_object();
    CHECK(json.str() ==
          "{\n  \"number\": 0.5,\n  \"invalid\": null,\n  \"samples\": [1, 2.5],\n"
          "  \"empty\": []\n}");
}

void test_case_summary() {
    arcspot::CaseResult result;
    result.config = {100, 11, 2, 512, "f16"};
    result.repetitions.push_back({0.5, 2.0, {0.25, 0.5}, std::vector<double>(10, 0.2), {}});

    const auto s = arcspot::summarize_case(result);
    CHECK(close_to(s.prompt_tokens_per_second.p50, 400));     // 2 * 100 / 0.5
    CHECK(close_to(s.generation_tokens_per_second.p50, 10));  // 2 * (11 - 1) / 2.0
    CHECK(s.ttft_seconds.count == 2 && close_to(s.ttft_seconds.max, 0.5));
    CHECK(s.inter_token_seconds.count == 10);
    CHECK(s.cached_ttft_seconds.count == 0);
}

void test_memory() {
    const auto memory = arcspot::process_memory();
    CHECK(memory.peak_resident_bytes > 0);
}

}  // namespace

int main() {
    test_summary();
    test_options();
    test_json();
    test_case_summary();
    test_memory();
    if (failures == 0) {
        std::puts("all unit tests passed");
    }
    return failures == 0 ? 0 : 1;
}
