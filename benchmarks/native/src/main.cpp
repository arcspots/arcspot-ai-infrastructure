#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"
#include "options.hpp"
#include "report.hpp"
#include "runner.hpp"

namespace {

// llama.cpp logs every load step; only problems are useful here.
void log_problems(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
    Backend(const Backend &) = delete;
    Backend & operator=(const Backend &) = delete;
};

int run(const arcspot::Options & options) {
    // Opened first, so that a wrong path fails before a long measurement.
    std::ofstream output;
    if (!options.output_path.empty()) {
        output.open(options.output_path, std::ios::binary);
        if (!output) {
            throw std::runtime_error("cannot write to '" + options.output_path + "'");
        }
    }

    llama_log_set(log_problems, nullptr);
    const Backend backend;
    arcspot::Runner runner(options);

    std::printf("%s | %d threads | %d GPU layers | median of %d repetitions\n\n%s",
                runner.model_info().description.c_str(), runner.threads(), options.gpu_layers,
                options.repetitions, arcspot::table_header().c_str());
    std::fflush(stdout);

    std::vector<arcspot::CaseResult> results;
    for (const auto & config : arcspot::expand_cases(options)) {
        results.push_back(runner.run(config));
        std::fputs(arcspot::table_row(results.back()).c_str(), stdout);
        std::fflush(stdout);
    }

    if (output.is_open()) {
        output << arcspot::json_report(options, runner.model_info(), runner.threads(), results);
        output.close();
        if (!output) {
            throw std::runtime_error("could not finish writing '" + options.output_path + "'");
        }
        std::printf("\nJSON report saved: %s\n", options.output_path.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto options =
            arcspot::parse_options(std::vector<std::string>(argv + 1, argv + argc));
        if (options.help) {
            std::fputs(arcspot::usage().c_str(), stdout);
            return 0;
        }
        return run(options);
    } catch (const arcspot::UsageError & error) {
        std::fprintf(stderr, "error: %s\n\n%s", error.what(), arcspot::usage().c_str());
        return 2;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
