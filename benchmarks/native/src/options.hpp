#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace arcspot {

struct Options {
    std::string model_path;
    std::string output_path;
    std::string hardware = "Not specified";
    std::vector<int> prompt_tokens = {128, 512};
    std::vector<int> parallel = {1, 4};
    std::vector<int> ubatch = {512};
    std::vector<std::string> kv_types = {"f16"};
    int gen_tokens = 64;
    int repetitions = 5;
    int warmup = 1;
    int threads = 0;  // 0 selects a default from the hardware
    int gpu_layers = 0;
    bool help = false;
};

// One point of the measurement grid.
struct Case {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    int parallel = 0;
    int ubatch = 0;
    std::string kv_type;
};

class UsageError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

Options parse_options(const std::vector<std::string> & args);
std::vector<Case> expand_cases(const Options & options);
std::string usage();

}  // namespace arcspot
