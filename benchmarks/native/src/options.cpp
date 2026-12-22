#include "options.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>

namespace arcspot {
namespace {

int parse_int(const std::string & flag, const std::string & text, int minimum) {
    int value = 0;
    const char * end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc() || result.ptr != end || value < minimum) {
        throw UsageError(flag + " expects an integer of at least " + std::to_string(minimum) +
                         ", got '" + text + "'");
    }
    return value;
}

std::vector<std::string> split(const std::string & text) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (true) {
        const auto comma = text.find(',', start);
        parts.push_back(text.substr(start, comma - start));
        if (comma == std::string::npos) {
            return parts;
        }
        start = comma + 1;
    }
}

std::vector<int> parse_int_list(const std::string & flag, const std::string & text) {
    std::vector<int> values;
    for (const auto & part : split(text)) {
        values.push_back(parse_int(flag, part, 1));
    }
    return values;
}

std::vector<std::string> parse_kv_types(const std::string & flag, const std::string & text) {
    static const std::vector<std::string> known = {"f32", "f16", "q8_0", "q4_0"};
    auto values = split(text);
    for (const auto & value : values) {
        if (std::find(known.begin(), known.end(), value) == known.end()) {
            throw UsageError(flag + " accepts f32, f16, q8_0 and q4_0, got '" + value + "'");
        }
    }
    return values;
}

}  // namespace

Options parse_options(const std::vector<std::string> & args) {
    Options options;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string & flag = args[i];
        if (flag == "--help" || flag == "-h") {
            options.help = true;
            return options;
        }

        const auto value = [&]() -> const std::string & {
            if (i + 1 >= args.size()) {
                throw UsageError(flag + " needs a value");
            }
            return args[++i];
        };

        if (flag == "--model" || flag == "-m") {
            options.model_path = value();
        } else if (flag == "--output" || flag == "-o") {
            options.output_path = value();
        } else if (flag == "--hardware") {
            options.hardware = value();
        } else if (flag == "--prompt-tokens") {
            options.prompt_tokens = parse_int_list(flag, value());
        } else if (flag == "--parallel") {
            options.parallel = parse_int_list(flag, value());
        } else if (flag == "--ubatch") {
            options.ubatch = parse_int_list(flag, value());
        } else if (flag == "--kv-type") {
            options.kv_types = parse_kv_types(flag, value());
        } else if (flag == "--gen-tokens") {
            // One token gives no interval, so there would be no decode rate.
            options.gen_tokens = parse_int(flag, value(), 2);
        } else if (flag == "--repetitions") {
            options.repetitions = parse_int(flag, value(), 1);
        } else if (flag == "--warmup") {
            options.warmup = parse_int(flag, value(), 0);
        } else if (flag == "--threads") {
            options.threads = parse_int(flag, value(), 1);
        } else if (flag == "--gpu-layers") {
            options.gpu_layers = parse_int(flag, value(), 0);
        } else {
            throw UsageError("unknown option '" + flag + "'");
        }
    }

    if (options.model_path.empty()) {
        throw UsageError("--model is required");
    }

    // Each decode step submits one token per sequence in a single batch.
    const int widest = *std::max_element(options.parallel.begin(), options.parallel.end());
    const int narrowest = *std::min_element(options.ubatch.begin(), options.ubatch.end());
    if (widest > narrowest) {
        throw UsageError("--parallel cannot be larger than --ubatch");
    }
    return options;
}

std::vector<Case> expand_cases(const Options & options) {
    std::vector<Case> cases;
    for (const auto & kv_type : options.kv_types) {
        for (const int ubatch : options.ubatch) {
            for (const int prompt : options.prompt_tokens) {
                for (const int parallel : options.parallel) {
                    cases.push_back({prompt, options.gen_tokens, parallel, ubatch, kv_type});
                }
            }
        }
    }
    return cases;
}

std::string usage() {
    return R"(Usage: arcspot-llama-bench --model FILE.gguf [options]

Measures llama.cpp inference in-process, without HTTP or a gateway.
Options that take a list measure every combination of the values.

  -m, --model FILE         GGUF model (required)
  -o, --output FILE        write the JSON report here
      --prompt-tokens LIST prompt length per sequence        (default 128,512)
      --gen-tokens N       tokens generated per sequence     (default 64)
      --parallel LIST      sequences decoded together        (default 1,4)
      --ubatch LIST        prompt tokens per physical batch  (default 512)
      --kv-type LIST       KV cache type: f32,f16,q8_0,q4_0  (default f16)
      --repetitions N      measured repetitions per case     (default 5)
      --warmup N           discarded repetitions per case    (default 1)
      --threads N          CPU threads (default: hardware threads, at most 8)
      --gpu-layers N       layers offloaded to a GPU build   (default 0)
      --hardware TEXT      hardware label stored in the report
)";
}

}  // namespace arcspot
