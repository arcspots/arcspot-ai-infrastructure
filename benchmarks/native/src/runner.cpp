#include "runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

namespace arcspot {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct ContextDeleter {
    void operator()(llama_context * ctx) const { llama_free(ctx); }
};
struct BatchDeleter {
    void operator()(llama_batch_ext * batch) const { llama_batch_ext_free(batch); }
};

ggml_type kv_ggml_type(const std::string & name) {
    if (name == "f32") return GGML_TYPE_F32;
    if (name == "f16") return GGML_TYPE_F16;
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    throw std::invalid_argument("unsupported KV cache type: " + name);
}

// Runs one benchmark case on its own context.
class Session {
public:
    Session(llama_model * model, const Case & config, int threads,
            std::vector<std::vector<llama_token>> prompts)
        : prompts_(std::move(prompts)),
          gen_tokens_(config.gen_tokens),
          ubatch_(config.ubatch),
          n_vocab_(llama_vocab_n_tokens(llama_model_get_vocab(model))) {
        const auto sequences = static_cast<std::uint32_t>(config.parallel);
        const auto needed = static_cast<std::uint32_t>(config.prompt_tokens + config.gen_tokens);

        auto params = llama_context_default_params();
        params.n_ctx = sequences * ((needed + 255) / 256 * 256);
        // Logical and physical batch are equal, so every call computes exactly
        // one physical batch and a first token is seen as soon as it exists.
        params.n_batch = static_cast<std::uint32_t>(config.ubatch);
        params.n_ubatch = params.n_batch;
        params.n_seq_max = sequences;
        params.n_outputs_max = sequences;
        params.n_threads = threads;
        params.n_threads_batch = threads;
        params.type_k = kv_ggml_type(config.kv_type);
        params.type_v = params.type_k;
        params.offload_kqv = true;
        params.no_perf = true;
        // The sequences share no prefix, so each one gets its own KV stream.
        params.kv_unified = false;

        ctx_.reset(llama_init_from_model(model, params));
        if (!ctx_) {
            throw std::runtime_error("could not create a context for this configuration");
        }
        if (llama_n_ctx_seq(ctx_.get()) < needed) {
            throw std::runtime_error("the context is too small for the prompt and output");
        }
        batch_.reset(llama_batch_ext_init(ctx_.get()));
        if (!batch_) {
            throw std::runtime_error("could not allocate a batch");
        }
    }

    Repetition repeat() {
        Repetition result;
        auto * memory = llama_get_memory(ctx_.get());
        llama_memory_clear(memory, false);

        next_.assign(prompts_.size(), 0);
        auto start = Clock::now();
        result.ttft_seconds = prefill(0, start);
        result.prefill_seconds = seconds_since(start);

        // The prefill already produced the first token of every sequence.
        const auto prompt_length = static_cast<llama_pos>(prompts_.front().size());
        start = Clock::now();
        for (int step = 0; step + 1 < gen_tokens_; ++step) {
            const auto step_start = Clock::now();
            decode_step(prompt_length + step);
            result.step_seconds.push_back(seconds_since(step_start));
        }
        result.decode_seconds = seconds_since(start);

        // Same prompts again with the KV cache in place: only the last prompt
        // token is computed, which is the best case for prefix reuse.
        bool reusable = true;
        for (std::size_t s = 0; s < prompts_.size(); ++s) {
            reusable = llama_memory_seq_rm(memory, static_cast<llama_seq_id>(s),
                                           prompt_length - 1, -1) && reusable;
        }
        if (reusable) {
            result.cached_ttft_seconds = prefill(prompts_.front().size() - 1, Clock::now());
        }
        return result;
    }

    std::uint32_t context_per_sequence() const { return llama_n_ctx_seq(ctx_.get()); }

    // Serialized KV cells of all sequences, a public-API measure of how much
    // cache the stored prompt tokens take.
    std::uint64_t kv_state_bytes() {
        std::uint64_t bytes = 0;
        for (std::size_t s = 0; s < prompts_.size(); ++s) {
            bytes += llama_state_seq_get_size(ctx_.get(), static_cast<llama_seq_id>(s));
        }
        return bytes;
    }

private:
    void add_token(std::size_t sequence, llama_token token, llama_pos position, bool output) {
        auto * batch = batch_.get();
        const auto index =
            llama_batch_ext_add_token(batch, static_cast<llama_seq_id>(sequence), token);
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position) ||
            !llama_batch_ext_set_output_logits(batch, index, output)) {
            throw std::runtime_error("could not add a token to the batch");
        }
        if (output) {
            outputs_.push_back({index, sequence});
        }
        ++batch_size_;
    }

    // Computes the batch and picks the next token of each sequence that asked
    // for output.
    void compute() {
        const int status =
            llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
        if (status != 0) {
            throw std::runtime_error("llama_process failed with status " + std::to_string(status));
        }
        // GPU backends return before the work is done.
        llama_synchronize(ctx_.get());

        for (const auto & output : outputs_) {
            const float * logits = llama_get_logits_ith(ctx_.get(), output.batch_index);
            if (logits == nullptr) {
                throw std::runtime_error("no logits for a requested output");
            }
            next_[output.sequence] =
                static_cast<llama_token>(std::max_element(logits, logits + n_vocab_) - logits);
        }
    }

    void reset_batch() {
        llama_batch_ext_clear(batch_.get());
        outputs_.clear();
        batch_size_ = 0;
    }

    // Processes the prompts from position `first` in submission order and
    // returns when each sequence got its first token.
    std::vector<double> prefill(std::size_t first, Clock::time_point start) {
        std::vector<double> ttft(prompts_.size());
        const auto flush = [&] {
            compute();
            const double elapsed = seconds_since(start);
            for (const auto & output : outputs_) {
                ttft[output.sequence] = elapsed;
            }
            reset_batch();
        };

        reset_batch();
        for (std::size_t s = 0; s < prompts_.size(); ++s) {
            for (std::size_t i = first; i < prompts_[s].size(); ++i) {
                add_token(s, prompts_[s][i], static_cast<llama_pos>(i), i + 1 == prompts_[s].size());
                if (batch_size_ == ubatch_) {
                    flush();
                }
            }
        }
        if (batch_size_ > 0) {
            flush();
        }
        return ttft;
    }

    void decode_step(llama_pos position) {
        reset_batch();
        for (std::size_t s = 0; s < next_.size(); ++s) {
            add_token(s, next_[s], position, true);
        }
        compute();
    }

    struct Output {
        std::int32_t batch_index;
        std::size_t sequence;
    };

    std::vector<std::vector<llama_token>> prompts_;
    int gen_tokens_;
    int ubatch_;
    int n_vocab_;
    std::unique_ptr<llama_context, ContextDeleter> ctx_;
    std::unique_ptr<llama_batch_ext, BatchDeleter> batch_;
    std::vector<Output> outputs_;
    std::vector<llama_token> next_;
    int batch_size_ = 0;
};

}  // namespace

Runner::Runner(const Options & options)
    : warmup_(options.warmup), repetitions_(options.repetitions) {
    threads_ = options.threads > 0
                   ? options.threads
                   : static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1U, 8U));

    auto params = llama_model_default_params();
    params.n_gpu_layers = options.gpu_layers;

    const auto start = Clock::now();
    model_.reset(llama_model_load_from_file(options.model_path.c_str(), params));
    if (!model_) {
        throw std::runtime_error("could not load the model '" + options.model_path + "'");
    }
    info_.load_seconds = seconds_since(start);
    info_.memory_after_load = process_memory();

    // Only the file name is reported: a full path can reveal a user name.
    info_.file = std::filesystem::path(options.model_path).filename().string();
    char description[128] = {};
    llama_model_desc(model_.get(), description, sizeof(description));
    info_.description = description;
    info_.parameters = llama_model_n_params(model_.get());
    info_.size_bytes = llama_model_size(model_.get());
    info_.layers = llama_model_n_layer(model_.get());
    info_.trained_context = llama_model_n_ctx_train(model_.get());

    const auto * vocab = llama_model_get_vocab(model_.get());
    for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
        if (!llama_vocab_is_control(vocab, token) && !llama_vocab_is_eog(vocab, token)) {
            usable_tokens_.push_back(token);
        }
    }
    if (usable_tokens_.empty()) {
        throw std::runtime_error("the model vocabulary has no ordinary tokens");
    }
}

std::vector<std::vector<llama_token>> Runner::make_prompts(const Case & config) const {
    // mt19937 output is fixed by the C++ standard, so every platform measures
    // the same tokens. The modulo bias does not matter here.
    std::mt19937 random(42);
    std::vector<std::vector<llama_token>> prompts(static_cast<std::size_t>(config.parallel));
    for (auto & prompt : prompts) {
        for (int i = 0; i < config.prompt_tokens; ++i) {
            prompt.push_back(usable_tokens_[random() % usable_tokens_.size()]);
        }
    }
    return prompts;
}

CaseResult Runner::run(const Case & config) {
    if (config.prompt_tokens + config.gen_tokens > info_.trained_context) {
        throw std::runtime_error("prompt and output exceed the model's trained context of " +
                                 std::to_string(info_.trained_context) + " tokens");
    }

    Session session(model_.get(), config, threads_, make_prompts(config));
    for (int i = 0; i < warmup_; ++i) {
        session.repeat();
    }

    CaseResult result;
    result.config = config;
    for (int i = 0; i < repetitions_; ++i) {
        result.repetitions.push_back(session.repeat());
    }
    result.context_per_sequence = session.context_per_sequence();
    result.kv_state_bytes = session.kv_state_bytes();
    result.memory = process_memory();
    return result;
}

}  // namespace arcspot
