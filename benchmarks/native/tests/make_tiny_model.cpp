// Writes a small llama-architecture GGUF with random weights. Its text is
// noise, but it takes the same code path as a real model, which lets the smoke
// test run in CI without a download.

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"

namespace {

constexpr int kEmbedding = 64;
constexpr int kHeads = 2;
constexpr int kLayers = 2;
constexpr int kFeedForward = 128;
constexpr int kVocabulary = 3 + 256;  // unknown, begin, end and one token per byte

struct Builder {
    ggml_context * tensors;
    gguf_context * file;
    std::mt19937 random{7};

    void add(const std::string & name, int columns, int rows = 0) {
        ggml_tensor * tensor = rows > 0
                                   ? ggml_new_tensor_2d(tensors, GGML_TYPE_F32, columns, rows)
                                   : ggml_new_tensor_1d(tensors, GGML_TYPE_F32, columns);
        ggml_set_name(tensor, name.c_str());
        auto * data = static_cast<float *>(tensor->data);
        for (std::int64_t i = 0; i < ggml_nelements(tensor); ++i) {
            // Norm weights are vectors and stay at one.
            data[i] = rows > 0 ? (static_cast<float>(random() % 2001) - 1000.0F) / 10000.0F : 1.0F;
        }
        gguf_add_tensor(file, tensor);
    }
};

void add_vocabulary(gguf_context * file) {
    std::vector<std::string> tokens = {"<unk>", "<s>", "</s>"};
    std::vector<std::int32_t> types = {2, 3, 3};  // unknown, control, control
    for (int byte = 0; byte < 256; ++byte) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", static_cast<unsigned>(byte));
        tokens.push_back(name);
        types.push_back(6);  // byte
    }
    std::vector<const char *> names;
    for (const auto & token : tokens) {
        names.push_back(token.c_str());
    }
    const std::vector<float> scores(tokens.size(), 0.0F);

    gguf_set_val_str(file, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(file, "tokenizer.ggml.tokens", names.data(), names.size());
    gguf_set_arr_data(file, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(file, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(file, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(file, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(file, "tokenizer.ggml.eos_token_id", 2);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: make-tiny-model OUTPUT.gguf\n");
        return 2;
    }

    Builder model{ggml_init({16 * 1024 * 1024, nullptr, false}), gguf_init_empty()};

    gguf_set_val_str(model.file, "general.architecture", "llama");
    gguf_set_val_str(model.file, "general.name", "ARCSPOT random test model");
    gguf_set_val_u32(model.file, "llama.context_length", 512);
    gguf_set_val_u32(model.file, "llama.embedding_length", kEmbedding);
    gguf_set_val_u32(model.file, "llama.block_count", kLayers);
    gguf_set_val_u32(model.file, "llama.feed_forward_length", kFeedForward);
    gguf_set_val_u32(model.file, "llama.attention.head_count", kHeads);
    gguf_set_val_u32(model.file, "llama.rope.dimension_count", kEmbedding / kHeads);
    gguf_set_val_f32(model.file, "llama.attention.layer_norm_rms_epsilon", 1e-5F);
    add_vocabulary(model.file);

    model.add("token_embd.weight", kEmbedding, kVocabulary);
    for (int layer = 0; layer < kLayers; ++layer) {
        const std::string block = "blk." + std::to_string(layer) + ".";
        model.add(block + "attn_norm.weight", kEmbedding);
        for (const char * name : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            model.add(block + name + ".weight", kEmbedding, kEmbedding);
        }
        model.add(block + "ffn_norm.weight", kEmbedding);
        model.add(block + "ffn_gate.weight", kEmbedding, kFeedForward);
        model.add(block + "ffn_up.weight", kEmbedding, kFeedForward);
        model.add(block + "ffn_down.weight", kFeedForward, kEmbedding);
    }
    model.add("output_norm.weight", kEmbedding);
    model.add("output.weight", kEmbedding, kVocabulary);

    const bool written = gguf_write_to_file(model.file, argv[1], false);
    gguf_free(model.file);
    ggml_free(model.tensors);
    if (!written) {
        std::fprintf(stderr, "could not write %s\n", argv[1]);
        return 1;
    }
    return 0;
}
