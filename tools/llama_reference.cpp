// Small llama.cpp oracle: read the original GGUF and save every prompt-token logit.
// Build instructions and the tested llama.cpp revision are in docs/gguf_loading.md.
#include "llama.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef ASTERIA_LLAMA_REVISION
#define ASTERIA_LLAMA_REVISION "unknown"
#endif

static std::string json_string(const std::string &value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

int main(int argc, char **argv) {
    if (argc != 5) {
        std::cerr << "Usage: llama_reference MODEL.gguf PROMPT OUTPUT_PREFIX THREADS\n";
        return 2;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    const auto *vocab = llama_model_get_vocab(model);
    std::string prompt(argv[2]), prefix(argv[3]);
    std::vector<llama_token> tokens(prompt.size() + 32);
    int count = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), false, true);
    if (count < 0) {
        tokens.resize(-count);
        count = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), false, true);
    }
    if (count <= 0) { llama_model_free(model); return 4; }
    tokens.resize(count);
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(256, count);
    cp.n_batch = cp.n_ubatch = std::max(256, count);
    cp.n_threads = cp.n_threads_batch = std::stoi(argv[4]);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return 5; }
#ifdef ASTERIA_USE_LLAMA_BATCH_EXT
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch) return 6;
    for (int i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = i;
        if (index != i || !llama_batch_ext_set_pos(batch, index, &pos) ||
            !llama_batch_ext_set_output_logits(batch, index, true)) return 6;
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 6;
#else
    auto batch = llama_batch_init(count, 0, 1);
    batch.n_tokens = count;
    for (int i = 0; i < count; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = true;
    }
    if (llama_decode(ctx, batch) != 0) return 6;
#endif
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::ofstream out(prefix + ".logits.bin", std::ios::binary);
    int32_t n_tokens = count;
    out.write(reinterpret_cast<const char *>(&n_tokens), sizeof(n_tokens));
    out.write(reinterpret_cast<const char *>(&n_vocab), sizeof(n_vocab));
    for (int i = 0; i < count; ++i) {
        auto *logits = llama_get_logits_ith(ctx, i);
        if (!logits) return 7;
        out.write(reinterpret_cast<const char *>(logits), n_vocab * sizeof(float));
    }
    std::ofstream ids(prefix + ".tokens.json");
    ids << "[";
    for (int i = 0; i < count; ++i) ids << (i ? ", " : "") << tokens[i];
    ids << "]\n";
    std::ofstream metadata(prefix + ".metadata.json");
    metadata << "{\n  \"engine\": \"llama.cpp\",\n  \"revision\": " << json_string(ASTERIA_LLAMA_REVISION)
             << ",\n  \"gguf_path\": " << json_string(std::filesystem::absolute(argv[1]).string())
             << ",\n  \"gguf_bytes\": " << std::filesystem::file_size(argv[1])
             << ",\n  \"prompt\": " << json_string(prompt)
             << ",\n  \"threads\": " << cp.n_threads
             << ",\n  \"kv_cache_dtype\": \"F32\",\n  \"flash_attention\": false,\n  \"gpu_layers\": 0\n}\n";
    bool ok = bool(out) && bool(ids) && bool(metadata);
    std::cout << "tokens=" << count << " vocab=" << n_vocab << "\n";
#ifdef ASTERIA_USE_LLAMA_BATCH_EXT
    llama_batch_ext_free(batch);
#else
    llama_batch_free(batch);
#endif
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 8;
}
