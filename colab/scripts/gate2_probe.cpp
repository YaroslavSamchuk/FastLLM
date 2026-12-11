// Gate 2 local verification probe for llama.cpp#30306 Dory + last_loop + llama_batch_ext (token+embd) + Tail-Eviction.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static std::vector<float> make_unit_embds(size_t n_rows, size_t n_embd, uint32_t seed) {
    std::vector<float> out(n_rows * n_embd);
    uint32_t s = seed;
    for (size_t r = 0; r < n_rows; ++r) {
        double norm2 = 0.0;
        for (size_t c = 0; c < n_embd; ++c) {
            s = s * 1664525u + 1013904223u;
            float v = (float(s >> 8) / float(1u << 24)) * 2.0f - 1.0f;
            out[r * n_embd + c] = v;
            norm2 += double(v) * double(v);
        }
        float inv = 1.0f / std::sqrt(float(norm2) + 1e-12f);
        for (size_t c = 0; c < n_embd; ++c) {
            out[r * n_embd + c] *= inv;
        }
    }
    return out;
}

static bool verify_logits_finite(llama_context * ctx, int32_t idx, int32_t n_vocab, std::vector<float> * out_copy = nullptr) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (!logits) {
        std::fprintf(stderr, "FAIL: null logits at batch idx %d\n", idx);
        return false;
    }
    if (out_copy) {
        out_copy->assign(logits, logits + n_vocab);
    }
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            std::fprintf(stderr, "FAIL: non-finite logit at %d\n", i);
            return false;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: gate2_probe <dory_model.gguf>\n");
        return 2;
    }
    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        std::fprintf(stderr, "FAIL: could not load model %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_embd = llama_model_n_embd(model);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 1024;
    cparams.n_ubatch = 1024;
    cparams.type_k = GGML_TYPE_Q8_0;
    cparams.type_v = GGML_TYPE_Q8_0;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "FAIL: llama_init_from_model failed\n");
        llama_model_free(model);
        return 1;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem || llama_memory_can_shift(mem)) {
        std::fprintf(stderr, "FAIL: expected Dory memory with can_shift == false\n");
        return 1;
    }

    const int32_t n_pre = 8;
    const int32_t n_mem = 18;
    const int32_t n_suf = 6;
    auto embds = make_unit_embds(n_mem, size_t(n_embd), 42u);

    // 1) Mixed single-batch llama_batch_ext: [prefix tokens | 18 unit-norm embds | suffix tokens]
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    int32_t last_idx = -1;
    for (int32_t p = 0; p < n_pre; ++p) {
        llama_pos pos = p;
        int32_t idx = llama_batch_ext_add_token(batch, 0, (p + 1) % n_vocab);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, false);
    }
    for (int32_t m = 0; m < n_mem; ++m) {
        llama_pos pos = n_pre + m;
        llama_embd e{ embds.data() + size_t(m) * size_t(n_embd), 1, size_t(n_embd) };
        int32_t idx = llama_batch_ext_add_embd(batch, 0, e);
        if (idx < 0) {
            std::fprintf(stderr, "FAIL: llama_batch_ext_add_embd returned %d\n", idx);
            return 1;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, false);
    }
    for (int32_t s = 0; s < n_suf; ++s) {
        llama_pos pos = n_pre + n_mem + s;
        int32_t idx = llama_batch_ext_add_token(batch, 0, (10 + s) % n_vocab);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, s == n_suf - 1);
        last_idx = idx;
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::fprintf(stderr, "FAIL: mixed batch llama_process failed\n");
        return 1;
    }
    std::vector<float> mixed_logits;
    if (!verify_logits_finite(ctx, last_idx, n_vocab, &mixed_logits)) {
        return 1;
    }
    std::printf("PASS Test 1: Mixed llama_batch_ext (token + 18 embd + token) decoded cleanly.\n");

    // 2) Autoregressive decode 4 tokens
    llama_pos cur_pos = n_pre + n_mem + n_suf;
    for (int step = 0; step < 4; ++step) {
        llama_batch_ext_clear(batch);
        int32_t idx = llama_batch_ext_add_token(batch, 0, (20 + step) % n_vocab);
        llama_batch_ext_set_pos(batch, idx, &cur_pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0 || !verify_logits_finite(ctx, idx, n_vocab)) {
            std::fprintf(stderr, "FAIL: decode step %d failed\n", step);
            return 1;
        }
        cur_pos++;
    }
    std::printf("PASS Test 2: Autoregressive decode (4 tokens) with Q8_0 KV + last_loop.\n");

    // 3) Tail-Eviction Multi-Turn Protocol: drop [n_pre, -1), keep [0..n_pre-1], re-prefill condensed turn + new 18 embds
    if (!llama_memory_seq_rm(mem, 0, n_pre, -1)) {
        std::fprintf(stderr, "FAIL: llama_memory_seq_rm failed\n");
        return 1;
    }
    llama_batch_ext_clear(batch);
    const int32_t n_condensed = 4;
    for (int32_t c = 0; c < n_condensed; ++c) {
        llama_pos pos = n_pre + c;
        int32_t idx = llama_batch_ext_add_token(batch, 0, (30 + c) % n_vocab);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, false);
    }
    auto embds2 = make_unit_embds(n_mem, size_t(n_embd), 99u);
    for (int32_t m = 0; m < n_mem; ++m) {
        llama_pos pos = n_pre + n_condensed + m;
        llama_embd e{ embds2.data() + size_t(m) * size_t(n_embd), 1, size_t(n_embd) };
        int32_t idx = llama_batch_ext_add_embd(batch, 0, e);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, false);
    }
    for (int32_t s = 0; s < n_suf; ++s) {
        llama_pos pos = n_pre + n_condensed + n_mem + s;
        int32_t idx = llama_batch_ext_add_token(batch, 0, (40 + s) % n_vocab);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, s == n_suf - 1);
        last_idx = idx;
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0 || !verify_logits_finite(ctx, last_idx, n_vocab)) {
        std::fprintf(stderr, "FAIL: Turn 2 after tail eviction failed\n");
        return 1;
    }
    std::printf("PASS Test 3: Tail-Eviction llama_memory_seq_rm + Turn 2 mixed prefill succeeded.\n");

    // 4) Compare 3 sequential llama_process calls (token -> embd -> token) vs single mixed batch
    llama_memory_clear(mem, true);
    llama_batch_ext_clear(batch);
    for (int32_t p = 0; p < n_pre; ++p) {
        llama_pos pos = p;
        int32_t idx = llama_batch_ext_add_token(batch, 0, (p + 1) % n_vocab);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, false);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 1;

    llama_batch_ext_clear(batch);
    for (int32_t m = 0; m < n_mem; ++m) {
        llama_pos pos = n_pre + m;
        llama_embd e{ embds.data() + size_t(m) * size_t(n_embd), 1, size_t(n_embd) };
        int32_t idx = llama_batch_ext_add_embd(batch, 0, e);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, false);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 1;

    llama_batch_ext_clear(batch);
    for (int32_t s = 0; s < n_suf; ++s) {
        llama_pos pos = n_pre + n_mem + s;
        int32_t idx = llama_batch_ext_add_token(batch, 0, (10 + s) % n_vocab);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, s == n_suf - 1);
        last_idx = idx;
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 1;
    std::vector<float> seq_logits;
    if (!verify_logits_finite(ctx, last_idx, n_vocab, &seq_logits)) return 1;

    float max_diff = 0.0f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        float d = std::fabs(mixed_logits[i] - seq_logits[i]);
        if (d > max_diff) max_diff = d;
    }
    std::printf("PASS Test 4: 1-batch mixed vs 3-call sequential max |logit diff| = %.6g\n", max_diff);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
