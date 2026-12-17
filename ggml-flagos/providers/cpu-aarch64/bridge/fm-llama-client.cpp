// libflagos-fm-llama: llama.cpp prefill for a FlagMega process, through llama.cpp's public API only.
//
// FlagMega (Python, ctypes) owns decode. This library loads the GGUF with every weight on the cpu-aarch64 device
// (FlagOS:CPU-AArch64), hands FlagMega's rdata pool to the provider first (flagos_cpu_aarch64_attach_pool, with
// FLAGOS_CPU_AARCH64_SHARE_MAP describing that image), so the process holds one copy of the weights. A prefill runs one
// batch at the positions after what sequence 0 holds; the state of sequence 0 (attention KV + recurrent state) comes
// out through llama_state_seq_get_data_ext in llama.cpp's own state format, which the caller parses.
//
// Environment: GGML_BACKEND_PATH must name libggml-flagos (llama.cpp loads out-of-tree backends from it).

#include "llama.h"

#include "ggml-backend.h"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct client {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    double          load_seconds = 0.0;
    std::vector<llama_model_tensor_buft_override> overrides;
};

bool g_open = false;

void set_error(char * err, size_t len, const std::string & msg) {
    if (err != nullptr && len > 0) {
        std::snprintf(err, len, "%s", msg.c_str());
    }
}

ggml_backend_dev_t provider_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (std::strncmp(ggml_backend_dev_name(d), "FlagOS:CPU-AArch64", 18) == 0) {
            return d;
        }
    }
    return nullptr;
}

}  // namespace

extern "C" {

// pool/pool_size: FlagMega's rdata pool (NULL: the provider maps the share map's image file itself).
void * fmc_open(const char * gguf, int threads, int ctx_max, const char * kv_type, void * pool, size_t pool_size,
                char * err, size_t err_len) {
    if (g_open) {
        set_error(err, err_len, "fmc_open: a client is already open in this process");
        return nullptr;
    }
    if (gguf == nullptr || threads <= 0 || ctx_max <= 0) {
        set_error(err, err_len, "fmc_open: invalid arguments");
        return nullptr;
    }
    const char * backend_path = std::getenv("GGML_BACKEND_PATH");
    if (backend_path == nullptr || *backend_path == '\0') {
        set_error(err, err_len, "fmc_open: GGML_BACKEND_PATH must name libggml-flagos");
        return nullptr;
    }
    // the ggml-cpu module sits next to this library; ggml_backend_load_all() (also run by llama_backend_init() when
    // nothing is registered) searches the executable's directory, which is the Python interpreter's here. Loading
    // first from this directory registers ggml-cpu before ggml-flagos (GGML_BACKEND_PATH), so the provider finds
    // the ggml-cpu GEMM kernels, and llama_backend_init() then loads nothing a second time.
    Dl_info self {};
    std::string dir;
    if (dladdr(reinterpret_cast<void *>(&fmc_open), &self) != 0 && self.dli_fname != nullptr) {
        dir = self.dli_fname;
        dir = dir.substr(0, dir.find_last_of('/') == std::string::npos ? 0 : dir.find_last_of('/'));
    }
    ggml_backend_load_all_from_path(dir.empty() ? nullptr : dir.c_str());
    llama_backend_init();
    ggml_backend_dev_t dev = provider_device();
    if (dev == nullptr) {
        set_error(err, err_len, "fmc_open: no FlagOS:CPU-AArch64 device (GGML_BACKEND_PATH, FLAGOS_CPU_AARCH64_DISABLE?)");
        return nullptr;
    }
    if (pool != nullptr) {
        void * h      = dlopen(backend_path, RTLD_NOW | RTLD_NOLOAD);
        using attach_t = bool (*)(void *, size_t);
        auto attach   = h != nullptr ? reinterpret_cast<attach_t>(dlsym(h, "flagos_cpu_aarch64_attach_pool")) : nullptr;
        if (attach == nullptr || !attach(pool, pool_size)) {
            set_error(err, err_len, "fmc_open: flagos_cpu_aarch64_attach_pool failed (FLAGOS_CPU_AARCH64_SHARE_MAP set "
                                    "and describing this rdata image?)");
            return nullptr;
        }
    }

    auto * c = new client();
    // every weight on the provider's buffer type: the ones the share map lists land in the rdata pool
    c->overrides.push_back({ ".*", ggml_backend_dev_buffer_type(dev) });
    c->overrides.push_back({ nullptr, nullptr });

    llama_model_params mp     = llama_model_default_params();
    mp.n_gpu_layers           = 999;
    mp.tensor_buft_overrides  = c->overrides.data();
    mp.use_extra_bufts        = false;  // a repacked copy would be a second copy of the weights
    mp.load_mode              = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode              = LLAMA_LAZY_MODE_OFF;
    mp.load_mtp               = false;
    const auto t0             = std::chrono::steady_clock::now();
    c->model                  = llama_model_load_from_file(gguf, mp);
    if (c->model == nullptr) {
        set_error(err, err_len, std::string("fmc_open: failed to load ") + gguf);
        delete c;
        return nullptr;
    }
    const bool bf16           = kv_type != nullptr && std::strcmp(kv_type, "bf16") == 0;
    llama_context_params cp   = llama_context_default_params();
    cp.n_ctx                  = uint32_t(ctx_max);
    cp.n_batch                = uint32_t(ctx_max) > 512u ? uint32_t(ctx_max) : 512u;
    cp.n_seq_max              = 1;
    cp.n_rs_seq               = 0;
    cp.n_threads              = threads;
    cp.n_threads_batch        = threads;
    cp.type_k                 = bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F16;
    cp.type_v                 = cp.type_k;
    cp.flash_attn_type        = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // V rows, not the transposed V layout
    c->ctx                    = llama_init_from_model(c->model, cp);
    if (c->ctx == nullptr) {
        set_error(err, err_len, "fmc_open: failed to create the llama context");
        llama_model_free(c->model);
        delete c;
        return nullptr;
    }
    c->load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    g_open          = true;
    return c;
}

double fmc_load_seconds(void * h) {
    return h != nullptr ? static_cast<client *>(h)->load_seconds : 0.0;
}

// Model metadata value by key (llama_model_meta_val_str); returns its length, or -1 when absent.
int32_t fmc_meta(void * h, const char * key, char * buf, size_t len) {
    return llama_model_meta_val_str(static_cast<client *>(h)->model, key, buf, len);
}

// Layer count of the model (without MTP layers).
int32_t fmc_n_layer(void * h) {
    return llama_model_n_layer(static_cast<client *>(h)->model);
}

// Bytes of the per-cell extension in the attention cache's state metadata (llama_kv_cell_ext: x, y, tok) for models
// whose cells carry one (M-RoPE / IMROPE), else 0.
int fmc_cell_ext_bytes(void * h) {
    const auto rope = llama_model_rope_type(static_cast<client *>(h)->model);
    return rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE ? 12 : 0;
}

}  // extern "C"

namespace {

// One batch of tokens at positions base.. of sequence 0; rows with want_logits(i) produce logits. Returns 0, or
// fills err.
template <typename F>
int run_batch(client * c, const int32_t * tokens, size_t n, llama_pos base, F want_logits, const char * what, char * err,
              size_t err_len) {
    if (size_t(base) + n > size_t(llama_n_ctx(c->ctx))) {
        set_error(err, err_len, std::string(what) + ": the sequence exceeds the context capacity");
        return -1;
    }
    const int32_t     n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(c->model));
    llama_batch_ext * batch   = llama_batch_ext_init(c->ctx);
    if (batch == nullptr) {
        set_error(err, err_len, std::string(what) + ": llama_batch_ext_init failed");
        return -1;
    }
    for (size_t i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab) {
            llama_batch_ext_free(batch);
            set_error(err, err_len, std::string(what) + ": token id out of range");
            return -1;
        }
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        llama_pos     pos = base + llama_pos(i);
        if (idx != int32_t(i) || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, want_logits(i))) {
            llama_batch_ext_free(batch);
            set_error(err, err_len, std::string(what) + ": batch construction failed (more than n_batch tokens?)");
            return -1;
        }
    }
    const int32_t rc = llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        set_error(err, err_len, std::string(what) + ": llama_process failed with code " + std::to_string(rc));
        return -1;
    }
    return 0;
}

llama_pos seq_end(client * c) {
    return llama_memory_seq_pos_max(llama_get_memory(c->ctx), 0) + 1;
}

}  // namespace

extern "C" {

// One batch at the positions after sequence 0's end (incremental != 0), or at 0.. after clearing the memory. No
// logits: FlagMega computes the last prompt token itself. Returns the prefill seconds, or a negative value with err.
double fmc_prefill(void * h, const int32_t * tokens, size_t n, int incremental, char * err, size_t err_len) {
    auto * c = static_cast<client *>(h);
    if (c == nullptr || tokens == nullptr || n == 0) {
        set_error(err, err_len, "fmc_prefill: invalid arguments");
        return -1.0;
    }
    llama_pos base = 0;
    if (incremental) {
        base = seq_end(c);
    } else {
        llama_memory_clear(llama_get_memory(c->ctx), true);
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (run_batch(c, tokens, n, base, [](size_t) { return false; }, "fmc_prefill", err, err_len) != 0) {
        return -1.0;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Teacher-forced scoring of tokens at positions base.. (base 0 clears the memory, otherwise sequence 0 must hold
// exactly base positions). For each i with targets[i] >= 0: out_lp[i] = log p(targets[i]), and with k > 0 the top-k
// ids/log-probs at out_ids/out_lps[i*k ..]; other rows get NaN. Returns 0, or -1 with err.
int fmc_score(void * h, const int32_t * tokens, size_t n, size_t base, const int32_t * targets, int k, float * out_lp,
              int32_t * out_ids, float * out_lps, char * err, size_t err_len) {
    auto * c = static_cast<client *>(h);
    if (c == nullptr || tokens == nullptr || targets == nullptr || out_lp == nullptr || n == 0 || k < 0 ||
        (k > 0 && (out_ids == nullptr || out_lps == nullptr))) {
        set_error(err, err_len, "fmc_score: invalid arguments");
        return -1;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(c->model));
    if (k > n_vocab) {
        set_error(err, err_len, "fmc_score: k exceeds the vocabulary");
        return -1;
    }
    for (size_t i = 0; i < n; ++i) {
        if (targets[i] >= n_vocab) {
            set_error(err, err_len, "fmc_score: target id out of range");
            return -1;
        }
    }
    if (base == 0) {
        llama_memory_clear(llama_get_memory(c->ctx), true);
    } else if (size_t(seq_end(c)) != base) {
        set_error(err, err_len, "fmc_score: memory holds " + std::to_string(seq_end(c)) + " positions, caller expects " +
                                    std::to_string(base));
        return -1;
    }
    if (run_batch(c, tokens, n, llama_pos(base), [&](size_t i) { return targets[i] >= 0; }, "fmc_score", err,
                  err_len) != 0) {
        return -1;
    }
    std::vector<int32_t> order(static_cast<size_t>(n_vocab));
    for (size_t i = 0; i < n; ++i) {
        out_lp[i] = std::numeric_limits<float>::quiet_NaN();
        if (targets[i] < 0) {
            continue;
        }
        const float * logits = llama_get_logits_ith(c->ctx, int32_t(i));
        if (logits == nullptr) {
            set_error(err, err_len, "fmc_score: missing logits for row " + std::to_string(i));
            return -1;
        }
        double mx = -INFINITY;
        for (int32_t v = 0; v < n_vocab; ++v) {
            mx = std::max(mx, double(logits[v]));
        }
        double sum = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            sum += std::exp(double(logits[v]) - mx);
        }
        const double lse = mx + std::log(sum);
        out_lp[i]        = float(logits[targets[i]] - lse);
        if (k > 0) {
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(),
                              [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
            for (int j = 0; j < k; ++j) {
                out_ids[i * size_t(k) + size_t(j)] = order[size_t(j)];
                out_lps[i * size_t(k) + size_t(j)] = float(logits[order[size_t(j)]] - lse);
            }
        }
    }
    return 0;
}

// Greedy generation: clears the memory, prefills the prompt, decodes up to max_new tokens into out, stopping after a
// stop id. Returns the number of tokens, or -1 with err.
int fmc_generate(void * h, const int32_t * prompt, size_t n_prompt, int max_new, const int32_t * stops, size_t n_stops,
                 int32_t * out, char * err, size_t err_len) {
    auto * c = static_cast<client *>(h);
    if (c == nullptr || prompt == nullptr || n_prompt == 0 || max_new <= 0 || out == nullptr ||
        (n_stops > 0 && stops == nullptr)) {
        set_error(err, err_len, "fmc_generate: invalid arguments");
        return -1;
    }
    if (n_prompt + size_t(max_new) > size_t(llama_n_ctx(c->ctx))) {
        set_error(err, err_len, "fmc_generate: prompt + max_new exceeds the context capacity");
        return -1;
    }
    llama_memory_clear(llama_get_memory(c->ctx), true);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(c->model));
    if (run_batch(c, prompt, n_prompt, 0, [&](size_t i) { return i + 1 == n_prompt; }, "fmc_generate", err, err_len) !=
        0) {
        return -1;
    }
    int32_t row = int32_t(n_prompt) - 1;
    int     n   = 0;
    while (n < max_new) {
        const float * logits = llama_get_logits_ith(c->ctx, row);
        if (logits == nullptr) {
            set_error(err, err_len, "fmc_generate: missing logits");
            return -1;
        }
        const int32_t next = int32_t(std::max_element(logits, logits + n_vocab) - logits);
        out[n++]           = next;
        if (std::find(stops, stops + n_stops, next) != stops + n_stops || n == max_new) {
            break;
        }
        if (run_batch(c, &next, 1, llama_pos(n_prompt) + n - 1, [](size_t) { return true; }, "fmc_generate", err,
                      err_len) != 0) {
            return -1;
        }
        row = 0;
    }
    return n;
}

// Positions sequence 0 holds (pos max + 1).
int32_t fmc_seq_len(void * h) {
    return llama_memory_seq_pos_max(llama_get_memory(static_cast<client *>(h)->ctx), 0) + 1;
}

// The state of sequence 0, llama.cpp's format: call with dst = NULL for the size.
size_t fmc_state(void * h, uint8_t * dst, size_t size) {
    auto * c = static_cast<client *>(h);
    if (dst == nullptr) {
        return llama_state_seq_get_size_ext(c->ctx, 0, 0);
    }
    return llama_state_seq_get_data_ext(c->ctx, dst, size, 0, 0);
}

void fmc_close(void * h) {
    auto * c = static_cast<client *>(h);
    if (c != nullptr) {
        llama_free(c->ctx);
        llama_model_free(c->model);
        delete c;
        g_open = false;
    }
}

}  // extern "C"
