// ARM CPU provider (cpu-aarch64): one ggml device over plain host memory.
//
// The device's buffers are host memory and say so (mem_caps.host_visible_buffers): ggml-cpu reads and writes the
// tensors in them in place, so the model weights live once, in this device's buffers, with no repacked copy. The
// provider claims only the Q4_0/Q8_0 matrix products of a batch of at least FLAGOS_CPU_AARCH64_MIN_TOKENS rows
// (MUL_MAT, and MUL_MAT_ID for the routed experts). Each worker takes a 4-aligned slice of the weight rows, interleaves
// 4 rows at a time into a block_q4_0x4 / block_q8_0x4 tile (the layout ggml's repack builds once at load, here built
// per call in L1) and runs ggml-cpu's own 4x8 i8mm GEMM on it against all the token rows. ggml-cpu runs everything
// else, including the 1-row matrix products of a decode step.
//
// The GEMM and activation quantizer are ggml-cpu's (ggml_gemm_q4_0_4x8_q8_0, ggml_gemm_q8_0_4x8_q8_0,
// ggml_quantize_mat_q8_0_4x8), resolved from the loaded ggml-cpu module at the first plan, so the provider follows
// the CPU variant ggml picked for the machine. Without them the provider claims nothing.
//
// Environment:
//   FLAGOS_CPU_AARCH64_DISABLE=1      no device
//   FLAGOS_CPU_AARCH64_KERNELS=0      device and buffers only, claim no op (ggml-cpu computes everything)
//   FLAGOS_CPU_AARCH64_MIN_TOKENS=N   smallest batch the provider claims (default 4)
//   FLAGOS_CPU_AARCH64_THREADS=N      worker threads (default: the process' CPU affinity count); with OpenMP keep it
//                                     equal to ggml-cpu's thread count so both share one OpenMP team
//   FLAGOS_CPU_AARCH64_TRACE=1        log each plan
//   FLAGOS_CPU_AARCH64_SHARE_MAP=F    share map (FMSHARE 1, FlagMega serving/shared_weights.py): the weights it lists
//                                     are placed in one pool holding the FlagMega rdata image, at its offsets; the
//                                     routed experts as strided views of FlagMega's packed banks. The pool is the one
//                                     given to flagos_cpu_aarch64_attach_pool (FlagMega in the same process), else the
//                                     image file of the map: FLAGOS_CPU_AARCH64_POOL=anon (default, a copy in huge
//                                     pages) or file (a read-only shared mapping, e.g. on a huge-page tmpfs).
//                                     Load with mmap (llama's default): the loader then hands every weight to the
//                                     buffer, which checks the shared ones against the GGUF bytes and keeps the pool's.
//   FLAGOS_CPU_AARCH64_FM_MANIFEST=F  FlagMega runs the model: F from flagmega.export.ggml_cpu (FlagMega-llama
//                                     scripts/arm_cpu/build_ggml.py). Every graph of the whole model runs as the
//                                     manifest's programs, a one-token graph as the decode program, a batch as
//                                     prefill chunks and decode steps (libflagmega_rt's fmr_plan_prefill,
//                                     FLAGMEGA_RT_LIBRARY), on the shared rdata pool (SHARE_MAP must be the
//                                     manifest's) and on llama.cpp's KV cache and GDN state, which are placed as the
//                                     programs' state (needs -ctk bf16 -ctv bf16, -fa on, -np 1, -c <= capacity).
//                                     FLAGOS_CPU_AARCH64_FM_WORKERS=N: FlagMega worker threads.
//   FLAGOS_CPU_AARCH64_PLE_WILLNEED=1  madvise(MADV_WILLNEED) the PLE n-gram table rows of each FM call before launch
//   FLAGOS_CPU_AARCH64_RDATA_POPULATE=1  with POOL=file, madvise(MADV_POPULATE_READ) the pool at open: the
//                                     image is read in and the page tables built once, before any graph runs
//   FLAGOS_CPU_AARCH64_VERIFY=sample  how the shared weights are checked: sample (default) compares the first and last
//                                     4 KiB of each piece the loader hands (a stale map or another artifact shifts
//                                     every tensor, which the sample catches), full compares every byte. full reads
//                                     the whole GGUF: each checked piece's source pages are paged out right away,
//                                     else ~18 GiB of page cache next to the pool push the pool to swap (THP split,
//                                     major faults in decode).

#include "flagos-cpu-aarch64.h"

#include "core/flagos-core-backend.h"
#include "core/flagos-core-status.h"

#include "ggml-backend.h"
#include "ggml-impl.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr uint64_t CPU_AARCH64_PROVIDER_ID   = 0x464c41474f534341ull;  // "FLAGOSCA"
constexpr uint64_t CPU_AARCH64_MEMORY_DOMAIN = 0x484f53544d454d31ull;  // "HOSTMEM1"
constexpr size_t   CPU_AARCH64_ALIGNMENT     = 64;
constexpr size_t   HUGE_PAGE                 = 2u << 20;

// ggml block layouts (ggml-common.h / ggml-cpu/repack.h), restated so the provider needs no ggml-cpu header
struct blk_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
struct blk_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct blk_q4_0x4 {
    uint16_t d[4];
    uint8_t  qs[64];
};
struct blk_q8_0x4 {
    uint16_t d[4];
    int8_t   qs[128];
};
static_assert(sizeof(blk_q4_0) == 18 && sizeof(blk_q8_0) == 34, "ggml block size");
static_assert(sizeof(blk_q4_0x4) == 72 && sizeof(blk_q8_0x4) == 136, "ggml x4 block size");

constexpr int64_t QK              = 32;
constexpr int64_t ROWS_PER_TILE   = 4;   // weight rows interleaved per tile block
constexpr int64_t TOKENS_PER_GRP  = 4;   // activation rows per blk_q8_0x4
constexpr int64_t W_CHUNK_ROWS    = 64;  // weight rows kept interleaved at a time
constexpr int64_t Y_CHUNK_GRPS    = 4;   // activation groups per GEMM call

using gemm_fn     = void (*)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
using quantize_fn = void (*)(const float * x, void * vy, int64_t k);

bool env_on(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "0") != 0 && *v != '\0';
}

int env_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    return v != nullptr && *v != '\0' ? std::atoi(v) : fallback;
}

// ---------------------------------------------------------------- ggml-cpu kernels

struct cpu_kernels {
    gemm_fn     gemm_q4_0  = nullptr;
    gemm_fn     gemm_q8_0  = nullptr;
    quantize_fn quantize   = nullptr;
    bool        resolved   = false;
    bool        ok         = false;
};

cpu_kernels g_kernels;
std::mutex  g_kernels_mutex;

// ggml-cpu's device. A backend module links only ggml-base: the registry (libggml, loaded by the application) is
// reached at run time.
ggml_backend_dev_t ggml_cpu_device() {
    using dev_by_type_fn = ggml_backend_dev_t (*)(enum ggml_backend_dev_type);
    static dev_by_type_fn by_type = [] {
        auto f = reinterpret_cast<dev_by_type_fn>(dlsym(RTLD_DEFAULT, "ggml_backend_dev_by_type"));
        if (f == nullptr) {
            // libggml loaded RTLD_LOCAL (e.g. through Python ctypes) is not in the global scope: open the loaded copy
            // next to libggml-base by name
            Dl_info base_info = {};
            if (dladdr(reinterpret_cast<void *>(&ggml_backend_dev_backend_reg), &base_info) != 0 &&
                base_info.dli_fname != nullptr) {
                std::string dir = base_info.dli_fname;
                dir             = dir.substr(0, dir.find_last_of('/') + 1);
                for (const char * name : { "libggml.so.1", "libggml.so", "libggml.1.dylib", "libggml.dylib" }) {
                    if (void * h = dlopen((dir + name).c_str(), RTLD_NOW | RTLD_NOLOAD)) {
                        f = reinterpret_cast<dev_by_type_fn>(dlsym(h, "ggml_backend_dev_by_type"));
                        break;
                    }
                }
            }
        }
        return f;
    }();
    return by_type != nullptr ? by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : nullptr;
}

// The loaded ggml-cpu module: located through the address of one of its exported functions.
const cpu_kernels & kernels() {
    std::lock_guard<std::mutex> lock(g_kernels_mutex);
    if (g_kernels.resolved) {
        return g_kernels;
    }
    g_kernels.resolved          = true;
    ggml_backend_dev_t   cpu    = ggml_cpu_device();
    ggml_backend_reg_t   reg    = cpu != nullptr ? ggml_backend_dev_backend_reg(cpu) : nullptr;
    void *               anchor = reg != nullptr ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads") : nullptr;
    Dl_info              info   = {};
    void *               handle = nullptr;
    if (anchor != nullptr && dladdr(anchor, &info) != 0 && info.dli_fname != nullptr) {
        handle = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    }
    if (handle == nullptr) {
        handle = dlopen(nullptr, RTLD_NOW);  // statically linked ggml-cpu
    }
    if (handle != nullptr) {
        g_kernels.gemm_q4_0 = reinterpret_cast<gemm_fn>(dlsym(handle, "ggml_gemm_q4_0_4x8_q8_0"));
        g_kernels.gemm_q8_0 = reinterpret_cast<gemm_fn>(dlsym(handle, "ggml_gemm_q8_0_4x8_q8_0"));
        g_kernels.quantize  = reinterpret_cast<quantize_fn>(dlsym(handle, "ggml_quantize_mat_q8_0_4x8"));
    }
    g_kernels.ok = g_kernels.gemm_q4_0 && g_kernels.gemm_q8_0 && g_kernels.quantize;
    if (!g_kernels.ok) {
        GGML_LOG_WARN("FlagOS cpu-aarch64: ggml-cpu GEMM kernels not found (%s); the provider claims no op\n",
                      info.dli_fname != nullptr ? info.dli_fname : "no ggml-cpu module");
    }
    return g_kernels;
}

// ---------------------------------------------------------------- worker pool

// Workers sleep between jobs: they share the cores with ggml-cpu's threads, which run every split this pool does not.
class worker_pool {
  public:
    explicit worker_pool(int n) : n_(std::max(1, n)) {
        for (int i = 1; i < n_; ++i) {
            threads_.emplace_back([this, i] { loop(i); });
        }
    }

    ~worker_pool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto & t : threads_) {
            t.join();
        }
    }

    int size() const { return n_; }

    // fn(ith, nth) on every worker, the caller as worker 0; returns after all finished.
    void run(const std::function<void(int, int)> & fn) {
        {
            std::lock_guard<std::mutex> lock(m_);
            job_     = &fn;
            pending_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        fn(0, n_);
        std::unique_lock<std::mutex> lock(m_);
        done_cv_.wait(lock, [this] { return pending_ == 0; });
        job_ = nullptr;
    }

  private:
    void loop(int ith) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int, int)> * job = nullptr;
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) {
                    return;
                }
                job = job_;
            }
            (*job)(ith, n_);
            {
                std::lock_guard<std::mutex> lock(m_);
                if (--pending_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    int                                   n_;
    std::vector<std::thread>              threads_;
    std::mutex                            m_;
    std::condition_variable               cv_, done_cv_;
    const std::function<void(int, int)> * job_     = nullptr;
    int                                   pending_ = 0;
    uint64_t                              gen_     = 0;
    bool                                  stop_    = false;
};

int default_threads() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return CPU_COUNT(&set);
    }
#endif
    return int(std::max(1u, std::thread::hardware_concurrency()));
}

int n_workers() {
    static const int n = std::max(1, env_int("FLAGOS_CPU_AARCH64_THREADS", default_threads()));
    return n;
}

// With OpenMP (ggml-cpu's default threading) the products run on the same OpenMP thread team ggml-cpu uses: a second
// pool on the same cores would compete with that team, which spin-waits after each of ggml-cpu's splits (measured on
// a 12-core Cortex-A720 board: 26.3 tok/s prefill with a separate pool, 31.5 with OMP_WAIT_POLICY=passive).
void parallel_run(const std::function<void(int, int)> & fn) {
#ifdef _OPENMP
    const int n = n_workers();
#pragma omp parallel num_threads(n)
    { fn(omp_get_thread_num(), omp_get_num_threads()); }
#else
    static worker_pool p(n_workers());
    p.run(fn);
#endif
}

// ---------------------------------------------------------------- tiled GEMM

// same interleave as make_block_q4_0x4(in, 8) in ggml-cpu/repack.cpp
inline void make_tile(const blk_q4_0 * const rows[4], int64_t b, blk_q4_0x4 * out) {
    constexpr uint64_t xor_mask = 0x8888888888888888ULL;
    for (int i = 0; i < 4; ++i) {
        out->d[i] = rows[i][b].d;
    }
    for (int i = 0; i < QK * 2 / 8; ++i) {
        uint64_t e;
        std::memcpy(&e, &rows[i % 4][b].qs[(i / 4) * 8], 8);
        e ^= xor_mask;
        std::memcpy(&out->qs[i * 8], &e, 8);
    }
}

// same interleave as make_block_q8_0x4(in, 8) in ggml-cpu/repack.cpp
inline void make_tile(const blk_q8_0 * const rows[4], int64_t b, blk_q8_0x4 * out) {
    for (int i = 0; i < 4; ++i) {
        out->d[i] = rows[i][b].d;
    }
    for (int i = 0; i < QK * 4 / 8; ++i) {
        std::memcpy(&out->qs[i * 8], &rows[i % 4][b].qs[(i / 4) * 8], 8);
    }
}

template <typename W> struct tile_of;
template <> struct tile_of<blk_q4_0> { using type = blk_q4_0x4; };
template <> struct tile_of<blk_q8_0> { using type = blk_q8_0x4; };

struct scratch {
    std::vector<float>      rows;
    std::vector<blk_q8_0x4> act;
    std::vector<uint8_t>    wtile;
    std::vector<float>      out;
};
thread_local scratch tls;

// The token rows of one product: activation row k and destination row k.
struct token_rows {
    const ggml_tensor * src1;
    ggml_tensor *       dst;
    const int32_t *     pairs;  // MUL_MAT_ID: (slot, token) per row; nullptr for MUL_MAT
    int64_t             n;

    const float * src(int64_t k) const {
        if (pairs != nullptr) {
            const int64_t i11 = pairs[2 * k] % src1->ne[1], i12 = pairs[2 * k + 1];
            return reinterpret_cast<const float *>(static_cast<const char *>(src1->data) + i11 * src1->nb[1] + i12 * src1->nb[2]);
        }
        const int64_t i11 = k % src1->ne[1], i12 = (k / src1->ne[1]) % src1->ne[2], i13 = k / (src1->ne[1] * src1->ne[2]);
        return reinterpret_cast<const float *>(static_cast<const char *>(src1->data) + i11 * src1->nb[1] + i12 * src1->nb[2] +
                                               i13 * src1->nb[3]);
    }

    float * out(int64_t k) const {
        if (pairs != nullptr) {
            return reinterpret_cast<float *>(static_cast<char *>(dst->data) + pairs[2 * k] * dst->nb[1] + pairs[2 * k + 1] * dst->nb[2]);
        }
        const int64_t i1 = k % dst->ne[1], i2 = (k / dst->ne[1]) % dst->ne[2], i3 = k / (dst->ne[1] * dst->ne[2]);
        return reinterpret_cast<float *>(static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
    }
};

// One weight matrix (ne01 rows of ne00, row stride w_nb1) against all token rows; worker ith of nth takes a
// 4-aligned slice of the weight rows and quantizes the activations itself.
template <typename W>
void tiled_gemm(const cpu_kernels & k, int ith, int nth, const char * w_base, size_t w_nb1, int64_t ne00, int64_t ne01,
                const token_rows & tok) {
    using T = typename tile_of<W>::type;
    const int64_t n_tiles = ne01 / ROWS_PER_TILE;
    const int64_t r0      = (n_tiles * ith / nth) * ROWS_PER_TILE;
    const int64_t r1      = (n_tiles * (ith + 1) / nth) * ROWS_PER_TILE;
    if (r0 >= r1 || tok.n == 0) {
        return;
    }
    const int64_t nb       = ne00 / QK;
    const int64_t n_groups = (tok.n + TOKENS_PER_GRP - 1) / TOKENS_PER_GRP;
    scratch &     s        = tls;
    s.rows.resize(size_t(TOKENS_PER_GRP * ne00));
    s.act.resize(size_t(n_groups * nb));
    s.wtile.resize(size_t((W_CHUNK_ROWS / ROWS_PER_TILE) * nb) * sizeof(T));
    s.out.resize(size_t(Y_CHUNK_GRPS * TOKENS_PER_GRP * W_CHUNK_ROWS));
    T * wtile = reinterpret_cast<T *>(s.wtile.data());

    for (int64_t g = 0; g < n_groups; ++g) {
        for (int64_t m = 0; m < TOKENS_PER_GRP; ++m) {
            float *       row = s.rows.data() + m * ne00;
            const int64_t r   = g * TOKENS_PER_GRP + m;
            if (r < tok.n) {
                std::memcpy(row, tok.src(r), size_t(ne00) * sizeof(float));
            } else {
                std::memset(row, 0, size_t(ne00) * sizeof(float));
            }
        }
        k.quantize(s.rows.data(), s.act.data() + g * nb, ne00);
    }

    const gemm_fn gemm = std::is_same<W, blk_q4_0>::value ? k.gemm_q4_0 : k.gemm_q8_0;
    for (int64_t w0 = r0; w0 < r1; w0 += W_CHUNK_ROWS) {
        const int64_t wn = std::min(W_CHUNK_ROWS, r1 - w0);
        for (int64_t t = 0; t < wn / ROWS_PER_TILE; ++t) {
            const W * rows[4];
            for (int i = 0; i < 4; ++i) {
                rows[i] = reinterpret_cast<const W *>(w_base + (w0 + t * ROWS_PER_TILE + i) * w_nb1);
            }
            for (int64_t b = 0; b < nb; ++b) {
                make_tile(rows, b, wtile + t * nb + b);
            }
        }
        for (int64_t g0 = 0; g0 < n_groups; g0 += Y_CHUNK_GRPS) {
            const int64_t gn = std::min(Y_CHUNK_GRPS, n_groups - g0);
            gemm(int(ne00), s.out.data(), size_t(wn), wtile, s.act.data() + g0 * nb, int(gn * TOKENS_PER_GRP), int(wn));
            for (int64_t m = 0; m < gn * TOKENS_PER_GRP; ++m) {
                const int64_t r = g0 * TOKENS_PER_GRP + m;
                if (r >= tok.n) {
                    break;
                }
                std::memcpy(tok.out(r) + w0, s.out.data() + m * wn, size_t(wn) * sizeof(float));
            }
        }
    }
}

// ---------------------------------------------------------------- the ops

int64_t batch_rows(const ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT_ID ? op->src[2]->ne[1] : op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3];
}

bool weight_ok(const ggml_tensor * w, bool q8_allowed) {
    return (w->type == GGML_TYPE_Q4_0 || (q8_allowed && w->type == GGML_TYPE_Q8_0)) && w->extra == nullptr &&
           w->nb[0] == ggml_type_size(w->type) && w->ne[0] % QK == 0 && w->ne[1] % ROWS_PER_TILE == 0;
}

bool claims(const ggml_tensor * op) {
    static const bool    enabled    = env_int("FLAGOS_CPU_AARCH64_KERNELS", 1) != 0;
    static const int64_t min_tokens = std::max(1, env_int("FLAGOS_CPU_AARCH64_MIN_TOKENS", 4));
    if (!enabled || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float) || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        // weight scales (ext matmul) and broadcast weights stay on ggml-cpu
        if (!weight_ok(w, true) || op->src[2] != nullptr || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
    } else {
        const ggml_tensor * ids = op->src[2];
        if (!weight_ok(w, false) || ids->type != GGML_TYPE_I32 || op->src[3] != nullptr || op->src[4] != nullptr) {
            return false;
        }
    }
    return batch_rows(op) >= min_tokens && kernels().ok;
}

void run_mul_mat(const cpu_kernels & k, ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const token_rows    tok{ op->src[1], op, nullptr, batch_rows(op) };
    parallel_run([&](int ith, int nth) {
        if (w->type == GGML_TYPE_Q4_0) {
            tiled_gemm<blk_q4_0>(k, ith, nth, static_cast<const char *>(w->data), w->nb[1], w->ne[0], w->ne[1], tok);
        } else {
            tiled_gemm<blk_q8_0>(k, ith, nth, static_cast<const char *>(w->data), w->nb[1], w->ne[0], w->ne[1], tok);
        }
    });
}

void run_mul_mat_id(const cpu_kernels & k, ggml_tensor * op) {
    const ggml_tensor * w   = op->src[0];
    const ggml_tensor * ids = op->src[2];
    const int64_t       n_as = w->ne[2];
    // (slot, token) pairs per expert; a -1 id selects no expert and zeroes its row
    std::vector<std::vector<int32_t>> rows(static_cast<size_t>(n_as));
    for (int64_t t = 0; t < ids->ne[1]; ++t) {
        for (int64_t e = 0; e < ids->ne[0]; ++e) {
            const int32_t id = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + t * ids->nb[1] + e * ids->nb[0]);
            if (id < 0) {
                std::memset(static_cast<char *>(op->data) + e * op->nb[1] + t * op->nb[2], 0, size_t(op->ne[0]) * sizeof(float));
                continue;
            }
            GGML_ASSERT(id < n_as);
            rows[size_t(id)].push_back(int32_t(e));
            rows[size_t(id)].push_back(int32_t(t));
        }
    }
    parallel_run([&](int ith, int nth) {
        for (int64_t a = 0; a < n_as; ++a) {
            const auto & r = rows[size_t(a)];
            if (r.empty()) {
                continue;
            }
            const token_rows tok{ op->src[1], op, r.data(), int64_t(r.size() / 2) };
            tiled_gemm<blk_q4_0>(k, ith, nth, static_cast<const char *>(w->data) + a * w->nb[2], w->nb[1], w->ne[0], w->ne[1], tok);
        }
    });
}

// ---------------------------------------------------------------- shared weights

flagos_core_status rt_buffer_alloc_raw(size_t size, void ** out);
// the FlagMega programs' sequence state (below): llama.cpp's KV cache and GDN state tensors
int  fm_place(ggml_tensor * const * tensors, int n, flagos_core_placement * out, std::vector<int> * kinds_of_chunks);
bool fm_placed(ggml_tensor * const * tensors, int n, void * const * chunks, int n_chunks);
bool fm_alloc_size(const ggml_tensor * t, size_t * size);
bool fm_is_conv(const ggml_tensor * t, int * layer);
bool fm_conv_transfer(const ggml_tensor * t, void * data, size_t soff, size_t sz, bool to_state);
bool fm_conv_fill(const ggml_tensor * t, uint8_t value, size_t soff, size_t sz);
bool fm_is_ple(const ggml_tensor * t, int * layer);
bool fm_ple_transfer(const ggml_tensor * t, void * data, size_t soff, size_t sz, bool to_state);
bool fm_ple_fill(const ggml_tensor * t, uint8_t value, size_t soff, size_t sz);
void               drop_gguf_pages_locked();

struct share_entry {
    size_t off = 0, nb1 = 0, nb2 = 0, nb3 = 0, gguf_off = 0, gguf_nbytes = 0;
};

struct shared_pool {
    std::unordered_map<std::string, share_entry> map;
    std::string                                  rdata_path, gguf_path;
    size_t                                       rdata_nbytes = 0;
    bool                                         loaded       = false;  // map read (or no map configured)
    bool                                         enabled      = false;
    char *                                       base         = nullptr;  // the pool: the rdata image
    size_t                                       size         = 0;
    bool                                         attached     = false;  // given by the host process
    bool                                         pending      = false;  // the next buffer_alloc of `size` is the pool
    bool                                         dropped_gguf = false;
    // anonymous pool: reserved at allocation, filled from the image once llama.cpp's load is over (its MAP_POPULATE
    // of the whole GGUF would otherwise push the pool to swap and split its huge pages); until then the loader's
    // bytes are checked against the image file
    int                                          image_fd     = -1;
    bool                                         unfilled     = false;
    std::unordered_set<const ggml_tensor *>      custom;  // placed shared tensors: transfers go through the share map
    struct placed {
        const share_entry * e        = nullptr;
        size_t              received = 0;      // GGUF bytes checked so far
        bool                viewed   = false;  // data/nb are the share map's view
    };
    std::unordered_map<const ggml_tensor *, placed> placed_tensors;
    size_t                                          n_viewed = 0;
};

shared_pool g_share;
std::mutex  g_share_mutex;

bool load_share_map() {
    if (g_share.loaded) {
        return g_share.enabled;
    }
    g_share.loaded   = true;
    const char * path = std::getenv("FLAGOS_CPU_AARCH64_SHARE_MAP");
    if (path == nullptr || *path == '\0') {
        return false;
    }
    std::ifstream in(path);
    std::string   line;
    if (!in || !std::getline(in, line) || line != "FMSHARE 1") {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: %s is not an FMSHARE 1 share map\n", path);
        return false;
    }
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string        kind;
        ss >> kind;
        if (kind == "rdata") {
            ss >> g_share.rdata_path >> g_share.rdata_nbytes;
        } else if (kind == "gguf") {
            size_t n = 0;
            ss >> g_share.gguf_path >> n;
        } else if (kind == "tensor") {
            std::string name;
            share_entry e;
            ss >> name >> e.off >> e.nb1 >> e.nb2 >> e.nb3 >> e.gguf_off >> e.gguf_nbytes;
            if (!ss.fail()) {
                g_share.map[name] = e;
            }
        }
    }
    g_share.enabled = !g_share.map.empty() && g_share.rdata_nbytes != 0;
    if (!g_share.enabled) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: share map %s lists no tensors or no rdata image\n", path);
    } else {
        GGML_LOG_INFO("FlagOS cpu-aarch64: share map %s: %zu tensors over a %.2f GiB rdata image\n", path,
                      g_share.map.size(), g_share.rdata_nbytes / 1073741824.0);
    }
    return g_share.enabled;
}

// The pool: attached by the host process, or the rdata image itself (an anonymous huge-page copy or a shared mapping).
bool open_pool() {
    if (g_share.base != nullptr) {
        return true;
    }
    const int fd = open(g_share.rdata_path.c_str(), O_RDONLY);
    if (fd < 0) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: cannot open rdata image %s\n", g_share.rdata_path.c_str());
        return false;
    }
    const off_t end = lseek(fd, 0, SEEK_END);
    if (end < 0 || size_t(end) != g_share.rdata_nbytes) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: %s is not the %zu-byte image of the share map\n", g_share.rdata_path.c_str(),
                       g_share.rdata_nbytes);
        close(fd);
        return false;
    }
    const char * mode = std::getenv("FLAGOS_CPU_AARCH64_POOL");
    if (mode != nullptr && std::strcmp(mode, "file") == 0) {
        void * p = mmap(nullptr, g_share.rdata_nbytes, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            return false;
        }
        g_share.base = static_cast<char *>(p);
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
        // POOL=file is demand-paged: an expert page is read at its first routing, so the experts no prompt token
        // routes to fault straight from NVMe inside decode steps (major) and every other page costs a minor fault
        // on first touch. POPULATE_READ reads the image in and builds the page tables once, synchronously, before
        // any graph runs (the k12 pool is 18.74 GiB and fits the page cache next to llama.cpp's allocations).
        if (env_on("FLAGOS_CPU_AARCH64_RDATA_POPULATE")) {
            const auto t0 = std::chrono::steady_clock::now();
            const int  rc = madvise(p, g_share.rdata_nbytes, MADV_POPULATE_READ);
            if (rc != 0) {
                GGML_LOG_WARN("FlagOS cpu-aarch64: MADV_POPULATE_READ of the pool failed (%s); pages fault on first use\n",
                              std::strerror(errno));
            } else {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                GGML_LOG_INFO("FlagOS cpu-aarch64: rdata pool populated in %.1f s (%.2f GiB)\n", s,
                              g_share.rdata_nbytes / 1073741824.0);
            }
        }
    } else {
        void * p = nullptr;
        if (rt_buffer_alloc_raw(g_share.rdata_nbytes, &p) != FLAGOS_CORE_STATUS_SUCCESS) {
            close(fd);
            return false;
        }
        g_share.base     = static_cast<char *>(p);
        g_share.image_fd = fd;  // filled at the first plan (fill_pool_locked)
        g_share.unfilled = true;
    }
    g_share.size = g_share.rdata_nbytes;
    GGML_LOG_INFO("FlagOS cpu-aarch64: rdata pool %.2f GiB (%s)\n", g_share.size / 1073741824.0,
                  mode != nullptr && std::strcmp(mode, "file") == 0 ? "shared file mapping" : "anonymous copy");
    return true;
}

// The anonymous pool's bytes from the image, after llama.cpp's load (its GGUF pages are dropped first).
bool fill_pool_locked() {
    if (!g_share.unfilled) {
        return true;
    }
    const auto t0   = std::chrono::steady_clock::now();
    size_t     done = 0;
    while (done < g_share.rdata_nbytes) {
        const size_t  chunk = std::min<size_t>(64u << 20, g_share.rdata_nbytes - done);
        const ssize_t n     = pread(g_share.image_fd, g_share.base + done, chunk, off_t(done));
        if (n <= 0) {
            GGML_LOG_ERROR("FlagOS cpu-aarch64: reading the rdata image %s failed at %zu\n", g_share.rdata_path.c_str(), done);
            return false;
        }
#ifdef POSIX_FADV_DONTNEED
        posix_fadvise(g_share.image_fd, off_t(done), off_t(n), POSIX_FADV_DONTNEED);
#endif
        done += size_t(n);
    }
    close(g_share.image_fd);
    g_share.image_fd = -1;
    g_share.unfilled = false;
    GGML_LOG_INFO("FlagOS cpu-aarch64: rdata pool filled from the image in %.1f s\n",
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// Byte span a shared tensor occupies in the pool for placement: plain tensors their own bytes; the three expert
// tensors of a layer split their packed bank into gate | up | down ranges (their real addressing is the strided view,
// set in tensors_placed).
bool placement_span(const ggml_tensor * t, const share_entry & e, size_t * off) {
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    if (e.nb1 == row && e.nb2 == row * size_t(t->ne[1])) {
        *off = e.off;
        return true;
    }
    const std::string name = ggml_get_name(t);
    const size_t      pos  = name.find("ffn_");
    if (pos == std::string::npos) {
        return false;
    }
    const std::string prefix = name.substr(0, pos);
    const auto        gate   = g_share.map.find(prefix + "ffn_gate_exps.weight");
    if (gate == g_share.map.end()) {
        return false;
    }
    const size_t bank = gate->second.off, part = gate->second.gguf_nbytes;
    if (name == prefix + "ffn_gate_exps.weight") {
        *off = bank;
    } else if (name == prefix + "ffn_up_exps.weight") {
        *off = bank + part;
    } else if (name == prefix + "ffn_down_exps.weight") {
        *off = bank + 2 * part;
    } else {
        return false;
    }
    return *off + e.gguf_nbytes <= bank + gate->second.nb3;  // inside the bank
}

flagos_core_status rt_place_tensors(void *, ggml_tensor * const * tensors, int n, flagos_core_placement * out) {
    {
        std::vector<int> kinds;
        const int        st = fm_place(tensors, n, out, &kinds);
        if (st != 0) {
            return st > 0 ? FLAGOS_CORE_STATUS_SUCCESS : FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
    }
    std::lock_guard<std::mutex> lock(g_share_mutex);
    if (!load_share_map()) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;
    }
    out->chunk_of.assign(size_t(n), -1);
    out->offset_of.assign(size_t(n), 0);
    std::vector<std::pair<size_t, size_t>> used;
    int                                    placed = 0;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t  = tensors[i];
        const auto          it = g_share.map.find(ggml_get_name(t));
        size_t              off = 0;
        if (it == g_share.map.end()) {
            continue;
        }
        const char * why = ggml_nbytes(t) != it->second.gguf_nbytes          ? "size differs from the map"
                           : !placement_span(t, it->second, &off)            ? "no placement span"
                           : off + ggml_nbytes(t) > g_share.rdata_nbytes     ? "outside the image"
                           : off % CPU_AARCH64_ALIGNMENT != 0                ? "offset not 64-byte aligned"
                                                                             : nullptr;
        if (why != nullptr) {
            if (env_on("FLAGOS_CPU_AARCH64_TRACE")) {
                GGML_LOG_INFO("FlagOS cpu-aarch64: %s stays a private copy: %s\n", t->name, why);
            }
            continue;
        }
        bool overlap = false;  // a GGUF tensor whose bytes another one already took stays a private copy
        for (const auto & u : used) {
            overlap = overlap || (off < u.second && u.first < off + ggml_nbytes(t));
        }
        if (overlap) {
            if (env_on("FLAGOS_CPU_AARCH64_TRACE")) {
                GGML_LOG_INFO("FlagOS cpu-aarch64: %s stays a private copy: its bytes are another tensor's\n", t->name);
            }
            continue;
        }
        used.emplace_back(off, off + ggml_nbytes(t));
        out->chunk_of[size_t(i)]  = 0;
        out->offset_of[size_t(i)] = off;
        ++placed;
    }
    if (placed == 0) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;  // e.g. the KV cache: core packs it
    }
    out->chunk_sizes = { g_share.rdata_nbytes };
    if (out->for_allocation) {
        if (!g_share.attached && !open_pool()) {
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        g_share.pending = true;
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_tensors_placed(void *, ggml_tensor * const * tensors, int n, void * const * chunks, int n_chunks) {
    {
        flagos_core_placement pl;
        std::vector<int>      kinds;
        if (fm_place(tensors, n, &pl, &kinds) == 1) {
            return fm_placed(tensors, n, chunks, n_chunks) ? FLAGOS_CORE_STATUS_SUCCESS : FLAGOS_CORE_STATUS_FAILED;
        }
    }
    std::lock_guard<std::mutex> lock(g_share_mutex);
    if (n_chunks != 1 || chunks[0] != g_share.base) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: the placed chunk is not the rdata pool\n");
        return FLAGOS_CORE_STATUS_FAILED;
    }
    size_t shared = 0;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t  = tensors[i];
        const auto          it = g_share.map.find(ggml_get_name(t));
        if (it == g_share.map.end() || t->data == nullptr || static_cast<const char *>(t->data) < g_share.base ||
            static_cast<const char *>(t->data) >= g_share.base + g_share.size) {
            continue;  // packed by core outside the pool
        }
        g_share.custom.insert(t);
        g_share.placed_tensors[t].e = &it->second;
        shared += ggml_nbytes(t);
    }
    GGML_LOG_INFO("FlagOS cpu-aarch64: %zu shared tensors, %.2f GiB, placed in the rdata pool\n", g_share.custom.size(),
                  shared / 1073741824.0);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

uint32_t rt_tensor_layout(void *, const ggml_tensor * t) {
    int layer = 0;
    if (fm_is_conv(t, &layer)) {
        return 2u;  // the programs' packed bf16 convolution state
    }
    std::lock_guard<std::mutex> lock(g_share_mutex);
    return g_share.custom.count(t) != 0 ? 1u : 0u;
}

size_t rt_tensor_alloc_size(void *, const ggml_tensor * t) {
    size_t size = 0;
    return fm_alloc_size(t, &size) ? size : ggml_nbytes(t);
}

// Logical byte range [soff, soff + sz) of a shared tensor in GGUF (row-major contiguous) order -> its rows in the pool,
// addressed by the share map's view (the tensor's own data/nb become that view only once its load is complete).
template <typename F> void for_rows(const ggml_tensor * t, const share_entry & e, size_t soff, size_t sz, F && fn) {
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    size_t       pos = soff;
    while (pos < soff + sz) {
        const size_t  r  = pos / row, in_row = pos % row, len = std::min(row - in_row, soff + sz - pos);
        const int64_t i1 = int64_t(r) % t->ne[1], i2 = (int64_t(r) / t->ne[1]) % t->ne[2], i3 = int64_t(r) / (t->ne[1] * t->ne[2]);
        char *        p  = g_share.base + e.off + i1 * e.nb1 + i2 * e.nb2 + i3 * e.nb3 + in_row;
        fn(p, pos - soff, len);
        pos += len;
    }
}

// llama.cpp's mmap populates the whole GGUF while it loads (MAP_POPULATE): next to the pool that page cache can push
// pool pages to swap, and the pages faulted back are small ones. Once the GGUF's pages are dropped, MADV_COLLAPSE
// brings the pool back resident in huge pages, synchronously, before the first graph runs.
void collapse_pool_locked() {
#if defined(__linux__)
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
    const uintptr_t huge = 2u << 20;
    const uintptr_t lo   = (uintptr_t(g_share.base) + huge - 1) / huge * huge;
    const uintptr_t hi   = (uintptr_t(g_share.base) + g_share.size) / huge * huge;
    if (hi <= lo) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int  rc = madvise(reinterpret_cast<void *>(lo), hi - lo, MADV_COLLAPSE);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != 0) {
        GGML_LOG_WARN("FlagOS cpu-aarch64: MADV_COLLAPSE of the pool failed (%s) after %.0f ms; it stays as it is\n",
                      std::strerror(errno), ms);
    } else if (env_on("FLAGOS_CPU_AARCH64_TRACE")) {
        GGML_LOG_INFO("FlagOS cpu-aarch64: pool collapsed into huge pages in %.0f ms\n", ms);
    }
#endif
}

// The tensor's data/nb become the share map's view: the routed experts address FlagMega's packed bank with its strides.
void apply_view(ggml_tensor * t, shared_pool::placed & pl) {
    t->data   = g_share.base + pl.e->off;
    t->nb[1]  = pl.e->nb1;
    t->nb[2]  = pl.e->nb2;
    t->nb[3]  = pl.e->nb3;
    pl.viewed = true;
    if (++g_share.n_viewed == g_share.placed_tensors.size()) {
        GGML_LOG_INFO("FlagOS cpu-aarch64: all %zu shared tensors checked against the GGUF and viewed in the pool\n",
                      g_share.n_viewed);
    }
}

constexpr size_t VERIFY_SAMPLE = 4096;

// Reclaim the whole pages of [p, p + n): the loader's source bytes (its GGUF mapping or a read buffer), read once.
// MADV_PAGEOUT keeps the contents (clean file pages are dropped, anonymous ones written to swap), unlike MADV_DONTNEED.
void page_out(const void * p, size_t n) {
#if defined(__linux__) && defined(MADV_PAGEOUT)
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    const uintptr_t lo   = (uintptr_t(p) + page - 1) / page * page;
    const uintptr_t hi   = (uintptr_t(p) + n) / page * page;
    if (hi > lo) {
        madvise(reinterpret_cast<void *>(lo), hi - lo, MADV_PAGEOUT);
    }
#else
    (void) p;
    (void) n;
#endif
}

// The loader hands the GGUF bytes of every shared tensor: compare them with the pool's (a stale map or another
// artifact fails the load here) and keep the pool's.
flagos_core_status rt_tensor_set(void *, ggml_tensor * storage, const void * data, size_t soff, size_t sz) {
    if (fm_conv_transfer(storage, const_cast<void *>(data), soff, sz, true)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (fm_ple_transfer(storage, const_cast<void *>(data), soff, sz, true)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_share_mutex);
    auto                        it = g_share.placed_tensors.find(storage);
    if (it == g_share.placed_tensors.end() || it->second.viewed) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: %s: unexpected write to a shared weight\n", storage->name);
        return FLAGOS_CORE_STATUS_FAILED;
    }
    bool       same    = true;
    std::vector<char> image_bytes;
    const auto compare = [&](size_t from, size_t n) {
        for_rows(storage, *it->second.e, soff + from, n, [&](const char * pool_row, size_t at, size_t len) {
            const char * have = pool_row;
            if (g_share.unfilled) {  // the pool is not filled yet: its bytes are the image's
                image_bytes.resize(len);
                same = same && pread(g_share.image_fd, image_bytes.data(), len, off_t(pool_row - g_share.base)) == ssize_t(len);
                have = image_bytes.data();
            }
            same = same && std::memcmp(have, static_cast<const char *>(data) + from + at, len) == 0;
        });
    };
    static const bool full = [] {
        const char * v = std::getenv("FLAGOS_CPU_AARCH64_VERIFY");
        return v != nullptr && std::strcmp(v, "full") == 0;
    }();
    if (full || sz <= 2 * VERIFY_SAMPLE) {
        compare(0, sz);
    } else {
        compare(0, VERIFY_SAMPLE);
        compare(sz - VERIFY_SAMPLE, VERIFY_SAMPLE);
    }
    if (full) {
        page_out(data, sz);
    }
    if (!same) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: %s differs from its bytes in the rdata pool (stale share map?)\n", storage->name);
        return FLAGOS_CORE_STATUS_FAILED;
    }
    it->second.received += sz;
    if (it->second.received >= it->second.e->gguf_nbytes) {
        apply_view(storage, it->second);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_tensor_get(void *, const ggml_tensor * storage, void * data, size_t soff, size_t sz) {
    if (fm_conv_transfer(storage, data, soff, sz, false)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (fm_ple_transfer(storage, data, soff, sz, false)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_share_mutex);
    const auto                  it = g_share.placed_tensors.find(storage);
    if (it == g_share.placed_tensors.end()) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    for_rows(storage, *it->second.e, soff, sz, [&](const char * pool_row, size_t at, size_t len) {
        std::memcpy(static_cast<char *>(data) + at, pool_row, len);
    });
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_tensor_fill(void *, ggml_tensor * storage, uint8_t value, size_t soff, size_t sz) {
    if (fm_conv_fill(storage, value, soff, sz)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (fm_ple_fill(storage, value, soff, sz)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    GGML_LOG_ERROR("FlagOS cpu-aarch64: %s is a shared weight, it cannot be filled\n", storage->name);
    return FLAGOS_CORE_STATUS_FAILED;
}

// After the load the GGUF's pages hold nothing the run reads (the shared weights come from the pool).
void drop_gguf_pages_locked() {
    if (!g_share.enabled || g_share.dropped_gguf || g_share.gguf_path.empty()) {
        return;
    }
    g_share.dropped_gguf = true;
#ifdef POSIX_FADV_DONTNEED
    const int fd = open(g_share.gguf_path.c_str(), O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
#endif
}

// ---------------------------------------------------------------- FlagMega programs (FLAGOS_CPU_AARCH64_FM_MANIFEST)
//
// llama.cpp is the process: it builds every graph and allocates every buffer. Each graph of the whole model runs as
// FlagMega CPU programs (flagmega.export.ggml_cpu): a one-token graph as the decode program, a batch as a plan of
// prefill chunks and decode steps (fmr_plan_prefill's exact plan, libflagmega_rt), on llama.cpp's own tensors:
//   - weights: the share map places them in the rdata pool the programs read (above);
//   - KV cache: llama.cpp's cache_k_l<il> / cache_v_l<il> are placed in one buffer at the program's offsets, the paged
//     KV state of one block of `capacity` cells ([layer][K/V][cell][row], bf16): llama.cpp's own layout (-ctk bf16
//     -ctv bf16, -fa on so that V is not transposed, -np 1);
//   - GDN state: cache_s_l<il> are the recurrent state's bytes ([head][v][k] f32); cache_r_l<il> hold the packed bf16
//     convolution state ([c / 8][history][c % 8]), a custom layout: llama.cpp's reads and writes of it (a session
//     save or restore, a context checkpoint) are converted from and to its own f32 [channel][history].
// So the sequence state exists once and is llama.cpp's: a restored session or a checkpoint is the programs' state too.
// One sequence, KV cells = positions (no context shift).

struct fm_arg {
    std::string          name, role, dtype;
    int                  lanes = 1;
    size_t               bytes = 0;
    std::vector<int64_t> dims;
    void *               data  = nullptr;
};

struct fm_program {
    int                 id = 0, rows = 0, logits_rows = 0;
    std::string         library;
    using launch_fn     = int (*)(void **, void *);
    launch_fn           launch = nullptr;
    std::vector<fm_arg> args;
    int a_ids = -1, a_logits = -1, a_seq = -1, a_slot = -1, a_qsl = -1, a_bt = -1, a_kv = -1, a_conv = -1, a_rec = -1;
    int a_ple_rows = -1, a_ple = -1;  // qwen4exp: the host n-gram rows input and the PLE convolution history state
    // qwen4exp compiled with --ple-table-input: the n-gram table stays in the GGUF (llama.cpp's mapping, on NVMe)
    // instead of the shared pool; the call's raw table rows are gathered into this input and ple_rows indexes it
    int a_ple_table = -1;
    std::vector<void *> ptrs;
};

struct fm_programs {
    bool                    configured = false;  // FLAGOS_CPU_AARCH64_FM_MANIFEST set
    bool                    ok         = false;  // manifest and libraries loaded
    std::string             manifest, share_map;
    int                     workers  = 0;
    int64_t                 capacity = 0;
    size_t                  rdata_bytes = 0;
    std::vector<fm_program> programs;  // [0]: decode
    // the sequence state (program 0's geometry, the same in every program)
    size_t  kv_bytes = 0, conv_bytes = 0, rec_bytes = 0;
    int64_t kv_layers = 0, kv_row = 0, n_gdn = 0, conv_dim = 0, conv_hist = 0, conv_lanes = 0, vocab = 0;
    void *  kv = nullptr, * conv = nullptr, * rec = nullptr;  // llama.cpp's state buffers once placed
    // qwen4exp PLE: the host n-gram rows input (ple_n_heads per token) and the dilated convolution history state
    size_t  ple_bytes = 0;
    int64_t n_ple = 0, ple_channels = 0, ple_hist = 0, ple_n_heads = 0;
    int64_t ple_row_bytes = 0;  // > 0: the programs take ple_table_rows (raw rows of this size), not the pooled table
    // llama.cpp's PLE table for the current replay (its lazy GGUF mapping): base, row stride, rows
    const uint8_t * ple_table = nullptr;
    size_t          ple_table_nb1 = 0;
    int64_t         ple_table_n = 0;
    void *  ple = nullptr;
    // llama.cpp's state tensors: tensor -> (kind: 0 cache_k, 1 cache_v, 2 cache_r, 3 cache_s; layer rank)
    std::unordered_map<const ggml_tensor *, std::pair<int, int>> state;
    bool    buffers = false;  // the programs' own arguments allocated
    int64_t length  = 0;      // tokens the state holds (the next position)
    std::mutex mutex;
    // fmr_plan_prefill (libflagmega_rt)
    struct fmr_prefill_program { int rows; double cost; };
    struct fmr_chunk { int program; int64_t valid; };
    int (*plan_prefill)(int64_t, int64_t, const fmr_prefill_program *, int, double, unsigned, fmr_chunk *, int) = nullptr;
};

constexpr unsigned FMR_PLAN_LOGITS = 4u;

fm_programs g_fm;

// Every graph is the device's whole when FlagMega runs the model.
bool whole_graph() {
    return g_fm.ok;
}

bool fm_fail(const std::string & msg) {
    GGML_LOG_ERROR("FlagOS cpu-aarch64 FM: %s\n", msg.c_str());
    return false;
}

int fm_role(const fm_program & p, const char * role) {
    for (size_t i = 0; i < p.args.size(); ++i) {
        if (p.args[i].role == role) {
            return int(i);
        }
    }
    return -1;
}

bool fm_load_rt() {
    const char * path = std::getenv("FLAGMEGA_RT_LIBRARY");
    void *       h    = dlopen(path != nullptr && *path != '\0' ? path : "libflagmega_rt.so", RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        return fm_fail(std::string("cannot open libflagmega_rt (FLAGMEGA_RT_LIBRARY): ") + dlerror());
    }
    auto version     = reinterpret_cast<int (*)()>(dlsym(h, "fmr_api_version"));
    g_fm.plan_prefill = reinterpret_cast<decltype(g_fm.plan_prefill)>(dlsym(h, "fmr_plan_prefill"));
    if (version == nullptr || g_fm.plan_prefill == nullptr || version() < 1) {
        return fm_fail("libflagmega_rt has no fmr_plan_prefill (FlagMega runtime C API version 1)");
    }
    return true;
}

// Read the manifest (flagmega.export.ggml_cpu) and open the libraries; at registration, before any graph.
bool fm_configure() {
    const char * path = std::getenv("FLAGOS_CPU_AARCH64_FM_MANIFEST");
    if (path == nullptr || *path == '\0') {
        return false;
    }
    g_fm.configured = true;
    g_fm.manifest   = path;
    std::ifstream in(path);
    std::string   line, policy, kv_layout;
    if (!in || !std::getline(in, line) || line != "flagmega-ggml-cpu-manifest 2") {
        return fm_fail(std::string(path) + " is not a flagmega-ggml-cpu-manifest 2 (python -m flagmega.export.ggml_cpu)");
    }
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string        kind;
        ss >> kind;
        if (kind == "policy") {
            ss >> policy >> g_fm.workers;
        } else if (kind == "kv_layout") {
            ss >> kv_layout;
        } else if (kind == "capacity") {
            ss >> g_fm.capacity;
        } else if (kind == "rdata") {
            std::string sha;
            ss >> g_fm.rdata_bytes >> sha;
        } else if (kind == "share_map") {
            ss >> g_fm.share_map;
        } else if (kind == "program") {
            fm_program p;
            std::string sha;
            ss >> p.id >> p.rows >> p.logits_rows >> p.library >> sha;
            if (ss.fail() || p.id != int(g_fm.programs.size()) || p.rows <= 0) {
                return fm_fail("malformed program record: " + line);
            }
            g_fm.programs.push_back(p);
        } else if (kind == "arg") {
            fm_arg a;
            size_t pid = 0, idx = 0;
            ss >> pid >> idx >> a.name >> a.role >> a.dtype >> a.lanes >> a.bytes;
            int64_t d;
            while (ss >> d) {
                a.dims.push_back(d);
            }
            if (pid >= g_fm.programs.size() || idx != g_fm.programs[pid].args.size() || a.bytes == 0) {
                return fm_fail("malformed arg record: " + line);
            }
            g_fm.programs[pid].args.push_back(a);
        } else if (!kind.empty()) {
            return fm_fail("unknown manifest record: " + line);
        }
    }
    if (policy != "cpu-worker/v1" || kv_layout != "llama" || g_fm.capacity <= 0 || g_fm.rdata_bytes == 0 ||
        g_fm.programs.empty() || g_fm.programs[0].rows != 1) {
        return fm_fail("manifest needs policy cpu-worker/v1, kv_layout llama, capacity, rdata and the decode program 0");
    }
    const char * share = std::getenv("FLAGOS_CPU_AARCH64_SHARE_MAP");
    if (share == nullptr || g_fm.share_map != share) {
        return fm_fail("FLAGOS_CPU_AARCH64_SHARE_MAP must be the manifest's share map " + g_fm.share_map);
    }
    if (!fm_load_rt()) {
        return false;
    }
    for (fm_program & p : g_fm.programs) {
        p.a_ids = fm_role(p, "input_ids");
        p.a_logits = fm_role(p, "logits");
        p.a_seq = fm_role(p, "kv.seq_lens");
        p.a_slot = fm_role(p, "kv.slot_mapping");
        p.a_qsl = fm_role(p, "kv.query_start_loc");
        p.a_bt = fm_role(p, "kv.block_table");
        p.a_kv = fm_role(p, "kv.kv_caches");
        p.a_conv = fm_role(p, "gdn.convolution");
        p.a_rec = fm_role(p, "gdn.recurrent");
        p.a_ple_rows = fm_role(p, "ple_rows");
        p.a_ple = fm_role(p, "ple.history");
        p.a_ple_table = fm_role(p, "ple_table_rows");
        if (p.a_ids < 0 || p.a_logits < 0 || p.a_seq < 0 || p.a_slot < 0 || p.a_qsl < 0 || p.a_bt < 0 || p.a_kv < 0 ||
            p.a_conv < 0 || p.a_rec < 0 || fm_role(p, "pool.rdata") < 0) {
            return fm_fail("program " + std::to_string(p.id) + " is not a Qwen3.5 hybrid program (input_ids, logits, "
                           "gdn.*, kv.*, pool.rdata)");
        }
        if ((p.a_ple_rows < 0) != (p.a_ple < 0)) {
            return fm_fail("program " + std::to_string(p.id) + ": ple_rows input and ple.history state must come together");
        }
        const fm_arg & kv = p.args[size_t(p.a_kv)], & cv = p.args[size_t(p.a_conv)], & rc = p.args[size_t(p.a_rec)];
        const fm_arg & lg = p.args[size_t(p.a_logits)];
        if (kv.dtype != "bfloat16" || kv.dims.size() != 6 || kv.dims[0] != 1 || kv.dims[2] != 2 ||
            kv.dims[3] != g_fm.capacity || cv.dtype != "bfloat16" || cv.dims.size() != 3 || rc.dtype != "float32" ||
            p.args[size_t(p.a_ids)].dtype != "int32" || lg.dtype != "float32" ||
            p.args[size_t(p.a_slot)].dtype != "int64") {
            return fm_fail("program " + std::to_string(p.id) + ": unexpected state types or shapes (one KV block of "
                           "the capacity, bf16 KV and convolution, f32 recurrent)");
        }
        if (p.a_ple >= 0) {
            const fm_arg & pl = p.args[size_t(p.a_ple)];
            const fm_arg & pr = p.args[size_t(p.a_ple_rows)];
            if (pl.dtype != "float32" || pl.dims.size() != 3 || pr.dtype != "int32" || pr.dims.size() != 2 ||
                pr.dims[0] != p.rows || pr.dims[1] <= 0 || pl.dims[0] <= 0 || pl.dims[1] <= 0 || pl.dims[2] <= 0) {
                return fm_fail("program " + std::to_string(p.id) + ": unexpected PLE state (f32 [layers][history][channels] "
                               "history, int32 [rows][heads] ple_rows)");
            }
        }
        if (p.a_ple_table >= 0) {
            const fm_arg & pt = p.args[size_t(p.a_ple_table)];
            if (p.a_ple_rows < 0 || pt.dtype != "uint8" || pt.dims.size() != 2 ||
                pt.dims[0] != p.rows * p.args[size_t(p.a_ple_rows)].dims[1] || pt.dims[1] <= 0) {
                return fm_fail("program " + std::to_string(p.id) + ": ple_table_rows must be uint8 [rows * heads][row bytes] "
                               "next to ple_rows");
            }
        }
        if ((p.a_ple_table >= 0) != (g_fm.programs[0].a_ple_table >= 0) ||
            (p.a_ple_table >= 0 && &p != &g_fm.programs[0] &&
             p.args[size_t(p.a_ple_table)].dims[1] != g_fm.ple_row_bytes)) {
            return fm_fail("program " + std::to_string(p.id) + ": every program must take the PLE table the same way "
                           "(pooled, or ple_table_rows of one row size)");
        }
        if (&p == &g_fm.programs[0]) {
            g_fm.kv_bytes   = kv.bytes;
            g_fm.conv_bytes = cv.bytes;
            g_fm.rec_bytes  = rc.bytes;
            g_fm.kv_layers  = kv.dims[1];
            g_fm.kv_row     = kv.dims[4] * kv.dims[5] * kv.lanes;
            g_fm.n_gdn      = cv.dims[0];
            g_fm.conv_dim   = cv.dims[1] * cv.lanes;
            g_fm.conv_hist  = cv.dims[2];
            g_fm.conv_lanes = cv.lanes;
            g_fm.vocab      = lg.dims.back();
            if (p.a_ple >= 0) {
                const fm_arg & pl = p.args[size_t(p.a_ple)];
                g_fm.ple_bytes    = pl.bytes;
                g_fm.n_ple        = pl.dims[0];
                g_fm.ple_hist     = pl.dims[1];
                g_fm.ple_channels = pl.dims[2];
                g_fm.ple_n_heads  = p.args[size_t(p.a_ple_rows)].dims[1];
            }
            g_fm.ple_row_bytes = p.a_ple_table >= 0 ? p.args[size_t(p.a_ple_table)].dims[1] : 0;
        } else if (kv.bytes != g_fm.kv_bytes || cv.bytes != g_fm.conv_bytes || rc.bytes != g_fm.rec_bytes ||
                   lg.dims.back() != g_fm.vocab ||
                   (p.a_ple >= 0 && p.args[size_t(p.a_ple)].bytes != g_fm.ple_bytes)) {
            return fm_fail("program " + std::to_string(p.id) + " has another sequence state than the decode program");
        }
        if (p.logits_rows != 1 && p.logits_rows != p.rows) {
            return fm_fail("program " + std::to_string(p.id) + ": logits of " + std::to_string(p.logits_rows) + " rows");
        }
        void * h = dlopen(p.library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) {
            return fm_fail(std::string("cannot open ") + p.library + ": " + dlerror());
        }
        auto count = reinterpret_cast<int (*)()>(dlsym(h, "flagmega_argument_count"));
        auto abi   = reinterpret_cast<int (*)()>(dlsym(h, "flagmega_abi_version"));
        auto pol   = reinterpret_cast<const char * (*)()>(dlsym(h, "flagmega_execution_policy"));
        p.launch   = reinterpret_cast<fm_program::launch_fn>(dlsym(h, "flagmega_launch"));
        if (count == nullptr || abi == nullptr || pol == nullptr || p.launch == nullptr || count() != int(p.args.size()) ||
            abi() != 1 || std::strcmp(pol(), "cpu-worker/v1") != 0) {
            return fm_fail(p.library + " is not the manifest's FlagMega C++ package (cpu-worker/v1)");
        }
        const int workers = env_int("FLAGOS_CPU_AARCH64_FM_WORKERS", 0);
        if (workers > 0) {
            auto set = reinterpret_cast<int (*)(int)>(dlsym(h, "flagmega_set_worker_count"));
            if (set == nullptr || workers > g_fm.workers || set(workers) != 0) {
                return fm_fail("cannot set " + std::to_string(workers) + " FlagMega workers");
            }
        }
    }
    g_fm.ok = true;
    std::string sizes;
    for (const fm_program & p : g_fm.programs) {
        sizes += (sizes.empty() ? "" : ",") + std::to_string(p.rows) + (p.logits_rows > 1 ? "*" : "");
    }
    GGML_LOG_INFO("FlagOS cpu-aarch64 FM: %zu programs (rows %s), KV %lld cells x %lld attention layers, %lld GDN "
                  "layers, vocab %lld\n", g_fm.programs.size(), sizes.c_str(), (long long) g_fm.capacity,
                  (long long) g_fm.kv_layers, (long long) g_fm.n_gdn, (long long) g_fm.vocab);
    return true;
}

// llama.cpp's state tensor kind from its name: 0 cache_k, 1 cache_v, 2 cache_r, 3 cache_s, 4 cache_ple_r; -1 not a state tensor.
int fm_state_kind(const ggml_tensor * t, int * il) {
    static const char * const names[5] = { "cache_k_l%d%n", "cache_v_l%d%n", "cache_r_l%d%n", "cache_s_l%d%n",
                                           "cache_ple_r_l%d%n" };
    if (t->view_src != nullptr) {
        return -1;  // a view of a state tensor (core initializes views itself)
    }
    for (int k = 0; k < 5; ++k) {
        int used = 0;
        if (std::sscanf(t->name, names[k], il, &used) == 1 && t->name[used] == '\0') {
            return k;
        }
    }
    return -1;
}

size_t fm_slot(int kind) {
    return kind < 2   ? size_t(g_fm.capacity * g_fm.kv_row) * 2
           : kind == 2 ? g_fm.conv_bytes / size_t(g_fm.n_gdn)
           : kind == 3 ? g_fm.rec_bytes / size_t(g_fm.n_gdn)
                       : g_fm.ple_bytes / size_t(g_fm.n_ple);
}

// The bytes a state tensor takes in its buffer: cache_r holds the packed bf16 convolution state of its layer;
// cache_ple_r holds the f32 PLE convolution history (transposed to the program's [history][channel] layout).
bool fm_alloc_size(const ggml_tensor * t, size_t * size) {
    int il = 0, k = fm_state_kind(t, &il);
    if (!g_fm.ok || (k != 2 && k != 4)) {
        return false;
    }
    *size = fm_slot(k);
    return true;
}

// Place llama.cpp's state tensors of one allocation in the programs' state layout: one chunk per state buffer (KV,
// convolution, recurrent) present in the list. 1: placed, 0: no state tensor in the list, -1: invalid.
int fm_place(ggml_tensor * const * tensors, int n, flagos_core_placement * out, std::vector<int> * kinds_of_chunks) {
    if (!g_fm.ok) {
        return 0;
    }
    std::map<int, std::vector<int>> layers;  // kind -> sorted layer ids
    for (int i = 0; i < n; ++i) {
        int il = 0, k = fm_state_kind(tensors[i], &il);
        if (k >= 0) {
            layers[k].push_back(il);
        }
    }
    if (layers.empty()) {
        return 0;
    }
    for (auto & kv : layers) {
        std::sort(kv.second.begin(), kv.second.end());
        const int64_t want = kv.first < 2 ? g_fm.kv_layers : kv.first == 4 ? g_fm.n_ple : g_fm.n_gdn;
        if (int64_t(kv.second.size()) != want) {
            fm_fail("llama.cpp allocates " + std::to_string(kv.second.size()) + " state tensors of kind " +
                    std::to_string(kv.first) + "; the programs have " + std::to_string(want) + " such layers");
            return -1;
        }
    }
    std::map<int, int> chunk_of_buffer;  // 0 KV, 1 convolution, 2 recurrent, 3 PLE history -> chunk
    out->chunk_of.assign(size_t(n), -1);
    out->offset_of.assign(size_t(n), 0);
    out->chunk_sizes.clear();
    kinds_of_chunks->clear();
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t  = tensors[i];
        int                 il = 0;
        const int           k  = fm_state_kind(t, &il);
        if (k < 0) {
            continue;
        }
        const auto &  ids  = layers[k];
        const int64_t rank = std::lower_bound(ids.begin(), ids.end(), il) - ids.begin();
        const char *  why  = nullptr;
        if (k < 2) {
            why = t->type != GGML_TYPE_BF16                        ? "not bf16 (run with -ctk bf16 -ctv bf16)"
                  : t->ne[0] != g_fm.kv_row || t->ne[2] != 1       ? "not one stream of cells of the program's rows (-np 1)"
                  : t->ne[1] > g_fm.capacity                       ? "more cells than the programs' capacity (-c)"
                                                                   : nullptr;
        } else if (k == 2) {
            why = t->type != GGML_TYPE_F32 || ggml_nelements(t) != g_fm.conv_dim * g_fm.conv_hist
                      ? "not one f32 convolution state of the program's channels (-np 1)" : nullptr;
        } else if (k == 3) {
            why = t->type != GGML_TYPE_F32 || ggml_nbytes(t) != fm_slot(3)
                      ? "not one f32 recurrent state of the program's heads (-np 1)" : nullptr;
        } else {
            why = t->type != GGML_TYPE_F32 || ggml_nelements(t) != g_fm.ple_channels * g_fm.ple_hist
                      ? "not one f32 PLE convolution history of the program's channels (-np 1)" : nullptr;
        }
        if (why != nullptr) {
            fm_fail(std::string(t->name) + ": " + why);
            return -1;
        }
        const int buffer = k < 2 ? 0 : k - 1;
        auto      it     = chunk_of_buffer.find(buffer);
        if (it == chunk_of_buffer.end()) {
            it = chunk_of_buffer.emplace(buffer, int(out->chunk_sizes.size())).first;
            out->chunk_sizes.push_back(buffer == 0 ? g_fm.kv_bytes : buffer == 1 ? g_fm.conv_bytes
                                       : buffer == 2 ? g_fm.rec_bytes : g_fm.ple_bytes);
            kinds_of_chunks->push_back(buffer);
        }
        out->chunk_of[size_t(i)]  = it->second;
        out->offset_of[size_t(i)] = size_t(k < 2 ? (rank * 2 + k) : rank) * fm_slot(k);
    }
    return 1;
}

// A new context (llama-bench's next test, a reloaded model) allocates new state buffers: every program's launch
// arguments follow them.
void fm_bind_state() {
    for (fm_program & p : g_fm.programs) {
        p.args[size_t(p.a_kv)].data   = g_fm.kv;
        p.args[size_t(p.a_conv)].data = g_fm.conv;
        p.args[size_t(p.a_rec)].data  = g_fm.rec;
        if (p.a_ple >= 0) {
            p.args[size_t(p.a_ple)].data = g_fm.ple;
        }
        p.ptrs.clear();
        for (const fm_arg & a : p.args) {
            p.ptrs.push_back(a.data);
        }
    }
}

bool fm_placed(ggml_tensor * const * tensors, int n, void * const * chunks, int n_chunks) {
    flagos_core_placement pl;
    std::vector<int>      kinds;
    if (fm_place(tensors, n, &pl, &kinds) != 1 || int(kinds.size()) != n_chunks) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fm.mutex);
    for (auto it = g_fm.state.begin(); it != g_fm.state.end();) {  // the previous context's tensors of these kinds
        const int k = it->second.first;
        bool      replaced = false;
        for (int kind : kinds) {
            replaced = replaced || (kind == 0 ? k < 2 : k == kind + 1);
        }
        it = replaced ? g_fm.state.erase(it) : std::next(it);
    }
    for (int c = 0; c < n_chunks; ++c) {
        void *& slot = kinds[size_t(c)] == 0 ? g_fm.kv : kinds[size_t(c)] == 1 ? g_fm.conv
                       : kinds[size_t(c)] == 2 ? g_fm.rec : g_fm.ple;
        slot         = chunks[c];
        std::memset(chunks[c], 0, pl.chunk_sizes[size_t(c)]);
    }
    for (int i = 0; i < n; ++i) {
        int il = 0, k = fm_state_kind(tensors[i], &il);
        if (k >= 0) {
            std::vector<int> ids;
            for (int j = 0; j < n; ++j) {
                int jl = 0;
                if (fm_state_kind(tensors[j], &jl) == k) {
                    ids.push_back(jl);
                }
            }
            std::sort(ids.begin(), ids.end());
            g_fm.state[tensors[i]] = { k, int(std::lower_bound(ids.begin(), ids.end(), il) - ids.begin()) };
        }
    }
    fm_bind_state();
    g_fm.length = 0;
    GGML_LOG_INFO("FlagOS cpu-aarch64 FM: %d llama.cpp state buffers are the programs' state (KV %s, GDN %s)\n", n_chunks,
                  g_fm.kv != nullptr ? "placed" : "-", g_fm.conv != nullptr && g_fm.rec != nullptr ? "placed" : "-");
    return true;
}

// cache_r: llama.cpp's f32 [channel][history] <-> the programs' bf16 [channel / L][history][channel % L].
bool fm_is_conv(const ggml_tensor * t, int * layer) {
    const auto it = g_fm.state.find(t);
    if (it == g_fm.state.end() || it->second.first != 2) {
        return false;
    }
    *layer = it->second.second;
    return true;
}

uint16_t * fm_conv_at(int layer, int64_t element) {
    const int64_t c = element / g_fm.conv_hist, h = element % g_fm.conv_hist, L = g_fm.conv_lanes;
    return static_cast<uint16_t *>(g_fm.conv) + size_t(layer) * size_t(g_fm.conv_dim * g_fm.conv_hist) +
           size_t(((c / L) * g_fm.conv_hist + h) * L + c % L);
}

bool fm_conv_transfer(const ggml_tensor * t, void * data, size_t soff, size_t sz, bool to_state) {
    int layer = 0;
    if (!fm_is_conv(t, &layer) || soff % 4 != 0 || sz % 4 != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fm.mutex);
    auto * f = static_cast<float *>(data);
    for (size_t i = 0; i < sz / 4; ++i) {
        uint16_t * s = fm_conv_at(layer, int64_t(soff / 4 + i));
        if (to_state) {
            *s = ggml_fp32_to_bf16(f[i]).bits;
        } else {
            const uint32_t u = uint32_t(*s) << 16;
            std::memcpy(&f[i], &u, 4);
        }
    }
    return true;
}

bool fm_conv_fill(const ggml_tensor * t, uint8_t value, size_t soff, size_t sz) {
    int layer = 0;
    if (!fm_is_conv(t, &layer) || value != 0 || soff % 4 != 0 || sz % 4 != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fm.mutex);
    for (size_t i = 0; i < sz / 4; ++i) {
        *fm_conv_at(layer, int64_t(soff / 4 + i)) = 0;
    }
    return true;
}

// cache_ple_r: llama.cpp's f32 [channel][history] <-> the programs' f32 [history][channel] (a transpose, both f32).
bool fm_is_ple(const ggml_tensor * t, int * layer) {
    const auto it = g_fm.state.find(t);
    if (it == g_fm.state.end() || it->second.first != 4) {
        return false;
    }
    *layer = it->second.second;
    return true;
}

float * fm_ple_at(int layer, int64_t element) {
    const int64_t c = element / g_fm.ple_hist, h = element % g_fm.ple_hist;
    return static_cast<float *>(g_fm.ple) + size_t(layer) * size_t(g_fm.ple_channels * g_fm.ple_hist) +
           size_t(h * g_fm.ple_channels + c);
}

bool fm_ple_transfer(const ggml_tensor * t, void * data, size_t soff, size_t sz, bool to_state) {
    int layer = 0;
    if (!fm_is_ple(t, &layer) || soff % 4 != 0 || sz % 4 != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fm.mutex);
    auto * f = static_cast<float *>(data);
    for (size_t i = 0; i < sz / 4; ++i) {
        float * s = fm_ple_at(layer, int64_t(soff / 4 + i));
        if (to_state) {
            *s = f[i];
        } else {
            f[i] = *s;
        }
    }
    return true;
}

bool fm_ple_fill(const ggml_tensor * t, uint8_t value, size_t soff, size_t sz) {
    int layer = 0;
    if (!fm_is_ple(t, &layer) || value != 0 || soff % 4 != 0 || sz % 4 != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fm.mutex);
    for (size_t i = 0; i < sz / 4; ++i) {
        *fm_ple_at(layer, int64_t(soff / 4 + i)) = 0.0f;
    }
    return true;
}

// The programs' own arguments: inputs, results, positions and pools (zeroed); rdata = the shared pool.
bool fm_buffers() {
    if (g_fm.buffers) {
        return true;
    }
    if (g_share.base == nullptr || g_share.size != g_fm.rdata_bytes) {
        return fm_fail("the programs read a " + std::to_string(g_fm.rdata_bytes) + "-byte rdata pool; the shared pool is " +
                       std::to_string(g_share.size) + " bytes (FLAGOS_CPU_AARCH64_SHARE_MAP of the manifest)");
    }
    if (g_fm.kv == nullptr || g_fm.conv == nullptr || g_fm.rec == nullptr ||
        (g_fm.n_ple > 0 && g_fm.ple == nullptr)) {
        return fm_fail("llama.cpp's KV cache and GDN/PLE state were not placed as the programs' state (allocated before "
                       "the provider loaded its manifest?)");
    }
    for (fm_program & p : g_fm.programs) {
        for (fm_arg & a : p.args) {
            if (a.role == "pool.rdata") {
                a.data = g_share.base;
            } else if (a.data == nullptr && rt_buffer_alloc_raw(a.bytes, &a.data) != FLAGOS_CORE_STATUS_SUCCESS) {
                return fm_fail("cannot allocate " + a.name);
            }
        }
        static_cast<int32_t *>(p.args[size_t(p.a_bt)].data)[0] = 0;  // one block: cell = position
        p.ptrs.clear();
        for (const fm_arg & a : p.args) {
            p.ptrs.push_back(a.data);
        }
    }
    g_fm.buffers = true;
    return true;
}

// One launch of program p on tokens [0, rows) at position pos; logits (f32, logits_rows x vocab) left in its result.
bool fm_launch(fm_program & p, const int32_t * tokens, int64_t pos, const int32_t * ple_rows) {
    if (pos + p.rows > g_fm.capacity) {
        return fm_fail("positions [" + std::to_string(pos) + ", " + std::to_string(pos + p.rows) +
                       ") past the programs' KV capacity " + std::to_string(g_fm.capacity));
    }
    std::memcpy(p.args[size_t(p.a_ids)].data, tokens, size_t(p.rows) * sizeof(int32_t));
    if (p.a_ple_rows >= 0 && p.a_ple_table >= 0) {
        // the table stays in llama.cpp's GGUF mapping: gather this chunk's hashed rows (raw bytes, the program
        // decodes them exactly as it decoded its pooled copy) and pass each row's index into the gathered input
        const int64_t n  = int64_t(p.rows) * g_fm.ple_n_heads;
        auto *        dst = static_cast<uint8_t *>(p.args[size_t(p.a_ple_table)].data);
        auto *        idx = static_cast<int32_t *>(p.args[size_t(p.a_ple_rows)].data);
        const size_t  rb  = size_t(g_fm.ple_row_bytes);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t row = ple_rows[size_t(i)];
            if (row < 0 || row >= g_fm.ple_table_n) {
                return fm_fail("PLE row " + std::to_string(row) + " outside the table's " + std::to_string(g_fm.ple_table_n));
            }
            std::memcpy(dst + size_t(i) * rb, g_fm.ple_table + size_t(row) * g_fm.ple_table_nb1, rb);
            idx[size_t(i)] = int32_t(i);
        }
    } else if (p.a_ple_rows >= 0) {
        // llama.cpp already hashed the n-grams (token-major, ple_n_heads per token); copy this chunk's rows
        std::memcpy(p.args[size_t(p.a_ple_rows)].data, ple_rows,
                    size_t(p.rows) * size_t(g_fm.ple_n_heads) * sizeof(int32_t));
    }
    *static_cast<int32_t *>(p.args[size_t(p.a_seq)].data) = int32_t(pos);  // tokens cached before this call
    auto * slots = static_cast<int64_t *>(p.args[size_t(p.a_slot)].data);
    const size_t n_slots = p.args[size_t(p.a_slot)].bytes / sizeof(int64_t);
    for (size_t i = 0; i < n_slots; ++i) {
        slots[i] = pos + int64_t(i);  // the cells the call writes (cell = position)
    }
    auto * qsl = static_cast<int32_t *>(p.args[size_t(p.a_qsl)].data);
    qsl[0]     = 0;
    qsl[p.args[size_t(p.a_qsl)].bytes / sizeof(int32_t) - 1] = p.rows;
    const int rc = p.launch(p.ptrs.data(), nullptr);
    static const bool trace = env_on("FLAGOS_CPU_AARCH64_TRACE");
    if (trace && rc == 0) {
        const auto * l    = static_cast<const float *>(p.args[size_t(p.a_logits)].data) +
                         size_t(p.logits_rows - 1) * size_t(g_fm.vocab);
        int64_t      best = 0;
        for (int64_t v = 1; v < g_fm.vocab; ++v) {
            best = l[v] > l[best] ? v : best;
        }
        GGML_LOG_INFO("FlagOS cpu-aarch64 FM: program %d (%d rows) at %lld, tokens %d..%d, argmax %lld\n", p.id, p.rows,
                      (long long) pos, tokens[0], tokens[p.rows - 1], (long long) best);
    }
    return rc == 0 ? true : fm_fail("flagmega_launch of program " + std::to_string(p.id) + " failed with " + std::to_string(rc));
}

// ---------------------------------------------------------------- core runtime ops

struct cpu_plan {
    std::vector<ggml_tensor *> steps;
    // FM: the device holds the whole graph and runs it as FlagMega programs
    enum kind_t { KERNELS, FM } kind = KERNELS;
    ggml_cgraph *              graph = nullptr;
    ggml_tensor *              tokens = nullptr, * pos = nullptr, * output = nullptr, * out_ids = nullptr;
    ggml_tensor *              ple_rows = nullptr;  // qwen4exp: the host n-gram rows input (ple_n_heads * n_tokens, I32)
    ggml_tensor *              ple_table = nullptr;  // qwen4exp: the table that GET_ROWS reads (llama.cpp's GGUF mapping)
    std::vector<ggml_tensor *> kv_idx;  // SET_ROWS indices into cache_k/v: llama.cpp's cell of each row
    int64_t                    n_tokens = 0;
};

struct cpu_device {
    flagos_core_device_context core_dev;
    std::mutex                 buffers_mutex;
    std::map<void *, size_t>   buffers;  // base -> mapped size
};

cpu_device  g_device;
bool        g_ready = false;
std::mutex  g_mutex;

long meminfo_kb(const char * key) {
    std::ifstream f("/proc/meminfo");
    std::string   k, unit;
    long          v = -1;
    while (f >> k >> v >> unit) {
        if (k == key) {
            return v;
        }
    }
    return -1;
}

flagos_core_status rt_device_memory(void *, void *, size_t * free, size_t * total) {
    const long avail = meminfo_kb("MemAvailable:"), all = meminfo_kb("MemTotal:");
    const size_t fallback = size_t(sysconf(_SC_PHYS_PAGES)) * size_t(sysconf(_SC_PAGESIZE));
    *total = all > 0 ? size_t(all) * 1024 : fallback;
    *free  = avail > 0 ? size_t(avail) * 1024 : *total;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

// Anonymous memory, 2 MiB aligned with transparent huge pages for large buffers (the weights).
flagos_core_status rt_buffer_alloc_raw(size_t size, void ** out) {
    const size_t len = std::max<size_t>(size, 1);
    void *       p   = mmap(nullptr, len + HUGE_PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return FLAGOS_CORE_STATUS_ALLOC_FAILED;
    }
    const uintptr_t raw   = reinterpret_cast<uintptr_t>(p);
    const uintptr_t base  = (raw + HUGE_PAGE - 1) & ~uintptr_t(HUGE_PAGE - 1);
    const size_t    head  = base - raw;
    if (head != 0) {
        munmap(p, head);
    }
    const size_t tail = HUGE_PAGE - head;
    if (tail != 0) {
        munmap(reinterpret_cast<void *>(base + len), tail);
    }
#ifdef MADV_HUGEPAGE
    if (len >= HUGE_PAGE) {
        madvise(reinterpret_cast<void *>(base), len, MADV_HUGEPAGE);
    }
#endif
    std::lock_guard<std::mutex> lock(g_device.buffers_mutex);
    g_device.buffers[reinterpret_cast<void *>(base)] = len;
    *out = reinterpret_cast<void *>(base);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_buffer_alloc(void *, void *, size_t size, void ** out) {
    {
        std::lock_guard<std::mutex> lock(g_share_mutex);
        if (g_share.pending && size == g_share.size) {
            g_share.pending = false;
            *out            = g_share.base;  // the placed weights' chunk is the rdata pool
            return FLAGOS_CORE_STATUS_SUCCESS;
        }
    }
    return rt_buffer_alloc_raw(size, out);
}

void rt_buffer_free(void *, void * buf) {
    {
        std::lock_guard<std::mutex> lock(g_share_mutex);
        if (buf == g_share.base) {
            return;  // the pool outlives the model's buffers (FlagMega's, or reused by the next load)
        }
    }
    std::lock_guard<std::mutex> lock(g_device.buffers_mutex);
    auto it = g_device.buffers.find(buf);
    if (it != g_device.buffers.end()) {
        munmap(it->first, it->second);
        g_device.buffers.erase(it);
    }
}

void * rt_buffer_base(void *, void * buf) {
    return buf;
}

flagos_core_status rt_buffer_clear(void *, void * buf, uint8_t value, size_t size) {
    std::memset(buf, value, size);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_mem_write(void *, void * buf, size_t off, const void * src, size_t sz) {
    std::memcpy(static_cast<char *>(buf) + off, src, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_mem_read(void *, void * buf, size_t off, void * dst, size_t sz) {
    std::memcpy(dst, static_cast<const char *>(buf) + off, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_mem_fill(void *, void * buf, size_t off, uint8_t val, size_t sz) {
    std::memset(static_cast<char *>(buf) + off, val, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_mem_copy_d2d(void *, void * dst, size_t doff, void * src, size_t soff, size_t sz) {
    std::memmove(static_cast<char *>(dst) + doff, static_cast<const char *>(src) + soff, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

flagos_core_status rt_stream_create(void *, void *, void ** out) {
    static int token = 0;
    *out             = &token;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void rt_stream_destroy(void *, void *) {}

flagos_core_status rt_stream_synchronize(void *, void *) {
    return FLAGOS_CORE_STATUS_SUCCESS;
}

bool rt_supports_op(void *, const ggml_tensor * op) {
    // FlagMega programs: every op, so that the scheduler hands the device each graph whole
    return whole_graph() || claims(op);
}

void * rt_plan_create(void *) {
    return new cpu_plan();
}

void rt_plan_destroy(void *, void * plan) {
    delete static_cast<cpu_plan *>(plan);
}

void rt_plan_reset(void *, void * plan) {
    *static_cast<cpu_plan *>(plan) = {};
}

bool is_noop(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return ggml_is_empty(t);
    }
}

ggml_tensor * find_src(ggml_cgraph * g, const char * name) {
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_tensor * t = ggml_graph_node(g, i);
        for (int j = 0; j < GGML_MAX_SRC && t->src[j] != nullptr; ++j) {
            if (std::strcmp(t->src[j]->name, name) == 0) {
                return t->src[j];
            }
        }
    }
    return nullptr;
}

// A graph of the whole model (the device holds every graph whole when FlagMega runs the model): token ids into the
// embedding (the first node, GET_ROWS of an I32 leaf), positions (inp_pos), the KV cells llama.cpp writes (SET_ROWS
// indices into cache_k/v), the output rows (out_ids, or every row) and the logits (result_output). Anything
// else is refused at plan time: the model's graphs never fall back to ggml-cpu.
bool fm_plan(ggml_cgraph * g, cpu_plan & plan) {
    const int n = ggml_graph_n_nodes(g);
    plan.graph  = g;
    plan.pos    = find_src(g, "inp_pos");
    plan.out_ids = find_src(g, "out_ids");  // llama_graph's build_inp_out_ids (absent when every row is an output)
    for (int i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_graph_node(g, i);
        if (t->op == GGML_OP_SET_ROWS && t->src[1] != nullptr && t->src[2] != nullptr) {
            const ggml_tensor * dst = t->src[2];
            while (dst->view_src != nullptr) {
                dst = dst->view_src;
            }
            if (std::strncmp(dst->name, "cache_k_l", 9) == 0 || std::strncmp(dst->name, "cache_v_l", 9) == 0) {
                // without flash attention llama.cpp keeps V transposed (rows of one value): not the programs' layout
                if (std::strncmp(dst->name, "cache_v_l", 9) == 0 && t->src[0]->ne[0] == 1 && dst->ne[0] != 1) {
                    return fm_fail(std::string(dst->name) + " is transposed (flash attention off): run with -fa on");
                }
                if (std::find(plan.kv_idx.begin(), plan.kv_idx.end(), t->src[1]) == plan.kv_idx.end()) {
                    plan.kv_idx.push_back(t->src[1]);
                }
            }
        }
    }
    ggml_tensor * last = n > 0 ? ggml_graph_node(g, n - 1) : nullptr;
    if (plan.pos == nullptr) {
        return fm_fail("graph has no inp_pos (" + std::to_string(n) + " nodes)");
    }
    // inp_pos is sized to the batch (n_batch), not the ubatch, so its ne[0] overstates the token count
    // (e.g. 2048 vs 512). Take n_tokens from the token input, which llama.cpp sizes to ubatch.n_tokens
    // (llm_graph_input_embd::tokens, "inp_tokens"); the PLE gather rows are then n_heads * n_tokens.
    ggml_tensor * inp_tokens = find_src(g, "inp_tokens");
    if (inp_tokens == nullptr) {
        return fm_fail("graph has no inp_tokens (" + std::to_string(n) + " nodes)");
    }
    plan.n_tokens = inp_tokens->ne[0];
    plan.tokens   = inp_tokens;
    // the token embedding rows (ne[0] == n_tokens) and, for qwen4, the PLE gather rows (ne[0] == n_heads * n_tokens).
    // qwen4's graph starts with the PLE gather, qwen3.5's with the token embedding: match by size, not by position.
    const int64_t ple_rows_len = g_fm.ple_n_heads * plan.n_tokens;
    for (int i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_graph_node(g, i);
        if (t->op != GGML_OP_GET_ROWS || t->src[1] == nullptr || t->src[1]->type != GGML_TYPE_I32) {
            continue;
        }
        ggml_tensor * rows = t->src[1];
        if (rows->ne[0] == plan.n_tokens && plan.tokens == nullptr) {
            plan.tokens = rows;
        } else if (ple_rows_len > 0 && rows->ne[0] == ple_rows_len && plan.ple_rows == nullptr) {
            plan.ple_rows  = rows;
            plan.ple_table = t->src[0];
        }
    }
    if (plan.tokens == nullptr || (g_fm.ple_n_heads > 0 && plan.ple_rows == nullptr)) {
        return fm_fail("graph does not start with the token embedding" +
                       std::string(g_fm.ple_n_heads > 0 ? " and the PLE gather rows" : "") + " (" +
                       std::to_string(n) + " nodes)");
    }
    if (plan.pos == nullptr || plan.kv_idx.empty() || last == nullptr || std::strcmp(last->name, "result_output") != 0 ||
        last->type != GGML_TYPE_F32 || last->ne[0] != g_fm.vocab) {
        return fm_fail("graph of " + std::to_string(plan.n_tokens) + " tokens is not the whole model (inp_pos, KV "
                       "writes, result_output of the vocab)");
    }
    plan.output = last;
    plan.kind   = cpu_plan::FM;
    return true;
}

// The cells llama.cpp writes for this call: rows at positions p0 + i in cells p0 + i (one sequence from 0).
bool fm_check_cells(const cpu_plan & plan, int64_t p0) {
    const auto * pos = static_cast<const int32_t *>(plan.pos->data);
    for (int64_t i = 0; i < plan.n_tokens; ++i) {
        if (pos[i] != p0 + i) {
            return fm_fail("row " + std::to_string(i) + " is at position " + std::to_string(pos[i]) +
                           " after position " + std::to_string(p0) + " (one sequence, contiguous positions)");
        }
    }
    for (const ggml_tensor * idx : plan.kv_idx) {
        if (idx->type != GGML_TYPE_I64 || idx->ne[0] < plan.n_tokens) {
            return fm_fail(std::string("unexpected KV index tensor ") + idx->name);
        }
        for (int64_t i = 0; i < plan.n_tokens; ++i) {
            const int64_t cell = static_cast<const int64_t *>(idx->data)[i];
            if (cell != p0 + i) {
                return fm_fail("row " + std::to_string(i) + " at position " + std::to_string(p0 + i) + " goes to KV cell " +
                               std::to_string(cell) + " (one sequence, cells = positions: no context shift)");
            }
        }
    }
    return true;
}

// Run rows [from, to) of the call's tokens at positions p0 + from... as fmr_plan_prefill's exact plan (the largest
// prefill programs that fit, the rest as decode steps). The logits of row to - 1 (and, with all-logits programs, of
// every row a prefill chunk covers) go straight to their output rows of `out` (want: row -> output index; done once
// written). No copy is kept: an all-logits perplexity call has thousands of output rows of a 248K vocabulary.
bool fm_run_rows(const int32_t * tokens, const int32_t * ple_base, int64_t from, int64_t to, int64_t p0,
                 std::map<int64_t, int64_t> & want, std::vector<bool> & written, float * out) {
    std::vector<fm_programs::fmr_prefill_program> sizes;
    std::vector<int>                              ids;
    for (const fm_program & p : g_fm.programs) {
        if (p.rows > 1) {
            sizes.push_back({ p.rows, 0.0 });
            ids.push_back(p.id);
        }
    }
    std::vector<fm_programs::fmr_chunk> chunks(size_t(to - from) + 1);
    const int count = g_fm.plan_prefill(to - from, g_fm.capacity - (p0 + from), sizes.data(), int(sizes.size()), 0.0,
                                        FMR_PLAN_LOGITS, chunks.data(), int(chunks.size()));
    if (count < 0) {
        return fm_fail("fmr_plan_prefill refused " + std::to_string(to - from) + " tokens");
    }
    int64_t row = from;
    for (int c = 0; c < count; ++c) {
        fm_program & p = chunks[size_t(c)].program < 0 ? g_fm.programs[0] : g_fm.programs[size_t(ids[size_t(chunks[size_t(c)].program)])];
        if (chunks[size_t(c)].valid != p.rows ||
            !fm_launch(p, tokens + row, p0 + row, ple_base ? ple_base + row * g_fm.ple_n_heads : nullptr)) {
            return chunks[size_t(c)].valid != p.rows ? fm_fail("a padded chunk (the CPU programs take whole rows)") : false;
        }
        const auto * logits = static_cast<const float *>(p.args[size_t(p.a_logits)].data);
        for (int r = 0; r < p.rows; ++r) {
            const int64_t at = row + r;
            const int     lr = p.logits_rows == 1 ? (r == p.rows - 1 ? 0 : -1) : r;
            auto          it = want.find(at);
            if (lr >= 0 && it != want.end() && !written[size_t(it->second)]) {
                std::memcpy(out + size_t(it->second) * size_t(g_fm.vocab), logits + size_t(lr) * size_t(g_fm.vocab),
                            size_t(g_fm.vocab) * sizeof(float));
                written[size_t(it->second)] = true;
            }
        }
        row += p.rows;
    }
    g_fm.length = p0 + to;
    return true;
}


// The PLE n-gram table's gathered rows (ple_n_heads per token) sit in the shared pool: with POOL=file each row's
// first touch is a major fault of the file mapping, serialised inside the gather at one NVMe latency each (and the
// 11 GiB table's pages get evicted again by the expert streams between calls).  Advising every row's pages before
// the launch queues those reads in parallel, so the gather takes page-cache hits instead.
static void ple_willneed(const int32_t * ple, int64_t n_tokens) {
    static const bool on = env_on("FLAGOS_CPU_AARCH64_PLE_WILLNEED");
    if (!on || ple == nullptr || n_tokens <= 0 || g_fm.ple_n_heads <= 0) {
        return;
    }
    const uint8_t * base = nullptr;
    size_t          nb1  = 0;
    int64_t         n_rows = 0;
    if (g_fm.ple_row_bytes > 0) {
        base = g_fm.ple_table, nb1 = g_fm.ple_table_nb1, n_rows = g_fm.ple_table_n;  // llama.cpp's GGUF mapping
    } else {
        std::lock_guard<std::mutex> lock(g_share_mutex);
        const auto it = g_share.map.find("per_layer_token_embd.weight");
        if (it == g_share.map.end() || it->second.nb1 == 0 || g_share.base == nullptr) {
            return;
        }
        base = reinterpret_cast<const uint8_t *>(g_share.base) + it->second.off, nb1 = it->second.nb1, n_rows = int64_t(it->second.nb2 / it->second.nb1);
    }
    if (base == nullptr || nb1 == 0) {
        return;
    }
    const size_t  page   = size_t(sysconf(_SC_PAGESIZE));
    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(size_t(n_tokens * g_fm.ple_n_heads));
    for (int64_t i = 0; i < n_tokens * g_fm.ple_n_heads; ++i) {
        const int64_t row = ple[size_t(i)];
        if (row < 0 || row >= n_rows) {
            continue;
        }
        const size_t a = size_t(reinterpret_cast<uintptr_t>(base)) + size_t(row) * nb1;
        const size_t b = a + nb1;
        spans.emplace_back(a & ~(page - 1), (b + page - 1) & ~(page - 1));
    }
    std::sort(spans.begin(), spans.end());
    spans.erase(std::unique(spans.begin(), spans.end()), spans.end());
    int64_t advised = 0;
    for (const auto & s : spans) {
        advised += ::madvise(reinterpret_cast<void *>(s.first), s.second - s.first, MADV_WILLNEED) == 0 ? 1 : 0;
    }
    static const bool trace = env_on("FLAGOS_CPU_AARCH64_TRACE");
    if (trace) {
        GGML_LOG_INFO("FlagOS cpu-aarch64 FM: ple WILLNEED %lld of %zu page spans\n", (long long) advised, spans.size());
    }
}

flagos_core_status fm_replay(const cpu_plan & plan) {
    std::unique_lock<std::mutex> lock(g_fm.mutex);
    if (!fm_buffers()) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    const auto *  tokens = static_cast<const int32_t *>(plan.tokens->data);
    const auto *  ple    = plan.ple_rows ? static_cast<const int32_t *>(plan.ple_rows->data) : nullptr;
    const int64_t p0     = static_cast<const int32_t *>(plan.pos->data)[0];
    if (!fm_check_cells(plan, p0)) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    if (g_fm.ple_row_bytes > 0) {
        const ggml_tensor * t = plan.ple_table;
        if (t == nullptr || t->data == nullptr || t->nb[1] < size_t(g_fm.ple_row_bytes) ||
            ggml_row_size(t->type, t->ne[0]) != size_t(g_fm.ple_row_bytes)) {
            fm_fail("the PLE table llama.cpp gathers from does not have the programs' row size " +
                    std::to_string(g_fm.ple_row_bytes));
            return FLAGOS_CORE_STATUS_FAILED;
        }
        g_fm.ple_table     = static_cast<const uint8_t *>(t->data);
        g_fm.ple_table_nb1 = t->nb[1];
        g_fm.ple_table_n   = t->ne[1];
    }
    ple_willneed(ple, plan.n_tokens);
    if (p0 == 0) {
        // a new sequence: llama.cpp's state holds nothing yet (its own clear may not have zeroed the GDN state)
        std::memset(g_fm.conv, 0, g_fm.conv_bytes);
        std::memset(g_fm.rec, 0, g_fm.rec_bytes);
        if (g_fm.n_ple > 0) {
            std::memset(g_fm.ple, 0, g_fm.ple_bytes);
        }
    }
    // any other start is llama.cpp's: its state (a restored session, a checkpoint, a reused prefix) is the programs'
    g_fm.length = p0;
    // the output rows, in result_output's order
    std::vector<int64_t> outs;
    const int64_t        n_out = plan.output->ne[1];
    if (plan.out_ids != nullptr) {
        for (int64_t j = 0; j < n_out; ++j) {
            outs.push_back(static_cast<const int32_t *>(plan.out_ids->data)[j]);
        }
    } else {
        for (int64_t j = 0; j < n_out; ++j) {
            outs.push_back(j);
        }
    }
    std::map<int64_t, int64_t> want;  // row -> its output index
    for (size_t j = 0; j < outs.size(); ++j) {
        if (outs[j] < 0 || outs[j] >= plan.n_tokens || want.count(outs[j]) != 0) {
            fm_fail("output row " + std::to_string(outs[j]) + " outside the call's " + std::to_string(plan.n_tokens) +
                    " rows or listed twice");
            return FLAGOS_CORE_STATUS_FAILED;
        }
        want[outs[j]] = int64_t(j);
    }
    auto *            out = static_cast<float *>(plan.output->data);
    std::vector<bool> written(outs.size(), false);
    // every output row ends a run (its logits are a decode step's or a prefill chunk's last row) unless the prefill
    // programs return every row's logits
    bool all_rows = true;
    for (const fm_program & p : g_fm.programs) {
        all_rows = all_rows && (p.rows == 1 || p.logits_rows == p.rows);
    }
    int64_t from = 0;
    for (const auto & w : want) {
        if (all_rows) {
            break;
        }
        if (!fm_run_rows(tokens, ple, from, w.first + 1, p0, want, written, out)) {
            return FLAGOS_CORE_STATUS_FAILED;
        }
        from = w.first + 1;
    }
    if (from < plan.n_tokens && !fm_run_rows(tokens, ple, from, plan.n_tokens, p0, want, written, out)) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    for (size_t j = 0; j < written.size(); ++j) {
        if (!written[j]) {
            fm_fail("no logits for output row " + std::to_string(outs[j]));
            return FLAGOS_CORE_STATUS_FAILED;
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

bool rt_plan_build(void *, void * plan_opaque, ggml_cgraph * g, bool, flagos_core_plan_summary * out) {
    static const bool trace = env_on("FLAGOS_CPU_AARCH64_TRACE");
    {
        // a loader that wrote the shared weights straight into host memory (no mmap) bypassed the checks and the
        // views, and overwrote FlagMega's packed banks: refuse to compute on them
        std::lock_guard<std::mutex> lock(g_share_mutex);
        if (g_share.n_viewed != g_share.placed_tensors.size()) {
            GGML_LOG_ERROR("FlagOS cpu-aarch64: %zu of %zu shared weights were loaded outside the buffer; load the model "
                           "with mmap (llama.cpp's default)\n", g_share.placed_tensors.size() - g_share.n_viewed,
                           g_share.placed_tensors.size());
            return false;
        }
        // the first plan comes after the load: llama.cpp has released the GGUF's fragments it does not keep mapped
        static bool settled = false;
        if (g_share.attached || g_share.base != nullptr) {
            if (!settled) {
                settled = true;
                drop_gguf_pages_locked();
                if (!fill_pool_locked()) {
                    return false;
                }
                collapse_pool_locked();
            }
        }
    }
    if (whole_graph()) {
        cpu_plan plan;
        if (!fm_plan(g, plan)) {
            return false;
        }
        if (trace) {
            GGML_LOG_INFO("FlagOS cpu-aarch64 FM: plan %s, %d nodes, %lld tokens, %zu segments\n",
                          "FlagMega programs", ggml_graph_n_nodes(g), (long long) plan.n_tokens, size_t(1));
        }
        *static_cast<cpu_plan *>(plan_opaque) = std::move(plan);
        out->n_steps                          = 1;
        out->workspace_size                   = 0;
        out->has_names                        = false;
        return true;
    }
    cpu_plan          plan;
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_tensor * t = ggml_graph_node(g, i);
        if (is_noop(t)) {
            continue;
        }
        if (!claims(t)) {
            GGML_LOG_ERROR("FlagOS cpu-aarch64: graph node %s (%s) is not a supported op\n", t->name, ggml_op_desc(t));
            return false;  // fail-closed: the previous plan stays
        }
        plan.steps.push_back(t);
    }
    if (trace) {
        GGML_LOG_INFO("FlagOS cpu-aarch64: plan %zu steps, first %s, rows %lld\n", plan.steps.size(),
                      plan.steps.empty() ? "-" : plan.steps.front()->name,
                      plan.steps.empty() ? 0LL : (long long) batch_rows(plan.steps.front()));
    }
    *static_cast<cpu_plan *>(plan_opaque) = std::move(plan);
    out->n_steps                          = static_cast<cpu_plan *>(plan_opaque)->steps.size();
    out->workspace_size                   = 0;
    out->has_names                        = false;
    return true;
}

flagos_core_status rt_replay(void *, void *, void * plan_opaque, size_t first, size_t count, void *, void *, size_t,
                             uint32_t) {
    if (static_cast<cpu_plan *>(plan_opaque)->kind != cpu_plan::KERNELS) {
        return first == 0 && count > 0 ? fm_replay(*static_cast<cpu_plan *>(plan_opaque)) : FLAGOS_CORE_STATUS_SUCCESS;
    }
    const auto & steps = static_cast<cpu_plan *>(plan_opaque)->steps;
    const auto & k     = kernels();
    if (!k.ok || first + count > steps.size()) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    for (size_t i = first; i < first + count; ++i) {
        ggml_tensor * t = steps[i];
        if (t->op == GGML_OP_MUL_MAT) {
            run_mul_mat(k, t);
        } else {
            run_mul_mat_id(k, t);
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

const ggml_guid k_backend_guid = { 0x46, 0x4c, 0x41, 0x47, 0x4f, 0x53, 0x2d, 0x43,
                                   0x50, 0x55, 0x2d, 0x41, 0x36, 0x34, 0x00, 0x01 };

bool cpu_probe(ggml_backend_reg_t owner_reg) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_ready) {
        return true;
    }
    if (env_on("FLAGOS_CPU_AARCH64_DISABLE")) {
        return false;
    }
    flagos_core_device_context & cd = g_device.core_dev;
    cd.name                         = "FlagOS:CPU-AArch64:0";
    cd.description                  = "ARM CPU, host memory, i8mm GEMM tiles for Q4_0/Q8_0 batch products";
    cd.buft_name                    = "FlagOS:CPU-AArch64:0";
    cd.log_prefix                   = "FlagOS cpu-aarch64";
    cd.ordinal                      = 0;
    cd.n_tiles                      = 1;
    cd.dev_type                     = GGML_BACKEND_DEVICE_TYPE_IGPU;
    cd.buffer_alignment             = CPU_AARCH64_ALIGNMENT;
    std::memcpy(&cd.backend_guid, &k_backend_guid, sizeof(k_backend_guid));
    // mmap_support: llama.cpp keeps loading from its mapping, so every weight reaches the buffer through set_tensor
    cd.mem_caps = { /* .mmap_support = */ true, /* .buffer_from_host_ptr = */ false,
                    /* .accepts_host_buffers = */ true, /* .host_visible_buffers = */ true };
    cd.exec_caps = { /* .replay_is_synchronous = */ true,
                     /* .serialize_runs = */ true,
                     /* .async_ggml_cap = */ false,
                     /* .host_buffer_cap = */ false,
                     /* .events_cap = */ false,
                     /* .fast_async_host_input_cap = */ false,
                     /* .require_step_counters_for_stats = */ false };
    cd.provider_ctx = &g_device;
    cd.plugin_dev   = &g_device;

    flagos_core_runtime_ops & rt = cd.ops;
    rt                           = {};
    rt.device_memory             = rt_device_memory;
    rt.buffer_alloc              = rt_buffer_alloc;
    rt.buffer_free               = rt_buffer_free;
    rt.buffer_base               = rt_buffer_base;
    rt.buffer_clear              = rt_buffer_clear;
    rt.mem_write                 = rt_mem_write;
    rt.mem_read                  = rt_mem_read;
    rt.mem_fill                  = rt_mem_fill;
    rt.mem_copy_d2d              = rt_mem_copy_d2d;
    rt.tensor_set                = rt_tensor_set;
    rt.tensor_get                = rt_tensor_get;
    rt.tensor_fill               = rt_tensor_fill;
    rt.tensor_layout             = rt_tensor_layout;
    rt.tensor_alloc_size         = rt_tensor_alloc_size;
    rt.place_tensors             = rt_place_tensors;
    rt.tensors_placed            = rt_tensors_placed;
    rt.stream_create             = rt_stream_create;
    rt.stream_destroy            = rt_stream_destroy;
    rt.stream_synchronize        = rt_stream_synchronize;
    rt.supports_op               = rt_supports_op;
    rt.plan_create               = rt_plan_create;
    rt.plan_destroy              = rt_plan_destroy;
    rt.plan_reset                = rt_plan_reset;
    rt.plan_build                = rt_plan_build;
    rt.replay                    = rt_replay;
    if (!flagos_core_device_init(&cd, owner_reg)) {
        GGML_LOG_WARN("FlagOS cpu-aarch64: core device init failed\n");
        return false;
    }
    g_ready = true;
    GGML_LOG_INFO("FlagOS cpu-aarch64: 1 device, host memory\n");
    if (fm_configure() || g_fm.configured) {
        if (!g_fm.ok) {
            GGML_LOG_ERROR("FlagOS cpu-aarch64: FLAGOS_CPU_AARCH64_FM_MANIFEST is set but unusable: the model runs on "
                           "llama.cpp's own kernels\n");
        }
    }
    return true;
}

size_t cpu_device_count() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_ready ? 1 : 0;
}

ggml_backend_dev_t cpu_device_get(size_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_ready && index == 0 ? &g_device.core_dev.device : nullptr;
}

bool cpu_device_identity(size_t index, flagos_device_identity * identity) {
    if (identity == nullptr || index != 0) {
        return false;
    }
    *identity = { CPU_AARCH64_PROVIDER_ID, 0x4341525036340001ull, 1, CPU_AARCH64_MEMORY_DOMAIN, 0 };
    return true;
}

bool cpu_device_caps(size_t index, flagos_device_caps * caps) {
    if (caps == nullptr || index != 0) {
        return false;
    }
    *caps = { flagos_provider_kind::cpu_accelerator, FLAGOS_MEMORY_HOST_VISIBLE | FLAGOS_MEMORY_UNIFIED_COHERENT, 0,
              nullptr };
    return true;
}

bool cpu_is_backend(ggml_backend_t backend) {
    return g_ready && flagos_core_is_backend(&g_device.core_dev, backend);
}

bool cpu_set_device(size_t index) {
    return index == 0 && g_ready;
}

int cpu_get_device() {
    return g_ready ? 0 : -1;
}

int cpu_score() {
#if defined(__aarch64__)
    return env_on("FLAGOS_CPU_AARCH64_DISABLE") ? 0 : 1;
#else
    return 0;
#endif
}

}  // namespace

const flagos_provider_v1 * flagos_cpu_aarch64_provider() {
    static const flagos_provider_v1 provider = {
        /* .api_version        = */ FLAGOS_PROVIDER_API_VERSION,
        /* .struct_size        = */ sizeof(flagos_provider_v1),
        /* .identity           = */ { CPU_AARCH64_PROVIDER_ID, "CPU-AArch64", 1 },
        /* .probe              = */ cpu_probe,
        /* .device_count       = */ cpu_device_count,
        /* .device_get         = */ cpu_device_get,
        /* .device_identity    = */ cpu_device_identity,
        /* .device_caps        = */ cpu_device_caps,
        /* .is_backend         = */ cpu_is_backend,
        /* .set_device         = */ cpu_set_device,
        /* .get_device         = */ cpu_get_device,
        /* .score              = */ cpu_score,
        /* .get_device_profile = */ nullptr,
    };
    return &provider;
}

// The host process (FlagMega in the same process) gives its rdata pool before llama.cpp loads the model; the share map
// (FLAGOS_CPU_AARCH64_SHARE_MAP) must describe that image.
extern "C" __attribute__((visibility("default"))) bool flagos_cpu_aarch64_attach_pool(void * base, size_t size) {
    std::lock_guard<std::mutex> lock(g_share_mutex);
    if (base == nullptr || reinterpret_cast<uintptr_t>(base) % CPU_AARCH64_ALIGNMENT != 0) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: attach_pool needs a %zu-byte aligned pool, got %p\n",
                       size_t(CPU_AARCH64_ALIGNMENT), base);
        return false;
    }
    if (!load_share_map()) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: attach_pool needs a share map (FLAGOS_CPU_AARCH64_SHARE_MAP)\n");
        return false;
    }
    if (size != g_share.rdata_nbytes) {
        GGML_LOG_ERROR("FlagOS cpu-aarch64: attach_pool needs the %zu-byte rdata image of the share map, got %zu bytes\n",
                       g_share.rdata_nbytes, size);
        return false;
    }
    g_share.base     = static_cast<char *>(base);
    g_share.size     = size;
    g_share.attached = true;
    return true;
}
