#include "core/flagos-core-backend.h"
#include "core/flagos-core-diagnostics.h"
#include "core/flagos-core-loader.h"
#include "core/flagos-core-plan.h"
#include "flagos-provider.h"
#include "flagos-registry.h"
#include "ggml-backend-impl.h"
#include "ggml-flagos.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

namespace {

void check(bool condition, const char * expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "check_core failed at line %d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

//
// Mock discrete GPU provider backed by PROT_NONE mmap addresses.
// Any host dereference of a device buffer pointer inside core/ triggers SIGSEGV immediately.
//

constexpr uint64_t k_discrete_provider_id = 0x4D4F434B00000001ULL;
constexpr uint64_t k_discrete_uuid_hi     = 0x4D4F434B47505500ULL;
constexpr uint64_t k_discrete_uuid_lo     = 0x0000000000000001ULL;
constexpr uint64_t k_discrete_mem_domain  = 0x4D4F434B47505501ULL;

const ggml_guid k_discrete_guid = { 0x46, 0x6c, 0x61, 0x67, 0x4f, 0x53, 0x2d, 0x4d,
                                    0x4f, 0x43, 0x4b, 0x44, 0x00, 0x00, 0x00, 0x01 };

struct mock_gpu_buffer {
    void *               mapped_addr = nullptr;  // PROT_NONE virtual range (never host-readable/writable)
    size_t               mapped_size = 0;
    size_t               size        = 0;
    std::vector<uint8_t> shadow;
};

struct mock_gpu_plan {
    std::vector<ggml_tensor *> add_nodes;
    size_t                     workspace_size = 0;
};

struct mock_gpu_stream {
    int dummy = 1;
};

struct mock_discrete_state {
    flagos_core_device_context     core_dev;
    std::vector<mock_gpu_buffer *> live_buffers;
    std::vector<std::string>       events;
    size_t                         requested_workspace = 4096;
    uint64_t                       d2d_calls           = 0;
    uint64_t                       clear_calls         = 0;
    uint64_t                       sync_calls          = 0;
    uint64_t                       plan_builds         = 0;
    int                            active_device       = -1;
    bool                           probed              = false;
};

mock_discrete_state g_discrete;

size_t host_page_size() {
#if !defined(_WIN32)
    const long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<size_t>(ps) : 4096;
#else
    return 4096;
#endif
}

mock_gpu_buffer * find_gpu_buffer(mock_discrete_state * st, const void * ptr, size_t * out_offset) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    for (mock_gpu_buffer * b : st->live_buffers) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(b->mapped_addr);
        if (addr >= base && addr - base <= b->size) {
            *out_offset = static_cast<size_t>(addr - base);
            return b;
        }
    }
    return nullptr;
}

enum flagos_core_status disc_device_memory(void *, void *, size_t * free, size_t * total) {
    *free  = size_t(30) << 30;
    *total = size_t(32) << 30;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status disc_buffer_alloc(void * p, void *, size_t size, void ** out) {
    auto * st = static_cast<mock_discrete_state *>(p);
    st->events.push_back("buffer_alloc");
    const size_t page   = host_page_size();
    const size_t mapped = size == 0 ? page : ((size + page - 1) / page) * page;
#if !defined(_WIN32)
    void * addr = mmap(nullptr, mapped, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (addr == MAP_FAILED) {
        return FLAGOS_CORE_STATUS_ALLOC_FAILED;
    }
#else
    void * addr = std::malloc(mapped);
    if (addr == nullptr) {
        return FLAGOS_CORE_STATUS_ALLOC_FAILED;
    }
#endif
    auto * b       = new mock_gpu_buffer;
    b->mapped_addr = addr;
    b->mapped_size = mapped;
    b->size        = size;
    b->shadow.assign(size, 0);
    st->live_buffers.push_back(b);
    *out = b;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void disc_buffer_free(void * p, void * buf) {
    auto * st = static_cast<mock_discrete_state *>(p);
    auto * b  = static_cast<mock_gpu_buffer *>(buf);
    st->events.push_back("buffer_free");
    if (b == nullptr) {
        return;
    }
    for (size_t i = 0; i < st->live_buffers.size(); i++) {
        if (st->live_buffers[i] == b) {
            st->live_buffers.erase(st->live_buffers.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }
#if !defined(_WIN32)
    if (b->mapped_addr != nullptr) {
        munmap(b->mapped_addr, b->mapped_size);
    }
#else
    std::free(b->mapped_addr);
#endif
    delete b;
}

void * disc_buffer_base(void *, void * buf) {
    auto * b = static_cast<mock_gpu_buffer *>(buf);
    return b != nullptr ? b->mapped_addr : nullptr;
}

enum flagos_core_status disc_buffer_clear(void * p, void * buf, uint8_t value, size_t size) {
    auto * st = static_cast<mock_discrete_state *>(p);
    auto * b  = static_cast<mock_gpu_buffer *>(buf);
    st->events.push_back("buffer_clear");
    st->clear_calls++;
    if (b == nullptr || size > b->size) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (size > 0) {
        std::memset(b->shadow.data(), value, size);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status disc_mem_write(void * p, void * buf, size_t off, const void * src, size_t sz) {
    auto * st = static_cast<mock_discrete_state *>(p);
    auto * b  = static_cast<mock_gpu_buffer *>(buf);
    st->events.push_back("mem_write");
    if (b == nullptr || src == nullptr || off > b->size || sz > b->size - off) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (sz > 0) {
        std::memcpy(b->shadow.data() + off, src, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status disc_mem_read(void * p, void * buf, size_t off, void * dst, size_t sz) {
    auto * st = static_cast<mock_discrete_state *>(p);
    auto * b  = static_cast<mock_gpu_buffer *>(buf);
    st->events.push_back("mem_read");
    if (b == nullptr || dst == nullptr || off > b->size || sz > b->size - off) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (sz > 0) {
        std::memcpy(dst, b->shadow.data() + off, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status disc_mem_fill(void * p, void * buf, size_t off, uint8_t val, size_t sz) {
    auto * st = static_cast<mock_discrete_state *>(p);
    auto * b  = static_cast<mock_gpu_buffer *>(buf);
    st->events.push_back("mem_fill");
    if (b == nullptr || off > b->size || sz > b->size - off) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (sz > 0) {
        std::memset(b->shadow.data() + off, val, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status disc_mem_copy_d2d(void * p, void * dst, size_t doff, void * src, size_t soff, size_t sz) {
    auto * st = static_cast<mock_discrete_state *>(p);
    auto * db = static_cast<mock_gpu_buffer *>(dst);
    auto * sb = static_cast<mock_gpu_buffer *>(src);
    st->events.push_back("mem_copy_d2d");
    st->d2d_calls++;
    if (db == nullptr || sb == nullptr || doff > db->size || sz > db->size - doff || soff > sb->size ||
        sz > sb->size - soff) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (sz > 0) {
        std::memcpy(db->shadow.data() + doff, sb->shadow.data() + soff, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status disc_stream_create(void *, void *, void ** out) {
    *out = new mock_gpu_stream;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void disc_stream_destroy(void * p, void * stream) {
    auto * st = static_cast<mock_discrete_state *>(p);
    st->events.push_back("stream_destroy");
    delete static_cast<mock_gpu_stream *>(stream);
}

enum flagos_core_status disc_stream_synchronize(void * p, void * stream) {
    auto * st = static_cast<mock_discrete_state *>(p);
    st->events.push_back("sync");
    st->sync_calls++;
    return stream != nullptr ? FLAGOS_CORE_STATUS_SUCCESS : FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
}

bool disc_supports_add(const ggml_tensor * op) {
    return op->op == GGML_OP_ADD && op->type == GGML_TYPE_F32 && op->src[0] != nullptr && op->src[1] != nullptr &&
           op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
           ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
           ggml_are_same_shape(op->src[0], op->src[1]) && ggml_are_same_shape(op->src[0], op);
}

bool disc_supports_op(void *, const ggml_tensor * op) {
    return disc_supports_add(op);
}

void * disc_plan_create(void *) {
    return new mock_gpu_plan;
}

void disc_plan_destroy(void * p, void * plan) {
    auto * st = static_cast<mock_discrete_state *>(p);
    st->events.push_back("plan_destroy");
    delete static_cast<mock_gpu_plan *>(plan);
}

void disc_plan_reset(void *, void * plan) {
    auto * pl = static_cast<mock_gpu_plan *>(plan);
    pl->add_nodes.clear();
    pl->workspace_size = 0;
}

bool disc_plan_build(void * p, void * plan_opaque, ggml_cgraph * cgraph, bool want_names,
                     flagos_core_plan_summary * out) {
    auto * st = static_cast<mock_discrete_state *>(p);
    auto * pl = static_cast<mock_gpu_plan *>(plan_opaque);
    st->events.push_back("plan_build");
    st->plan_builds++;

    std::vector<ggml_tensor *> nodes;
    const int                  n = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n; i++) {
        ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (ggml_op_is_empty(node->op) || ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (flagos_core_op_disabled(node->op, "FlagOS MockDiscrete") || !disc_supports_add(node) ||
            !flagos_core_buffer_usable(node, &st->core_dev.buffer_type, false) ||
            !flagos_core_buffer_usable(node->src[0], &st->core_dev.buffer_type, false) ||
            !flagos_core_buffer_usable(node->src[1], &st->core_dev.buffer_type, false) ||
            node->data == nullptr || node->src[0]->data == nullptr || node->src[1]->data == nullptr) {
            return false;  // fail closed without mutating pl
        }
        nodes.push_back(node);
    }

    pl->add_nodes      = std::move(nodes);
    pl->workspace_size = pl->add_nodes.empty() ? 0 : st->requested_workspace;
    out->n_steps       = pl->add_nodes.size();
    out->workspace_size = pl->workspace_size;
    out->has_names      = want_names || pl->add_nodes.empty();
    return true;
}

void disc_plan_diag_steps(void *, void * plan_opaque, std::vector<flagos_core_diag_step> & out) {
    const auto * pl = static_cast<const mock_gpu_plan *>(plan_opaque);
    out.clear();
    out.reserve(pl->add_nodes.size());
    for (ggml_tensor * node : pl->add_nodes) {
        out.push_back({ 1ULL, node, "add.f32" });
    }
}

enum flagos_core_status disc_replay(void * p, void *, void * plan_opaque, size_t first, size_t count, void * ws_buf,
                                    void * ws_base, size_t ws_size, uint32_t) {
    auto *       st = static_cast<mock_discrete_state *>(p);
    const auto * pl = static_cast<const mock_gpu_plan *>(plan_opaque);
    st->events.push_back("replay");

    // Verify workspace came from our PROT_NONE buffer_alloc (never host malloc).
    if (pl->workspace_size > 0) {
        auto * wb = static_cast<mock_gpu_buffer *>(ws_buf);
        if (wb == nullptr || wb->mapped_addr != ws_base || ws_size < pl->workspace_size) {
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        // Write into shadow workspace to prove handle validity.
        wb->shadow[0] = 0x42;
    }

    for (size_t idx = first; idx < first + count; idx++) {
        ggml_tensor * node  = pl->add_nodes[idx];
        size_t        off_a = 0, off_b = 0, off_d = 0;
        auto *        ba = find_gpu_buffer(st, node->src[0]->data, &off_a);
        auto *        bb = find_gpu_buffer(st, node->src[1]->data, &off_b);
        auto *        bd = find_gpu_buffer(st, node->data, &off_d);
        if (ba == nullptr || bb == nullptr || bd == nullptr) {
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        const int64_t n = ggml_nelements(node);
        for (int64_t i = 0; i < n; i++) {
            float a = 0.0f, b = 0.0f;
            std::memcpy(&a, ba->shadow.data() + off_a + static_cast<size_t>(i) * sizeof(float), sizeof(float));
            std::memcpy(&b, bb->shadow.data() + off_b + static_cast<size_t>(i) * sizeof(float), sizeof(float));
            const float sum = a + b;
            std::memcpy(bd->shadow.data() + off_d + static_cast<size_t>(i) * sizeof(float), &sum, sizeof(float));
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

bool disc_probe(ggml_backend_reg_t owner_reg) {
    if (g_discrete.probed) {
        return true;
    }
    flagos_core_device_context & cd = g_discrete.core_dev;
    cd.name                         = "FlagOS:MockDiscrete:0";
    cd.description                  = "mock discrete GPU with PROT_NONE device memory";
    cd.buft_name                    = "FlagOS:MockDiscrete";
    cd.log_prefix                   = "FlagOS MockDiscrete";
    cd.device_id                    = "0000:01:00.0";
    cd.ordinal                      = 0;
    cd.n_tiles                      = 0;
    cd.dev_type                     = GGML_BACKEND_DEVICE_TYPE_GPU;
    cd.buffer_alignment             = 256;
    std::memcpy(&cd.backend_guid, &k_discrete_guid, sizeof(k_discrete_guid));
    cd.mem_caps  = { /* .mmap_support = */ true, /* .buffer_from_host_ptr = */ false,
                     /* .accepts_host_buffers = */ false };
    cd.exec_caps = { /* .replay_is_synchronous = */ false,
                     /* .serialize_runs = */ false,
                     /* .async_ggml_cap = */ false,
                     /* .host_buffer_cap = */ false,
                     /* .events_cap = */ false,
                     /* .fast_async_host_input_cap = */ false,
                     /* .require_step_counters_for_stats = */ false };
    cd.provider_ctx = &g_discrete;
    cd.plugin_dev   = &g_discrete;

    flagos_core_runtime_ops & rt = cd.ops;
    rt                           = {};
    rt.device_memory             = disc_device_memory;
    rt.buffer_alloc              = disc_buffer_alloc;
    rt.buffer_free               = disc_buffer_free;
    rt.buffer_base               = disc_buffer_base;
    rt.buffer_clear              = disc_buffer_clear;
    rt.mem_write                 = disc_mem_write;
    rt.mem_read                  = disc_mem_read;
    rt.mem_fill                  = disc_mem_fill;
    rt.mem_copy_d2d              = disc_mem_copy_d2d;
    rt.stream_create             = disc_stream_create;
    rt.stream_destroy            = disc_stream_destroy;
    rt.stream_synchronize        = disc_stream_synchronize;
    rt.supports_op               = disc_supports_op;
    rt.plan_create               = disc_plan_create;
    rt.plan_destroy              = disc_plan_destroy;
    rt.plan_reset                = disc_plan_reset;
    rt.plan_build                = disc_plan_build;
    rt.plan_diag_steps           = disc_plan_diag_steps;
    rt.replay                    = disc_replay;

    CHECK(flagos_core_device_init(&cd, owner_reg));
    g_discrete.active_device = 0;
    g_discrete.probed        = true;
    return true;
}

size_t disc_device_count() {
    return g_discrete.probed ? 1 : 0;
}

ggml_backend_dev_t disc_device_get(size_t index) {
    return g_discrete.probed && index == 0 ? &g_discrete.core_dev.device : nullptr;
}

bool disc_device_identity(size_t index, flagos_device_identity * id) {
    if (index != 0 || id == nullptr) {
        return false;
    }
    *id = { k_discrete_provider_id, k_discrete_uuid_hi, k_discrete_uuid_lo, k_discrete_mem_domain, 0 };
    return true;
}

bool disc_device_caps(size_t index, flagos_device_caps * caps) {
    if (index != 0 || caps == nullptr) {
        return false;
    }
    *caps = { flagos_provider_kind::gpu, FLAGOS_MEMORY_DEVICE_LOCAL, 0, nullptr };
    return true;
}

bool disc_device_profile(size_t index, flagos_device_profile * p) {
    if (index != 0 || p == nullptr || !g_discrete.probed) {
        return false;
    }
    *p                   = {};
    p->struct_size       = sizeof(flagos_device_profile);
    p->version           = 1;
    p->engine            = flagos_engine_kind::gpu;
    p->features          = FLAGOS_FEATURE_SIMD | FLAGOS_FEATURE_FP16 | FLAGOS_FEATURE_WAVE64;
    p->lane_count        = 64;
    p->concurrency       = 1;
    p->memory_domain_id  = k_discrete_mem_domain;
    p->vendor            = "MockDiscrete";
    p->architecture      = "gpu";
    p->microarchitecture = "mock-wave64";
    p->target            = "mock-discrete-gpu";
    p->runtime           = "mock";
    return flagos_device_profile_is_valid(p);
}

bool disc_is_backend(ggml_backend_t b) {
    return flagos_core_is_backend(&g_discrete.core_dev, b);
}

bool disc_set_device(size_t index) {
    if (!g_discrete.probed || index != 0) {
        return false;
    }
    g_discrete.active_device = 0;
    return true;
}

int disc_get_device() {
    return g_discrete.active_device;
}

int disc_score() {
    return 1;
}

const flagos_provider_v1 k_discrete_provider = {
    /* .api_version        = */ FLAGOS_PROVIDER_API_VERSION,
    /* .struct_size        = */ sizeof(flagos_provider_v1),
    /* .identity           = */ { k_discrete_provider_id, "MockDiscrete", 1 },
    /* .probe              = */ disc_probe,
    /* .device_count       = */ disc_device_count,
    /* .device_get         = */ disc_device_get,
    /* .device_identity    = */ disc_device_identity,
    /* .device_caps        = */ disc_device_caps,
    /* .is_backend         = */ disc_is_backend,
    /* .set_device         = */ disc_set_device,
    /* .get_device         = */ disc_get_device,
    /* .score              = */ disc_score,
    /* .get_device_profile = */ disc_device_profile,
};

//
// Second in-test provider: unified/synchronous IGPU mock (for dual-provider & cross-provider copy checks).
//

constexpr uint64_t k_unified_provider_id = 0x4D4F434B00000002ULL;
constexpr uint64_t k_unified_uuid_hi     = 0x4D4F434B554E4900ULL;
constexpr uint64_t k_unified_uuid_lo     = 0x0000000000000002ULL;
constexpr uint64_t k_unified_mem_domain  = 0x4D4F434B554E4901ULL;

const ggml_guid k_unified_guid = { 0x46, 0x6c, 0x61, 0x67, 0x4f, 0x53, 0x2d, 0x4d,
                                   0x4f, 0x43, 0x4b, 0x55, 0x00, 0x00, 0x00, 0x02 };

struct mock_uni_buffer {
    void * data = nullptr;
    size_t size = 0;
};

struct mock_uni_state {
    flagos_core_device_context core_dev;
    int                        active_device = -1;
    bool                       probed        = false;
};

mock_uni_state g_unified;

enum flagos_core_status uni_device_memory(void *, void *, size_t * free, size_t * total) {
    *free  = size_t(16) << 30;
    *total = size_t(16) << 30;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status uni_buffer_alloc(void *, void *, size_t size, void ** out) {
    auto * b = new mock_uni_buffer;
    b->size  = size;
    if (size > 0) {
        b->data = ggml_aligned_malloc(size);
        if (b->data == nullptr) {
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        std::memset(b->data, 0, size);
    }
    *out = b;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void uni_buffer_free(void *, void * buf) {
    auto * b = static_cast<mock_uni_buffer *>(buf);
    if (b != nullptr) {
        if (b->data != nullptr) {
            ggml_aligned_free(b->data, b->size);
        }
        delete b;
    }
}

void * uni_buffer_base(void *, void * buf) {
    auto * b = static_cast<mock_uni_buffer *>(buf);
    return b != nullptr ? b->data : nullptr;
}

enum flagos_core_status uni_buffer_clear(void *, void * buf, uint8_t val, size_t sz) {
    auto * b = static_cast<mock_uni_buffer *>(buf);
    if (sz > 0) {
        std::memset(b->data, val, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status uni_mem_write(void *, void * buf, size_t off, const void * src, size_t sz) {
    auto * b = static_cast<mock_uni_buffer *>(buf);
    if (sz > 0) {
        std::memcpy(static_cast<uint8_t *>(b->data) + off, src, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status uni_mem_read(void *, void * buf, size_t off, void * dst, size_t sz) {
    auto * b = static_cast<mock_uni_buffer *>(buf);
    if (sz > 0) {
        std::memcpy(dst, static_cast<const uint8_t *>(b->data) + off, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status uni_mem_fill(void *, void * buf, size_t off, uint8_t val, size_t sz) {
    auto * b = static_cast<mock_uni_buffer *>(buf);
    if (sz > 0) {
        std::memset(static_cast<uint8_t *>(b->data) + off, val, sz);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status uni_stream_create(void *, void *, void ** out) {
    *out = new int(1);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void uni_stream_destroy(void *, void * s) {
    delete static_cast<int *>(s);
}

enum flagos_core_status uni_stream_synchronize(void *, void *) {
    return FLAGOS_CORE_STATUS_SUCCESS;
}

bool uni_supports_op(void *, const ggml_tensor * op) {
    return disc_supports_add(op);
}

void * uni_plan_create(void *) {
    return new int(0);
}

void uni_plan_destroy(void *, void * pl) {
    delete static_cast<int *>(pl);
}

bool uni_plan_build(void *, void *, ggml_cgraph *, bool, flagos_core_plan_summary * out) {
    *out = {};
    return true;
}

enum flagos_core_status uni_replay(void *, void *, void *, size_t, size_t, void *, void *, size_t, uint32_t) {
    return FLAGOS_CORE_STATUS_SUCCESS;
}

bool uni_probe(ggml_backend_reg_t owner_reg) {
    if (g_unified.probed) {
        return true;
    }
    flagos_core_device_context & cd = g_unified.core_dev;
    cd.name                         = "FlagOS:MockUnified:0";
    cd.description                  = "mock unified synchronous IGPU";
    cd.buft_name                    = "FlagOS:MockUnified";
    cd.log_prefix                   = "FlagOS MockUnified";
    cd.ordinal                      = 0;
    cd.n_tiles                      = 1;
    cd.dev_type                     = GGML_BACKEND_DEVICE_TYPE_IGPU;
    cd.buffer_alignment             = 64;
    std::memcpy(&cd.backend_guid, &k_unified_guid, sizeof(k_unified_guid));
    cd.mem_caps  = { /* .mmap_support = */ false, /* .buffer_from_host_ptr = */ false,
                     /* .accepts_host_buffers = */ true };
    cd.exec_caps = { /* .replay_is_synchronous = */ true,
                     /* .serialize_runs = */ true,
                     /* .async_ggml_cap = */ false,
                     /* .host_buffer_cap = */ false,
                     /* .events_cap = */ false,
                     /* .fast_async_host_input_cap = */ false,
                     /* .require_step_counters_for_stats = */ true };
    cd.provider_ctx = &g_unified;
    cd.plugin_dev   = &g_unified;

    flagos_core_runtime_ops & rt = cd.ops;
    rt                           = {};
    rt.device_memory             = uni_device_memory;
    rt.buffer_alloc              = uni_buffer_alloc;
    rt.buffer_free               = uni_buffer_free;
    rt.buffer_base               = uni_buffer_base;
    rt.buffer_clear              = uni_buffer_clear;
    rt.mem_write                 = uni_mem_write;
    rt.mem_read                  = uni_mem_read;
    rt.mem_fill                  = uni_mem_fill;
    rt.stream_create             = uni_stream_create;
    rt.stream_destroy            = uni_stream_destroy;
    rt.stream_synchronize        = uni_stream_synchronize;
    rt.supports_op               = uni_supports_op;
    rt.plan_create               = uni_plan_create;
    rt.plan_destroy              = uni_plan_destroy;
    rt.plan_build                = uni_plan_build;
    rt.replay                    = uni_replay;

    CHECK(flagos_core_device_init(&cd, owner_reg));
    g_unified.active_device = 0;
    g_unified.probed        = true;
    return true;
}

size_t uni_device_count() {
    return g_unified.probed ? 1 : 0;
}

ggml_backend_dev_t uni_device_get(size_t index) {
    return g_unified.probed && index == 0 ? &g_unified.core_dev.device : nullptr;
}

bool uni_device_identity(size_t index, flagos_device_identity * id) {
    if (index != 0 || id == nullptr) {
        return false;
    }
    *id = { k_unified_provider_id, k_unified_uuid_hi, k_unified_uuid_lo, k_unified_mem_domain, 0 };
    return true;
}

bool uni_device_caps(size_t index, flagos_device_caps * caps) {
    if (index != 0 || caps == nullptr) {
        return false;
    }
    *caps = { flagos_provider_kind::cpu_accelerator, FLAGOS_MEMORY_HOST_VISIBLE | FLAGOS_MEMORY_UNIFIED_COHERENT, 0,
              nullptr };
    return true;
}

bool uni_device_profile(size_t index, flagos_device_profile * p) {
    if (index != 0 || p == nullptr || !g_unified.probed) {
        return false;
    }
    *p                   = {};
    p->struct_size       = sizeof(flagos_device_profile);
    p->version           = 1;
    p->engine            = flagos_engine_kind::cpu;
    p->features          = FLAGOS_FEATURE_SIMD | FLAGOS_FEATURE_UNIFIED_MEMORY;
    p->vector_bits       = 256;
    p->lane_count        = 8;
    p->concurrency       = 1;
    p->memory_domain_id  = k_unified_mem_domain;
    p->vendor            = "MockUnified";
    p->architecture      = "cpu";
    p->microarchitecture = "mock-uni";
    p->target            = "mock-unified";
    p->runtime           = "mock";
    return flagos_device_profile_is_valid(p);
}

bool uni_is_backend(ggml_backend_t b) {
    return flagos_core_is_backend(&g_unified.core_dev, b);
}

bool uni_set_device(size_t index) {
    if (!g_unified.probed || index != 0) {
        return false;
    }
    g_unified.active_device = 0;
    return true;
}

int uni_get_device() {
    return g_unified.active_device;
}

int uni_score() {
    return 1;
}

const flagos_provider_v1 k_unified_provider = {
    /* .api_version        = */ FLAGOS_PROVIDER_API_VERSION,
    /* .struct_size        = */ sizeof(flagos_provider_v1),
    /* .identity           = */ { k_unified_provider_id, "MockUnified", 1 },
    /* .probe              = */ uni_probe,
    /* .device_count       = */ uni_device_count,
    /* .device_get         = */ uni_device_get,
    /* .device_identity    = */ uni_device_identity,
    /* .device_caps        = */ uni_device_caps,
    /* .is_backend         = */ uni_is_backend,
    /* .set_device         = */ uni_set_device,
    /* .get_device         = */ uni_get_device,
    /* .score              = */ uni_score,
    /* .get_device_profile = */ uni_device_profile,
};

// Foreign non-host buffer with bogus context (0xDEAD) to test safe cpy_tensor rejection.
void foreign_free(ggml_backend_buffer_t) {}
void * foreign_base(ggml_backend_buffer_t) {
    return reinterpret_cast<void *>(uintptr_t(0x1000));
}
void foreign_set(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) {}
void foreign_get(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t) {}
void foreign_clear(ggml_backend_buffer_t, uint8_t) {}
const char * foreign_buft_name(ggml_backend_buffer_type_t) {
    return "ForeignNonHost";
}
size_t foreign_buft_align(ggml_backend_buffer_type_t) {
    return 64;
}
bool foreign_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

void test_dual_provider_registration() {
    ggml_backend_reg_t reg = ggml_backend_flagos_reg();
    CHECK(reg != nullptr);
    CHECK(ggml_backend_reg_dev_count(reg) == 2);

    ggml_backend_dev_t d0 = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_dev_t d1 = ggml_backend_reg_dev_get(reg, 1);
    CHECK(d0 != nullptr && d1 != nullptr && d0 != d1);
    CHECK(std::strcmp(ggml_backend_dev_name(d0), "FlagOS:MockDiscrete:0") == 0);
    CHECK(std::strcmp(ggml_backend_dev_name(d1), "FlagOS:MockUnified:0") == 0);

    ggml_backend_dev_props p0 = {}, p1 = {};
    ggml_backend_dev_get_props(d0, &p0);
    ggml_backend_dev_get_props(d1, &p1);
    CHECK(p0.type == GGML_BACKEND_DEVICE_TYPE_GPU);
    CHECK(p0.device_id != nullptr && std::strcmp(p0.device_id, "0000:01:00.0") == 0);
    CHECK(p0.caps.mmap_support && !p0.caps.buffer_from_host_ptr && !p0.caps.async && !p0.caps.events);
    CHECK(p1.type == GGML_BACKEND_DEVICE_TYPE_IGPU);
    CHECK(p1.device_id == nullptr);
    CHECK(!p1.caps.mmap_support && !p1.caps.buffer_from_host_ptr);

    CHECK(ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(d0)) == 256);
    CHECK(ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(d1)) == 64);

    flagos_device_info i0 = {}, i1 = {};
    CHECK(flagos_registry_get_device_info(0, &i0));
    CHECK(flagos_registry_get_device_info(1, &i1));
    CHECK(std::strcmp(i0.provider.name, "MockDiscrete") == 0 && i0.identity.provider_id == k_discrete_provider_id);
    CHECK(std::strcmp(i1.provider.name, "MockUnified") == 0 && i1.identity.provider_id == k_unified_provider_id);
    CHECK(i0.identity.ordinal == 0 && i1.identity.ordinal == 0);

    // Explicit provider selection vs ambiguous auto-single
    flagos_provider_selector_v1 sel  = {};
    flagos_provider_selection_v1 res = {};
    sel.struct_size                  = sizeof(sel);
    sel.version                      = 1;
    res.struct_size                  = sizeof(res);
    res.version                      = 1;

    sel.policy = FLAGOS_SELECT_AUTO_SINGLE;
    CHECK(flagos_select_provider_v1(&sel, &res) == FLAGOS_STATUS_AMBIGUOUS);

    sel.policy        = FLAGOS_SELECT_EXPLICIT;
    sel.provider_name = "MockDiscrete";
    CHECK(flagos_select_provider_v1(&sel, &res) == FLAGOS_STATUS_SUCCESS);
    CHECK(res.global_device_index == 0 && res.provider_id == k_discrete_provider_id);

    sel.provider_name = nullptr;
    sel.provider_id   = k_unified_provider_id;
    CHECK(flagos_select_provider_v1(&sel, &res) == FLAGOS_STATUS_SUCCESS);
    CHECK(res.global_device_index == 1 && std::strcmp(res.provider_name, "MockUnified") == 0);

    ggml_backend_t b0 = ggml_backend_flagos_init(0);
    ggml_backend_t b1 = ggml_backend_flagos_init(1);
    CHECK(b0 != nullptr && b1 != nullptr);
    CHECK(ggml_backend_is_flagos(b0) && ggml_backend_is_flagos(b1));
    CHECK(flagos_core_is_backend(&g_discrete.core_dev, b0) && !flagos_core_is_backend(&g_discrete.core_dev, b1));
    CHECK(flagos_core_is_backend(&g_unified.core_dev, b1) && !flagos_core_is_backend(&g_unified.core_dev, b0));
    ggml_backend_free(b0);
    ggml_backend_free(b1);
}

void test_memory_caps_and_host_buffer_gating() {
    ggml_backend_reg_t         reg      = ggml_backend_flagos_reg();
    ggml_backend_dev_t         disc     = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_dev_t         uni      = ggml_backend_reg_dev_get(reg, 1);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t d_buft   = ggml_backend_dev_buffer_type(disc);
    ggml_backend_buffer_type_t u_buft   = ggml_backend_dev_buffer_type(uni);

    CHECK(ggml_backend_dev_supports_buft(disc, d_buft));
    CHECK(!ggml_backend_dev_supports_buft(disc, cpu_buft));
    CHECK(!ggml_backend_dev_supports_buft(disc, u_buft));

    CHECK(ggml_backend_dev_supports_buft(uni, u_buft));
    CHECK(ggml_backend_dev_supports_buft(uni, cpu_buft));
    CHECK(!ggml_backend_dev_supports_buft(uni, d_buft));

    ggml_init_params p   = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context *   ctx = ggml_init(p);
    CHECK(ctx != nullptr);
    ggml_tensor * a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_tensor * b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_tensor * sum = ggml_add(ctx, a, b);

    // Placement time (unallocated): both accept valid F32 ADD.
    CHECK(ggml_backend_dev_supports_op(disc, sum));
    CHECK(ggml_backend_dev_supports_op(uni, sum));

    // Allocate operands on CPU host buffer: discrete GPU must reject; unified must accept.
    ggml_backend_buffer_t cpu_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, cpu_buft);
    CHECK(cpu_buf != nullptr);
    CHECK(!ggml_backend_dev_supports_op(disc, sum));
    CHECK(ggml_backend_dev_supports_op(uni, sum));
    ggml_backend_buffer_free(cpu_buf);
    ggml_free(ctx);
}

void test_prot_none_transfers_views_and_d2d() {
    ggml_backend_reg_t         reg    = ggml_backend_flagos_reg();
    ggml_backend_dev_t         disc   = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_dev_t         uni    = ggml_backend_reg_dev_get(reg, 1);
    ggml_backend_buffer_type_t d_buft = ggml_backend_dev_buffer_type(disc);
    ggml_backend_buffer_type_t u_buft = ggml_backend_dev_buffer_type(uni);

    // 0-byte buffer clear must succeed cleanly without touching PROT_NONE or NULL.
    ggml_backend_buffer_t empty = ggml_backend_buft_alloc_buffer(d_buft, 0);
    CHECK(empty != nullptr && ggml_backend_buffer_get_size(empty) == 0);
    ggml_backend_buffer_clear(empty, 0xaa);
    ggml_backend_buffer_free(empty);

    ggml_init_params p   = { ggml_tensor_overhead() * 32, nullptr, true };
    ggml_context *   ctx = ggml_init(p);
    CHECK(ctx != nullptr);
    ggml_tensor * a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_tensor * b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_tensor * va = ggml_view_1d(ctx, a, 8, 4 * sizeof(float));  // nonzero view_offs = 16 B
    ggml_tensor * vb = ggml_view_1d(ctx, b, 8, 6 * sizeof(float));  // nonzero view_offs = 24 B
    ggml_tensor * ov = ggml_view_1d(ctx, a, 8, 6 * sizeof(float));  // overlaps va by 6 floats

    ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, d_buft);
    CHECK(dbuf != nullptr);
    CHECK(dbuf->iface.cpy_tensor != nullptr);

    // Whole-buffer clear on PROT_NONE device memory.
    const uint64_t clears_before = g_discrete.clear_calls;
    ggml_backend_buffer_clear(dbuf, 0x5a);
    CHECK(g_discrete.clear_calls == clears_before + 1);
    std::vector<uint8_t> bytes(ggml_nbytes(a), 0);
    ggml_backend_tensor_get(a, bytes.data(), 0, bytes.size());
    for (uint8_t byte : bytes) {
        CHECK(byte == 0x5a);
    }

    // Plain view-address rule: nonzero view_offs (4 floats) + nonzero offset (2 floats) => base float index 6.
    const float patch[3] = { 11.25f, -22.5f, 33.75f };
    ggml_backend_tensor_set(va, patch, 2 * sizeof(float), sizeof(patch));
    float read_view[3] = {};
    float read_base[3] = {};
    ggml_backend_tensor_get(va, read_view, 2 * sizeof(float), sizeof(read_view));
    ggml_backend_tensor_get(a, read_base, 6 * sizeof(float), sizeof(read_base));
    CHECK(std::memcmp(patch, read_view, sizeof(patch)) == 0);
    CHECK(std::memcmp(patch, read_base, sizeof(patch)) == 0);

    // Zero-size transfers must be clean no-ops.
    ggml_backend_tensor_set(va, nullptr, 0, 0);
    ggml_backend_tensor_get(va, nullptr, 0, 0);
    ggml_backend_tensor_memset(va, 0x11, 0, 0);

    // Tensor memset on view with nonzero view_offs + nonzero offset (base byte 20..31).
    ggml_backend_tensor_memset(va, 0x3c, 1 * sizeof(float), 3 * sizeof(float));
    std::vector<uint8_t> check_bytes(ggml_nbytes(a), 0);
    ggml_backend_tensor_get(a, check_bytes.data(), 0, check_bytes.size());
    for (size_t i = 0; i < check_bytes.size(); i++) {
        const size_t lo = 5 * sizeof(float);
        const size_t hi = 8 * sizeof(float);
        if (i >= lo && i < hi) {
            CHECK(check_bytes[i] == 0x3c);
        }
    }

    // D2D cpy_tensor: non-overlapping views within discrete GPU buffer.
    std::vector<float> vals(16);
    for (int i = 0; i < 16; i++) {
        vals[static_cast<size_t>(i)] = static_cast<float>(i + 1) * 1.5f;
    }
    ggml_backend_tensor_set(a, vals.data(), 0, ggml_nbytes(a));
    const uint64_t d2d_before = g_discrete.d2d_calls;
    ggml_backend_tensor_copy(va, vb);
    CHECK(g_discrete.d2d_calls == d2d_before + 1);
    std::vector<float> got_vb(8, 0.0f);
    ggml_backend_tensor_get(vb, got_vb.data(), 0, ggml_nbytes(vb));
    for (int i = 0; i < 8; i++) {
        CHECK(got_vb[static_cast<size_t>(i)] == vals[static_cast<size_t>(i + 4)]);
    }

    // Overlapping same-buffer views: cpy_tensor must refuse (not call mem_copy_d2d) and fall back safely.
    const uint64_t d2d_before_ov = g_discrete.d2d_calls;
    CHECK(!dbuf->iface.cpy_tensor(dbuf, va, ov));
    CHECK(g_discrete.d2d_calls == d2d_before_ov);
    ggml_backend_tensor_copy(va, ov);
    std::vector<float> got_ov(8, 0.0f);
    ggml_backend_tensor_get(ov, got_ov.data(), 0, ggml_nbytes(ov));
    for (int i = 0; i < 8; i++) {
        CHECK(got_ov[static_cast<size_t>(i)] == vals[static_cast<size_t>(i + 4)]);
    }

    // 0-byte dummy buffer sharing same buft with context == nullptr must return false without crashing.
    ggml_backend_buffer dummy_buf = {};
    dummy_buf.buft                = d_buft;
    dummy_buf.context             = nullptr;
    dummy_buf.size                = 0;
    ggml_tensor dummy_src         = *va;
    dummy_src.view_src            = nullptr;
    dummy_src.buffer              = &dummy_buf;
    CHECK(!dbuf->iface.cpy_tensor(dbuf, &dummy_src, vb));

    // Foreign non-host buffer with bogus context (0xDEAD) must return false without dereferencing.
    ggml_backend_buffer_type foreign_buft = {
        { foreign_buft_name, nullptr, nullptr, foreign_buft_align, nullptr, nullptr, nullptr, foreign_buft_is_host },
        nullptr,
        nullptr,
    };
    ggml_backend_buffer foreign_buf = {
        { foreign_free, foreign_base, nullptr, nullptr, foreign_set, foreign_get, nullptr, nullptr, nullptr,
          foreign_clear, nullptr, nullptr, nullptr, nullptr },
        &foreign_buft,
        reinterpret_cast<void *>(uintptr_t(0xDEAD)),
        4096,
        GGML_BACKEND_BUFFER_USAGE_ANY,
    };
    ggml_tensor foreign_src = *va;
    foreign_src.view_src    = nullptr;
    foreign_src.buffer      = &foreign_buf;
    CHECK(!dbuf->iface.cpy_tensor(dbuf, &foreign_src, vb));

    // Cross-provider copy between MockDiscrete (PROT_NONE) and MockUnified (no D2D) succeeds via host staging.
    ggml_init_params pu   = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context *   uctx = ggml_init(pu);
    CHECK(uctx != nullptr);
    ggml_tensor *         u_t  = ggml_new_tensor_1d(uctx, GGML_TYPE_F32, 8);
    ggml_backend_buffer_t ubuf = ggml_backend_alloc_ctx_tensors_from_buft(uctx, u_buft);
    CHECK(ubuf != nullptr);
    CHECK(ubuf->iface.cpy_tensor == nullptr);  // MockUnified left mem_copy_d2d == nullptr

    ggml_backend_tensor_copy(vb, u_t);
    std::vector<float> got_u(8, 0.0f);
    ggml_backend_tensor_get(u_t, got_u.data(), 0, ggml_nbytes(u_t));
    CHECK(std::memcmp(got_u.data(), got_vb.data(), ggml_nbytes(u_t)) == 0);

    for (float & x : got_u) {
        x = x * 2.0f + 0.5f;
    }
    ggml_backend_tensor_set(u_t, got_u.data(), 0, ggml_nbytes(u_t));
    ggml_backend_tensor_copy(u_t, vb);
    std::vector<float> got_back(8, 0.0f);
    ggml_backend_tensor_get(vb, got_back.data(), 0, ggml_nbytes(vb));
    CHECK(std::memcmp(got_back.data(), got_u.data(), ggml_nbytes(vb)) == 0);

    ggml_backend_buffer_free(ubuf);
    ggml_free(uctx);
    ggml_backend_buffer_free(dbuf);
    ggml_free(ctx);
}

void test_graph_compute_sync_workspace_and_teardown() {
    ggml_backend_reg_t         reg    = ggml_backend_flagos_reg();
    ggml_backend_dev_t         disc   = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_buffer_type_t d_buft = ggml_backend_dev_buffer_type(disc);
    ggml_backend_t             be     = ggml_backend_dev_init(disc, nullptr);
    CHECK(be != nullptr);
    CHECK(be->iface.synchronize != nullptr);

    g_discrete.events.clear();
    ggml_backend_synchronize(be);
    CHECK(g_discrete.events.size() == 1 && g_discrete.events[0] == "sync");

    ggml_init_params p   = { ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 4, nullptr, true };
    ggml_context *   ctx = ggml_init(p);
    CHECK(ctx != nullptr);
    ggml_tensor * a    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_tensor * b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_tensor * sum  = ggml_add(ctx, a, b);
    ggml_tensor * diff = ggml_sub(ctx, a, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, d_buft);
    CHECK(buf != nullptr);

    std::vector<float> va(16), vb(16), out(16, 0.0f);
    for (int i = 0; i < 16; i++) {
        va[static_cast<size_t>(i)] = static_cast<float>(i) * 0.5f;
        vb[static_cast<size_t>(i)] = static_cast<float>(16 - i) * 0.25f;
    }
    ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));

    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, sum);
    g->uid = 1001;

    // 1st run via graph_compute_async (what ggml_backend_sched calls):
    // miss -> plan_build -> buffer_alloc(ws) -> replay -> sync (synchronous bring-up boundary).
    g_discrete.requested_workspace = 4096;
    g_discrete.events.clear();
    flagos_core_plan_counters_take();
    CHECK(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
    flagos_core_plan_counters pc = flagos_core_plan_counters_take();
    CHECK(pc.misses == 1 && pc.hits_uid == 0);
    CHECK(g_discrete.events.size() == 4);
    CHECK(g_discrete.events[0] == "plan_build");
    CHECK(g_discrete.events[1] == "buffer_alloc");
    CHECK(g_discrete.events[2] == "replay");
    CHECK(g_discrete.events[3] == "sync");

    ggml_backend_tensor_get(sum, out.data(), 0, ggml_nbytes(sum));
    for (int i = 0; i < 16; i++) {
        CHECK(out[static_cast<size_t>(i)] == va[static_cast<size_t>(i)] + vb[static_cast<size_t>(i)]);
    }

    // 2nd run via graph_compute_async with same uid: hit -> replay -> sync (no plan_build, no workspace realloc).
    g_discrete.events.clear();
    CHECK(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
    pc = flagos_core_plan_counters_take();
    CHECK(pc.misses == 0 && pc.hits_uid == 1);
    CHECK(g_discrete.events.size() == 2);
    CHECK(g_discrete.events[0] == "replay");
    CHECK(g_discrete.events[1] == "sync");

    // Synchronous ggml_backend_graph_compute also calls wired backend->iface.synchronize after graph_compute_async.
    g_discrete.events.clear();
    CHECK(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
    pc = flagos_core_plan_counters_take();
    CHECK(pc.misses == 0 && pc.hits_uid == 1);
    CHECK(g_discrete.events.size() == 3);
    CHECK(g_discrete.events[0] == "replay");
    CHECK(g_discrete.events[1] == "sync");
    CHECK(g_discrete.events[2] == "sync");

    // Fail-closed check: unclaimed SUB fails without invalidating cached plan for g.
    ggml_cgraph * bad_g = ggml_new_graph(ctx);
    ggml_build_forward_expand(bad_g, diff);
    bad_g->uid = 1002;
    CHECK(ggml_backend_graph_compute_async(be, bad_g) == GGML_STATUS_FAILED);
    pc = flagos_core_plan_counters_take();
    CHECK(pc.misses == 0 && pc.hits_uid == 0);

    // Re-running g still hits the cached plan.
    g_discrete.events.clear();
    CHECK(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
    pc = flagos_core_plan_counters_take();
    CHECK(pc.hits_uid == 1 && pc.misses == 0);

    // Workspace grow (4096 -> 16384): must free old workspace BEFORE allocating new workspace.
    g_discrete.requested_workspace = 16384;
    g->uid                         = 1003;
    g_discrete.events.clear();
    CHECK(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
    CHECK(g_discrete.events.size() == 5);
    CHECK(g_discrete.events[0] == "plan_build");
    CHECK(g_discrete.events[1] == "buffer_free");
    CHECK(g_discrete.events[2] == "buffer_alloc");
    CHECK(g_discrete.events[3] == "replay");
    CHECK(g_discrete.events[4] == "sync");

    // GGML_FLAGOS_DISABLE_OPS disables ADD in core_device_supports_op.
    setenv("GGML_FLAGOS_DISABLE_OPS", "ADD", 1);
    flagos_core_diagnostics_reset();
    CHECK(!ggml_backend_dev_supports_op(disc, sum));
    unsetenv("GGML_FLAGOS_DISABLE_OPS");
    flagos_core_diagnostics_reset();
    CHECK(ggml_backend_dev_supports_op(disc, sum));

    // Ordered backend teardown: sync -> plan_destroy -> buffer_free(ws) -> stream_destroy.
    g_discrete.events.clear();
    ggml_backend_free(be);
    CHECK(g_discrete.events.size() == 4);
    CHECK(g_discrete.events[0] == "sync");
    CHECK(g_discrete.events[1] == "plan_destroy");
    CHECK(g_discrete.events[2] == "buffer_free");
    CHECK(g_discrete.events[3] == "stream_destroy");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    CHECK(g_discrete.live_buffers.empty());
}

void test_host_only_stats_and_loader_helpers() {
    // Host-only GGML_FLAGOS_STATS (n_tiles = 0, kernel_ns = nullptr) writes valid JSON without crashing.
    const std::string path = "/tmp/flagos-check-core-stats.jsonl";
    std::remove(path.c_str());
    {
        flagos_core_stats_file sf(path.c_str(), "FlagOS MockDiscrete");
        flagos_core_run_stats  run = {};
        run.n_steps                = 3;
        run.launches               = 1;
        run.n_tiles                = 0;
        sf.add("per-split", 1, -1, run, 42.5, flagos_core_plan_result::miss, 5.0, 2.0);
    }
    {
        std::ifstream in(path);
        std::string   line;
        CHECK(std::getline(in, line).good());
        CHECK(line.find("\"graphs\":1,\"steps\":3,\"launches\":1,\"tiles\":0") != std::string::npos);
        CHECK(line.find("\"graph_us\":42.500") != std::string::npos);
    }
    std::remove(path.c_str());

    // Loader default path: single-file GGML_FLAGOS_PROVIDER_PATH override applies to every provider
    // (non-matching providers get no_entry cleanly), while a per-provider override takes precedence
    // for that provider alone and unset resolves distinct sibling libraries.
    setenv("GGML_FLAGOS_PROVIDER_PATH", "/custom/plugin/libflagos-provider-iluvatar.so", 1);
    CHECK(flagos_core_default_plugin_path("flagos-provider-iluvatar") ==
          "/custom/plugin/libflagos-provider-iluvatar.so");
    CHECK(flagos_core_default_plugin_path("flagos-provider-spacemit") ==
          "/custom/plugin/libflagos-provider-iluvatar.so");
    setenv("GGML_FLAGOS_SPACEMIT_PROVIDER_PATH", "/custom/plugin/libflagos-provider-spacemit.so", 1);
    CHECK(flagos_core_default_plugin_path("flagos-provider-spacemit", "GGML_FLAGOS_SPACEMIT_PROVIDER_PATH") ==
          "/custom/plugin/libflagos-provider-spacemit.so");
    CHECK(flagos_core_default_plugin_path("flagos-provider-iluvatar", "GGML_FLAGOS_ILUVATAR_PROVIDER_PATH") ==
          "/custom/plugin/libflagos-provider-iluvatar.so");
    unsetenv("GGML_FLAGOS_PROVIDER_PATH");
    CHECK(flagos_core_default_plugin_path("flagos-provider-spacemit", "GGML_FLAGOS_SPACEMIT_PROVIDER_PATH") ==
          "/custom/plugin/libflagos-provider-spacemit.so");
    const std::string sib_b_only =
        flagos_core_default_plugin_path("flagos-provider-iluvatar", "GGML_FLAGOS_ILUVATAR_PROVIDER_PATH");
    unsetenv("GGML_FLAGOS_SPACEMIT_PROVIDER_PATH");
    const std::string sib_a = flagos_core_default_plugin_path("flagos-provider-spacemit");
    const std::string sib_b = flagos_core_default_plugin_path("flagos-provider-iluvatar");
    CHECK(sib_b_only == sib_b);
#if defined(__APPLE__)
    const std::string want_suffix_a = "libflagos-provider-spacemit.dylib";
    const std::string want_suffix_b = "libflagos-provider-iluvatar.dylib";
#else
    const std::string want_suffix_a = "libflagos-provider-spacemit.so";
    const std::string want_suffix_b = "libflagos-provider-iluvatar.so";
#endif
    CHECK(sib_a.size() >= want_suffix_a.size() &&
          sib_a.compare(sib_a.size() - want_suffix_a.size(), want_suffix_a.size(), want_suffix_a) == 0);
    CHECK(sib_b.size() >= want_suffix_b.size() &&
          sib_b.compare(sib_b.size() - want_suffix_b.size(), want_suffix_b.size(), want_suffix_b) == 0);
    CHECK(sib_a != sib_b);

    // Missing library returns not_found; missing entry symbol in an existing binary returns no_entry.
    {
        void *      handle = nullptr;
        void *      sym    = nullptr;
        std::string detail;
        CHECK(flagos_core_dl_open("/nonexistent/flagos-provider-missing.so", "flagos_missing_v1", &handle, &sym,
                                  &detail) == flagos_core_dl_status::not_found);
        CHECK(handle == nullptr && sym == nullptr && !detail.empty());

        const size_t cut = sib_a.find_last_of('/');
        if (cut != std::string::npos) {
            // Open a real shared module (glibc >= 2.30 rejects dlopen on PIE executables).
            const std::string existing_so = sib_a.substr(0, cut + 1) + "libggml-flagos.so";
            CHECK(flagos_core_dl_open(existing_so.c_str(), "flagos_definitely_absent_entry_v1", &handle, &sym,
                                      &detail) == flagos_core_dl_status::no_entry);
            CHECK(handle == nullptr && sym == nullptr && !detail.empty());
        }
    }

    // Table member null checker.
    const flagos_core_table_member ok_members[] = { { "a", true }, { "b", true } };
    CHECK(flagos_core_find_null_member(ok_members, 2) == nullptr);
    const flagos_core_table_member bad_members[] = { { "a", true }, { "missing_fn", false }, { "c", true } };
    const char *                   missing       = flagos_core_find_null_member(bad_members, 3);
    CHECK(missing != nullptr && std::strcmp(missing, "missing_fn") == 0);
}


//
// Provider placement of one alloc_buffer_n call (place_tensors / tensors_placed / buffer_max_size), on the
// unified mock device (alignment 64): the provider's chunks, the rest packed by core, every invalid result refused
// with nothing leaked.
//

enum class place_mode { valid, misaligned, overlap, out_of_bounds, wrong_size, placed_fails, unsupported, error };

struct place_test_state {
    place_mode          mode = place_mode::valid;
    int                 live = 0;  // provider buffers allocated and not freed
    int                 placed_calls = 0;
    std::vector<void *> placed_chunks;
};

place_test_state g_place;

enum flagos_core_status place_buffer_alloc(void * p, void * dev, size_t size, void ** out) {
    const enum flagos_core_status st = uni_buffer_alloc(p, dev, size, out);
    g_place.live += st == FLAGOS_CORE_STATUS_SUCCESS ? 1 : 0;
    return st;
}

void place_buffer_free(void * p, void * buf) {
    g_place.live -= buf != nullptr ? 1 : 0;
    uni_buffer_free(p, buf);
}

// a, c -> chunk 0 (256 B) at 128 and 0; b -> chunk 1 (128 B) at 0; d (and the view) -> core.
enum flagos_core_status place_tensors_mock(void *, ggml_tensor * const * tensors, int n, flagos_core_placement * out) {
    switch (g_place.mode) {
        case place_mode::unsupported: return FLAGOS_CORE_STATUS_UNSUPPORTED;
        case place_mode::error:       return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        default:                      break;
    }
    out->chunk_sizes = { 256, 128 };
    out->chunk_of.assign(size_t(n), -1);
    out->offset_of.assign(size_t(n), 0);
    for (int i = 0; i < n; ++i) {
        const std::string name = tensors[i]->name;
        if (name == "a") {
            out->chunk_of[i]  = 0;
            out->offset_of[i] = g_place.mode == place_mode::misaligned    ? 96 :
                                g_place.mode == place_mode::out_of_bounds ? 256 : 128;
        } else if (name == "b") {
            out->chunk_of[i] = 1;
        } else if (name == "c") {
            out->chunk_of[i]  = 0;
            out->offset_of[i] = g_place.mode == place_mode::overlap ? 128 : 0;
        }
    }
    if (g_place.mode == place_mode::wrong_size) {
        out->chunk_of.pop_back();
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status tensors_placed_mock(void *, ggml_tensor * const *, int, void * const * chunks, int n_chunks) {
    ++g_place.placed_calls;
    g_place.placed_chunks.assign(chunks, chunks + n_chunks);
    return g_place.mode == place_mode::placed_fails ? FLAGOS_CORE_STATUS_INVALID_ARGUMENT : FLAGOS_CORE_STATUS_SUCCESS;
}

size_t g_place_max_size = 0;

size_t buffer_max_size_mock(void *) {
    return g_place_max_size;
}

void test_provider_placement() {
    ggml_backend_dev_t         uni  = ggml_backend_reg_dev_get(ggml_backend_flagos_reg(), 1);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(uni);
    CHECK(ggml_backend_buft_get_alignment(buft) == 64);
    flagos_core_runtime_ops & ops   = g_unified.core_dev.ops;
    const flagos_core_runtime_ops saved = ops;
    ops.buffer_alloc   = place_buffer_alloc;
    ops.buffer_free    = place_buffer_free;
    ops.place_tensors  = place_tensors_mock;
    ops.tensors_placed = tensors_placed_mock;
    ops.buffer_max_size = buffer_max_size_mock;
    CHECK(ggml_backend_buft_get_max_size(buft) == SIZE_MAX);  // 0 from the provider = no limit

    ggml_init_params p   = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context *   ctx = nullptr;
    ggml_tensor *    t[4];
    ggml_tensor *    view = nullptr;
    auto make = [&]() {
        ctx = ggml_init(p);
        CHECK(ctx != nullptr);
        const char * names[4] = { "a", "b", "c", "d" };
        for (int i = 0; i < 4; ++i) {
            t[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);  // 64 bytes
            ggml_set_name(t[i], names[i]);
        }
        view = ggml_view_1d(ctx, t[0], 8, 16);
    };

    // Valid placement: sizes, addresses, the view, the tensors_placed call, and the core-packed rest.
    g_place = place_test_state();
    make();
    CHECK(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft) == 256 + 128 + 64);
    CHECK(g_place.live == 0);  // sizing allocates nothing
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);
    CHECK(ggml_backend_buffer_get_size(buf) == 256 + 128 + 64);
    CHECK(g_place.live == 3);
    CHECK(g_place.placed_calls == 1 && g_place.placed_chunks.size() == 2);
    char * c0 = static_cast<char *>(uni_buffer_base(nullptr, g_place.placed_chunks[0]));
    char * c1 = static_cast<char *>(uni_buffer_base(nullptr, g_place.placed_chunks[1]));
    CHECK(t[0]->data == c0 + 128 && t[2]->data == c0 && t[1]->data == c1);
    CHECK(t[3]->data != nullptr && (static_cast<char *>(t[3]->data) < c0 || static_cast<char *>(t[3]->data) >= c0 + 256) &&
          (static_cast<char *>(t[3]->data) < c1 || static_cast<char *>(t[3]->data) >= c1 + 128));
    CHECK(view->data == c0 + 128 + 16 && view->buffer != nullptr);
    const float x[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    float       y[16] = {};
    ggml_backend_tensor_set(t[0], x, 0, sizeof(x));
    ggml_backend_tensor_get(view, y, 0, 8 * sizeof(float));
    CHECK(y[0] == 5 && y[7] == 12);
    ggml_backend_buffer_free(buf);
    CHECK(g_place.live == 0);
    ggml_free(ctx);

    // Every invalid result is refused: no buffer, nothing leaked, tensors left unallocated.
    const place_mode bad[] = { place_mode::misaligned, place_mode::overlap, place_mode::out_of_bounds,
                               place_mode::wrong_size, place_mode::placed_fails, place_mode::error };
    for (place_mode m : bad) {
        g_place      = place_test_state();
        g_place.mode = m;
        make();
        if (m != place_mode::placed_fails) {
            CHECK(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft) == 0);
        }
        CHECK(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft) == nullptr);
        CHECK(g_place.live == 0);
        CHECK(g_place.placed_calls == (m == place_mode::placed_fails ? 1 : 0));
        ggml_free(ctx);
    }

    // UNSUPPORTED: core packs everything, as ggml would, and splits at the provider's buffer_max_size.
    g_place      = place_test_state();
    g_place.mode = place_mode::unsupported;
    make();
    buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr && g_place.live == 1 && g_place.placed_calls == 0);
    CHECK(static_cast<char *>(t[1]->data) == static_cast<char *>(t[0]->data) + 64);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    g_place_max_size = 128;
    CHECK(ggml_backend_buft_get_max_size(buft) == 128);
    make();
    buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr && g_place.live == 2 && ggml_backend_buffer_get_size(buf) == 256);
    ggml_backend_buffer_free(buf);
    CHECK(g_place.live == 0);
    ggml_free(ctx);
    g_place_max_size = 0;

    ops = saved;
}

}  // namespace

int main() {
    CHECK(flagos_registry_register_provider(&k_discrete_provider));
    CHECK(flagos_registry_register_provider(&k_unified_provider));

    test_dual_provider_registration();
    test_memory_caps_and_host_buffer_gating();
    test_prot_none_transfers_views_and_d2d();
    test_graph_compute_sync_workspace_and_teardown();
    test_host_only_stats_and_loader_helpers();
    test_provider_placement();

    std::printf("FlagOS shared core checks passed\n");
    return 0;
}
