#include "flagos-core-backend.h"

#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

struct core_buffer_context {
    flagos_core_device_context * dev  = nullptr;
    void *                       buf  = nullptr;
    void *                       data = nullptr;
    size_t                       size = 0;
};

struct core_backend_context {
    flagos_core_device_context * dev            = nullptr;
    void *                       stream         = nullptr;
    void *                       plan           = nullptr;
    flagos_core_plan_key         plan_key;
    flagos_core_plan_summary     plan_summary;
    void *                       workspace_buf  = nullptr;
    void *                       workspace_base = nullptr;
    size_t                       workspace_size = 0;
    flagos_core_run_stats_store  run_stats;

    ~core_backend_context() {
        if (dev == nullptr) {
            return;
        }
        if (stream != nullptr) {
            if (dev->exec_caps.serialize_runs) {
                std::lock_guard<std::mutex> lock(dev->run_mutex);
                (void) dev->ops.stream_synchronize(dev->provider_ctx, stream);
            } else {
                (void) dev->ops.stream_synchronize(dev->provider_ctx, stream);
            }
        }
        if (plan != nullptr) {
            dev->ops.plan_destroy(dev->provider_ctx, plan);
            plan = nullptr;
        }
        if (workspace_buf != nullptr) {
            dev->ops.buffer_free(dev->provider_ctx, workspace_buf);
            workspace_buf  = nullptr;
            workspace_base = nullptr;
            workspace_size = 0;
        }
        if (stream != nullptr) {
            dev->ops.stream_destroy(dev->provider_ctx, stream);
            stream = nullptr;
        }
    }
};

const char * prefix_of(const flagos_core_device_context * dev) {
    return dev != nullptr && !dev->log_prefix.empty() ? dev->log_prefix.c_str() : "FlagOS";
}

void log_status(const flagos_core_device_context * dev, const char * what, enum flagos_core_status status) {
    if (status != FLAGOS_CORE_STATUS_SUCCESS) {
        GGML_LOG_ERROR("%s: %s failed: %s\n", prefix_of(dev), what, flagos_core_status_name(status));
    }
}

uint32_t tensor_layout_of(const flagos_core_device_context * dev, const ggml_tensor * t) {
    return dev->ops.tensor_layout != nullptr ? dev->ops.tensor_layout(dev->provider_ctx, t) : 0u;
}

// Single unambiguous view-address rule for plain byte-offset tensors:
// ggml_backend_view_init already added view_offs into tensor->data, so tensor->data - buffer_base
// is the tensor's byte offset in the buffer. Do not add view_offs a second time.
bool plain_buffer_offset(const core_buffer_context * ctx, const ggml_tensor * tensor, size_t offset, size_t size,
                         size_t * out_offset) {
    if (ctx == nullptr || tensor == nullptr || tensor->data == nullptr || ctx->data == nullptr) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->data);
    const uintptr_t ptr  = reinterpret_cast<uintptr_t>(tensor->data);
    if (ptr < base) {
        return false;
    }
    const size_t tensor_off = static_cast<size_t>(ptr - base);
    if (tensor_off > ctx->size || offset > ctx->size - tensor_off || size > ctx->size - tensor_off - offset) {
        return false;
    }
    *out_offset = tensor_off + offset;
    return true;
}

// Custom-layout view rule: resolve the base storage tensor and accumulate view_offs + offset.
bool custom_storage_mut(ggml_tensor * tensor, size_t offset, ggml_tensor ** out_storage, size_t * out_offset) {
    if (tensor == nullptr) {
        return false;
    }
    ggml_tensor * storage = tensor;
    size_t        total   = offset;
    while (storage->view_src != nullptr) {
        if (storage->view_offs > std::numeric_limits<size_t>::max() - total) {
            return false;
        }
        total += storage->view_offs;
        storage = storage->view_src;
    }
    *out_storage = storage;
    *out_offset  = total;
    return true;
}

bool custom_storage_const(const ggml_tensor * tensor, size_t offset, const ggml_tensor ** out_storage,
                          size_t * out_offset) {
    if (tensor == nullptr) {
        return false;
    }
    const ggml_tensor * storage = tensor;
    size_t              total   = offset;
    while (storage->view_src != nullptr) {
        if (storage->view_offs > std::numeric_limits<size_t>::max() - total) {
            return false;
        }
        total += storage->view_offs;
        storage = storage->view_src;
    }
    *out_storage = storage;
    *out_offset  = total;
    return true;
}

//
// buffer
//

void core_buffer_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<core_buffer_context *>(buffer->context);
    ctx->dev->ops.buffer_free(ctx->dev->provider_ctx, ctx->buf);
    delete ctx;
}

void * core_buffer_base(ggml_backend_buffer_t buffer) {
    return static_cast<core_buffer_context *>(buffer->context)->data;
}

void core_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset,
                               size_t size) {
    if (size == 0) {
        return;
    }
    auto * ctx = static_cast<core_buffer_context *>(buffer->context);
    auto * dev = ctx->dev;
    if (tensor_layout_of(dev, tensor) == 0 && dev->ops.mem_fill != nullptr) {
        size_t buf_off = 0;
        if (!plain_buffer_offset(ctx, tensor, offset, size, &buf_off)) {
            log_status(dev, "memset_tensor", FLAGOS_CORE_STATUS_INVALID_ARGUMENT);
            return;
        }
        log_status(dev, "memset_tensor", dev->ops.mem_fill(dev->provider_ctx, ctx->buf, buf_off, value, size));
        return;
    }
    ggml_tensor * storage     = nullptr;
    size_t        storage_off = 0;
    if (dev->ops.tensor_fill == nullptr || !custom_storage_mut(tensor, offset, &storage, &storage_off)) {
        log_status(dev, "memset_tensor", FLAGOS_CORE_STATUS_INVALID_ARGUMENT);
        return;
    }
    log_status(dev, "memset_tensor", dev->ops.tensor_fill(dev->provider_ctx, storage, value, storage_off, size));
}

void core_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset,
                            size_t size) {
    if (size == 0) {
        return;
    }
    auto * ctx = static_cast<core_buffer_context *>(buffer->context);
    auto * dev = ctx->dev;
    if (tensor_layout_of(dev, tensor) == 0 && dev->ops.mem_write != nullptr) {
        size_t buf_off = 0;
        if (data == nullptr || !plain_buffer_offset(ctx, tensor, offset, size, &buf_off)) {
            log_status(dev, "set_tensor", FLAGOS_CORE_STATUS_INVALID_ARGUMENT);
            return;
        }
        log_status(dev, "set_tensor", dev->ops.mem_write(dev->provider_ctx, ctx->buf, buf_off, data, size));
        return;
    }
    ggml_tensor * storage     = nullptr;
    size_t        storage_off = 0;
    if (dev->ops.tensor_set == nullptr || !custom_storage_mut(tensor, offset, &storage, &storage_off)) {
        log_status(dev, "set_tensor", FLAGOS_CORE_STATUS_INVALID_ARGUMENT);
        return;
    }
    log_status(dev, "set_tensor", dev->ops.tensor_set(dev->provider_ctx, storage, data, storage_off, size));
}

void core_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset,
                            size_t size) {
    if (size == 0) {
        return;
    }
    auto * ctx = static_cast<core_buffer_context *>(buffer->context);
    auto * dev = ctx->dev;
    if (tensor_layout_of(dev, tensor) == 0 && dev->ops.mem_read != nullptr) {
        size_t buf_off = 0;
        if (data == nullptr || !plain_buffer_offset(ctx, tensor, offset, size, &buf_off)) {
            log_status(dev, "get_tensor", FLAGOS_CORE_STATUS_INVALID_ARGUMENT);
            return;
        }
        log_status(dev, "get_tensor", dev->ops.mem_read(dev->provider_ctx, ctx->buf, buf_off, data, size));
        return;
    }
    const ggml_tensor * storage     = nullptr;
    size_t              storage_off = 0;
    if (dev->ops.tensor_get == nullptr || !custom_storage_const(tensor, offset, &storage, &storage_off)) {
        log_status(dev, "get_tensor", FLAGOS_CORE_STATUS_INVALID_ARGUMENT);
        return;
    }
    log_status(dev, "get_tensor", dev->ops.tensor_get(dev->provider_ctx, storage, data, storage_off, size));
}

bool core_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (buffer == nullptr || src == nullptr || dst == nullptr) {
        return false;
    }
    const ggml_backend_buffer_t src_buf = src->view_src != nullptr ? src->view_src->buffer : src->buffer;
    const ggml_backend_buffer_t dst_buf = dst->view_src != nullptr ? dst->view_src->buffer : dst->buffer;
    // Guard against foreign buffers and ggml's 0-byte dummy buffers (which share buft with context == NULL).
    if (src_buf == nullptr || dst_buf == nullptr || dst_buf != buffer || src_buf->buft != dst_buf->buft ||
        src_buf->context == nullptr || dst_buf->context == nullptr ||
        src_buf->iface.free_buffer != dst_buf->iface.free_buffer || src_buf->iface.free_buffer != core_buffer_free) {
        return false;
    }
    auto * dst_ctx = static_cast<core_buffer_context *>(dst_buf->context);
    auto * src_ctx = static_cast<core_buffer_context *>(src_buf->context);
    auto * dev     = dst_ctx->dev;
    if (src_ctx->dev != dev || dev->ops.mem_copy_d2d == nullptr) {
        return false;
    }
    if (tensor_layout_of(dev, src) != 0 || tensor_layout_of(dev, dst) != 0) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes != ggml_nbytes(dst)) {
        return false;
    }
    if (nbytes == 0) {
        return true;
    }
    size_t src_off = 0;
    size_t dst_off = 0;
    if (!plain_buffer_offset(src_ctx, src, 0, nbytes, &src_off) ||
        !plain_buffer_offset(dst_ctx, dst, 0, nbytes, &dst_off)) {
        return false;
    }
    if (src_ctx->buf == dst_ctx->buf) {
        const size_t src_end = src_off + nbytes;
        const size_t dst_end = dst_off + nbytes;
        if (src_off < dst_end && dst_off < src_end) {
            return false;  // overlapping same-buffer copy falls back to safe host-staged copy
        }
    }
    return dev->ops.mem_copy_d2d(dev->provider_ctx, dst_ctx->buf, dst_off, src_ctx->buf, src_off, nbytes) ==
           FLAGOS_CORE_STATUS_SUCCESS;
}

void core_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<core_buffer_context *>(buffer->context);
    if (ctx->size == 0) {
        return;
    }
    log_status(ctx->dev, "clear", ctx->dev->ops.buffer_clear(ctx->dev->provider_ctx, ctx->buf, value, ctx->size));
}

const ggml_backend_buffer_i g_core_buffer_iface_no_d2d = {
    /* .free_buffer   = */ core_buffer_free,
    /* .get_base      = */ core_buffer_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ core_buffer_memset_tensor,
    /* .set_tensor    = */ core_buffer_set_tensor,
    /* .get_tensor    = */ core_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ core_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

const ggml_backend_buffer_i g_core_buffer_iface_d2d = {
    /* .free_buffer   = */ core_buffer_free,
    /* .get_base      = */ core_buffer_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ core_buffer_memset_tensor,
    /* .set_tensor    = */ core_buffer_set_tensor,
    /* .get_tensor    = */ core_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ core_buffer_cpy_tensor,
    /* .clear         = */ core_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

//
// buffer type
//

const char * core_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return static_cast<flagos_core_device_context *>(buft->context)->buft_name.c_str();
}

ggml_backend_buffer_t core_buffer_type_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto *                  dev    = static_cast<flagos_core_device_context *>(buft->context);
    void *                  buf    = nullptr;
    enum flagos_core_status status = dev->ops.buffer_alloc(dev->provider_ctx, dev->plugin_dev, size, &buf);
    if (status != FLAGOS_CORE_STATUS_SUCCESS || buf == nullptr) {
        log_status(dev, "alloc_buffer",
                   status != FLAGOS_CORE_STATUS_SUCCESS ? status : FLAGOS_CORE_STATUS_ALLOC_FAILED);
        return nullptr;
    }
    void * base = dev->ops.buffer_base(dev->provider_ctx, buf);
    if (size > 0 && base == nullptr) {
        dev->ops.buffer_free(dev->provider_ctx, buf);
        log_status(dev, "alloc_buffer", FLAGOS_CORE_STATUS_ALLOC_FAILED);
        return nullptr;
    }
    auto * ctx = new core_buffer_context{ dev, buf, base, size };
    const ggml_backend_buffer_i & iface =
        dev->ops.mem_copy_d2d != nullptr ? g_core_buffer_iface_d2d : g_core_buffer_iface_no_d2d;
    return ggml_backend_buffer_init(buft, iface, ctx, size);
}

size_t core_buffer_type_alignment(ggml_backend_buffer_type_t buft) {
    return static_cast<flagos_core_device_context *>(buft->context)->buffer_alignment;
}

size_t core_buffer_type_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    auto * dev = static_cast<flagos_core_device_context *>(buft->context);
    if (dev->ops.tensor_alloc_size != nullptr) {
        return dev->ops.tensor_alloc_size(dev->provider_ctx, tensor);
    }
    return ggml_nbytes(tensor);
}

size_t core_buffer_type_max_size(ggml_backend_buffer_type_t buft) {
    auto * dev = static_cast<flagos_core_device_context *>(buft->context);
    const size_t max = dev->ops.buffer_max_size != nullptr ? dev->ops.buffer_max_size(dev->provider_ctx) : 0;
    return max != 0 ? max : SIZE_MAX;
}

// One allocation of an alloc_buffer_n call: its size and the tensors (indices) it holds.
struct core_chunk_plan {
    size_t           size = 0;
    std::vector<int> tensors;
    std::vector<size_t> offsets;
    bool             packed = false;  // core-packed: tensors go in through ggml_tallocr, exactly as ggml's default
};

bool needs_alloc(const ggml_tensor * t) {
    return t->data == nullptr && t->view_src == nullptr;
}

// ggml's own packing (ggml_backend_buft_alloc_buffer_n_plan): in list order, a new buffer whenever the next tensor
// would pass max_size. `skip[i]` excludes tensors the provider placed.
void core_pack(ggml_backend_buffer_type_t buft, ggml_tensor * const * tensors, int n, const std::vector<bool> & skip,
               std::vector<core_chunk_plan> & out) {
    const size_t align = ggml_backend_buft_get_alignment(buft), max = ggml_backend_buft_get_max_size(buft);
    core_chunk_plan cur;
    for (int i = 0; i < n; ++i) {
        if (skip[i] || !needs_alloc(tensors[i])) {
            continue;
        }
        const size_t sz = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, tensors[i]), align);
        if (cur.size > 0 && cur.size + sz > max) {
            out.push_back(std::move(cur));
            cur = core_chunk_plan();
        }
        cur.packed = true;
        cur.tensors.push_back(i);
        cur.offsets.push_back(cur.size);
        cur.size += sz;
    }
    if (cur.size > 0) {
        out.push_back(std::move(cur));
    }
}

// The whole plan of an alloc_buffer_n call: the provider's chunks (checked: in bounds, aligned, no overlap) then
// core-packed chunks for the rest. False on an invalid placement.
bool core_plan_n(ggml_backend_buffer_type_t buft, ggml_tensor * const * tensors, int n,
                 std::vector<core_chunk_plan> & plan, size_t & n_provider, bool for_allocation) {
    auto *                  dev = static_cast<flagos_core_device_context *>(buft->context);
    flagos_core_placement   pl;
    pl.for_allocation = for_allocation;
    enum flagos_core_status st  = dev->ops.place_tensors != nullptr ?
                                      dev->ops.place_tensors(dev->provider_ctx, tensors, n, &pl) :
                                      FLAGOS_CORE_STATUS_UNSUPPORTED;
    std::vector<bool> skip(size_t(n), false);
    n_provider = 0;
    if (st == FLAGOS_CORE_STATUS_SUCCESS) {
        if (pl.chunk_of.size() != size_t(n) || pl.offset_of.size() != size_t(n)) {
            log_status(dev, "place_tensors (result size)", FLAGOS_CORE_STATUS_INVALID_ARGUMENT);
            return false;
        }
        const size_t align = ggml_backend_buft_get_alignment(buft);
        plan.resize(pl.chunk_sizes.size());
        for (size_t k = 0; k < plan.size(); ++k) {
            plan[k].size = pl.chunk_sizes[k];
        }
        for (int i = 0; i < n; ++i) {
            const int k = pl.chunk_of[size_t(i)];
            if (k < 0 || !needs_alloc(tensors[i])) {
                continue;
            }
            const size_t off = pl.offset_of[size_t(i)], sz = ggml_backend_buft_get_alloc_size(buft, tensors[i]);
            if (size_t(k) >= plan.size() || off % align != 0 || off + sz > plan[size_t(k)].size) {
                GGML_LOG_ERROR("%s: placement of %s (chunk %d, offset %zu, %zu bytes) is invalid\n", prefix_of(dev),
                               tensors[i]->name, k, off, sz);
                return false;
            }
            plan[size_t(k)].tensors.push_back(i);
            plan[size_t(k)].offsets.push_back(off);
            skip[size_t(i)] = true;
        }
        for (const core_chunk_plan & cp : plan) {  // a custom layout must never alias two tensors
            std::vector<std::pair<size_t, size_t>> spans;
            for (size_t j = 0; j < cp.tensors.size(); ++j) {
                spans.emplace_back(cp.offsets[j], cp.offsets[j] + ggml_backend_buft_get_alloc_size(buft, tensors[cp.tensors[j]]));
            }
            std::sort(spans.begin(), spans.end());
            for (size_t j = 1; j < spans.size(); ++j) {
                if (spans[j].first < spans[j - 1].second) {
                    GGML_LOG_ERROR("%s: placement overlaps tensors\n", prefix_of(dev));
                    return false;
                }
            }
        }
        n_provider = plan.size();
    } else if (st != FLAGOS_CORE_STATUS_UNSUPPORTED) {
        log_status(dev, "place_tensors", st);
        return false;
    }
    core_pack(buft, tensors, n, skip, plan);
    return true;
}

ggml_backend_buffer_t core_buffer_type_alloc_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n) {
    auto *                       dev = static_cast<flagos_core_device_context *>(buft->context);
    std::vector<core_chunk_plan> plan;
    size_t                       n_provider = 0;
    if (!core_plan_n(buft, tensors, n, plan, n_provider, true)) {
        return nullptr;
    }
    std::vector<ggml_backend_buffer_t> buffers;
    auto fail = [&](const char * what, const ggml_tensor * t) -> ggml_backend_buffer_t {
        GGML_LOG_ERROR("%s: alloc_buffer_n: %s%s%s\n", prefix_of(dev), what, t ? " " : "", t ? t->name : "");
        for (ggml_backend_buffer_t b : buffers) {
            ggml_backend_buffer_free(b);
        }
        return nullptr;
    };
    for (const core_chunk_plan & cp : plan) {
        ggml_backend_buffer_t b = core_buffer_type_alloc(buft, cp.size);
        if (b == nullptr) {
            return fail("chunk allocation failed", nullptr);
        }
        buffers.push_back(b);
        if (cp.packed) {
            ggml_tallocr talloc = ggml_tallocr_new(b);
            for (int i : cp.tensors) {
                if (ggml_tallocr_alloc(&talloc, tensors[i]) != GGML_STATUS_SUCCESS) {
                    return fail("tensor allocation failed", tensors[i]);
                }
            }
            continue;
        }
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(b));
        for (size_t j = 0; j < cp.tensors.size(); ++j) {
            if (ggml_backend_tensor_alloc(b, tensors[cp.tensors[j]], base + cp.offsets[j]) != GGML_STATUS_SUCCESS) {
                return fail("tensor placement failed", tensors[cp.tensors[j]]);
            }
        }
    }
    for (int i = 0; i < n; ++i) {  // views (as ggml's default does)
        ggml_tensor * t = tensors[i];
        if (t->view_src != nullptr && t->buffer == nullptr && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
            return fail("view init failed", t);
        }
    }
    if (n_provider > 0 && dev->ops.tensors_placed != nullptr) {
        std::vector<void *> chunks;
        for (size_t k = 0; k < n_provider; ++k) {
            chunks.push_back(static_cast<core_buffer_context *>(buffers[k]->context)->buf);
        }
        const enum flagos_core_status st =
            dev->ops.tensors_placed(dev->provider_ctx, tensors, n, chunks.data(), int(chunks.size()));
        if (st != FLAGOS_CORE_STATUS_SUCCESS) {
            log_status(dev, "tensors_placed", st);
            return fail("provider rejected the placement", nullptr);
        }
    }
    if (buffers.empty()) {
        return nullptr;
    }
    if (buffers.size() == 1) {
        return buffers[0];
    }
    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

size_t core_buffer_type_alloc_size_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n) {
    std::vector<core_chunk_plan> plan;
    size_t                       n_provider = 0, total = 0;
    if (core_plan_n(buft, tensors, n, plan, n_provider, false)) {
        for (const core_chunk_plan & cp : plan) {
            total += cp.size;
        }
    }
    return total;
}

bool core_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return static_cast<const flagos_core_device_context *>(buft->context)->mem_caps.host_visible_buffers;
}

const ggml_backend_buffer_type_i g_core_buffer_type_iface = {
    /* .get_name         = */ core_buffer_type_name,
    /* .alloc_buffer     = */ core_buffer_type_alloc,
    /* .alloc_buffer_n   = */ core_buffer_type_alloc_n,
    /* .get_alignment    = */ core_buffer_type_alignment,
    /* .get_max_size     = */ core_buffer_type_max_size,
    /* .get_alloc_size   = */ core_buffer_type_alloc_size,
    /* .get_alloc_size_n = */ core_buffer_type_alloc_size_n,
    /* .is_host          = */ core_buffer_type_is_host,
};

//
// backend
//

const char * core_backend_name(ggml_backend_t backend) {
    return static_cast<flagos_core_device_context *>(backend->device->context)->name.c_str();
}

void core_backend_free(ggml_backend_t backend) {
    delete static_cast<core_backend_context *>(backend->context);
    delete backend;
}

void core_backend_synchronize(ggml_backend_t backend) {
    auto *                  ctx    = static_cast<core_backend_context *>(backend->context);
    auto *                  dev    = ctx->dev;
    enum flagos_core_status status = FLAGOS_CORE_STATUS_SUCCESS;
    if (dev->exec_caps.serialize_runs) {
        std::lock_guard<std::mutex> lock(dev->run_mutex);
        status = dev->ops.stream_synchronize(dev->provider_ctx, ctx->stream);
    } else {
        status = dev->ops.stream_synchronize(dev->provider_ctx, ctx->stream);
    }
    log_status(dev, "synchronize", status);
}

void scan_graph_kind(ggml_cgraph * cgraph, int64_t * rows, int64_t * n_kv) {
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes && (*rows < 0 || *n_kv < 0); i++) {
        const ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (ggml_op_is_empty(node->op) || ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (*rows < 0 && node->op == GGML_OP_MUL_MAT && node->src[1] != nullptr) {
            *rows = node->src[1]->ne[1];
        }
        if (*n_kv < 0 && node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1] != nullptr) {
            *n_kv = node->src[1]->ne[1];
        }
    }
}

bool ensure_workspace(core_backend_context * ctx, size_t needed) {
    if (needed <= ctx->workspace_size) {
        return true;
    }
    auto * dev = ctx->dev;
    if (ctx->workspace_buf != nullptr) {
        dev->ops.buffer_free(dev->provider_ctx, ctx->workspace_buf);
        ctx->workspace_buf  = nullptr;
        ctx->workspace_base = nullptr;
        ctx->workspace_size = 0;
    }

    void *                  new_buf  = nullptr;
    void *                  new_base = nullptr;
    enum flagos_core_status status   = dev->ops.buffer_alloc(dev->provider_ctx, dev->plugin_dev, needed, &new_buf);
    if (status == FLAGOS_CORE_STATUS_SUCCESS && new_buf != nullptr) {
        new_base = dev->ops.buffer_base(dev->provider_ctx, new_buf);
    }
    if (status != FLAGOS_CORE_STATUS_SUCCESS || new_buf == nullptr || (needed > 0 && new_base == nullptr)) {
        if (new_buf != nullptr) {
            dev->ops.buffer_free(dev->provider_ctx, new_buf);
        }
        GGML_LOG_ERROR("%s: failed to allocate a %zu-byte workspace\n", prefix_of(dev), needed);
        ctx->plan_key.reset();
        if (dev->ops.plan_reset != nullptr) {
            dev->ops.plan_reset(dev->provider_ctx, ctx->plan);
        }
        ctx->plan_summary = {};
        return false;
    }
    ctx->workspace_buf  = new_buf;
    ctx->workspace_base = new_base;
    ctx->workspace_size = needed;
    return true;
}

ggml_status core_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * ctx = static_cast<core_backend_context *>(backend->context);
    auto * dev = ctx->dev;
    const char * const prefix = prefix_of(dev);

    flagos_core_stats_file * const    stats    = flagos_core_stats_file::get(prefix);
    flagos_core_op_stats_file * const op_stats = flagos_core_op_stats_file::get(prefix);
    const bool                        timed    = stats != nullptr || op_stats != nullptr;
    const bool                        trace    = flagos_core_trace_launch();
    const bool                        want_names = op_stats != nullptr || trace;

    const flagos_core_plan_mode                 plan_mode = flagos_core_plan_mode_get();
    const std::chrono::steady_clock::time_point start =
        timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int64_t rows = -1, n_kv = -1;

    const bool cached = plan_mode == flagos_core_plan_mode::uid_trust;
    const uint64_t word =
        cached && dev->ops.config_word != nullptr ? dev->ops.config_word(dev->provider_ctx) : 0;
    const flagos_core_plan_result plan_res =
        cached ? ctx->plan_key.probe(cgraph, word, want_names) : flagos_core_plan_result::off;
    const bool trusted = plan_res == flagos_core_plan_result::hit_uid;

    if (!trusted) {
        flagos_core_plan_summary built = {};
        if (!dev->ops.plan_build(dev->provider_ctx, ctx->plan, cgraph, want_names, &built)) {
            return GGML_STATUS_FAILED;
        }
        ctx->plan_summary = built;
        if (!cached) {
            ctx->plan_key.reset();
        }
    }
    if (timed) {
        scan_graph_kind(cgraph, &rows, &n_kv);
    }

    const std::chrono::steady_clock::time_point checked =
        timed && !trusted ? std::chrono::steady_clock::now() : start;
    if (cached && !trusted) {
        ctx->plan_key.set_key(cgraph, word, ctx->plan_summary.has_names);
    }
    const std::chrono::steady_clock::time_point in_hand =
        timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const double lookup_us = std::chrono::duration<double, std::micro>(in_hand - start).count();
    const double key_us    = std::chrono::duration<double, std::micro>(in_hand - checked).count();
    if (cached) {
        flagos_core_plan_counters_add(plan_res);
    }

    const size_t n_steps = ctx->plan_summary.n_steps;
    if (n_steps == 0) {
        return GGML_STATUS_SUCCESS;
    }

    if (!ensure_workspace(ctx, ctx->plan_summary.workspace_size)) {
        return GGML_STATUS_FAILED;
    }

    std::unique_lock<std::mutex> lock(dev->run_mutex, std::defer_lock);
    if (dev->exec_caps.serialize_runs) {
        lock.lock();
    }

    const flagos_core_launch_kind mode       = flagos_core_launch_mode();
    const bool                    has_attach = dev->ops.stats_attach != nullptr;
    if (timed && !has_attach && dev->exec_caps.require_step_counters_for_stats) {
        if (!dev->warned_no_stats.exchange(true)) {
            GGML_LOG_WARN("%s: the plugin has no step counters; the test statistics stay off\n", prefix);
        }
    }
    const bool counted_stats = timed && (has_attach || !dev->exec_caps.require_step_counters_for_stats);
    const bool counted_ops   = op_stats != nullptr && has_attach;

    if (has_attach && timed) {
        ctx->run_stats.reset(n_steps, dev->n_tiles);
        dev->ops.stats_attach(dev->provider_ctx, ctx->stream, &ctx->run_stats);
    } else if (counted_stats) {
        ctx->run_stats.reset(n_steps, 0);
        ctx->run_stats.n_steps = n_steps;
    }

    std::vector<flagos_core_diag_step> diag_steps;
    if ((trace || counted_ops) && dev->ops.plan_diag_steps != nullptr) {
        dev->ops.plan_diag_steps(dev->provider_ctx, ctx->plan, diag_steps);
    }

    const uint32_t flags = mode == flagos_core_launch_kind::per_step ? FLAGOS_CORE_REPLAY_SYNC_LAUNCH : 0u;
    if (trace) {
        flagos_core_trace_steps(diag_steps, prefix);
        GGML_LOG_INFO("%s: launch %zu steps\n", prefix, n_steps);
    }

    enum flagos_core_status status          = FLAGOS_CORE_STATUS_SUCCESS;
    uint64_t                launches_issued = 0;
    if (trace && mode == flagos_core_launch_kind::per_step) {
        for (size_t i = 0; i < n_steps && status == FLAGOS_CORE_STATUS_SUCCESS; i++) {
            status = dev->ops.replay(dev->provider_ctx, ctx->stream, ctx->plan, i, 1, ctx->workspace_buf,
                                     ctx->workspace_base, ctx->workspace_size, flags);
            launches_issued++;
            if (status == FLAGOS_CORE_STATUS_SUCCESS && !dev->exec_caps.replay_is_synchronous) {
                status = dev->ops.stream_synchronize(dev->provider_ctx, ctx->stream);
            }
            GGML_LOG_INFO("%s: launch step %zu/%zu: %s\n", prefix, i + 1, n_steps, flagos_core_status_name(status));
        }
    } else {
        status = dev->ops.replay(dev->provider_ctx, ctx->stream, ctx->plan, 0, n_steps, ctx->workspace_buf,
                                 ctx->workspace_base, ctx->workspace_size, flags);
        launches_issued = mode == flagos_core_launch_kind::per_step ? n_steps : 1;
        if (status == FLAGOS_CORE_STATUS_SUCCESS && !dev->exec_caps.replay_is_synchronous) {
            status = dev->ops.stream_synchronize(dev->provider_ctx, ctx->stream);
        }
    }
    if (trace) {
        GGML_LOG_INFO("%s: launch %zu steps: %s\n", prefix, n_steps, flagos_core_status_name(status));
    }

    const bool ok = status == FLAGOS_CORE_STATUS_SUCCESS;
    if (has_attach && timed) {
        if (dev->ops.stats_finish != nullptr) {
            dev->ops.stats_finish(dev->provider_ctx, ctx->stream, &ctx->run_stats);
        }
        dev->ops.stats_attach(dev->provider_ctx, ctx->stream, nullptr);
    } else if (counted_stats) {
        ctx->run_stats.launches = launches_issued;
    }

    if (ok && counted_stats) {
        const char * launch   = mode == flagos_core_launch_kind::per_step ? "per-step" : "per-split";
        const double graph_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (stats != nullptr) {
            stats->add(launch, rows, n_kv, ctx->run_stats, graph_us, plan_res, lookup_us, key_us);
        }
        if (counted_ops) {
            op_stats->add(launch, rows, n_kv, diag_steps, ctx->run_stats, dev->ops.step_label);
        }
    }
    return ok ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

const ggml_backend_i g_core_backend_iface = {
    /* .get_name            = */ core_backend_name,
    /* .free                = */ core_backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ core_backend_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ core_backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

//
// device
//

flagos_core_device_context * core_device_from_dev(ggml_backend_dev_t dev) {
    return static_cast<flagos_core_device_context *>(dev->context);
}

const char * core_device_name(ggml_backend_dev_t dev) {
    return core_device_from_dev(dev)->name.c_str();
}

const char * core_device_description(ggml_backend_dev_t dev) {
    return core_device_from_dev(dev)->description.c_str();
}

void core_device_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto * ctx = core_device_from_dev(dev);
    *free      = 0;
    *total     = 0;
    log_status(ctx, "get_memory", ctx->ops.device_memory(ctx->provider_ctx, ctx->plugin_dev, free, total));
}

enum ggml_backend_dev_type core_device_type(ggml_backend_dev_t dev) {
    return core_device_from_dev(dev)->dev_type;
}

void core_device_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    auto * ctx         = core_device_from_dev(dev);
    props->name        = core_device_name(dev);
    props->description = core_device_description(dev);
    core_device_memory(dev, &props->memory_free, &props->memory_total);
    props->type      = core_device_type(dev);
    props->device_id = ctx->device_id.empty() ? nullptr : ctx->device_id.c_str();
    props->caps      = {
        /* .async                 = */ ctx->exec_caps.async_ggml_cap,
        /* .host_buffer           = */ ctx->exec_caps.host_buffer_cap,
        /* .buffer_from_host_ptr  = */ ctx->mem_caps.buffer_from_host_ptr,
        /* .events                = */ ctx->exec_caps.events_cap,
        /* .mmap_support          = */ ctx->mem_caps.mmap_support,
        /* .fast_async_host_input = */ ctx->exec_caps.fast_async_host_input_cap,
    };
}

ggml_backend_t core_device_init(ggml_backend_dev_t dev, const char *) {
    auto *                  dctx   = core_device_from_dev(dev);
    void *                  stream = nullptr;
    enum flagos_core_status status = dctx->ops.stream_create(dctx->provider_ctx, dctx->plugin_dev, &stream);
    if (status != FLAGOS_CORE_STATUS_SUCCESS || stream == nullptr) {
        GGML_LOG_ERROR("%s: the plugin could not create a stream: %s\n", prefix_of(dctx),
                       flagos_core_status_name(status != FLAGOS_CORE_STATUS_SUCCESS ? status :
                                                                                      FLAGOS_CORE_STATUS_FAILED));
        return nullptr;
    }
    void * plan = dctx->ops.plan_create(dctx->provider_ctx);
    if (plan == nullptr) {
        dctx->ops.stream_destroy(dctx->provider_ctx, stream);
        GGML_LOG_ERROR("%s: failed to create backend plan state\n", prefix_of(dctx));
        return nullptr;
    }
    auto * ctx  = new core_backend_context;
    ctx->dev    = dctx;
    ctx->stream = stream;
    ctx->plan   = plan;
    return new ggml_backend{
        /* .guid    = */ &dctx->backend_guid,
        /* .iface   = */ g_core_backend_iface,
        /* .device  = */ dev,
        /* .context = */ ctx,
    };
}

ggml_backend_buffer_type_t core_device_buffer_type(ggml_backend_dev_t dev) {
    return &core_device_from_dev(dev)->buffer_type;
}

bool core_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto * dctx = core_device_from_dev(dev);
    if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
        return true;
    }
    if (flagos_core_op_disabled(op->op, prefix_of(dctx))) {
        return false;
    }
    if (!flagos_core_buffer_usable(op, &dctx->buffer_type, dctx->mem_caps.accepts_host_buffers)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] != nullptr &&
            !flagos_core_buffer_usable(op->src[i], &dctx->buffer_type, dctx->mem_caps.accepts_host_buffers)) {
            return false;
        }
    }
    return dctx->ops.supports_op(dctx->provider_ctx, op);
}

bool core_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto * dctx = core_device_from_dev(dev);
    return buft == &dctx->buffer_type || (dctx->mem_caps.accepts_host_buffers && ggml_backend_buft_is_host(buft));
}

const ggml_backend_device_i g_core_device_iface = {
    /* .get_name             = */ core_device_name,
    /* .get_description      = */ core_device_description,
    /* .get_memory           = */ core_device_memory,
    /* .get_type             = */ core_device_type,
    /* .get_props            = */ core_device_props,
    /* .init_backend         = */ core_device_init,
    /* .get_buffer_type      = */ core_device_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ core_device_supports_op,
    /* .supports_buft        = */ core_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

}  // namespace

bool flagos_core_buffer_usable(const ggml_tensor * t, ggml_backend_buffer_type_t own_buft, bool accepts_host_buffers) {
    const ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
    if (buffer == nullptr) {
        return true;
    }
    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buffer);
    return buft == own_buft || (accepts_host_buffers && ggml_backend_buft_is_host(buft));
}

bool flagos_core_is_backend(flagos_core_device_context * ctx, ggml_backend_t backend) {
    return ctx != nullptr && backend != nullptr && ggml_guid_matches(backend->guid, &ctx->backend_guid);
}

bool flagos_core_device_init(flagos_core_device_context * ctx, ggml_backend_reg_t owner_reg) {
    if (ctx == nullptr || ctx->buffer_alignment == 0) {
        return false;
    }
    const flagos_core_runtime_ops & ops = ctx->ops;
    const bool has_plain_mem  = ops.mem_write != nullptr && ops.mem_read != nullptr && ops.mem_fill != nullptr;
    const bool has_tensor_mem = ops.tensor_set != nullptr && ops.tensor_get != nullptr && ops.tensor_fill != nullptr;
    if (ops.device_memory == nullptr || ops.buffer_alloc == nullptr || ops.buffer_free == nullptr ||
        ops.buffer_base == nullptr || ops.buffer_clear == nullptr || (!has_plain_mem && !has_tensor_mem) ||
        ops.stream_create == nullptr || ops.stream_destroy == nullptr ||
        ops.stream_synchronize == nullptr || ops.supports_op == nullptr || ops.plan_create == nullptr ||
        ops.plan_destroy == nullptr || ops.plan_build == nullptr || ops.replay == nullptr) {
        return false;
    }

    ctx->device.iface        = g_core_device_iface;
    ctx->device.reg          = owner_reg;
    ctx->device.context      = ctx;
    ctx->buffer_type.iface   = g_core_buffer_type_iface;
    ctx->buffer_type.device  = &ctx->device;
    ctx->buffer_type.context = ctx;

    // Warm GGML_FLAGOS_DISABLE_OPS at registration so once-only warnings surface before trial loads filter INFO/WARN.
    (void) flagos_core_op_disabled(GGML_OP_NONE, prefix_of(ctx));
    return true;
}
