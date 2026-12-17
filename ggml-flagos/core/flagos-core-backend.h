#pragma once

#include "flagos-core-diagnostics.h"
#include "flagos-core-plan.h"
#include "flagos-core-status.h"

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

enum : uint32_t {
    FLAGOS_CORE_REPLAY_SYNC_LAUNCH = 1u << 0,
};

// Separate memory capability dimensions (do not collapse into one unified/discrete boolean).
struct flagos_core_memory_caps {
    bool mmap_support         = false;  // ggml_backend_dev_props::caps.mmap_support
    bool buffer_from_host_ptr = false;  // ggml_backend_dev_props::caps.buffer_from_host_ptr
    bool accepts_host_buffers = false;  // supports_buft() and flagos_core_buffer_usable() host acceptance
    // The device's own buffers are CPU-addressable host memory: the buffer type reports is_host, so ggml-cpu runs the
    // ops the provider does not claim on those tensors in place instead of copying them (weights stay one copy).
    bool host_visible_buffers = false;
};

struct flagos_core_exec_caps {
    bool replay_is_synchronous           = true;
    bool serialize_runs                  = true;
    bool async_ggml_cap                  = false;
    bool host_buffer_cap                 = false;
    bool events_cap                      = false;
    bool fast_async_host_input_cap       = false;
    bool require_step_counters_for_stats = true;  // false allows host-only GGML_FLAGOS_STATS without stats_attach
};

struct flagos_core_plan_summary {
    size_t n_steps        = 0;
    size_t workspace_size = 0;
    bool   has_names      = false;
};

// Provider-decided placement of the tensors of one ggml alloc_buffer_n call (weights, KV cache): the buffers
// ("chunks") to allocate and, per tensor, its chunk and byte offset in it. chunk_of[i] < 0 leaves tensor i to core,
// which packs those after the provider's chunks (split at buffer_max_size). Views and pre-allocated tensors are
// ignored (core initializes views itself).
struct flagos_core_placement {
    std::vector<size_t> chunk_sizes;
    std::vector<int>    chunk_of;   // per tensor
    std::vector<size_t> offset_of;  // per tensor, bytes from the chunk base
    // Set by core for alloc_buffer_n: the chunks are allocated next (buffer_alloc, in order), then tensors_placed.
    // False for get_alloc_size_n (sizing only): the provider must not expect those allocations.
    bool                for_allocation = false;
};

// Internal C++ runtime vtable connecting shared L0 core/ to a provider adapter inside libggml-flagos.
// Uses opaque handles (dev, buf, stream, plan) so vendor-specific step/tile types never leak into core/.
struct flagos_core_runtime_ops {
    // Required memory and buffer lifecycle
    enum flagos_core_status (*device_memory)(void * p, void * dev, size_t * free, size_t * total) = nullptr;
    enum flagos_core_status (*buffer_alloc)(void * p, void * dev, size_t size, void ** out)       = nullptr;
    void                    (*buffer_free)(void * p, void * buf)                                  = nullptr;
    void *                  (*buffer_base)(void * p, void * buf)                                  = nullptr;
    enum flagos_core_status (*buffer_clear)(void * p, void * buf, uint8_t value, size_t size)     = nullptr;

    // Plain byte-offset transfers (discrete GPU / plain layout tensors: buf + byte offset, no ggml_tensor *)
    enum flagos_core_status (*mem_write)(void * p, void * buf, size_t off, const void * src, size_t sz) = nullptr;
    enum flagos_core_status (*mem_read)(void * p, void * buf, size_t off, void * dst, size_t sz)        = nullptr;
    enum flagos_core_status (*mem_fill)(void * p, void * buf, size_t off, uint8_t val, size_t sz)       = nullptr;
    enum flagos_core_status (*mem_copy_d2d)(void * p, void * dst, size_t doff, void * src, size_t soff,
                                            size_t sz)                                                  = nullptr;

    // Custom-layout transfers (repacked weights: core passes resolved storage tensor + storage_offset)
    enum flagos_core_status (*tensor_set)(void * p, ggml_tensor * storage, const void * data, size_t soff,
                                          size_t sz)                                               = nullptr;
    enum flagos_core_status (*tensor_get)(void * p, const ggml_tensor * storage, void * data, size_t soff,
                                          size_t sz)                                               = nullptr;
    enum flagos_core_status (*tensor_fill)(void * p, ggml_tensor * storage, uint8_t val, size_t soff,
                                           size_t sz)                                              = nullptr;

    // Optional layout queries (NULL => plain layout 0 / ggml_nbytes)
    uint32_t (*tensor_layout)(void * p, const ggml_tensor * t)     = nullptr;
    size_t   (*tensor_alloc_size)(void * p, const ggml_tensor * t) = nullptr;

    // Optional buffer limits and placement (NULL => no limit / ggml's packing)
    // The largest single buffer the device maps (e.g. a 32-bit IOVA context bank); ggml splits allocations under it.
    size_t                  (*buffer_max_size)(void * p)                                          = nullptr;
    // UNSUPPORTED => core packs the list itself. Must be pure (also called to size an allocation).
    enum flagos_core_status (*place_tensors)(void * p, ggml_tensor * const * tensors, int n,
                                             flagos_core_placement * out)                          = nullptr;
    // After a placed allocation: the chunks (provider buffers, in placement order) now holding the tensors.
    enum flagos_core_status (*tensors_placed)(void * p, ggml_tensor * const * tensors, int n,
                                              void * const * chunks, int n_chunks)                 = nullptr;

    // Required stream and opaque-plan graph execution
    enum flagos_core_status (*stream_create)(void * p, void * dev, void ** out)                   = nullptr;
    void                    (*stream_destroy)(void * p, void * stream)                            = nullptr;
    enum flagos_core_status (*stream_synchronize)(void * p, void * stream)                        = nullptr;
    bool                    (*supports_op)(void * p, const ggml_tensor * op)                      = nullptr;
    void *                  (*plan_create)(void * p)                                              = nullptr;
    void                    (*plan_destroy)(void * p, void * plan)                                = nullptr;
    void                    (*plan_reset)(void * p, void * plan)                                  = nullptr;
    bool                    (*plan_build)(void * p, void * plan, ggml_cgraph * g, bool want_names,
                                          flagos_core_plan_summary * out)                         = nullptr;
    void                    (*plan_diag_steps)(void * p, void * plan,
                                               std::vector<flagos_core_diag_step> & out)          = nullptr;
    enum flagos_core_status (*replay)(void * p, void * stream, void * plan, size_t first, size_t count,
                                      void * ws_buf, void * ws_base, size_t ws_size,
                                      uint32_t flags)                                             = nullptr;

    // Optional hooks (all nullable)
    uint64_t                  (*config_word)(void * p)                                            = nullptr;
    void                      (*stats_attach)(void * p, void * stream,
                                              flagos_core_run_stats * stats)                      = nullptr;
    void                      (*stats_finish)(void * p, void * stream,
                                              flagos_core_run_stats * stats)                      = nullptr;
    flagos_core_step_label_fn step_label                                                          = nullptr;
};

struct flagos_core_device_context {
    std::string                name;
    std::string                description;
    std::string                buft_name;
    std::string                log_prefix;
    std::string                device_id;  // optional PCI bus ID; empty => nullptr in ggml_backend_dev_props
    uint32_t                   ordinal          = 0;
    uint32_t                   n_tiles          = 0;
    enum ggml_backend_dev_type dev_type         = GGML_BACKEND_DEVICE_TYPE_GPU;
    size_t                     buffer_alignment = 64;
    ggml_guid                  backend_guid     = {};
    flagos_core_memory_caps    mem_caps;
    flagos_core_exec_caps      exec_caps;
    void *                     provider_ctx     = nullptr;
    void *                     plugin_dev       = nullptr;
    flagos_core_runtime_ops    ops;

    ggml_backend_device      device      = {};
    ggml_backend_buffer_type buffer_type = {};
    std::mutex               run_mutex;
    std::atomic<bool>        warned_no_stats{ false };
};

// Validates ops and initializes ctx->device and ctx->buffer_type.
bool flagos_core_device_init(flagos_core_device_context * ctx, ggml_backend_reg_t owner_reg);

// Returns true when t is unallocated (placement time), in own_buft, or (if accepts_host_buffers) in host memory.
bool flagos_core_buffer_usable(const ggml_tensor * t, ggml_backend_buffer_type_t own_buft, bool accepts_host_buffers);

bool flagos_core_is_backend(flagos_core_device_context * ctx, ggml_backend_t backend);
