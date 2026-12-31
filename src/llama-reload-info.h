#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <string>
#include <vector>
#include <unordered_map>
#include <atomic>
#include <sys/stat.h>
#include <fstream>

struct llama_model;
struct llama_model_loader;

struct tensor_reload_source {
    std::string   path;          // original source file (composition symlink/shard)
    std::string   original_path; // same as path, kept explicitly for OOM-swap restores
    std::string   current_path;  // file the current data came from (updated by OOM swap)
    size_t        data_offset   = 0;
    size_t        nbytes        = 0;
    int64_t       last_mtime    = 0;
    int64_t       last_mtime_ns = 0;

    ggml_backend_buffer_t original_buffer = nullptr;
    void                * original_data   = nullptr;
    ggml_type             original_type     = GGML_TYPE_COUNT;
    size_t                original_nbytes   = 0;
    float                 original_input_scale = 0.0f;
    int64_t               original_ne[GGML_MAX_DIMS];
    size_t                original_nb[GGML_MAX_DIMS];

    struct split_info {
        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        void  * data;
        ggml_backend_buffer_t buffer;
        struct ggml_tensor * tensor = nullptr;
    };
    std::vector<split_info> original_splits;

    std::vector<std::string> sibling_names;
    ggml_split_tensor_t    * original_extra = nullptr;

    enum class reload_state {
        UNINITIALIZED,
        ON_ORIGINAL,
        DETACHED,
        FALLBACK_CPU
    };
    reload_state state = reload_state::UNINITIALIZED;
};

struct reload_info {
    std::unordered_map<std::string, tensor_reload_source> tensor_reload_sources;
    std::atomic<bool> reload_snapshots_done{false};
    bool fp8_w8a8;

    // OOM-triggered downgrade: smaller-quant per-tensor files discovered for
    // a tensor, sorted by decreasing size.
    struct oom_alt_file {
        std::string path;
        ggml_type   type   = GGML_TYPE_COUNT;
        size_t      nbytes = 0;
    };
    std::unordered_map<std::string, std::vector<oom_alt_file>> oom_swap_alternatives;

    // Original state of every tensor downgraded by the OOM hook, so all of
    // them can be restored to their original quantization via the API/endpoint.
    struct oom_swap_record {
        std::string name;
        std::string original_path;
        ggml_type   original_type   = GGML_TYPE_COUNT;
        size_t      original_nbytes = 0;
    };
    std::unordered_map<std::string, oom_swap_record> oom_swap_records;

    reload_info(const llama_model_loader & ml);

    bool reload_tensor(const char * name, llama_model & model);
    bool reload_changed_tensors(llama_model & model);
    void snapshot_all_reload_tensors(llama_model & model);

    // Replace the tensor's storage with the data from a smaller-quant file,
    // freeing the replaced buffer(s) so the VRAM is actually returned.
    bool oom_swap_tensor(llama_model & model, const char * name, const oom_alt_file & alt);

    // Restore all OOM-downgraded tensors to their original quantization.
    int oom_restore_all(llama_model & model);

    // JSON description of OOM-downgraded tensors (swapped=true) or all loaded
    // tensors (swapped=false).
    std::string oom_swap_info_json(const llama_model & model, bool all_tensors = false) const;
};

// OOM-triggered tensor downgrade (opt-in via LLAMA_OOM_SWAP_ENABLED=1).
// Routed-expert tensors are allocated in their own buffers at load so that a
// downgrade can return their memory, and a CUDA OOM hook swaps the largest
// such tensor on the device that ran out of memory to the next smaller quant.
bool llama_oom_swap_enabled();
bool llama_cuda_standalone_tensors_enabled();
bool llama_oom_swap_preallocate_ctx(struct ggml_context * ctx, ggml_backend_buffer_type_t buft, llama_model & model);
void llama_oom_swap_register_hook();
