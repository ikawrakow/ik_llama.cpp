# On-Demand Tensor Reload

## Overview

This patch introduces **selective tensor hot-swapping** for `ik_llama.cpp` models, now with full support for `graph`/`layer` split mode.
It allows individual tensors (or groups of tensors) to be reloaded from their original on-disk GGUF files **without tearing down the process, the `llama_model`, or the `llama_context`**. Tensors may reside on any backend—GPU, CPU, or split across multiple GPUs—and the reload logic preserves that placement.

This is primarily intended for:

* Iterative experimentation and LoRA-like surgical updates.
* Dynamic MoE (Mixture-of-Experts) expert swapping.
* **Mixed-quantization perplexity benchmarks**, where the bulk of a model lives in one quant (e.g., Q4_X) on GPU while individual experts are hot-swapped one-by-one into a different quant (e.g., IQ1_KT) to measure isolated quality impact.

---

## Motivation

Standard `ik_llama.cpp` workflows require restarting the entire executable to pick up new weights. For large models distributed across multiple GPUs—or models that spill into CPU memory—this incurs significant downtime. This patch solves that by:

1. **Tracking provenance**: At load time, every tensor is mapped back to its source GGUF shard, byte offset, and modification time.
2. **Detecting changes**: At runtime, it cheaply `stat()`s the source files to see if a tensor’s backing data has changed.
3. **Surgical replacement**: Only the changed tensors are re-mapped/re-allocated. The rest of the model stays resident in GPU/CPU memory.
4. **Graph safety**: Cached CUDA graphs are invalidated and the context’s cached compute graphs (`ctx->prev` / `ctx->prev_mtp`) are reset so that the next evaluation rebuilds the graph with the new buffer pointers, sizes, or types.

---

## High-Level Architecture

The patch adds a `reload_info` registry to `llama_model` (defined in `src/llama-reload-info.h`). The lifecycle has five phases:

### 1. Registration Phase (`llama_model_load`)
During model loading, every weight that is successfully mapped gets an entry in `model.reload->tensor_reload_sources` **only when the environment variable `LLAMA_HOTSWAP_ENABLED` is set**:

```cpp
struct tensor_reload_source {
    std::string   path;          // Absolute path to the GGUF shard
    size_t        data_offset;   // Byte offset of the tensor data in the file
    size_t        nbytes;        // Current byte size
    int64_t       last_mtime;    // Last modification time (seconds)
    int64_t       last_mtime_ns; // Nanosecond precision on Linux

    // Snapshots of the *original* loaded state so we can reattach later
    ggml_backend_buffer_t original_buffer;
    void                * original_data;
    ggml_type             original_type;
    int64_t               original_ne[GGML_MAX_DIMS];
    size_t                original_nb[GGML_MAX_DIMS];
    ggml_split_tensor_t * original_extra;
    std::vector<split_info> original_splits;
    std::vector<std::string> sibling_names; // MoE siblings
    reload_state          state;
};
```

### 2. Snapshot Phase (`snapshot_all_reload_tensors`)
The first time a reload is requested, an **eager snapshot** is taken of every registered tensor and its MoE siblings. This captures the original buffer handles, split descriptors, and strides. This snapshot is essential for:

* **Reattachment**: If a tensor was detached to a private buffer because it grew, but later shrinks back to its original size/type, it can be reattached to the original shared buffer, avoiding memory fragmentation.
* **MoE consistency**: MoE layers often have three sibling tensors (`ffn_down_exps`, `ffn_up_exps`, `ffn_gate_exps`) that must share the same split topology across GPUs.

### 3. Detection Phase (`reload_changed_tensors`)
When the user (or the server health-check loop) calls `llama_reload_changed_tensors()`:

1. It iterates over the registry and `stat()`s each source file.
2. If `mtime` (or `mtime_ns`) differs, it re-parses the GGUF header (`gguf_find_tensor_meta`) to get the new `offset`, `nbytes`, `ggml_type`, and on-disk shape (`ne`).
3. **Shape verification**: If the on-disk dimensions differ from the model tensor (`file_ne[i] != tensor->ne[i]`), the tensor is skipped entirely; the reload logic refuses to change logical shapes.
4. It builds a **sorted job list**: tensors that are **returning to their original snapshot** are processed first. This maximizes the chance of freeing private buffers before allocating new ones, reducing memory pressure.

### 4. Reload Phase (`reload_tensor`)
For each changed tensor, the patch performs a careful in-place update.

#### 0. Shape Verification
Before any metadata or buffer changes, the code verifies that the on-disk `ne[0..3]` exactly match the current model tensor. If any dimension differs, the reload is aborted with a log message and the tensor is left untouched.

#### A. Returning Check
The first decision is whether the tensor's new on-disk type matches its **original** snapshot type (`curr_type == src.original_type`).

* **Returning to original**: The tensor is reattached to its original shared buffer and original split descriptors. Any private buffer allocated during a previous reload is freed (only if the tensor's state is `DETACHED` or `FALLBACK_CPU`). State becomes `ON_ORIGINAL`.
* **Changed**: Proceed to metadata update and buffer reallocation.

#### B. Metadata Update & Block-Size Alignment
If the tensor’s `ggml_type` changed (e.g., Q4_X → IQ1_KT), the main tensor descriptor and all its split descriptors are updated with new `type` and `nb` values. The logical shape (`ne`) is guaranteed unchanged by the preceding shape verification. However, for fused/multi-GPU splits the per-device boundaries must be recalculated.

**Critical constraint for fused/multi-GPU splits:**  
Different quants use different block sizes:
* **Q4_X / Q4_0**: block size **32**
* **IQ1_KT**: block size **256**

When a tensor changes between these types, `apply_tensor_type_change()` re-rounds every GPU slice’s `ne[0]` to the nearest multiple of the new block size. If this redistribution is not propagated to all siblings in the same MoE layer, the CUDA split backend dispatches rows to the wrong devices and **matmul fails**.

#### C. Buffer Lifecycle
The patch tracks each tensor with a `reload_state` enum (`UNINITIALIZED`, `ON_ORIGINAL`, `DETACHED`, `FALLBACK_CPU`). Buffers are only freed if the state is not `ON_ORIGINAL`, ensuring shared original buffers are never corrupted.

| Scenario | Action |
|----------|--------|
| Returning to original snapshot | **Reattach** to `original_buffer`, restore original splits, free old private buffer if any. |
| Changed type/size while previously on original | **Detach** from the shared buffer to a newly allocated private buffer so the shared region isn’t corrupted for other tensors. |
| Changed type/size while already detached | Free old private buffer, allocate new one. |
| Allocation fails on target backend | **CPU fallback**: allocate on `ggml_backend_cpu_buffer_type()` and clear split metadata. State becomes `FALLBACK_CPU`. |

#### D. Split Tensor (Multi-GPU) Handling
For split tensors, the patch:
- Recomputes per-device bounds using the new block-size alignment.
- Reallocates per-device split buffers if necessary.
- **Resyncs MoE siblings**: If `ffn_down_exps` changes its split topology, `ffn_up_exps` and `ffn_gate_exps` in the same layer are forced to adopt identical per-device `ne[0]` distributions and strides. This is required by the CUDA split-backend contract.

#### E. Data Copy
Finally, the tensor bytes are read from the updated file and copied into the (possibly new) backend buffer via `ggml_backend_tensor_set`.

---

## Hybrid CPU/GPU Inference

When running with `--split-mode layer --fit --gpu-layers 99` (or any configuration where the model does not fully fit in VRAM), some tensors naturally land in CPU memory. The hot-swap system fully supports this:

* **CPU tensors are reloadable**: The reload logic reads the new data from disk and copies it into the CPU backend buffer exactly as it would for CUDA buffers.
* **Fallback allocator**: If a GPU buffer allocation fails during a reload (e.g., because an IQ1_KT expert is larger than the original Q4_X expert), the system automatically falls back to a CPU buffer for that tensor.

This allows you to keep, for example, 90 % of an MoE model on 13 GPUs while a few large expert tensors cycle through CPU RAM, or to benchmark quants that vary in size per-expert without worrying about exact VRAM fitting.

---

## API & Environment Variables

### Public C API
```cpp
// include/llama.h
LLAMA_API bool llama_reload_changed_tensors(struct llama_context * ctx);
```

Returns `true` if at least one tensor was reloaded. When this happens, the function also resets the context’s cached compute graphs (`ctx->prev` and `ctx->prev_mtp`) so that the next evaluation performs a full graph rebuild with the new tensor pointers.

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `LLAMA_HOTSWAP_ENABLED` | Enables the hot-swap loop in `perplexity` and the health-check hook in `server`. |
| `LLAMA_PERPLEXITY_PRE_RELOAD_SCRIPT` | Path to an executable script run between perplexity iterations (e.g., to regenerate/re-quantize a tensor file). Legacy loop mode only. |
| `LLAMA_HOTSWAP_CONTROL_FILE` | Path to a command file polled by `perplexity`. Setting it (together with `LLAMA_HOTSWAP_ENABLED`) switches the tool into **signal mode** (see below). |
| `LLAMA_HOTSWAP_STATUS_FILE` | Path to a status file written by `perplexity` in signal mode. Required when `LLAMA_HOTSWAP_CONTROL_FILE` is set. |

---

## Integration Points

### `examples/perplexity/perplexity.cpp` (legacy loop mode)
When `LLAMA_HOTSWAP_ENABLED` is set (and `LLAMA_HOTSWAP_CONTROL_FILE` is not), the tool runs in a loop:

1. Perform an initial `llama_reload_changed_tensors()` to apply any pending changes before the first evaluation.
2. Compute perplexity (or Hellaswag, KL divergence, etc.).
3. Print timings and write logs.
4. Execute the optional pre-reload script.
5. Call `llama_reload_changed_tensors(ctx)`. If no tensors changed, exit; otherwise repeat from step 2.

### `examples/perplexity/perplexity.cpp` (signal mode)

When both `LLAMA_HOTSWAP_ENABLED` and `LLAMA_HOTSWAP_CONTROL_FILE` are set (the latter requires `LLAMA_HOTSWAP_STATUS_FILE` too), the tool **never terminates on its own**. Instead, an external driver (e.g. `benchmark_each_tensor.sh --hotswap` from Thireus' GGUF Tool Suite) swaps GGUF shards on disk and steers the process through two plain files. Files are used instead of POSIX signals so the exact same protocol works on Windows, macOS and Linux.

**Status file** (written atomically by `perplexity` via tmp-file + rename, single line):

```
<state> <iter> <seq>
```

* `<state>` — `computing` (an evaluation is running), `done` (evaluation finished, waiting for a command), `reload_failed` (a `reload` command found no changed tensor; still waiting), `exiting` (an `exit` command was accepted).
* `<iter>` — 1-based index of the evaluation. It only advances when a `reload` or `compute` command is accepted.
* `<seq>` — sequence number of the last accepted command (`0` before any command).

**Control file** (written by the driver — ideally atomically via tmp-file + rename —, consumed and deleted by `perplexity`, single line):

```
<command> <seq>
```

* `reload <seq>` — call `llama_reload_changed_tensors()`; on success re-evaluate, on "nothing changed" publish `reload_failed` and keep waiting.
* `compute <seq>` — re-evaluate without reloading (useful when the on-disk state already matches the desired state).
* `exit <seq>` — publish `exiting`, free the model and terminate (aliases: `quit`, `stop`).
* `<seq>` must increase monotonically; a command whose `<seq>` is not greater than the last accepted one is deleted and ignored, which makes duplicate delivery harmless. A command without `<seq>` is always executed (convenient for manual testing: `echo reload > ctrl`).

Driver loop in a nutshell:

1. Swap the shard(s) of the tensor(s) to benchmark, start `llama-perplexity` with the three environment variables, redirecting stdout+stderr to a session log; wait for `done 1`.
2. Capture the per-benchmark log by remembering the session log's byte size before each command and slicing from that offset once `done <iter>` appears.
3. Restore the previous shard(s), swap the next one(s), write `reload <seq>` and wait for `done <iter+1>` — both the restore and the new swap are applied by the same reload.
4. When finished, write `exit <seq>`.

This mode works with any of the evaluation flavours (`perplexity`, `--kl-divergence`, HellaSwag, ...); KL divergence is fully re-entrant since the base-logits file is re-read on every iteration.

**Load-time-derived tensors (MLA).** `llm_prepare_mla` derives tensors at load time: when a GGUF ships `attn_k_b`/`attn_v_b` but no `attn_kv_b`, a combined `attn_kv_b` is computed from them - and the `mla>1` prompt-processing path consumes the *derived* tensor, not the originals. Reloading `attn_k_b`/`attn_v_b` therefore also re-derives the affected layer's `attn_kv_b` in place (`llm_refresh_computed_wkv_b`), logging `hotswap: refreshed derived tensor 'blk.N.attn_kv_b.weight'`. If a refresh is impossible (per-rank split tensors under `-sm graph/attn`, or the reverse derivation where `attn_k_b`/`attn_v_b` were computed from a reloaded `attn_kv_b`), a `hotswap: failed to refresh derived tensor ...` warning is emitted so external drivers can quarantine the affected evaluation instead of recording stale results.

**Other load-time weight transforms (refused or propagated).** Several mechanisms transform, merge or fuse weights at load/context-creation time, making a raw-byte reload wrong or ineffective. The reload machinery handles them as follows:

* **Refused with a loud `hotswap: tensor '...' cannot be hot-swapped: <reason>` warning** (`reload_tensor` returns false, so drivers see no `reloaded tensor` line and quarantine the round):
  * views into merged tensors created by **`-mqkv`** (merged `wqkv`) and **`-muge`** (merged `ffn_gate_up_exps`, which is additionally re-interleaved per expert at context creation);
  * `attn_k_b`/`attn_v_b`/`attn_kv_b` when the **`-khad`** Hadamard transform was folded into the MLA weights (`khad_pretransformed`);
  * `ffn_gate_inp_s` (scaled in place at load by `llm_scale_gate_inp_s`);
  * BitNet `*.scale` tensors (fused into the paired weight's `op_params` at load);
  * OpenPangu `param_sink*` and `attn_kv_a_norm` (feed load-time-derived parameter sinks);
  * same-dtype swaps of tensors whose original data is **mmap-backed** (read-only mapping cannot be refreshed in place; use `--no-mmap` for hot-swap workflows).
* **Propagated automatically**: tensors physically duplicated at load under the same name (tied lm-head copy of `token_embd`, per-layer `rope_freqs`/`rope_factors` copies, expert-bias `*_dup` copies) - the reloaded data is written to every duplicate instance, or a `failed to refresh derived tensor` warning is emitted when that is impossible.
* **Warned as stale**: the pre-transposed `wk_b_pp` under `-sm graph/attn`, and the runtime-requantized MTP head (`output_extra.weight`) after an `output.weight` reload.
* **`-rtr` (run-time repacking)**: a warning is emitted at registration - restores write the plain file type and cannot reproduce the repacked state (mathematically equivalent for lossless repacks, but `F16 -> BF16_R16` is lossy), so benchmark results may be inconsistent.

**llama-server specifics.** The new `POST /tensors/reload` endpoint reloads changed tensor files on demand when no slot is processing; after a successful reload it clears the KV cache, the RAM prompt cache, the per-slot context checkpoints (including spilled checkpoint files) and the cached system prompt KV (re-evaluated on the next request), since all of those were computed with the previous weights. The old `/health` reload trigger is deprecated but kept for compatibility (it only attempts a reload when no slot is processing, best effort). Note that a draft/speculative model and an mtmd projector are separate models with their own files and are not covered by the hot-swap registry.

### `examples/server/server.cpp`
The preferred external trigger is `POST /tensors/reload`, which calls `llama_reload_changed_tensors()` when `LLAMA_HOTSWAP_ENABLED` is set: `touch` or overwrite a tensor’s source GGUF file and `POST /tensors/reload` to apply the change.  For compatibility the old `/health` hook (polling `/health` also triggers a reload when `LLAMA_HOTSWAP_ENABLED` is set) is deprecated and should not be used by new clients.

---

## MoE Sibling Resync

MoE weights are often stored as three separate tensors that must be split identically across GPUs. The patch automatically detects these families by suffix:

- `.ffn_down_exps.weight`
- `.ffn_up_exps.weight`
- `.ffn_gate_exps.weight`

When one member of the family is reloaded and its per-device split dimensions change—especially when crossing quant types with different block sizes (Q4_X=32 vs IQ1_KT=256)—`resync_moe_sibling_splits()` is invoked. The logic follows these steps:

1. **Fast path**: If the reference tensor is returning to its original snapshot, the siblings are also reattached to their original snapshots via `reattach_split_tensor_to_shared()`—no data movement is required.
2. **Phase A – Detach**: Siblings are detached from shared buffers (freeing only non-original buffers) and new main handles are allocated. Split tensors receive a dummy `data` pointer because the split backend uses `extra->splits`.
3. **Phase B – Propagate dimensions**: The reference tensor’s per-device `ne[0]` distribution is copied to the siblings, and strides (`nb[]`) are recomputed using a temporary `ggml_context`. This step is mandatory because the valid split boundaries depend on the quantization block size.
4. **Phase C – Allocate GPU splits**: New per-device GPU buffers are allocated for each sibling split.
5. **Phase D – CPU fallback (if needed)**: If any GPU allocation fails, the **entire** sibling group is moved to CPU buffers to maintain consistency.
6. **Phase E – Write back**: The original sibling data (which has not changed, only the layout) is written back into the new buffers via `ggml_backend_tensor_set`.

---

## Buffer Lifecycle Details

### Reattachment to Shared Buffers
If a tensor was originally loaded in a large shared GGUF buffer alongside other tensors, and it was previously detached because it grew, the patch attempts to **reattach** it when it returns to its original size and type. This is done by restoring:

- `tensor->buffer = original_buffer`
- `tensor->data   = original_data`
- `tensor->extra  = original_extra` (restoring all split descriptors)

This prevents unbounded memory growth during iterative experiments where tensors oscillate between two states.

### State Machine
Because `ggml` does not provide native reference counting on buffers, the patch uses a per-tensor state machine to avoid corrupting shared allocations:

* `ON_ORIGINAL`: The tensor still lives in its initial shared buffer. This buffer is **never** freed during reload.
* `DETACHED`: The tensor was moved to a privately allocated buffer. This buffer **is** freed before the next reload.
* `FALLBACK_CPU`: The tensor was moved to CPU memory after a GPU allocation failure.

Only buffers belonging to tensors in the `DETACHED` or `FALLBACK_CPU` states are released, ensuring that shared original buffers remain valid for all other tensors that still reference them.

---

## Limitations & Safety Notes

1. **File path stability**: The source file must remain at the same path. Renaming or removing shards will cause `stat()` or `open()` to fail.
2. **No locking**: There is no file-locking protocol. The user must ensure the GGUF file is not being written to while `ik_llama.cpp` is reading it.
3. **Graph rebuild cost**: While cheaper than a full process restart, rebuilding the CUDA graph (or CPU graph) incurs a one-time latency spike after a reload.
4. **Platform specifics**: Nanosecond mtime checks use `st_mtim.tv_nsec` and are guarded by `#ifdef __linux__`.
5. **Thread safety**: `llama_reload_changed_tensors` is **not** thread-safe with active inference. Ensure the context is idle before calling (the perplexity example naturally guarantees this; the server example only invokes it during the synchronous `/health` handler).

---

## Usage Example: Per-Expert Quantization Sweep (Q4_X ↔ IQ1_KT)

This example benchmarks a massive MoE model where the base weights are **Q4_X**. The tool iteratively replaces individual `ffn_down_exps.weight` tensors with **IQ1_KT** equivalents to measure the isolated perplexity impact of each expert's quantization level.

A sanity check is embedded in the source directory: one of the "IQ1_KT" shard files is actually the original **Q4_X** tensor. When the rotation reaches that slot, the reloaded tensor is byte-for-byte identical to the baseline, so the PPL must match exactly—confirming that the hot-swap machinery introduces no loss.

### 1. Helper script (`tensor-swap.sh`)
Place the rotation script in your model directory (e.g., `/opt/THIREUS/Kimi-K2.6/Q4_X/`). It maintains `.bak` files so that each iteration restores the previous tensor before installing the next candidate.

```bash
#!/bin/bash
set -euo pipefail

TARGET_GLOB="*Q4_X*gguf"
SOURCE_DIR="../smol-IQ1-KT-mist.bin"
TENSOR_NAME_PATTERN="blk\.[0-9]+\.ffn_down_exps\.weight"

# ... (see full script in patch) ...
```

The script scans for target files matching `*Q4_X*gguf` containing `blk.[N].ffn_down_exps.weight`, then pulls replacements from `../smol-IQ1-KT-mist.bin/` by matching the `SPECIAL_TENSOR-NNNN-of-XXXX.gguf` shard number.

### 2. Launch perplexity with hot-swap enabled

```bash
ulimit -n 9999
ulimit -l unlimited

export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7,8,9,10,11,12"
export LLAMA_HOTSWAP_ENABLED=1
export LLAMA_PERPLEXITY_PRE_RELOAD_SCRIPT=./tensor-swap.sh
export LLAMA_DEBUG=1

# --offload-policy -1,off \

GGML_CUDA_NO_PINNED=1 \
/opt/ik_llama.cpp/ik_llama.cpp/build/bin/llama-perplexity \
    --chunks 8 \
    -f /opt/ik_llama.cpp/wiki.test.raw \
    --model /opt/THIREUS/Kimi-K2.6/Q4_X/Kimi-K2.6-THIREUS-Q4_X-SPECIAL_TENSOR-00001-of-01097.gguf \
    --alias THIREUS/Kimi-K2.6-Q4_X.bin \
    -b 512 -ub 512 \
    --ctx-size 512 \
    --fit \
    --fit-margin 4200 \
    --gpu-fit-margin 0,4400,12,4400 \
    --temp 0.0 --top-k 0 --top-p 1.0 \
    -ctk f16 \
    -ctv q8_0 \
    -amb 128 \
    -mea 128 \
    -wgt 1 \
    --mlock \
    --split-mode layer \
    --graph-reduce-type f16 \
    --threads $(grep ^cpu\\scores /proc/cpuinfo | uniq | awk '{print $4}' | xargs -I{} echo "{}-0" | bc) \
    -sas \
    --gpu-layers 99 \
    --no-offload-only-active-experts \
    --host 0.0.0.0 \
    --port 8080 \
    --log-enable \
    --logdir /var/log/ \
    --jinja \
    --special \
    --prompt-cache "$HOME/.cache/ik_llama.cpp/prompt-cache.bin" --prompt-cache-all \
    --slot-save-path "$HOME/.cache/ik_llama.cpp/slot.bin" \
    --lookup-cache-dynamic "$HOME/.cache/ik_llama.cpp/slot.bin" \
    --keep -1 \
    --slot-prompt-similarity 0.35 \
    --metrics \
    -cuda fusion=1
```

### 3. What happens

1. The model loads with **Q4_X** weights distributed across 13 GPUs using layer splitting.
2. The first pass computes the baseline perplexity over 8 chunks.
3. `tensor-swap.sh` runs between iterations:
   * Restores the previously swapped tensor from `.bak` to its original Q4_X state.
   * Copies the next IQ1_KT expert shard into place.
4. `llama_reload_changed_tensors()` detects the `mtime` changes, re-parses the GGUF headers, and reloads the affected `ffn_down_exps.weight` tensor(s).
   * The restored tensor **returns to its original Q4_X snapshot** and reattaches to its shared buffer.
   * The newly swapped tensor is loaded into a private buffer with the new IQ1_KT data.
   * Because Q4_X and IQ1_KT have different block sizes (32 vs 256), the split backend redistributes per-device boundaries and resyncs the MoE siblings (`ffn_up_exps` and `ffn_gate_exps`) to the same layout.
5. The CUDA graphs are invalidated and the next perplexity iteration begins.
6. When the rotation hits the sanity-check slot (where the source file is actually the original Q4_X tensor), the perplexity returns to the exact baseline value, confirming the reload is lossless.

### 4. Expected behavior

```text
snapshot_all_reload_tensors: eager snapshot of all reload tensors + siblings
perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
[1]1.0622,[2]1.2068,[3]1.2327,[4]1.1873,[5]1.1487,[6]1.1283,[7]1.1214,[8]1.1109,
Final estimate: PPL = 1.1109

main: executing pre-reload script: ./tensor-swap.sh
main: [pre-reload] Swapped index 0 (tensor #00918)
reloaded tensor 'blk.1.ffn_down_exps.weight'

perplexity: calculating perplexity over 8 chunks ...
Final estimate: PPL = 1.1105

main: executing pre-reload script: ./tensor-swap.sh
main: [pre-reload] Restored index 0. Advancing to index 1.
main: [pre-reload] Swapped index 1 (tensor #00921)
reloaded tensor 'blk.1.ffn_down_exps.weight'
reloaded tensor 'blk.2.ffn_down_exps.weight'

perplexity: calculating perplexity over 8 chunks ...
Final estimate: PPL = 1.1080
```

Notice that when the script restores a tensor to its original Q4_X shard, the reload reattaches it to the shared buffer with zero copy. When the sanity-check slot is reached, the PPL returns to the exact baseline, proving the mechanism is sound.

---


---

## OOM-Triggered Tensor Downgrade

The hot-swap machinery above is driven externally (a driver swaps files and
calls `llama_reload_changed_tensors()`). There is also an **automatic** mode
for memory pressure: when a CUDA allocation fails with out-of-memory on a
device, a hook picks the largest routed-expert tensor resident on that GPU and
swaps it to the next smaller quant available in the per-tensor split
directory, frees the old buffer, and the allocator retries.

### Enabling

| Variable | Purpose |
|----------|---------|
| `LLAMA_OOM_SWAP_ENABLED=1` | Enable the OOM hook and (auto) standalone buffers for routed-expert tensors at load. |
| `LLAMA_CUDA_STANDALONE_TENSORS_ENABLED=1` | Allocate routed-expert tensors in their own buffers at load (off by default; auto-enabled by `LLAMA_OOM_SWAP_ENABLED=1`). Without the OOM hook the buffers are still separate, but no downgrade/restore happens. |
| `LLAMA_OOM_SWAP_DIR=<path>` | Override the quant split root. If unset, it is derived from the tensor's resolved source path (see below). |
| `LLAMA_OOM_SWAP_TYPES=IQ3_KT,IQ2_KT,IQ1_KT` | Optional preference order (quant type name or quant directory name). Default: largest smaller quant first. |
| `LLAMA_OOM_SWAP_MARGIN_MB=N` | Free-memory margin to leave after a swap (default 256 MiB). |

### How the default quant directory is found

The per-tensor layout expected by the hook is:

```
<split-root>/<quant>/blk/<N>/<tensor>.gguf
<split-root>/<quant>/<top-level-tensor>.gguf
```

For example, with the DeepSeek-V4.1-Flash-1214 MXFP4 split:

```
/opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/split-mxfp4_r8/MXFP4_R8/blk/8/ffn_down_exps.weight.gguf
```

Given a tensor `blk.8.ffn_down_exps.weight`:

1. Its source path (from the GGUF loader, typically a symlink in a composition
   directory) is resolved with `realpath()`.
2. The tensor-relative path is built from the name:
   `blk.8.ffn_down_exps.weight` -> `blk/8/ffn_down_exps.weight.gguf`;
   `token_embd.weight` -> `token_embd.weight.gguf`.
3. If the resolved path ends with `/<rel>`, the prefix is the **quant
   directory** (e.g. `/opt/.../split-mxfp4_r8/MXFP4_R8`) and its parent is the
   **split root** (e.g. `/opt/.../split-mxfp4_r8`).
4. Alternatives are the files `<split-root>/<other-quant>/<rel>` for sibling
   quant directories (e.g. `/opt/.../split-mxfp4_r8/IQ3_KT/blk/8/ffn_down_exps.weight.gguf`).

If the source file does not resolve to that layout (or it is not a symlink in a
composition directory), set `LLAMA_OOM_SWAP_DIR` to the split root explicitly.

### Producing the per-tensor split layout

`llama-quantize` itself does **not** write one GGUF per tensor in this layout.
Use the `gguf-dump` / `gguf-quant.sh` tools from the
[gguf-quant repository](https://github.com/magikRUKKOLA/gguf-quant):

```bash
gguf-dump --split-tensors model.gguf /path/to/pool
# or, for a whole model (all shards):
gguf-dump --split-tensors shard-00001-of-*.gguf shard-00002-of-*.gguf ... /path/to/pool
```

`gguf-dump --split-tensors` produces the `<quant>/blk/N/<tensor>.gguf` directory
tree (one directory per quant type with per-tensor files inside), the
metadata-only main shard and the per-tensor relative symlinks that make up the
pool. `gguf-dump --compose <pool>` builds a selection directory on top of the
pool and `gguf-quant.sh` provides helpers for composing, verifying, swapping,
and measuring PPL. That is the layout the OOM hook expects; alternatively,
point `LLAMA_OOM_SWAP_DIR` at a directory tree with the same structure.

`llama-gguf-split --split-max-tensors 1 --no-tensor-first-split <in.gguf> <out>`
can also split one GGUF into one-tensor-per-file shards (this is what the GGUF
Tool Suite's `monitor_and_split.sh` uses), but it does not create the per-quant
directory tree.

### How the swap is chosen

1. On CUDA OOM for device `d` (allocation failure in `cudaMalloc`,
   `cuMemCreate`, or a kernel launch returning `cudaErrorMemoryAllocation`),
   the hook runs for device `d`.
2. Candidate tensors are routed-expert weights
   (`blk.N.ffn_{down,up,gate}_exps.weight`) resident on device `d` whose
   buffers are private (per-tensor buffers created at load) and whose source
   file has smaller-quant alternatives.
3. Alternatives are discovered as described above from the resolved source path
   and sibling quant directories.
4. The largest smaller quant is picked first (`MXFP4_R8 -> IQ3_KT -> IQ2_KT ->
   IQ1_KT` as available), so repeated OOMs degrade gradually.
5. The hook keeps downgrading until `requested_size + LLAMA_OOM_SWAP_MARGIN_MB`
   fits, leaving headroom for subsequent allocations and kernel launches.

### Buffer lifecycle

- At load, when `LLAMA_OOM_SWAP_ENABLED=1` (or
  `LLAMA_CUDA_STANDALONE_TENSORS_ENABLED=1`), routed-expert tensors are
  allocated in their own CUDA buffers instead of the per-device shared buffer.
  This is what makes freeing a tensor return VRAM: the shared load-time buffer
  cannot shrink.
- Because the original buffer may be freed by a downgrade, returning to the
  original quant does not rely on the original buffer still existing: the
  snapshot keeps the original file path/type/nbytes and reload reads the data
  back from that file into a freshly allocated buffer when needed.
- The swap frees the old buffer **before** allocating the smaller one
  (rolling back to the old buffer if the new allocation fails).
- Graph-split tensors are also supported: each split's per-device buffer is
  freed and replaced; the new type's block size must divide every split slice.
- The hot-swap snapshot (`original_buffer`, `original_type`, `original_splits`,
  `src.path`) is updated to the new storage, and the CUDA graph cache is
  invalidated so the next evaluation re-captures with the new pointers.

### Logging

Every swap emits:

```
oom-swap: downgraded '<tensor>' on device <N>: <old_type> (<old MiB>) -> <new_type> (<new MiB>), freed <X MiB>
```

`grep "oom-swap:" <log>` gives the full history of which tensor on which device
was changed to which quant. Example:

```
oom-swap: downgraded 'blk.5.ffn_up_exps.weight' on device 1: mxfp4_r8 (2295.0 MiB) -> iq2_kt (1150.9 MiB), freed 1144.1 MiB
oom-swap: downgraded 'blk.10.ffn_up_exps.weight' on device 2: mxfp4_r8 (2295.0 MiB) -> iq3_kt (1690.9 MiB), freed 604.1 MiB
```

### Kernel-launch OOM retry

A CUDA kernel launch can fail with `cudaErrorMemoryAllocation` when the
device is exactly full. `ggml_cuda_op_mul_mat_id()` checks the launch result,
invokes the OOM hook, and retries the `mul_mat_vec_q_id` launch (up to 16
times). Combined with the default 256 MiB margin this avoids the
`CUDA_CHECK` abort seen with high batch sizes and `--fit-margin 0`.

### Restoring the original quant (llama-server)

The hook records the original source file/type/nbytes of every tensor it
downgrades. The neutral `/tensors/*` endpoints expose and undo the downgrades;
the old `/oom-swap/*` routes are deprecated aliases kept for compatibility:

- `GET /tensors/swap` (alias `GET /oom-swap/info`) lists only the
  OOM-downgraded (swapped) tensors. It returns JSON:

```json
{
  "oom_swap_enabled": true,
  "margin_mb": 256,
  "downgraded_count": 1,
  "tensors": [
    {
      "name": "blk.25.ffn_down_exps.weight",
      "type": "iq4_kt",
      "original_type": "mxfp4_r8",
      "nbytes": 2167675008,
      "devices": [5],
      "buffer": "0x...",
      "downgraded": true,
      "original_path": "/opt/.../split-mxfp4_r8/MXFP4_R8/blk/25/ffn_down_exps.weight.gguf",
      "source_path": "/opt/.../split-mxfp4_r8/IQ4_KT/blk/25/ffn_down_exps.weight.gguf"
    }
  ]
}
```

  Each entry has `name`, current `type`, `original_type`, `nbytes`, `devices`
  (CUDA device indices), `downgraded` (always `true` here), `original_path` and
  `source_path`. CPU-resident tensors have `"devices": []`.

- `GET /tensors/info` (alias `GET /oom-swap/tensors`) lists **all** loaded
  tensors (downgraded or not), with the same fields plus `"downgraded": false`
  for untouched tensors.

- `POST /tensors/restore` (alias `POST /oom-swap/restore`) restores every
  OOM-downgraded tensor to its original
  quant from the original file (allocation must fit; if it does not, the tensor
  stays downgraded and its record remains). On success it clears the KV cache,
  cached prompts, slot checkpoints and system prompt KV (same as a hot-swap
  reload) and returns:

```json
{"status": "restored", "restored": 12}
```

  If there is nothing downgraded: `{"status": "noop", "restored": 0}`.
  The endpoint is refused (503) while any slot is processing.

- `POST /tensors/reload` reloads tensors whose source files changed on disk
  (hot-swap, requires `LLAMA_HOTSWAP_ENABLED=1`), clears the caches and
  returns `{"status":"reloaded","reloaded":true}` or
  `{"status":"noop","reloaded":false}`.  It is refused (503) while any slot
  is processing.

### Reproducing the OOM fallback

The commands below were run on an 8x RTX 3090 host with the
DeepSeek-V4.1-Flash-1214 MXFP4 original split (`split-mxfp4_r8`), 1K batches.

1. **Baseline full-wiki perplexity** (ctx 512, full `wiki.test.raw`, no `--chunks`):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 LLAMA_OOM_SWAP_ENABLED=1 \
/opt/ik_llama.cpp/ik_llama.cpp/build/bin/llama-perplexity \
  --model /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/split-mxfp4_r8/DeepSeek-V4.1-Flash-1214-MXFP4_R8-weights-00001-of-01045.gguf \
  --ngram-file /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-MXFP4-ngram.gguf \
  --fit -ngl 99 --fit-margin 0 \
  -c 512 -b 1024 -ub 1024 \
  -ctk q8_0 -ictk q8_0 -fa on \
  -f /opt/ik_llama.cpp/wiki.test.raw -t 64
```

2. **OOM-triggering sweep-bench** (ctx 131072, `--fit-margin 0`, 12 swaps):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 LLAMA_OOM_SWAP_ENABLED=1 \
/opt/ik_llama.cpp/ik_llama.cpp/build/bin/llama-sweep-bench \
  --model /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/split-mxfp4_r8/DeepSeek-V4.1-Flash-1214-MXFP4_R8-weights-00001-of-01045.gguf \
  --ngram-file /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-MXFP4-ngram.gguf \
  --fit -ngl 99 --fit-margin 0 \
  -c 131072 -b 1024 -ub 1024 \
  -ctk q8_0 -ictk q8_0 -fa on \
  --sweep-stride 16 --warmup-batch -n 128 -t 64
```

3. **OOM-triggering sweep-bench** (ctx 65536, 1 swap):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 LLAMA_OOM_SWAP_ENABLED=1 \
/opt/ik_llama.cpp/ik_llama.cpp/build/bin/llama-sweep-bench \
  --model /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/split-mxfp4_r8/DeepSeek-V4.1-Flash-1214-MXFP4_R8-weights-00001-of-01045.gguf \
  --ngram-file /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-MXFP4-ngram.gguf \
  --fit -ngl 99 --fit-margin 0 \
  -c 65536 -b 1024 -ub 1024 \
  -ctk q8_0 -ictk q8_0 -fa on \
  --sweep-stride 8 --warmup-batch -n 128 -t 64
```

4. **Full-offload balanced model sweep** (actual flags from `run-ik_llama.cpp.sh` + `run-sweep-test.env`: GPUS `3 4 5 6 7 2 1 0`, THREADS=64, SWEEP_CTX=4096, SWEEP_BATCH=1024, SWEEP_UBATCH=1024, SWEEP_N=128):

```bash
CUDA_VISIBLE_DEVICES=3,4,5,6,7,2,1,0 LLAMA_OOM_SWAP_ENABLED=1 \
/opt/ik_llama.cpp/ik_llama.cpp/build/bin/llama-sweep-bench \
  --mlock -wgt 1 --seed 42 \
  --model /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/deepseek-balanced-1m-2.492bpw-35329550de4db9d3/DeepSeek-V4.1-Flash-1214-MXFP4_R8-weights-00001-of-01045.gguf \
  --ngram-file /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/deepseek-balanced-1m-2.492bpw-35329550de4db9d3/../DeepSeek-V4.1-Flash-1214-MXFP4-ngram.gguf \
  --defer-ple --alias DeepSeek-V4.1-Flash-1214 \
  --reasoning on --reasoning-format deepseek \
  --chat-template-kwargs '{"reasoning_effort":"high"}' \
  --swa-compress -cram 24576 --ctx-checkpoints 100 \
  --ctx-checkpoints-interval 24576 --ctx-checkpoints-live-n 8 \
  --ctx-size 4096 --keep -1 --slot-prompt-similarity 0.5 \
  -b 1024 -ub 1024 --temp 1.0 --top-p 1.0 --top-k 200 --min-p 0.01 \
  --dry-multiplier 0.05 --dry-base 1.75 --dry-allowed-length 1120 \
  --dry-penalty-last-n 2240 -ctk q8_0 -ictk q8_0 \
  -fidx -ptcall -amb 128 -mea 128 \
  --split-mode layer --graph-reduce-type bf16 \
  -ger -smgs -sas -fa on --threads 64 \
  -ngl 99 --dry-sequence-breaker none -n 128
```

5. **Server endpoints**:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 LLAMA_OOM_SWAP_ENABLED=1 \
/opt/ik_llama.cpp/ik_llama.cpp/build/bin/llama-server \
  --model /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/split-mxfp4_r8/DeepSeek-V4.1-Flash-1214-MXFP4_R8-weights-00001-of-01045.gguf \
  --ngram-file /opt/deepseek-ai/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-MXFP4-ngram.gguf \
  --fit -ngl 99 --fit-margin 0 \
  -c 131072 -b 1024 -ub 1024 \
  -ctk q8_0 -ictk q8_0 -fa on --split-mode layer \
  --host 127.0.0.1 --port 8080

curl http://127.0.0.1:8080/tensors/info
curl http://127.0.0.1:8080/tensors/swap
curl -X POST http://127.0.0.1:8080/tensors/reload
curl -X POST http://127.0.0.1:8080/tensors/restore
# deprecated aliases:
curl http://127.0.0.1:8080/oom-swap/info
curl -X POST http://127.0.0.1:8080/oom-swap/restore
```

### Validation (OOM-triggering runs only)

On 8x RTX 3090 with the DeepSeek-V4.1-Flash-1214 MXFP4 original split
(`--fit -ngl 99 --fit-margin 0`, `LLAMA_OOM_SWAP_ENABLED=1`):

| Config | ctx | b/ub | split mode | swaps | Result |
|---|---:|---:|---|---:|---|
| sweep-bench | 65536 | 1024 | layer | 1 | PP 415.5 t/s, TG 27.7 t/s |
| sweep-bench | 131072 | 1024 | layer | 12 | PP 388.9 t/s, TG 26.2 t/s |
| perplexity (full wiki) | 512 | 1024 | layer | 0 | baseline PPL 3.0855 +/- 0.01688 |
| perplexity (full wiki, higher batch) | 512 | 2048/2048 | layer | 5 | PPL 3.2113 +/- 0.01807 |
| perplexity (full wiki, balanced 2.492 bpw) | 512 | 1024 | layer | 0 | baseline PPL 3.4802 +/- 0.01963 |
| perplexity (full wiki, balanced 2.492 bpw, higher batch) | 512 | 8192/4096 | layer | 1 | PPL 3.4852 +/- 0.01963 |

### Combining hot-swap and OOM-swap

Both modes can be enabled together (`LLAMA_HOTSWAP_ENABLED=1
LLAMA_OOM_SWAP_ENABLED=1`). They share the `reload_info` registry and are
serialized by an internal mutex.

- OOM swap keeps `src.path` pointing at the original source file; the smaller
  quant file currently in use is tracked in `src.current_path`, and the
  original path/type/nbytes are kept in `oom_swap_records`.
- Hot-swap file-mtime tracking therefore still follows the original file. If a
  hot-swap reload returns a tensor to its snapshot type after the snapshot
  buffer was freed by an OOM swap, `reload_tensor()` allocates a fresh buffer
  and reloads the data from the saved original file path.
- If hot-swap already restored a tensor to its original quant, the stale
  `oom_swap_records` entry is dropped on the next `/tensors/restore` (or `/oom-swap/restore`).

### Notes and limitations

- Only tensors currently resident on a GPU can be downgraded. Tensors `--fit`
  placed on CPU (e.g. the MXFP4 original split on 8x24 GB GPUs) are not
  affected.
- The hook is skipped while a CUDA graph is being captured, because
  `cudaMalloc`/`cudaFree` are not allowed during capture. The margin leaves
  enough headroom for the capture and later launches.
- The downgrade is destructive (quality drops) and stays in effect until
  `POST /tensors/restore` (or `llama_oom_swap_restore_all()`) is called; the
  restore requires enough VRAM for the original quants.
- The hook is global; it iterates `llama_all_loaded_models()` and swaps in the
  first model that has a candidate on the OOM device.

---

## Summary of Changed Files

| File | Change |
|------|--------|
| `examples/perplexity/perplexity.cpp` | Hot-swap loop + pre-reload script execution. |
| `examples/server/server.cpp` | Trigger reload on `POST /tensors/reload` (the old `/health` trigger is deprecated but kept); add `/tensors/info` (all tensors), `/tensors/swap` (downgraded tensors), `/tensors/restore` (restore original quants); `/oom-swap/*` are deprecated aliases. |
| `ggml/include/ggml-cuda.h` | Add `ggml_backend_cuda_invalidate_graphs()`. |
| `ggml/include/ggml.h` | Conditional `GGML_MAX_SRC` override. |
| `ggml/src/CMakeLists.txt` | Propagate `GGML_MAX_SRC` compile definition. |
| `ggml/src/ggml-cuda.cu` | Implement graph invalidation; debug prints for split tensors. |
| `ggml/src/ggml.c` | Debug print in `ggml_mul_mat_id` for shape mismatches. |
| `include/llama.h` | Declare `llama_reload_changed_tensors()`, `llama_oom_swap_restore_all()`, `llama_oom_swap_info_json()`. |
| `src/llama-mmap.cpp/h` | Expose `llama_file::get_path()` so reload registry knows the source file path. |
| `src/llama-model.h` | Add `std::unique_ptr<reload_info> reload` to `llama_model`. |
| `src/llama-reload-info.h` | **New.** Defines `tensor_reload_source`, `reload_state`, and `reload_info` registry. |
| `src/llama-reload.cpp` | **New.** Core implementation: GGUF header parser, snapshot, reload, MoE resync, buffer management, CPU fallback, shape verification. |
| `src/llama.cpp` | Wire reload registry into `llama_model_load`; reset cached compute graphs (`ctx->prev` / `ctx->prev_mtp`) on reload; export C API. |
| `src/CMakeLists.txt` | Propagate `GGML_MAX_SRC` compile definition. |
| `ggml/include/ggml-cuda.h` | Add OOM hook API, buffer-type device helpers, `ggml_backend_cuda_invalidate_all_graphs()`. |
| `ggml/src/ggml-cuda.cu` | OOM hook invocation in device malloc / VMM / kernel-launch retry; per-tensor preallocation support; capture-depth guard. |
| `src/llama-reload-info.h` | OOM swap declarations and alternative-quant cache. |
| `src/llama-reload.cpp` | OOM swap implementation: candidate discovery, buffer free/realloc, split-tensor support, margin, snapshot update. |
| `src/llama.cpp` | Preallocate routed-expert tensors; register hook; load preallocated tensors from buffer-less contexts. |
