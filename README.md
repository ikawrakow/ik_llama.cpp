# ik_llama.cpp: llama.cpp fork with better CPU performance

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

## TL;DR

Fork of [llama.cpp](https://github.com/ggerganov/llama.cpp), started in June 2024 and last synced in August 2024. It adds SOTA quantization types and often better performance. Many inference features landed here first: MLA, quant repacking, fused delta-net (GDN in `llama.cpp`), tensor parallel, MTP, DFlash. As of late 2026 it has diverged substantially from upstream. See [Latest News](#latest-news) for recent changes and [Model Support](#model-support) / [Quantization](#quantization) for the full lists.

>[!IMPORTANT]
>If you are running hybrid CPU/GPU inference for MoE models with all or some experts left on the CPU, **do not use -rtr** unless you know what you are doing. The `-rtr` option causes all tensors left in RAM to be repacked to row-interleaved format while loading the model. As not all quantization types have a CUDA implementation, this will result in matrix multiplications with these tensors to be **always done on the CPU**, even when it would have been much better to offload the computation to the GPU, typically resulting in lower prompt processing speed. Most notably, plain k-quants (`Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`) still have no CUDA row-interleaved implementation; `Q3_K_R4`, `MXFP4_R8`, `IQ3_S_R4`, `IQ2_S_R4` and `IQ3_XXS_R4` now do.

>[!NOTE]
>The only fully functional and performant compute backends are CPU (`AVX2` or better, `ARM_NEON` or better) and CUDA (Turing or newer; Pascal and Volta are functional, but some flash-attention steps fall back to the CPU, see [here](docs/pascal-volta.md) for details)
>Please do not enter issues related to ROCm, Vulkan, Metal, old Nvidia GPUs, `AVX` CPUs, etc. They will not get resolved unless you roll up your sleeves and help bring your favorite backend up to speed. With the current regular contributors this project simply does not have the bandwidth to work on all backends available in `llama.cpp`.
 
>[!IMPORTANT]
>Do not use quantized models from Unsloth that have `_XL` in their name. These are likely to not work with `ik_llama.cpp`.
>
>The above has caused some stir, so to clarify: the Unsloth `_XL` models that are likely to not work are those that contain `f16` tensors (which is never a good idea in the first place). All others are fine.

>[!NOTE]
>Some users have reported issues with graph parallel (a.k.a. split mode `graph`) and partial GPU offload (using `--cpu-moe` or `--n-cpu-moe` or tensor overrides). If you are using/want to use split mode graph and observe gibberish/incoherent responses, try adding `-cuda graphs=0` to your command line.

## Highlights

- Split mode `graph`: graph-parallel multi-GPU inference ([details](#features))
- MLA and FlashMLA on CPU and CUDA ([details](#flash-mla))
- IQK quantization: AVX-512 repacking, trellis, ternary, FP8/NVFP4 and IQ3_NT/IQ4_NT ([details](#quantization))
- Speculative decoding: MTP, DFlash/DSpark and self-speculation ([details](#features))
- MoE: dynamic expert cache, tuner and on-demand tensor reload ([details](#features))
- Backends: CPU and CUDA, including multi-GPU CUDA quantization ([details](#features))

## Quickstart

### Prerequisites

```
git clone https://github.com/ikawrakow/ik_llama.cpp

cd ik_llama.cpp
```

On Debian/Ubuntu Linux, install the required packages (if using another Linux distro, you need to find the corresponding packages and adapt):

```
apt-get update && apt-get install build-essential git libcurl4-openssl-dev curl libgomp1 cmake
```

### Build for CPU

```
cmake -B build -DGGML_NATIVE=ON

cmake --build build --config Release -j$(nproc)
```

For AVX-512-capable CPUs (AMD Zen4 / Intel Sapphire Rapids+), see
[`docs/build.md`](docs/build.md) section "CPU build flags for AVX-512" for the
additional flags that activate the IQK quantized GEMM kernels (the
`HAVE_FANCY_SIMD` path). Without those flags, a vanilla `Release` build
silently falls back to the AVX2 path on this hardware.

### Build for GPU

Install Nvidia Drivers and [CUDA Toolkit](https://developer.nvidia.com/cuda/toolkit).

```
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON

cmake --build build --config Release -j$(nproc)
```
### Windows build
For step-by-step instructions for a successful Windows build, see [docs/build.md](docs/build.md).

### Run

Download `.gguf` model files (e.g. [bartowski/Qwen_Qwen3.5-0.8B-IQ4_NL.gguf](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF/blob/main/Qwen_Qwen3.5-0.8B-IQ4_NL.gguf)) to your favorite directory (e.g. `/my_local_files/gguf`).

Start the server with one of the commands (CPU or GPU):

```
./build/bin/llama-server --model /my_local_files/gguf/Qwen_Qwen3.5-0.8B-IQ4_NL.gguf --ctx-size 4096
```

```
./build/bin/llama-server --model /my_local_files/gguf/Qwen_Qwen3.5-0.8B-IQ4_NL.gguf --ctx-size 4096 -ngl 999
```

That's all! Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in Browser and start chatting, or use the available API endpoints in your program/harness.

### Run in Docker or Podman

Pull one of the available images from `ghcr.io`. [View all tags](https://github.com/ikawrakow/ik_llama.cpp/pkgs/container/ik-llama-cpp/versions?filters%5Bversion_type%5D=tagged)

```bash
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cpu-swap
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cpu-server
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cpu-full

docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu12-swap
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu12-server
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu12-full

docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu13-swap
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu13-server
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu13-full
```

Check [Step by step guide](./docker/README.md) for image customization and other details.

### [Common parameters and options](./docs/parameters.md)

## Latest News

_Last updated: 2026-12-14. Newest first. Older entries are in the sections below._

**Models**

- Dory 1.0 (`dory`, looped nGPT architecture), with KV cache improvements [PR 2992](https://github.com/ikawrakow/ik_llama.cpp/pull/2992) [PR 3148](https://github.com/ikawrakow/ik_llama.cpp/pull/3148)
- LingLoop / LingLoop-2 variants of BailingMoE3 (`bailingmoe3_loop`), with separate KV/recurrent state per logical slot [PR 3120](https://github.com/ikawrakow/ik_llama.cpp/pull/3120) [PR 3160](https://github.com/ikawrakow/ik_llama.cpp/pull/3160)
- MiniCPM5-MoE (`minicpm5_moe`): gated GQA, dense lead, sigmoid-routed and shared experts [PR 3114](https://github.com/ikawrakow/ik_llama.cpp/pull/3114)
- Qwen4 and Qwen4-MoE (`qwen4exp`), including the open Qwen4-35B-A3B, with DFlash2 draft [PR 3083](https://github.com/ikawrakow/ik_llama.cpp/pull/3083) [PR 3103](https://github.com/ikawrakow/ik_llama.cpp/pull/3103) and `-mtprot` support [PR 3151](https://github.com/ikawrakow/ik_llama.cpp/pull/3151)
- Inkling 2 Mini (`inkling2_loop`: looped MoE, relative-position bias FA, vision), with DFlash2 draft [PR 2967](https://github.com/ikawrakow/ik_llama.cpp/pull/2967) [PR 3028](https://github.com/ikawrakow/ik_llama.cpp/pull/3028) [PR 2994](https://github.com/ikawrakow/ik_llama.cpp/pull/2994)
- SenseNova-Loop (partial layer loop with per-visit state, mHC, `qwen35`) [PR 2936](https://github.com/ikawrakow/ik_llama.cpp/pull/2936), with DFlash2 draft [PR 3009](https://github.com/ikawrakow/ik_llama.cpp/pull/3009)
- Nemotron-H / Nemotron 3.5 (Mamba-2 + NoPE attention + squared ReLU FFN/MoE) [PR 2850](https://github.com/ikawrakow/ik_llama.cpp/pull/2850), see [docs/README-nemotron.md](docs/README-nemotron.md)
- Step-5-Preview (dense text; sparse indexer, MTP, SWA-compress and vision pending) [PR 2914](https://github.com/ikawrakow/ik_llama.cpp/pull/2914)
- Raon-1 nano (3.1B dense hybrid: RDA + NoPE MLA + MTP) [PR 2903](https://github.com/ikawrakow/ik_llama.cpp/pull/2903)
- HY MT2 / MT3 (Hunyuan V3 MoE, `hy_v3`) [PR 2900](https://github.com/ikawrakow/ik_llama.cpp/pull/2900)
- DeepSeek-V4 / V4.1 [PR 2165](https://github.com/ikawrakow/ik_llama.cpp/pull/2165) [PR 2455](https://github.com/ikawrakow/ik_llama.cpp/pull/2455), vision [PR 2545](https://github.com/ikawrakow/ik_llama.cpp/pull/2545)
- Qwen-3.8-Flash-Next [PR 2365](https://github.com/ikawrakow/ik_llama.cpp/pull/2365)

**Quantization**

- `IQ4_NT` / `IQ3_NT` nibble and 3-bit trellis types (4.1 / 3.1 bpw), with exact columns, CPU AVX-512/AVX2, CUDA MMVQ/MMQ, MoE exact columns and faster CUDA Viterbi quantization [PR 2978](https://github.com/ikawrakow/ik_llama.cpp/pull/2978) [PR 3142](https://github.com/ikawrakow/ik_llama.cpp/pull/3142) [PR 3161](https://github.com/ikawrakow/ik_llama.cpp/pull/3161)
- NEON `MXFP4_R8` / `Q2_0_R8` GEMM kernels, and NEON quantization for `IQ1_KT`-`IQ4_KT` [PR 3049](https://github.com/ikawrakow/ik_llama.cpp/pull/3049) [PR 3068](https://github.com/ikawrakow/ik_llama.cpp/pull/3068)
- CUDA dequant/MMVQ/MMQ/MMQ-ID kernels for CPU-repacked (`-rtr`) `Q3_K_R4`, `MXFP4_R8`, `IQ3_S_R4`, `IQ2_S_R4` and `IQ3_XXS_R4` [PR 3023](https://github.com/ikawrakow/ik_llama.cpp/pull/3023) [PR 3027](https://github.com/ikawrakow/ik_llama.cpp/pull/3027) [PR 3057](https://github.com/ikawrakow/ik_llama.cpp/pull/3057)
- `Q4_0_4_4`, `Q4_0_4_8` and `Q4_0_8_8` removed [PR 2960](https://github.com/ikawrakow/ik_llama.cpp/pull/2960)
- FP8 E4M3 types `F8_E4M3_KS` / `F8_E4M3_B128`, with `--fp8-precision auto|w8a16|w8a8` [PR 2918](https://github.com/ikawrakow/ik_llama.cpp/pull/2918)
- Estimated imatrix: attention-tensor coupling improves PPL for dense models when combined with a computed imatrix [PR 2894](https://github.com/ikawrakow/ik_llama.cpp/pull/2894)
- NVFP4 on Blackwell: native W4A4 kernels via `--nvfp4-precision` [PR 2868](https://github.com/ikawrakow/ik_llama.cpp/pull/2868), and the `NVFP4_KS` row-scale type [PR 2858](https://github.com/ikawrakow/ik_llama.cpp/pull/2858)

**Performance**

- Inkling 2: about 2x faster on CUDA and 1.5x on CPU since the initial support, from the mix, relative-bias FA, fused SiTU and the convolution op [PR 2967](https://github.com/ikawrakow/ik_llama.cpp/pull/2967) [PR 2972](https://github.com/ikawrakow/ik_llama.cpp/pull/2972) [PR 2982](https://github.com/ikawrakow/ik_llama.cpp/pull/2982) [PR 3019](https://github.com/ikawrakow/ik_llama.cpp/pull/3019) [PR 3024](https://github.com/ikawrakow/ik_llama.cpp/pull/3024) [PR 3074](https://github.com/ikawrakow/ik_llama.cpp/pull/3074)
- DeepSeek-V4/V4.1: fused sqrt-softplus router and HC rms_norm + mixes on CUDA, enabled by default [PR 3088](https://github.com/ikawrakow/ik_llama.cpp/pull/3088) [PR 3089](https://github.com/ikawrakow/ik_llama.cpp/pull/3089) [PR 3135](https://github.com/ikawrakow/ik_llama.cpp/pull/3135)
- MoE cache: GPU/CPU overlap for share-split layers, direct expert-id lookup and the shared expert inside the overlap window [PR 3060](https://github.com/ikawrakow/ik_llama.cpp/pull/3060) [PR 3093](https://github.com/ikawrakow/ik_llama.cpp/pull/3093) [PR 3092](https://github.com/ikawrakow/ik_llama.cpp/pull/3092)
- CUDA: MoE prefill MMQ speedups [PR 3102](https://github.com/ikawrakow/ik_llama.cpp/pull/3102), BF16 cuBLAS writes F32 output directly [PR 3156](https://github.com/ikawrakow/ik_llama.cpp/pull/3156), shift-and-mask byte extraction in IQ1/IQ2/IQ3 kernels [PR 3155](https://github.com/ikawrakow/ik_llama.cpp/pull/3155)
- Qwen4/Dory: fused hyper-connection combine/rms_norm/mix [PR 3147](https://github.com/ikawrakow/ik_llama.cpp/pull/3147), one product for HC down/inject [PR 3109](https://github.com/ikawrakow/ik_llama.cpp/pull/3109), Dory KV cache improvements [PR 3148](https://github.com/ikawrakow/ik_llama.cpp/pull/3148)
- Indexer and load: faster grouped indexer `top_k` on CPU [PR 3128](https://github.com/ikawrakow/ik_llama.cpp/pull/3128), cached GLM5next pooled indexer keys [PR 3131](https://github.com/ikawrakow/ik_llama.cpp/pull/3131), parallel pinned-buffer prefault and split O_DIRECT reads [PR 3096](https://github.com/ikawrakow/ik_llama.cpp/pull/3096), CUB MaxPairs when available [PR 3115](https://github.com/ikawrakow/ik_llama.cpp/pull/3115)
- Sampling and speculative decode: penalties only on window tokens and direct greedy argmax speed up CPU sampling [PR 3001](https://github.com/ikawrakow/ik_llama.cpp/pull/3001); IQK FA split-K for 2-7 token decode [PR 3005](https://github.com/ikawrakow/ik_llama.cpp/pull/3005); parallel recurrent-state restore after rejected drafts [PR 3006](https://github.com/ikawrakow/ik_llama.cpp/pull/3006)
- CPU vision prefill is significantly faster at high resolutions with `-mtmd-fa on` [PR 3071](https://github.com/ikawrakow/ik_llama.cpp/pull/3071); the CUDA FA GQA=5 path improves Nemotron-H long context [PR 2949](https://github.com/ikawrakow/ik_llama.cpp/pull/2949)

**Features**

- `-mtmd-fa, --mtmd-flash-attn auto|on|off`: MTMD vision/audio flash attention is now opt-in and off by default [PR 3126](https://github.com/ikawrakow/ik_llama.cpp/pull/3126)
- Server: `return_tokens` returns the generated token ids in `tokens` [PR 3146](https://github.com/ikawrakow/ik_llama.cpp/pull/3146)
- DeepSeek-V4.1 unsloth GGUFs and `deepseek41v` mmproj, with Jinja `dict()` [PR 3055](https://github.com/ikawrakow/ik_llama.cpp/pull/3055)
- `reasoning_effort: "off"` also works inside `chat_template_kwargs` [PR 3098](https://github.com/ikawrakow/ik_llama.cpp/pull/3098)
- `LLAMA_LOAD_DIRECT=1` (`O_DIRECT` for large host tensors) and `LLAMA_LOAD_THREADS=N` [PR 3056](https://github.com/ikawrakow/ik_llama.cpp/pull/3056)
- `-feod, --force-expert-offload-device` puts the MoE ops on the default layer device [PR 2933](https://github.com/ikawrakow/ik_llama.cpp/pull/2933)
- `sweep-bench-tune.py` searches MoE-cache budgets and CPU shares for a sweep and reports the fastest confirmed setting [PR 3008](https://github.com/ikawrakow/ik_llama.cpp/pull/3008)
- ngram/suffix self-speculation with `--mmproj` [PR 3058](https://github.com/ikawrakow/ik_llama.cpp/pull/3058)
- DFlash/DSpark reuse the target-window ring buffer and project the draft KV cache during PP [PR 3046](https://github.com/ikawrakow/ik_llama.cpp/pull/3046) [PR 3061](https://github.com/ikawrakow/ik_llama.cpp/pull/3061)
- Gemma 4 unified vision/audio projectors (`gemma4uv`, `gemma4ua`), including audio input in `llama-mtmd-cli`/`llama-server` [PR 2896](https://github.com/ikawrakow/ik_llama.cpp/pull/2896)
- Estimated imatrix from the model weights: `--estimate-imatrix`, `--analytical-imatrix FILE` [PR 2862](https://github.com/ikawrakow/ik_llama.cpp/pull/2862)

**Fixes**

- DeepSeek-V4.1-Flash-1017 vision fix [PR 3111](https://github.com/ikawrakow/ik_llama.cpp/pull/3111), Granite tool-call role and generation prefix [PR 3157](https://github.com/ikawrakow/ik_llama.cpp/pull/3157)
- Qwen4 QSA block construction [PR 3141](https://github.com/ikawrakow/ik_llama.cpp/pull/3141), stale state on recurrent/hybrid models [PR 3145](https://github.com/ikawrakow/ik_llama.cpp/pull/3145), out-of-range `id_slot` wrapping [PR 3153](https://github.com/ikawrakow/ik_llama.cpp/pull/3153)
- FA: SWA KV trim dropping keys inside the window [PR 3138](https://github.com/ikawrakow/ik_llama.cpp/pull/3138), single-token sink normalization [PR 3129](https://github.com/ikawrakow/ik_llama.cpp/pull/3129)
- DFlash2 with a grammar decoding slowly [PR 3116](https://github.com/ikawrakow/ik_llama.cpp/pull/3116), MTP companion GGUFs comparing special tokens [PR 3137](https://github.com/ikawrakow/ik_llama.cpp/pull/3137)
- Windows build after the indexer `top_k` changes [PR 3132](https://github.com/ikawrakow/ik_llama.cpp/pull/3132), Arm F16 x F16 rows shorter than 32 [PR 3118](https://github.com/ikawrakow/ik_llama.cpp/pull/3118)
- Empty JSON schema treated as any object [PR 3066](https://github.com/ikawrakow/ik_llama.cpp/pull/3066)
- `IQ3_KS_R16` AVX2 kernel fix [PR 3065](https://github.com/ikawrakow/ik_llama.cpp/pull/3065), checkpoint restore and spill eviction fixes [PR 3067](https://github.com/ikawrakow/ik_llama.cpp/pull/3067), whitespace-only checkpoint divergence [PR 3038](https://github.com/ikawrakow/ik_llama.cpp/pull/3038)
- MoE-cache lookup with small batches [PR 3030](https://github.com/ikawrakow/ik_llama.cpp/pull/3030), Gemma4 non-causal vision with a compacted SWA cache [PR 3034](https://github.com/ikawrakow/ik_llama.cpp/pull/3034)
- Sampling: expiring logit bias parsed before the sampler is created, fixing a crash [PR 3020](https://github.com/ikawrakow/ik_llama.cpp/pull/3020); parameters read after `llama_sampling_prepare()`, fixing an abort when a temperature bias expires [PR 3021](https://github.com/ikawrakow/ik_llama.cpp/pull/3021); a sequence-state file not read to its end is refused [PR 2996](https://github.com/ikawrakow/ik_llama.cpp/pull/2996)
- Server slots that reject a prompt before starting are released instead of staying busy [PR 2970](https://github.com/ikawrakow/ik_llama.cpp/pull/2970); slot/LoRA task errors are delivered to the waiting worker [PR 2995](https://github.com/ikawrakow/ik_llama.cpp/pull/2995); `n_kv` with a hole in the last KV block cell [PR 2964](https://github.com/ikawrakow/ik_llama.cpp/pull/2964)
- `qwen35` MTP `result_norm` lifetime [PR 2965](https://github.com/ikawrakow/ik_llama.cpp/pull/2965), CUDA `MULTI_ADD+SCALE` fusion bound check [PR 2966](https://github.com/ikawrakow/ik_llama.cpp/pull/2966)

## Model Support

Newest first.

- Dory 1.0 (`dory`, looped nGPT architecture) [PR 2992](https://github.com/ikawrakow/ik_llama.cpp/pull/2992)
- LingLoop / LingLoop-2 (`bailingmoe3_loop`) [PR 3120](https://github.com/ikawrakow/ik_llama.cpp/pull/3120) [PR 3160](https://github.com/ikawrakow/ik_llama.cpp/pull/3160)
- MiniCPM5-MoE (`minicpm5_moe`) [PR 3114](https://github.com/ikawrakow/ik_llama.cpp/pull/3114)
- Qwen4 / Qwen4-MoE (`qwen4exp`, including Qwen4-35B-A3B) [PR 3083](https://github.com/ikawrakow/ik_llama.cpp/pull/3083)
- Inkling 2 Mini (`inkling2_loop`, looped MoE, vision) [PR 2967](https://github.com/ikawrakow/ik_llama.cpp/pull/2967) [PR 3028](https://github.com/ikawrakow/ik_llama.cpp/pull/3028)
- SenseNova-Loop (partial layer loop + mHC, `qwen35`) [PR 2936](https://github.com/ikawrakow/ik_llama.cpp/pull/2936)
- Nemotron-H / Nemotron 3.5 (`nemotron_h`, `nemotron_h_moe`) [PR 2850](https://github.com/ikawrakow/ik_llama.cpp/pull/2850)
- Step-5-Preview dense text [PR 2914](https://github.com/ikawrakow/ik_llama.cpp/pull/2914)
- Raon-1 nano (3.1B dense hybrid: RDA + NoPE MLA + MTP) [PR 2903](https://github.com/ikawrakow/ik_llama.cpp/pull/2903)
- HY MT2 / MT3 (Hunyuan V3 MoE, `hy_v3`) [PR 2900](https://github.com/ikawrakow/ik_llama.cpp/pull/2900)
- Ripple-65B Preview [PR 2852](https://github.com/ikawrakow/ik_llama.cpp/pull/2852)
- Xing4.0 [PR 2832](https://github.com/ikawrakow/ik_llama.cpp/pull/2832) [PR 2847](https://github.com/ikawrakow/ik_llama.cpp/pull/2847)
- GLM-OCR (text, MTP, vision) [PR 2814](https://github.com/ikawrakow/ik_llama.cpp/pull/2814)
- MiniMax-M3.1 conversion [PR 2793](https://github.com/ikawrakow/ik_llama.cpp/pull/2793)
- LFM3 (dense) [PR 2782](https://github.com/ikawrakow/ik_llama.cpp/pull/2782)
- Spark-X2.5 [PR 2770](https://github.com/ikawrakow/ik_llama.cpp/pull/2770)
- Raon-1 mini [PR 2759](https://github.com/ikawrakow/ik_llama.cpp/pull/2759)
- Flint [PR 2725](https://github.com/ikawrakow/ik_llama.cpp/pull/2725)
- Maple (20B-A1B ternary MoE) [PR 2694](https://github.com/ikawrakow/ik_llama.cpp/pull/2694)
- Ling-3.0 [PR 2295](https://github.com/ikawrakow/ik_llama.cpp/pull/2295), with vision [PR 2609](https://github.com/ikawrakow/ik_llama.cpp/pull/2609)
- Nanbeige 4.x (looped transformer, 4.2 / 4.3) [PR 2590](https://github.com/ikawrakow/ik_llama.cpp/pull/2590)
- Ternary Bonsai 2.x / Prism ternary (`PQ2_0`/`PTQ1_0`) [PR 2550](https://github.com/ikawrakow/ik_llama.cpp/pull/2550)
- DeepSeek-V4.1 [PR 2455](https://github.com/ikawrakow/ik_llama.cpp/pull/2455), with vision [PR 2545](https://github.com/ikawrakow/ik_llama.cpp/pull/2545)
- LFM2.5 [PR 2382](https://github.com/ikawrakow/ik_llama.cpp/pull/2382) and LFM2-MoE [PR 2530](https://github.com/ikawrakow/ik_llama.cpp/pull/2530)
- K2-Horizon [PR 2435](https://github.com/ikawrakow/ik_llama.cpp/pull/2435) and [PR 2466](https://github.com/ikawrakow/ik_llama.cpp/pull/2466)
- MiniCPM5 [PR 2447](https://github.com/ikawrakow/ik_llama.cpp/pull/2447)
- DeepSeek-V4-Flash-Vision-Exp [PR 2431](https://github.com/ikawrakow/ik_llama.cpp/pull/2431)
- GLM-5.3-Flash [PR 2376](https://github.com/ikawrakow/ik_llama.cpp/pull/2376)
- Qwen-3.8-Flash-Next [PR 2365](https://github.com/ikawrakow/ik_llama.cpp/pull/2365)
- DSpark [PR 2304](https://github.com/ikawrakow/ik_llama.cpp/pull/2304)
- Muse-Glimmer [PR 2293](https://github.com/ikawrakow/ik_llama.cpp/pull/2293)
- DeepSeek-V4 [PR 2165](https://github.com/ikawrakow/ik_llama.cpp/pull/2165)
- Laguna XS 2.1 (DFlash draft) [PR 2124](https://github.com/ikawrakow/ik_llama.cpp/pull/2124)
- OpenPangu [PR 2065](https://github.com/ikawrakow/ik_llama.cpp/pull/2065)
- Laguna M.1 [PR 2003](https://github.com/ikawrakow/ik_llama.cpp/pull/2003)
- MiniMax-M3 [PR 1963](https://github.com/ikawrakow/ik_llama.cpp/pull/1963), with vision [PR 2086](https://github.com/ikawrakow/ik_llama.cpp/pull/2086)
- Cohere2-MoE North Mini Code [PR 1945](https://github.com/ikawrakow/ik_llama.cpp/pull/1945)
- JetBrains Mellum2 [PR 1919](https://github.com/ikawrakow/ik_llama.cpp/pull/1919)
- Poolside Laguna XS.2 [PR 1911](https://github.com/ikawrakow/ik_llama.cpp/pull/1911)
- Mimo-2.5 [PR 1723](https://github.com/ikawrakow/ik_llama.cpp/pull/1723)
- Gemma4 [PR 1581](https://github.com/ikawrakow/ik_llama.cpp/pull/1581), including assistant
- Gemma4 unified vision/audio projectors (`gemma4uv`, `gemma4ua`, incl. audio input via `llama-mtmd-cli`/`llama-server`) [PR 2896](https://github.com/ikawrakow/ik_llama.cpp/pull/2896)
- Bonsai 1-bit [PR 1570](https://github.com/ikawrakow/ik_llama.cpp/pull/1570)
- Mistral 4 [PR 1450](https://github.com/ikawrakow/ik_llama.cpp/pull/1450)
- Qwen3.5-MoE [PR 1288](https://github.com/ikawrakow/ik_llama.cpp/pull/1288) and dense Qwen-3.5 [PR 1326](https://github.com/ikawrakow/ik_llama.cpp/pull/1326)
- GLM-5 [PR 1268](https://github.com/ikawrakow/ik_llama.cpp/pull/1268)
- Qwen3-Next [PR 1266](https://github.com/ikawrakow/ik_llama.cpp/pull/1266)
- Step-3.5-Flash [PR 1231](https://github.com/ikawrakow/ik_llama.cpp/pull/1231)
- Seed-OSS [PR 1218](https://github.com/ikawrakow/ik_llama.cpp/pull/1218)
- GLM-4.7-Flash [PR 1168](https://github.com/ikawrakow/ik_llama.cpp/pull/1168)
- Mimo-V2-Flash [PR 1096](https://github.com/ikawrakow/ik_llama.cpp/pull/1096)
- ministral3 [PR 1030](https://github.com/ikawrakow/ik_llama.cpp/pull/1030)
- GigaChat3 [PR 995](https://github.com/ikawrakow/ik_llama.cpp/pull/995)
- SmolLM3 [PR 934](https://github.com/ikawrakow/ik_llama.cpp/pull/934)
- Qwen3-VL [PR 883](https://github.com/ikawrakow/ik_llama.cpp/pull/883)
- Ling/Ring (Bailing-MoE2) [PR 833](https://github.com/ikawrakow/ik_llama.cpp/pull/833)
- grok-2 [PR 782](https://github.com/ikawrakow/ik_llama.cpp/pull/782)
- Ernie 4.5 MOE and 0.3B [PR 759](https://github.com/ikawrakow/ik_llama.cpp/pull/759)
- GLM-4.5 [PR 668](https://github.com/ikawrakow/ik_llama.cpp/pull/668) (4.5/4.6/4.7/AIR)
- Kimi-2 [PR 609](https://github.com/ikawrakow/ik_llama.cpp/pull/609)
- dots.llm1 [PR 573](https://github.com/ikawrakow/ik_llama.cpp/pull/573)
- Hunyuan [PR 565](https://github.com/ikawrakow/ik_llama.cpp/pull/565)
- LLaMA-3-Nemotron [PR 377](https://github.com/ikawrakow/ik_llama.cpp/pull/377)
- Qwen3 [PR 355](https://github.com/ikawrakow/ik_llama.cpp/pull/355)
- GLM-4 [PR 344](https://github.com/ikawrakow/ik_llama.cpp/pull/344)
- Command-A [PR 341](https://github.com/ikawrakow/ik_llama.cpp/pull/341) and Cohere2 [PR 341](https://github.com/ikawrakow/ik_llama.cpp/pull/341)
- bitnet-b1.58-2B-4T [PR 337](https://github.com/ikawrakow/ik_llama.cpp/pull/337)
- LLaMA-4 [PR 321](https://github.com/ikawrakow/ik_llama.cpp/pull/321)
- Gemma3 [PR 276](https://github.com/ikawrakow/ik_llama.cpp/pull/276)
- DeepSeek-V3 [PR 176](https://github.com/ikawrakow/ik_llama.cpp/pull/176)
- Granite / GraniteMoE [PR 102](https://github.com/ikawrakow/ik_llama.cpp/pull/102)

## Quantization

#### Quantization additions

##### Trellis quants (`IQ1_KT`, `IQ2_KT`, `IQ3_KT`, `IQ4_KT`)

Information and the original CUDA implementation in [PR 113](https://github.com/ikawrakow/ik_llama.cpp/pull/113). Additional implementations: Metal [PR 475](https://github.com/ikawrakow/ik_llama.cpp/pull/475), Neon [PR 471](https://github.com/ikawrakow/ik_llama.cpp/pull/471), CPU [PR 441](https://github.com/ikawrakow/ik_llama.cpp/pull/441). `IQ1_KT` was added more recently in [PR 616](https://github.com/ikawrakow/ik_llama.cpp/pull/616). These use an integer-based trellis that keeps CPU performance reasonable; see [PR 529](https://github.com/ikawrakow/ik_llama.cpp/pull/529) and the PRs quoted there. NEON quantization for `IQ1_KT`-`IQ4_KT` was added in [PR 3068](https://github.com/ikawrakow/ik_llama.cpp/pull/3068).

Gyro Trellis quants (`TQ2_T`, `TQK6`/`TQK7`, `TQP5`-`TQP7`) [PR 2812](https://github.com/ikawrakow/ik_llama.cpp/pull/2812)

##### IQK quants

Information can be found in [Discussion 8](https://github.com/ikawrakow/ik_llama.cpp/discussions/8).

Initial implementations (Zen4, AVX2, NEON): `IQ5_KS_R4` [PR 426](https://github.com/ikawrakow/ik_llama.cpp/pull/426), `IQ5_KS` [PR 422](https://github.com/ikawrakow/ik_llama.cpp/pull/422), `IQ4_KS_R4` [PR 150](https://github.com/ikawrakow/ik_llama.cpp/pull/150), `IQ5_K_R4` [PR 149](https://github.com/ikawrakow/ik_llama.cpp/pull/149), `IQ2_K_R4` [PR 146](https://github.com/ikawrakow/ik_llama.cpp/pull/146), `IQ3_K_R4` [PR 145](https://github.com/ikawrakow/ik_llama.cpp/pull/145), `IQ4_K_R4` [PR 138](https://github.com/ikawrakow/ik_llama.cpp/pull/138), `IQ4_KSS` [PR 89](https://github.com/ikawrakow/ik_llama.cpp/pull/89), `IQ2_KS` [PR 85](https://github.com/ikawrakow/ik_llama.cpp/pull/85), `IQ4_KS` [PR 83](https://github.com/ikawrakow/ik_llama.cpp/pull/83), `IQ6_K` [PR 14](https://github.com/ikawrakow/ik_llama.cpp/pull/14), `IQ2_K, IQ3_K and IQ5_K` [PR 7](https://github.com/ikawrakow/ik_llama.cpp/pull/7), `IQ4_K` [PR 6](https://github.com/ikawrakow/ik_llama.cpp/pull/6)

Cuda implementations:  `IQ4_KS_R4` and `IQ5_KS_R4` [PR 493](https://github.com/ikawrakow/ik_llama.cpp/pull/493), `IQ1_S_R4` [PR 492](https://github.com/ikawrakow/ik_llama.cpp/pull/492), `IQ1_M_R4` [PR 494](https://github.com/ikawrakow/ik_llama.cpp/pull/494). `IQ4_KS_R4` and `IQ5_KS_R4` [PR 462](https://github.com/ikawrakow/ik_llama.cpp/pull/462), `IQ2_K_R4`, `IQ3_K_R4`, `IQ4_K_R4`, `IQ5_K_R4` [PR 461](https://github.com/ikawrakow/ik_llama.cpp/pull/461), `IQ4_K, IQ5_K, IQ6_K` [PR 417](https://github.com/ikawrakow/ik_llama.cpp/pull/417), `IQ2_KS, IQ2_K, IQ3_K` [PR 418](https://github.com/ikawrakow/ik_llama.cpp/pull/418)

`IQ2_KL` is a more recent addition in [PR 602](https://github.com/ikawrakow/ik_llama.cpp/pull/602)

`IQ4_KS_R16` 16-row interleaved `IQ4_KS` [PR 2480](https://github.com/ikawrakow/ik_llama.cpp/pull/2480), [PR 2526](https://github.com/ikawrakow/ik_llama.cpp/pull/2526), [PR 2586](https://github.com/ikawrakow/ik_llama.cpp/pull/2586)

`IQ3_KS_R16` 16-row interleaved `IQ3_KS` [PR 2622](https://github.com/ikawrakow/ik_llama.cpp/pull/2622)

`IQ5_KS_R16` 16-row interleaved `IQ5_KS` [PR 2703](https://github.com/ikawrakow/ik_llama.cpp/pull/2703)

`Q8_K_R16` (`q8_k_r16`) 16-row interleaved 8-bit type suited for AVX-512, plus the internal `Q8_0_R16` conversion target [PR 2764](https://github.com/ikawrakow/ik_llama.cpp/pull/2764) [PR 2765](https://github.com/ikawrakow/ik_llama.cpp/pull/2765). `Q8_0_R16` is now also used for `Q4_0`, `Q5_0`, `Q6_0`, `IQ4_NL` and `MXFP4` on AVX-512, with cheaper setup, and `q8_k_r16` conversion is faster [PR 2807](https://github.com/ikawrakow/ik_llama.cpp/pull/2807) [PR 2813](https://github.com/ikawrakow/ik_llama.cpp/pull/2813)

##### Bitnet, Bonsai, Ternary

`IQ1_BN`, `IQ2_BN` [PR 44](https://github.com/ikawrakow/ik_llama.cpp/pull/44)

`Q1_0_G128_R8` [PR 2541](https://github.com/ikawrakow/ik_llama.cpp/pull/2541)

`Q2_0` [PR 2659](https://github.com/ikawrakow/ik_llama.cpp/pull/2659) and 8-row repacked `Q2_0_R8` [PR 2785](https://github.com/ikawrakow/ik_llama.cpp/pull/2785), with a NEON GEMM kernel [PR 3049](https://github.com/ikawrakow/ik_llama.cpp/pull/3049)

`PQ2_0` / `PTQ1_0` (Prism ternary) and 8-row interleaved `PQ2_0_R8` / `PTQ1_0_R8` [PR 2550](https://github.com/ikawrakow/ik_llama.cpp/pull/2550) [PR 2691](https://github.com/ikawrakow/ik_llama.cpp/pull/2691)

Cuda implementations: `Q2_0` and `PQ2_0` [PR 2691](https://github.com/ikawrakow/ik_llama.cpp/pull/2691) [PR 2747](https://github.com/ikawrakow/ik_llama.cpp/pull/2747) (recommended for GPU offload). `PTQ1_0` and the `_R8` variants are currently CPU-only (recommended for CPU with `-rtr`).

Upstream/mainline ternary GGUFs (`TQ1_0`, `TQ2_0`) are supported through the lossless conversion script `scripts/repack_ternary_to_prism.py` (added with Maple in [PR 2694](https://github.com/ikawrakow/ik_llama.cpp/pull/2694)): it repacks `TQ1_0` -> `PTQ1_0` and `TQ2_0` -> `PQ2_0` (QK 256 -> 128) without re-quantisation, so decoded values are bit-for-bit identical. Usage: `python3 scripts/repack_ternary_to_prism.py input.gguf output.gguf`.

##### Hadamard transforms for K-cache

CPU [PR 1033](https://github.com/ikawrakow/ik_llama.cpp/pull/1033) and CUDA [PR 1034](https://github.com/ikawrakow/ik_llama.cpp/pull/1034)

##### Hadamard transforms for V-cache

[PR 1527](https://github.com/ikawrakow/ik_llama.cpp/pull/1527)

##### MXFP4 as used in gpt-oss models

Implemented for Zen4, AVX2, ARM_NEON, Metal, CUDA [PR 682](https://github.com/ikawrakow/ik_llama.cpp/pull/682). The row-interleaved `MXFP4_R8` has a CUDA kernel [PR 3027](https://github.com/ikawrakow/ik_llama.cpp/pull/3027) and a NEON kernel [PR 3049](https://github.com/ikawrakow/ik_llama.cpp/pull/3049).

`NVFP4_KS` NVFP4 with a row scale: mainline's 36-byte blocks (E2M1 values, UE4M3 block scales) with the FP32 tensor scale kept as a row scale, as for `IQ4_KS` [PR 2858](https://github.com/ikawrakow/ik_llama.cpp/pull/2858). Mainline NVFP4 GGUFs (type 40, incl. NVIDIA's NVFP4 checkpoints) load directly: `.scale` values become row scales, `.input_scale` tensors are dropped (activations stay int8), and converted tensors are read into memory instead of mmapped. Converting with `llama-quantize --allow-requantize --pure --output-tensor-type bf16 --token-embedding-type bf16` gives a bit-identical, mmap-able `NVFP4_KS` file. CPU (AVX2, AVX-512, NEON) and CUDA (MMVQ, MMQ, MoE); on CUDA the MMQ tile loader converts pairs of 16-value blocks into 32-value int8 blocks, bringing prefill to ~98% of `Q4_0`/`IQ4_KS`.

##### Native FP8 (`F8_E4M3_KS`, `F8_E4M3_B128`)

FP8 E4M3 weights, loaded directly from FP8 GGUFs or produced by conversion/quantization [PR 2918](https://github.com/ikawrakow/ik_llama.cpp/pull/2918). `F8_E4M3_KS` keeps a row scale as for `IQ4_KS`; `F8_E4M3_B128` uses 128-value blocks. CPU has W8A8 (AVX-512 VNNI) and BF16 BFDOT paths, CUDA has mat-vec and MMA kernels including TMA FP8 on Blackwell. `--fp8-precision auto|w8a16|w8a8` chooses the activation precision: `auto` uses W8A8 when the file declares 8-bit activations or carries FP8 input scales, otherwise W8A16; `w8a16` is the exact-mode choice. The converter also reads ModelOpt NVFP4 checkpoints of Qwen3.5 and Qwen4Exp, keeping native FP8 tensors and the MTP head [PR 2919](https://github.com/ikawrakow/ik_llama.cpp/pull/2919).

##### Nibble / 3-bit trellis (`IQ3_NT`, `IQ4_NT`)

`IQ4_NT` (4.1 bpw) and `IQ3_NT` (3.1 bpw) are 4096-state trellis types: `IQ4_NT` indexes the next nibble from the four previous nibbles, `IQ3_NT` uses five previous 3-bit symbols. Values are decoded with four 8-entry tables (`vpshufb` on CPU, `__byte_perm` on CUDA), with a row scale and one scale byte per 128 weights. The four matrix columns with the highest imatrix values are stored exactly as BF16 outliers. CPU has AVX-512 and AVX2 kernels for 1-8 activation columns; there are no ARM NEON or Metal kernels yet. CPU Viterbi quantization is slow, so `--cuda-quantize` with an imatrix is recommended. CUDA quantization is about 45% faster for `IQ4_NT` and 22% for `IQ3_NT` than the initial CUDA quantizer [PR 2978](https://github.com/ikawrakow/ik_llama.cpp/pull/2978) [PR 3142](https://github.com/ikawrakow/ik_llama.cpp/pull/3142) [PR 3161](https://github.com/ikawrakow/ik_llama.cpp/pull/3161).

##### Retired quantization types

`Q4_0_4_4`, `Q4_0_4_8` and `Q4_0_8_8` were removed [PR 2960](https://github.com/ikawrakow/ik_llama.cpp/pull/2960).

#### Quantization improvements

* `IQ1_M` [PR 327](https://github.com/ikawrakow/ik_llama.cpp/pull/327), `IQ2_XS` [PR 312](https://github.com/ikawrakow/ik_llama.cpp/pull/312), `Q2_K, Q4_K, Q5_K, Q4_1, Q5_1` [PR 302](https://github.com/ikawrakow/ik_llama.cpp/pull/302), `Q4_0, Q5_0, Q6_0, Q3_K, Q6_K, IQ4_XS, IQ4_NL` [PR 295](https://github.com/ikawrakow/ik_llama.cpp/pull/295)
* Low perplexity `Q4_0` KV cache [PR 1547](https://github.com/ikawrakow/ik_llama.cpp/pull/1547) [PR 1556](https://github.com/ikawrakow/ik_llama.cpp/pull/1556)
* MTP: option to use re-quantized output tensor `--mtp-requantize-output-tensor new_type` [PR 1809](https://github.com/ikawrakow/ik_llama.cpp/pull/1809)
* Estimated imatrix: attention-tensor coupling improves PPL for dense models when combined with a computed imatrix [PR 2894](https://github.com/ikawrakow/ik_llama.cpp/pull/2894)

#### Quantization performance improvements 

* `IQ3_NT` / `IQ4_NT`: CPU AVX-512/AVX2 and CUDA MMVQ/MMQ kernels, exact columns, MoE expert-cache support, fused MoE up/gate mat-vec, and faster CUDA Viterbi quantization [PR 2978](https://github.com/ikawrakow/ik_llama.cpp/pull/2978) [PR 3142](https://github.com/ikawrakow/ik_llama.cpp/pull/3142) [PR 3161](https://github.com/ikawrakow/ik_llama.cpp/pull/3161)
* Native FP8: CPU W8A8 (AVX-512 VNNI) and BF16 BFDOT paths, CUDA mat-vec/MMA and Blackwell TMA FP8 kernels [PR 2918](https://github.com/ikawrakow/ik_llama.cpp/pull/2918)
* CUDA kernels for CPU-repacked (`-rtr`) `Q3_K_R4`, `MXFP4_R8`, `IQ3_S_R4`, `IQ2_S_R4` and `IQ3_XXS_R4` [PR 3023](https://github.com/ikawrakow/ik_llama.cpp/pull/3023) [PR 3027](https://github.com/ikawrakow/ik_llama.cpp/pull/3027) [PR 3057](https://github.com/ikawrakow/ik_llama.cpp/pull/3057)
* NEON `MXFP4_R8` and `Q2_0_R8` GEMM kernels, and NEON quantization for `IQ1_KT`-`IQ4_KT` [PR 3049](https://github.com/ikawrakow/ik_llama.cpp/pull/3049) [PR 3068](https://github.com/ikawrakow/ik_llama.cpp/pull/3068)
* CUDA Blackwell: MXFP4 via the native W4A4 FP4 kernels (`--nvfp4-precision w4a4`) [PR 2880](https://github.com/ikawrakow/ik_llama.cpp/pull/2880)
* CUDA Blackwell (`sm_120`/`sm_121`): native W4A4 NVFP4 MMQ and MMQ-ID; activations are quantized to NVFP4 and multiplied on the FP4 tensor cores, roughly doubling prefill over the int8 path (`--nvfp4-precision`) [PR 2868](https://github.com/ikawrakow/ik_llama.cpp/pull/2868)
* Much faster CPU prompt processing for all non-interleaved quants. Initial idea in [PR 515](https://github.com/ikawrakow/ik_llama.cpp/pull/515) and [PR 531](https://github.com/ikawrakow/ik_llama.cpp/pull/531), with many follow up PRs to apply to all quantization types for the 3 supported CPU platforms.
* All quantization types now have quantized matrix multiplication CUDA kernels, see [PR 557](https://github.com/ikawrakow/ik_llama.cpp/pull/557) and several others
* Faster CPU prompt processing for Trellis quants and MoE models. [PR 488](https://github.com/ikawrakow/ik_llama.cpp/pull/488)
* Trellis quants: faster CPU prompt processing [PR 482](https://github.com/ikawrakow/ik_llama.cpp/pull/482).
* Minor (~2%) `iq2_ks` TG performance improvement on CUDA [PR 468](https://github.com/ikawrakow/ik_llama.cpp/pull/468)
* Faster `IQ3_KT` and `IQ4_KT` [PR 453](https://github.com/ikawrakow/ik_llama.cpp/pull/453)
* Zen4: Faster PP for `IQ2_KS, IQ4_KS, IQ5_KS` [PR 428](https://github.com/ikawrakow/ik_llama.cpp/pull/428)
* Fast GEMM/GEMV for `IQ1_S` [PR 212](https://github.com/ikawrakow/ik_llama.cpp/pull/212)
* AVX-VNNI optimizations [PR 1446](https://github.com/ikawrakow/ik_llama.cpp/pull/1446) [PR 1455](https://github.com/ikawrakow/ik_llama.cpp/pull/1455) [PR 1467](https://github.com/ikawrakow/ik_llama.cpp/pull/1467) [PR 1474](https://github.com/ikawrakow/ik_llama.cpp/pull/1474) [PR 1482](https://github.com/ikawrakow/ik_llama.cpp/pull/1482)

## Features

* Server: `return_tokens` returns the generated token ids in `tokens`, including EOG and matched stop-string tokens [PR 3146](https://github.com/ikawrakow/ik_llama.cpp/pull/3146)
* DeepSeek-V4.1 unsloth GGUFs (`ple.*` Engram layout, shared per-layer table, fused `engram_gate`) and `deepseek41v` mmproj; Jinja `dict()` [PR 3055](https://github.com/ikawrakow/ik_llama.cpp/pull/3055)
* `reasoning_effort: "off"` inside `chat_template_kwargs` turns thinking off instead of raising a template conflict [PR 3098](https://github.com/ikawrakow/ik_llama.cpp/pull/3098)
* Qwen4 supports `-mtprot` [PR 3151](https://github.com/ikawrakow/ik_llama.cpp/pull/3151)
* FP8 E4M3 weights: `F8_E4M3_KS` and `F8_E4M3_B128`, with `--fp8-precision auto|w8a16|w8a8` [PR 2918](https://github.com/ikawrakow/ik_llama.cpp/pull/2918); the converter also handles ModelOpt NVFP4 Qwen3.5/Qwen4Exp checkpoints with native FP8 tensors and the MTP head [PR 2919](https://github.com/ikawrakow/ik_llama.cpp/pull/2919)
* `LLAMA_LOAD_DIRECT=1` reads large tensors that live in their own host buffer with `O_DIRECT` on Linux; `LLAMA_LOAD_THREADS=N` sets the number of load workers [PR 3056](https://github.com/ikawrakow/ik_llama.cpp/pull/3056)
* `-feod, --force-expert-offload-device` puts the MoE ops on the default layer device so the scheduler can run RAM-resident experts on the GPU [PR 2933](https://github.com/ikawrakow/ik_llama.cpp/pull/2933)
* `sweep-bench-tune.py` searches MoE-cache budgets and CPU shares for a sweep and reports the fastest confirmed setting [PR 3008](https://github.com/ikawrakow/ik_llama.cpp/pull/3008)
* ngram and suffix self-speculation work with `--mmproj`; media positions are left out of the text history [PR 3058](https://github.com/ikawrakow/ik_llama.cpp/pull/3058)
* `mtmd` vision Flash Attention is opt-in via `-mtmd-fa`/`--mtmd-flash-attn` (off by default), and IQK FA adds a maskless path with padded support for unaligned K/V lengths (avoiding the slow scalar fallback on CPU) [PR 3071](https://github.com/ikawrakow/ik_llama.cpp/pull/3071) [PR 3126](https://github.com/ikawrakow/ik_llama.cpp/pull/3126)
* DFlash/DSpark read target features directly from the ring buffer when contiguous, and project the draft KV cache during prompt processing instead of the first decode step [PR 3046](https://github.com/ikawrakow/ik_llama.cpp/pull/3046) [PR 3061](https://github.com/ikawrakow/ik_llama.cpp/pull/3061)
* The MoE cache shares entries between layers that use the same expert tensors (looped models) and resolves expert views by the weight they alias [PR 3015](https://github.com/ikawrakow/ik_llama.cpp/pull/3015) [PR 3063](https://github.com/ikawrakow/ik_llama.cpp/pull/3063) [PR 3075](https://github.com/ikawrakow/ik_llama.cpp/pull/3075)
* Grammar: large repetition upper bounds are treated as unbounded [PR 3069](https://github.com/ikawrakow/ik_llama.cpp/pull/3069), and unanchored JSON-schema patterns become search rules [PR 3035](https://github.com/ikawrakow/ik_llama.cpp/pull/3035)
* `ggml` contexts are allocated dynamically, so `GGML_MAX_CONTEXTS` no longer caps live contexts [PR 2931](https://github.com/ikawrakow/ik_llama.cpp/pull/2931)
* New multi-add / mul-unary / scale op, fused on CUDA with a scalar CPU fallback [PR 2957](https://github.com/ikawrakow/ik_llama.cpp/pull/2957)
* CLIP op for Inkling 2 [PR 2971](https://github.com/ikawrakow/ik_llama.cpp/pull/2971)
* Split mode `attn` was removed [PR 2929](https://github.com/ikawrakow/ik_llama.cpp/pull/2929)
* Gemma 4 unified vision/audio projectors (`gemma4uv`, `gemma4ua`), including audio input in `llama-mtmd-cli` and `llama-server` [PR 2896](https://github.com/ikawrakow/ik_llama.cpp/pull/2896)
* HIP: integrated AMD GPUs use managed memory automatically and report host `MemAvailable`; `GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `GGML_HIP_NO_UMA` and `GGML_HIP_NO_MEMINFO_CAP` override the defaults [PR 3082](https://github.com/ikawrakow/ik_llama.cpp/pull/3082)
* Estimated imatrix from the model weights: `--estimate-imatrix`, `--analytical-imatrix FILE` [PR 2862](https://github.com/ikawrakow/ik_llama.cpp/pull/2862)
* `llama-bench`: common options and `-ncmoe` loader [PR 2841](https://github.com/ikawrakow/ik_llama.cpp/pull/2841)
* `minimax-m3`: BF16 indexer projections [PR 2792](https://github.com/ikawrakow/ik_llama.cpp/pull/2792) and CPU MSA behind `--dsa` [PR 2790](https://github.com/ikawrakow/ik_llama.cpp/pull/2790)
* New split mode "graph" for multi GPU setups [PR 1022](https://github.com/ikawrakow/ik_llama.cpp/pull/1022)
* Fused delta-net for Qwen3-Next and Qwen3.5-MoE [PR 1315](https://github.com/ikawrakow/ik_llama.cpp/pull/1315) [PR 1333](https://github.com/ikawrakow/ik_llama.cpp/pull/1333) [PR 1362](https://github.com/ikawrakow/ik_llama.cpp/pull/1362) [PR 1373](https://github.com/ikawrakow/ik_llama.cpp/pull/1373)
* Hadamard transforms for K-cache and V-cache [PR 1033](https://github.com/ikawrakow/ik_llama.cpp/pull/1033) [PR 1034](https://github.com/ikawrakow/ik_llama.cpp/pull/1034) [PR 1527](https://github.com/ikawrakow/ik_llama.cpp/pull/1527)
* Auto-fit offloaded tensors to available VRAM (MoE and dense models) [PR 1501](https://github.com/ikawrakow/ik_llama.cpp/pull/1501) [PR 1504](https://github.com/ikawrakow/ik_llama.cpp/pull/1504), allows per GPU fit margin [PR 1872](https://github.com/ikawrakow/ik_llama.cpp/pull/1872)
* Checkpoints for recurrent models [PR 1310](https://github.com/ikawrakow/ik_llama.cpp/pull/1310) [PR 1398](https://github.com/ikawrakow/ik_llama.cpp/pull/1398)
* MTP decoding support for popular models like GLM-4.x MoE [1270](https://github.com/ikawrakow/ik_llama.cpp/pull/1270), GLM-5.3/glm5next [2548](https://github.com/ikawrakow/ik_llama.cpp/pull/2548), Qwen 3.5/3.6 [1698](https://github.com/ikawrakow/ik_llama.cpp/pull/1698) [1745](https://github.com/ikawrakow/ik_llama.cpp/pull/1745), Gemma 4 [1744](https://github.com/ikawrakow/ik_llama.cpp/pull/1744), GLM 5 [1890](https://github.com/ikawrakow/ik_llama.cpp/pull/1890), Step 3.7 [2250](https://github.com/ikawrakow/ik_llama.cpp/pull/2250), Qwen 3.8 [2369](https://github.com/ikawrakow/ik_llama.cpp/pull/2369) (incl. standalone MTP heads via `-md`)
* Self speculative decoding, ngram [PR 1261](https://github.com/ikawrakow/ik_llama.cpp/pull/1261), suffix [PR 1646](https://github.com/ikawrakow/ik_llama.cpp/pull/1646)
* DFlash initial support [PR 1970](https://github.com/ikawrakow/ik_llama.cpp/pull/1970)
* DFlash 2 support for models like GLM-5.3-Flash and Qwen3.8-Flash-Next [PR 2761](https://github.com/ikawrakow/ik_llama.cpp/pull/2761), Raon-1 mini, SenseNova-Loop [PR 3009](https://github.com/ikawrakow/ik_llama.cpp/pull/3009), Inkling 2 Mini [PR 2994](https://github.com/ikawrakow/ik_llama.cpp/pull/2994) and Qwen4 [PR 3103](https://github.com/ikawrakow/ik_llama.cpp/pull/3103)
* DSpark initial support [PR 2280](https://github.com/ikawrakow/ik_llama.cpp/pull/2280)
* Nemotron-H / Nemotron-H-MoE (Mamba-2 + NoPE attention + squared ReLU FFN/MoE) [PR 2850](https://github.com/ikawrakow/ik_llama.cpp/pull/2850),
  incl. Nemotron 3.5 Bolt 74B-A9B; one sequence per context for the Mamba-2 path. See [docs/README-nemotron.md](docs/README-nemotron.md)
* GLM-DSA architecture indexer cache
* GLM-5.2 vision hack [PR 2283](https://github.com/ikawrakow/ik_llama.cpp/pull/2283)
* String ban function for all completions [PR 1185](https://github.com/ikawrakow/ik_llama.cpp/pull/1185) [PR 1243](https://github.com/ikawrakow/ik_llama.cpp/pull/1243)
* Expiring Logit Bias [PR 1731](https://github.com/ikawrakow/ik_llama.cpp/pull/1731)
* OpenAI `/v1/responses` API endpoint [PR 1184](https://github.com/ikawrakow/ik_llama.cpp/pull/1184)
* OpenAI `/v1/systemone` endpoint for decision models (lev, OpenJev, nimble) [PR 2592](https://github.com/ikawrakow/ik_llama.cpp/pull/2592)
* Function call support [PR 628](https://github.com/ikawrakow/ik_llama.cpp/pull/628)
* jinja template support [PR 677](https://github.com/ikawrakow/ik_llama.cpp/pull/677)
* Webui: New Features for Conversations, Settings, and Chat Messages [PR 618](https://github.com/ikawrakow/ik_llama.cpp/pull/618), MCP [PR 1904](https://github.com/ikawrakow/ik_llama.cpp/pull/1904)
* On-demand tensor reload [PR 1989](https://github.com/ikawrakow/ik_llama.cpp/pull/1989)
* Dynamic MoE expert cache [PR 2644](https://github.com/ikawrakow/ik_llama.cpp/pull/2644), ClassLRU policy via `--moe-cache-policy` [PR 2861](https://github.com/ikawrakow/ik_llama.cpp/pull/2861), CPU share for cache misses with `--moe-cache-cpu-share` [PR 2883](https://github.com/ikawrakow/ik_llama.cpp/pull/2883)
* Multi-GPU CUDA quantization [PR 2674](https://github.com/ikawrakow/ik_llama.cpp/pull/2674), with on-GPU encoding for more quantization types [PR 2671](https://github.com/ikawrakow/ik_llama.cpp/pull/2671) [PR 2682](https://github.com/ikawrakow/ik_llama.cpp/pull/2682)
* `-cuda max-graphs=N` [PR 2715](https://github.com/ikawrakow/ik_llama.cpp/pull/2715)
* Unicode NFC normalization for BPE tokenizers that declare `tokenizer.ggml.normalizer.nfc` [PR 2735](https://github.com/ikawrakow/ik_llama.cpp/pull/2735)
* Per-device memory usage reported on `/memory` and `/metrics` [PR 2776](https://github.com/ikawrakow/ik_llama.cpp/pull/2776)
* Fused-multiply-add (FMA) op in `ggml` [PR 2794](https://github.com/ikawrakow/ik_llama.cpp/pull/2794)
* Load GGUFs with merged weight pairs (upstream `Qwen3.8-Flash-Next` converter output, also `mimo2` QKV unmerge): the halves are row views of the merged tensor, `llama-quantize` finds imatrix data under the first half, `-rtr` leaves view tensors unrepacked, and a hot-swap that changes a merged weight type is refused [PR 2816](https://github.com/ikawrakow/ik_llama.cpp/pull/2816)
* Dynamic control vector management endpoints [PR 1223](https://github.com/ikawrakow/ik_llama.cpp/pull/1223)
* Legacy quants conversion schemes in `convert_hf_to_gguf.py` [PR 449](https://github.com/ikawrakow/ik_llama.cpp/pull/449), `Q6_0` in [PR 483](https://github.com/ikawrakow/ik_llama.cpp/pull/483)
* Adaptive-P Sampler [PR 1100](https://github.com/ikawrakow/ik_llama.cpp/pull/1100) implemented as designed by its author; supported on Webui
* Multi-modal Vision support in `llama-mtmd-cli` [PR 798](https://github.com/ikawrakow/ik_llama.cpp/pull/798) and in `llama-server` [PR 901](https://github.com/ikawrakow/ik_llama.cpp/pull/901)
* mikupad as an alternative WebUI [PR 558](https://github.com/ikawrakow/ik_llama.cpp/pull/558)
* June 8 2025: Webui updated (legacy still available when `--path ./examples/server/public_legacy` is passed) [PR 481](https://github.com/ikawrakow/ik_llama.cpp/pull/481)
* June 8 2025: RPC improvements [PR 480](https://github.com/ikawrakow/ik_llama.cpp/pull/480)
* June 7 2025: Add an endpoint that lists all the saved prompt caches to server [PR 502](https://github.com/ikawrakow/ik_llama.cpp/pull/502)
* June 6 2025: Make prompt cache saving and restoring MLA aware [PR 497](https://github.com/ikawrakow/ik_llama.cpp/pull/497)
* June 3 2025: Added samplers, XTC [PR 486](https://github.com/ikawrakow/ik_llama.cpp/pull/486), top-n σ [PR 489](https://github.com/ikawrakow/ik_llama.cpp/pull/489).
* May 22 2025: Refactor `iqk_mul_mat.cpp` which speeds up compilation time significantly. [PR 435](https://github.com/ikawrakow/ik_llama.cpp/pull/435)
* May 17 2025: Option to enable or disable the CPU FA kernels [PR 429](https://github.com/ikawrakow/ik_llama.cpp/pull/429).
* May 12 2025: User can now control if/which operations with tensors held in RAM are offloaded to the GPU. See [PR 405](https://github.com/ikawrakow/ik_llama.cpp/pull/405) 
* May 12 2025: Compatibility issues with mainline `llama.cpp` GGUFs for DeepSeek models with MLA enabled were resolved in [PR 394](https://github.com/ikawrakow/ik_llama.cpp/pull/394). The lower prompt processing performance resulting from using `llama.cpp`-style MLA GGUFs was recovered in [PR 409](https://github.com/ikawrakow/ik_llama.cpp/pull/409).
* April 21 2025: ik_llama.cpp builds and runs successfully on Android (using termux), see [PR 336](https://github.com/ikawrakow/ik_llama.cpp/pull/336)
* March 1 2025: Smart Expert Reduction for faster DeepSeek inference [PR 239](https://github.com/ikawrakow/ik_llama.cpp/pull/239) 
* Feb 25 2025: Tensor overrides for better control where model weights are stored (GPU or CPU) [PR 232](https://github.com/ikawrakow/ik_llama.cpp/pull/232)
* Feb 23 2025: `sweep-bench` - better performance benchmarking [PR 225](https://github.com/ikawrakow/ik_llama.cpp/pull/225)
* Feb 19 2025: `Q8_KV` - new type for 8-bit KV-cache quantization [PR 208](https://github.com/ikawrakow/ik_llama.cpp/pull/208)
* March 7 2025: Custom quantization mixes using regular expressions [PR 244](https://github.com/ikawrakow/ik_llama.cpp/pull/244)

## Performance improvements

* December 13 2026: Qwen4 sequence-local QSA blocks for parallel decoding (prototype) [PR 3099](https://github.com/ikawrakow/ik_llama.cpp/pull/3099), shift-and-mask byte extraction in IQ1/IQ2/IQ3 CUDA kernels [PR 3155](https://github.com/ikawrakow/ik_llama.cpp/pull/3155), BF16 cuBLAS writes F32 output directly [PR 3156](https://github.com/ikawrakow/ik_llama.cpp/pull/3156)
* December 12 2026: Merged up/gate experts are interleaved only once per model [PR 3154](https://github.com/ikawrakow/ik_llama.cpp/pull/3154), CUDA fuses the Qwen4 hyper-connection combine, rms_norm and mix for prompt batches [PR 3147](https://github.com/ikawrakow/ik_llama.cpp/pull/3147), MTP keeps the sampler state after a rejected draft, samples the pending token only when needed, and bounds KV cell scans by `used_max` [PR 3149](https://github.com/ikawrakow/ik_llama.cpp/pull/3149), faster grouped indexer `top_k` on CPU [PR 3128](https://github.com/ikawrakow/ik_llama.cpp/pull/3128)
* December 11 2026: GLM5next caches pooled indexer keys instead of re-pooling the cache [PR 3131](https://github.com/ikawrakow/ik_llama.cpp/pull/3131), IQK FA adds BF16 K/V on Arm and applies the KQ mask after softcap [PR 3130](https://github.com/ikawrakow/ik_llama.cpp/pull/3130)
* December 10 2026: Faster cold load with parallel pinned-buffer prefault and split O_DIRECT reads [PR 3096](https://github.com/ikawrakow/ik_llama.cpp/pull/3096), DeepSeek-V4/V4.1 sqrt-softplus router and HC rms_norm + mixes fusions on CUDA [PR 3088](https://github.com/ikawrakow/ik_llama.cpp/pull/3088) [PR 3089](https://github.com/ikawrakow/ik_llama.cpp/pull/3089), enabled by default [PR 3135](https://github.com/ikawrakow/ik_llama.cpp/pull/3135); MoE cache overlaps GPU/CPU experts, uses direct expert-id lookups and runs the shared expert in the overlap window [PR 3060](https://github.com/ikawrakow/ik_llama.cpp/pull/3060) [PR 3093](https://github.com/ikawrakow/ik_llama.cpp/pull/3093) [PR 3092](https://github.com/ikawrakow/ik_llama.cpp/pull/3092) [PR 3091](https://github.com/ikawrakow/ik_llama.cpp/pull/3091)
* December 9 2026: CUDA indexer top-k skips the sorted buffer when not needed and folds ReLU into the weighted score [PR 3125](https://github.com/ikawrakow/ik_llama.cpp/pull/3125), `k_topk_select` enabled on HIP for more than 1024 columns [PR 3124](https://github.com/ikawrakow/ik_llama.cpp/pull/3124)
* December 7 2026: Qwen4 hyper-connection down and inject projections share one product at one token [PR 3109](https://github.com/ikawrakow/ik_llama.cpp/pull/3109), CUB MaxPairs for indexer top-k when available [PR 3115](https://github.com/ikawrakow/ik_llama.cpp/pull/3115)
* December 6 2026: CUDA one warp per row for short MMVQ rows [PR 3108](https://github.com/ikawrakow/ik_llama.cpp/pull/3108)
* December 5 2026: CUDA MoE prefill MMQ speedups, tiled routed MMQ by expert columns and parallel stream-K fixups [PR 3102](https://github.com/ikawrakow/ik_llama.cpp/pull/3102)
* December 4 2026: Better `ncmoe` strategy for looped models [PR 3077](https://github.com/ikawrakow/ik_llama.cpp/pull/3077), DeepSeek-V4 KV cell scans stop at `used_max` [PR 3084](https://github.com/ikawrakow/ik_llama.cpp/pull/3084), CUDA q8_1 block sums from the quantized values [PR 3101](https://github.com/ikawrakow/ik_llama.cpp/pull/3101), faster dup on CUDA [PR 3100](https://github.com/ikawrakow/ik_llama.cpp/pull/3100)
* December 3 2026: Inkling 2 convolution op (token generation only for now) [PR 3074](https://github.com/ikawrakow/ik_llama.cpp/pull/3074), masked fused MoE matmuls skip preparation [PR 3072](https://github.com/ikawrakow/ik_llama.cpp/pull/3072), CUDA FA expands q8_0/q4_0 KV in place for speculative verify [PR 3079](https://github.com/ikawrakow/ik_llama.cpp/pull/3079), expert views created only when needed [PR 3076](https://github.com/ikawrakow/ik_llama.cpp/pull/3076)
* December 2 2026: Short IQK MMVQ rows on CUDA use one warp per row [PR 3052](https://github.com/ikawrakow/ik_llama.cpp/pull/3052); masked MoE matmuls return zeros early when no expert id is active [PR 3043](https://github.com/ikawrakow/ik_llama.cpp/pull/3043); CPU vision prefill is significantly faster at high resolutions with `-mtmd-fa on` [PR 3071](https://github.com/ikawrakow/ik_llama.cpp/pull/3071)
* December 1 2026: The CPU half of a `--moe-cache-cpu-share` split uses the fused up/gate kernel [PR 3059](https://github.com/ikawrakow/ik_llama.cpp/pull/3059); CUDA concat avoids the two-`cudaMemcpy` path for transposed and contiguous F32 inputs [PR 3048](https://github.com/ikawrakow/ik_llama.cpp/pull/3048)
* November 30 2026: CUDA FA expands `q8_0`/`q4_0` KV tiles in place for 2-8 row MMA batches [PR 3051](https://github.com/ikawrakow/ik_llama.cpp/pull/3051), Inkling 2 mix op [PR 3024](https://github.com/ikawrakow/ik_llama.cpp/pull/3024)
* November 27 2026: Repetition/frequency/presence penalties only touch window tokens, and the greedy path takes the argmax directly when nothing else needs the candidate array [PR 3001](https://github.com/ikawrakow/ik_llama.cpp/pull/3001); faster AVX2 top-1 [PR 3022](https://github.com/ikawrakow/ik_llama.cpp/pull/3022)
* November 26 2026: Rejected speculative drafts restore recurrent state with one parallel host copy [PR 3006](https://github.com/ikawrakow/ik_llama.cpp/pull/3006), IQK FA split-K for 2-7 token decode batches [PR 3005](https://github.com/ikawrakow/ik_llama.cpp/pull/3005), delta-net PP split over heads and 32-row blocks [PR 2999](https://github.com/ikawrakow/ik_llama.cpp/pull/2999), fused `ssm_conv_m2` + add + scale [PR 3012](https://github.com/ikawrakow/ik_llama.cpp/pull/3012)
* November 24 2026: In-place scaling of quantized rows for per-expert folding [PR 2979](https://github.com/ikawrakow/ik_llama.cpp/pull/2979), one softmax row per pass [PR 2984](https://github.com/ikawrakow/ik_llama.cpp/pull/2984)
* November 22 2026: Inkling 2 gets SiTU folded into the CUDA up/gate op, mix and SSM convolution optimizations, relative-bias FA (also for an F16 cache) [PR 2972](https://github.com/ikawrakow/ik_llama.cpp/pull/2972) [PR 2974](https://github.com/ikawrakow/ik_llama.cpp/pull/2974) [PR 2982](https://github.com/ikawrakow/ik_llama.cpp/pull/2982) [PR 3019](https://github.com/ikawrakow/ik_llama.cpp/pull/3019) [PR 2987](https://github.com/ikawrakow/ik_llama.cpp/pull/2987) [PR 2993](https://github.com/ikawrakow/ik_llama.cpp/pull/2993); CPU FA handles GQA=3 [PR 2975](https://github.com/ikawrakow/ik_llama.cpp/pull/2975)
* November 19 2026: CUDA new-MMA FA path for GQA=5, the long-context Nemotron-H case [PR 2949](https://github.com/ikawrakow/ik_llama.cpp/pull/2949), `-feod` for scheduler offloads [PR 2933](https://github.com/ikawrakow/ik_llama.cpp/pull/2933), periodic refresh of GPU experts at MoE cache CPU share 1.0 [PR 2938](https://github.com/ikawrakow/ik_llama.cpp/pull/2938)
* November 17 2026: Faster KQ-mask and QSA-bias fill for prompt processing [PR 2924](https://github.com/ikawrakow/ik_llama.cpp/pull/2924)
* November 16 2026: Warmup is now an explicit flag instead of being inferred from a one-token batch, so empty prompts and `-w 0` benchmarks no longer keep the warmup graph (up to ~5x `tg` on CPU, ~2.6x with `-sm graph` on 2 GPUs) [PR 2926](https://github.com/ikawrakow/ik_llama.cpp/pull/2926)
* November 16 2026: Reuse cached MoE experts during prompt processing with `--moe-cache-mib` [PR 2915](https://github.com/ikawrakow/ik_llama.cpp/pull/2915)
* November 14 2026: `qwen4exp` PP with partial GPU offload: tiled delta-net prompt kernel, single-upload F16 QSA bias, 64b-aligned CUDA pinned buffers [PR 2913](https://github.com/ikawrakow/ik_llama.cpp/pull/2913)
* November 13 2026: `dsv4`: fast device-side cache clear on sequence reset with a single stream [PR 2911](https://github.com/ikawrakow/ik_llama.cpp/pull/2911)
* November 12 2026: MoE combine stays on the CPU with `-ot 'ffn_.*_exps=CPU'`, cutting CPU->GPU copies ~9x [PR 2901](https://github.com/ikawrakow/ik_llama.cpp/pull/2901)
* November 11 2026: Faster one-column BF16/F16 and NVFP4_KS mat-vec on CUDA [PR 2892](https://github.com/ikawrakow/ik_llama.cpp/pull/2892); `SSM_CONV` and Q/K RMS norms run on the GPU when the layers are in RAM [PR 2889](https://github.com/ikawrakow/ik_llama.cpp/pull/2889)
* November 10 2026: `DeepSeek-V4.1`: separate graph builder is now the default, giving much improved PP with `--swa-compress` [PR 2878](https://github.com/ikawrakow/ik_llama.cpp/pull/2878)
* November 6 2026: Xing4: support a transposed combine matrix in `ggml_hc_pre` [PR 2848](https://github.com/ikawrakow/ik_llama.cpp/pull/2848)
* November 4 2026: `deepseek41` selected-row reuse [PR 2840](https://github.com/ikawrakow/ik_llama.cpp/pull/2840) and fused block/position selection in the candidate pool [PR 2819](https://github.com/ikawrakow/ik_llama.cpp/pull/2819); one block per row tile and expert in CUDA MoE MMQ [PR 2831](https://github.com/ikawrakow/ik_llama.cpp/pull/2831); small `ggml` threading improvements [PR 2829](https://github.com/ikawrakow/ik_llama.cpp/pull/2829)
* November 3 2026: CUDA graphs are enabled again with Hadamard rotations [PR 2824](https://github.com/ikawrakow/ik_llama.cpp/pull/2824)
* November 2 2026: Fused scale->sigmoid->scale->FMA [PR 2823](https://github.com/ikawrakow/ik_llama.cpp/pull/2823), merged up/gate experts with Hadamard [PR 2822](https://github.com/ikawrakow/ik_llama.cpp/pull/2822), AVX-512 build options [PR 2818](https://github.com/ikawrakow/ik_llama.cpp/pull/2818)
* November 1 2026: `raon` MLA decode micro-optimizations [PR 2804](https://github.com/ikawrakow/ik_llama.cpp/pull/2804); fused scale + sigmoid + scale [PR 2805](https://github.com/ikawrakow/ik_llama.cpp/pull/2805); `qwen4exp` block scoring in the fused CUDA indexer [PR 2809](https://github.com/ikawrakow/ik_llama.cpp/pull/2809)
* October 30 2026: CUDA static per-stream cuBLAS workspace [PR 2803](https://github.com/ikawrakow/ik_llama.cpp/pull/2803), shared expanded MLA prefill path for Raon [PR 2799](https://github.com/ikawrakow/ik_llama.cpp/pull/2799), dropped dense top-k mask in `qwen4exp` [PR 2801](https://github.com/ikawrakow/ik_llama.cpp/pull/2801), CPU activation quantization tuning [PR 2796](https://github.com/ikawrakow/ik_llama.cpp/pull/2796)
* October 29 2026: Reuse the DeepSeek-V4.1 decode graph [PR 2791](https://github.com/ikawrakow/ik_llama.cpp/pull/2791), dropped dense masks in DeepSeek-V4/V4.1 [PR 2787](https://github.com/ikawrakow/ik_llama.cpp/pull/2787) [PR 2779](https://github.com/ikawrakow/ik_llama.cpp/pull/2779), skipped indexer tensors in `MiniMax-M3` [PR 2788](https://github.com/ikawrakow/ik_llama.cpp/pull/2788), CPU `pool_1d` now uses all threads for MiniMax-M3 sparse attention [PR 2789](https://github.com/ikawrakow/ik_llama.cpp/pull/2789)
* October 28 2026: CUDA fused indexer score kernel [PR 2784](https://github.com/ikawrakow/ik_llama.cpp/pull/2784), DMMV where available [PR 2781](https://github.com/ikawrakow/ik_llama.cpp/pull/2781), fused sigmoid+mul in delta-net [PR 2783](https://github.com/ikawrakow/ik_llama.cpp/pull/2783), fused SiTU IQK path for Raon [PR 2763](https://github.com/ikawrakow/ik_llama.cpp/pull/2763), Qwen3.8-Flash-Next CPU prefill: multithreaded MoE activation quantization, one fewer quantization pass in `qwen4exp`, smaller sin/cos cache [PR 2777](https://github.com/ikawrakow/ik_llama.cpp/pull/2777)
* October 27 2026: CUDA radix-select indexer top-k [PR 2767](https://github.com/ikawrakow/ik_llama.cpp/pull/2767), fused grouped RMS norm in `qwen4exp` [PR 2768](https://github.com/ikawrakow/ik_llama.cpp/pull/2768)
* October 26 2026: Faster `Qwen3.8-Next` long-context CPU prefill [PR 2751](https://github.com/ikawrakow/ik_llama.cpp/pull/2751), Qwen3.8-Flash-Next CPU prefill optimizations [PR 2757](https://github.com/ikawrakow/ik_llama.cpp/pull/2757), SWA-bounded decoder replay for `DeepSeek-V4.1` [PR 2743](https://github.com/ikawrakow/ik_llama.cpp/pull/2743)
* October 25 2026: Faster `rms_norm` for `Qwen3.8-Flash-Next` [PR 2752](https://github.com/ikawrakow/ik_llama.cpp/pull/2752)
* October 23 2026: Sparse FA for `qwen4exp` QSA prefill [PR 2738](https://github.com/ikawrakow/ik_llama.cpp/pull/2738)
* October 22 2026: 🚀 Improved `pp`/`tg` performance for KT quants with AVX-512 [PR 2724](https://github.com/ikawrakow/ik_llama.cpp/pull/2724)
* October 22 2026: Sparse FA for `glm5next` DSA attention [PR 2723](https://github.com/ikawrakow/ik_llama.cpp/pull/2723)
* October 21 2026: Sparse FA for `DeepSeek-V4` compressed layers [PR 2714](https://github.com/ikawrakow/ik_llama.cpp/pull/2714)
* October 20 2026: AVX-512 kernels for `IQ1_S`/`IQ1_M` token generation [PR 2705](https://github.com/ikawrakow/ik_llama.cpp/pull/2705)
* October 12 2026: Better `IQ3_XXS_R4` TG performance on AVX-512+VNNI CPUs [PR 2633](https://github.com/ikawrakow/ik_llama.cpp/pull/2633)
* September 24 2026: Grouped `fused_rms_norm` [PR 2514](https://github.com/ikawrakow/ik_llama.cpp/pull/2514)
* September 17 2026: Faster `Q4_0_R8` and `MXFP4_R8` on AVX-512 VNNI CPUs [PR 2465](https://github.com/ikawrakow/ik_llama.cpp/pull/2465), faster `Q4_0_R8` GEMM on vanilla AVX2 CPUs [PR 2472](https://github.com/ikawrakow/ik_llama.cpp/pull/2472)
* August 28 2026: Faster `Qwen3.8-Flash-Next` TG on CUDA [PR 2373](https://github.com/ikawrakow/ik_llama.cpp/pull/2373)
* August 8 2026: Indexer top-k optimization [PR 2274](https://github.com/ikawrakow/ik_llama.cpp/pull/2274)
* July 30 2026: Faster long-context TG for `DeepSeek-V4` [PR 2201](https://github.com/ikawrakow/ik_llama.cpp/pull/2201)
* July 25 2026: `DeepSeek-V4` optimizations [PR 2169](https://github.com/ikawrakow/ik_llama.cpp/pull/2169)
* July 12 2026: Much better long-context PP for `GLM-DSA` on CUDA [PR 2109](https://github.com/ikawrakow/ik_llama.cpp/pull/2109)
* July 6 2026: Much better long-context PP for `GLM-DSA` on the CPU [PR 2074](https://github.com/ikawrakow/ik_llama.cpp/pull/2074)
* April 13 2026: Fused `rms_norm` + add [PR 1627](https://github.com/ikawrakow/ik_llama.cpp/pull/1627)
* February 18 2026: Better CPU performance for `Qwen3-Next` [PR 1283](https://github.com/ikawrakow/ik_llama.cpp/pull/1283)
* January 28 2026: Much faster long-context TG for `GLM-4.5/4.6/4.7/AIR` [PR 1193](https://github.com/ikawrakow/ik_llama.cpp/pull/1193) and `MiniMax-M2` [PR 1194](https://github.com/ikawrakow/ik_llama.cpp/pull/1194)
* January 25 2026: Much faster rng sampling [PR 1187](https://github.com/ikawrakow/ik_llama.cpp/pull/1187)
* December 24 2025: Fused norm [PR 1086](https://github.com/ikawrakow/ik_llama.cpp/pull/1086)
* December 16 2025: Much better TG speed with split mode "graph" [PR 1067](https://github.com/ikawrakow/ik_llama.cpp/pull/1067)
* November 5 2025: Much better CPU TG performance at long context for `GLM-4.5` [PR 899](https://github.com/ikawrakow/ik_llama.cpp/pull/899)
* October 13 2025: Attention mask tweaks for better long-context performance [PR 825](https://github.com/ikawrakow/ik_llama.cpp/pull/825)
* June 12 2025: Better GPU offload strategy for MoE models when using hybrid GPU/CPU inference, see [PR 520](https://github.com/ikawrakow/ik_llama.cpp/pull/520)
* May 13 2025: Better CPU FA performance for DeepSeek-Lite. [PR 410](https://github.com/ikawrakow/ik_llama.cpp/pull/410)
* May 11 2025: Slightly faster flash attention for DeepSeek models on CUDA, along with extending compatibility to Turing or newer GPUs. [PR 408](https://github.com/ikawrakow/ik_llama.cpp/pull/408)
* May 4 2025: Significant token generation performance improvement on CUDA with Flash Attention for GQA models. For details and benchmarks. [PR 370](https://github.com/ikawrakow/ik_llama.cpp/pull/370) 
* April 17 2025: Better CPU Flash Attention token generation performance. [PR 332](https://github.com/ikawrakow/ik_llama.cpp/pull/332)
* April 3 2025: Much faster MoE implementation on Metal. [PR 307](https://github.com/ikawrakow/ik_llama.cpp/pull/307) 
* March 25 2025: Better MoE performance on CUDA [PR 283](https://github.com/ikawrakow/ik_llama.cpp/pull/283)
* March 23 2025: Better batched processing speed for DeepSeek models [PR 282](https://github.com/ikawrakow/ik_llama.cpp/pull/282)
* March 18 2025: Reduce compute buffer size [PR 237](https://github.com/ikawrakow/ik_llama.cpp/pull/237)
* March 10 2025: Better TG performance for MoE models on CUDA [PR 248](https://github.com/ikawrakow/ik_llama.cpp/pull/248)
* Feb 23 2025: Fused FFN ops for faster MoE inference [PR 229](https://github.com/ikawrakow/ik_llama.cpp/pull/229)

## Flash-MLA

* October 20 2026: Reserve the MLA flash-attention work buffer for every consumer branch [PR 2710](https://github.com/ikawrakow/ik_llama.cpp/pull/2710)
* September 21 2026: Allocate the derived MLA weights with the backend's padded size [PR 2493](https://github.com/ikawrakow/ik_llama.cpp/pull/2493)
* July 6 2026: 🚀 MLA flash-attention decode on Pascal GPUs (`vec_f32` K=576/V=512), including `Q8_0` KV cache [PR 2079](https://github.com/ikawrakow/ik_llama.cpp/pull/2079)
* June 25 2026: Fix MLA flash-attention vector decode for asymmetric K/V head sizes on CUDA [PR 2031](https://github.com/ikawrakow/ik_llama.cpp/pull/2031)
* May 21 2026: Fused `dequant_hadamard` op for MLA tensor-parallel (`-khad`) [PR 1852](https://github.com/ikawrakow/ik_llama.cpp/pull/1852)
* May 20 2026: MLA tensor-parallel prompt-processing optimization [PR 1841](https://github.com/ikawrakow/ik_llama.cpp/pull/1841)
* April 16 2026: Allow all supported quantization types for FlashMLA on the CPU [PR 1641](https://github.com/ikawrakow/ik_llama.cpp/pull/1641)
* November 10 2025: DeepSeek FA optimizations [PR 929](https://github.com/ikawrakow/ik_llama.cpp/pull/929)
* May 7 2025: 🚀 FlashMLA-3 for DeepSeek models on CUDA. [PR 386](https://github.com/ikawrakow/ik_llama.cpp/pull/386). Caveat: Ampere or newer Nvidia GPU required
* March 21 2025: 🚀 FlashMLA-3: fastest CPU-only inference for DeepSeek models [PR 273](https://github.com/ikawrakow/ik_llama.cpp/pull/273)
* March 17 2025: 🚀 FlashMLA-2 performance improvements [PR 253](https://github.com/ikawrakow/ik_llama.cpp/pull/253)
* March 12 2025: Allow `Q8_0` KV cache with FlashMLA-2 on CUDA [PR 265](https://github.com/ikawrakow/ik_llama.cpp/pull/265)
* March 9 2025: 🚀 FlashMLA on CUDA [PR 247](https://github.com/ikawrakow/ik_llama.cpp/pull/247)
* March 8 2025: 🚀 Faster FlashMLA CPU implementation [PR 243](https://github.com/ikawrakow/ik_llama.cpp/pull/243)
* March 3 2025: 🚀 Introducing FlashMLA - MLA with Flash Attention [PR 240](https://github.com/ikawrakow/ik_llama.cpp/pull/240)
* Feb 27 2025: MLA without transposed cache [PR 235](https://github.com/ikawrakow/ik_llama.cpp/pull/235)
* Feb 13 2025: Allow `Q8_0` quantized cache with MLA [PR 206](https://github.com/ikawrakow/ik_llama.cpp/pull/206)
* Feb 11 2025: 🚀 Flash Attention support for DeepSeek models [PR 200](https://github.com/ikawrakow/ik_llama.cpp/pull/200)
* Feb 9 2025: 🚀 MLA for DeepSeek models [PR 188](https://github.com/ikawrakow/ik_llama.cpp/pull/188)

## Fixes

* December 14 2026: Granite tool-call role and generation prefix [PR 3157](https://github.com/ikawrakow/ik_llama.cpp/pull/3157), `size_t` compile error [PR 3162](https://github.com/ikawrakow/ik_llama.cpp/pull/3162)
* December 13 2026: Out-of-range `id_slot` is wrapped as in `llama.cpp` [PR 3153](https://github.com/ikawrakow/ik_llama.cpp/pull/3153)
* December 12 2026: No stale state on recurrent and hybrid models in `llama-cli`/`llama-server` [PR 3145](https://github.com/ikawrakow/ik_llama.cpp/pull/3145), Qwen4 QSA block construction [PR 3141](https://github.com/ikawrakow/ik_llama.cpp/pull/3141)
* December 10 2026: DFlash2 selector tables are no longer repacked by `-rtr` [PR 3139](https://github.com/ikawrakow/ik_llama.cpp/pull/3139), FA SWA KV trim dropping keys inside the window [PR 3138](https://github.com/ikawrakow/ik_llama.cpp/pull/3138), MTP companion GGUFs comparing special tokens [PR 3137](https://github.com/ikawrakow/ik_llama.cpp/pull/3137), Windows build after indexer `top_k` changes [PR 3132](https://github.com/ikawrakow/ik_llama.cpp/pull/3132), Arm F16 x F16 rows shorter than 32 [PR 3118](https://github.com/ikawrakow/ik_llama.cpp/pull/3118), single-token sink normalization [PR 3129](https://github.com/ikawrakow/ik_llama.cpp/pull/3129)
* December 9 2026: Arm Q4_1 K cache quantizes Q to `block_q8_1` [PR 3121](https://github.com/ikawrakow/ik_llama.cpp/pull/3121), DFlash2 decoding with a grammar was slow [PR 3116](https://github.com/ikawrakow/ik_llama.cpp/pull/3116)
* December 7 2026: DeepSeek-V4.1-Flash-1017 vision fix [PR 3111](https://github.com/ikawrakow/ik_llama.cpp/pull/3111)
* December 6 2026: CUDA dup uses the F32 copy path only when src and dst have the same shape [PR 3112](https://github.com/ikawrakow/ik_llama.cpp/pull/3112); Qwen4 `ple_conv1d` is no longer repacked by `-rtr` [PR 3107](https://github.com/ikawrakow/ik_llama.cpp/pull/3107)
* December 3 2026: An empty JSON schema is treated as any object [PR 3066](https://github.com/ikawrakow/ik_llama.cpp/pull/3066), CPU `dup` support for I32 tensors [PR 3073](https://github.com/ikawrakow/ik_llama.cpp/pull/3073)
* December 2 2026: `IQ3_KS_R16` AVX2 kernel fix [PR 3065](https://github.com/ikawrakow/ik_llama.cpp/pull/3065), checkpoint restore and spill eviction fixes [PR 3067](https://github.com/ikawrakow/ik_llama.cpp/pull/3067), ICC build errors/warnings [PR 3040](https://github.com/ikawrakow/ik_llama.cpp/pull/3040)
* December 1 2026: A whitespace-only prompt difference no longer invalidates recurrent checkpoints [PR 3038](https://github.com/ikawrakow/ik_llama.cpp/pull/3038)
* November 30 2026: MoE-cache lookup for small batches [PR 3030](https://github.com/ikawrakow/ik_llama.cpp/pull/3030), Gemma4 non-causal vision with compacted SWA cache [PR 3034](https://github.com/ikawrakow/ik_llama.cpp/pull/3034), GCC 16 aarch64 warnings [PR 3032](https://github.com/ikawrakow/ik_llama.cpp/pull/3032)
* November 27 2026: An expiring logit bias is parsed before the sampler is created, fixing a crash on the first sampled token [PR 3020](https://github.com/ikawrakow/ik_llama.cpp/pull/3020); sampling parameters are read after `llama_sampling_prepare()`, fixing an abort when a temperature bias expires [PR 3021](https://github.com/ikawrakow/ik_llama.cpp/pull/3021); BailingMoE3 de-interleaves q/k rope pairs before M-RoPE on VL models [PR 3011](https://github.com/ikawrakow/ik_llama.cpp/pull/3011)
* November 26 2026: A sequence-state file that is not read to its end is refused [PR 2996](https://github.com/ikawrakow/ik_llama.cpp/pull/2996), slot/LoRA task errors reach their waiter [PR 2995](https://github.com/ikawrakow/ik_llama.cpp/pull/2995), DeepSeek-V4 state sizes index-key rows by the largest tensor [PR 2997](https://github.com/ikawrakow/ik_llama.cpp/pull/2997)
* November 25 2026: `n_kv` no longer ends a block too low when the last cell of a KV block is a hole [PR 2964](https://github.com/ikawrakow/ik_llama.cpp/pull/2964), in-place ops stay on their backing tensor backend [PR 2594](https://github.com/ikawrakow/ik_llama.cpp/pull/2594), SSM_CONV layout detection fixed for Mamba-2/Inkling 2 vs Qwen3-Next [PR 3003](https://github.com/ikawrakow/ik_llama.cpp/pull/3003)
* November 24 2026: The multi-threaded CPU clamp no longer skips rows [PR 2980](https://github.com/ikawrakow/ik_llama.cpp/pull/2980)
* November 23 2026: A tied output head uses `tok_embd` directly when input and output share a buffer type [PR 2976](https://github.com/ikawrakow/ik_llama.cpp/pull/2976)
* November 22 2026: Server slots that reject a prompt before starting are released again instead of staying busy until the KV cache fills [PR 2970](https://github.com/ikawrakow/ik_llama.cpp/pull/2970); HIP pointer mappings in `hip.h` [PR 2969](https://github.com/ikawrakow/ik_llama.cpp/pull/2969)
* November 21 2026: `qwen35` keeps `result_norm` alive for MTP draft heads [PR 2965](https://github.com/ikawrakow/ik_llama.cpp/pull/2965); CUDA `MULTI_ADD+SCALE` fusion bound check fix [PR 2966](https://github.com/ikawrakow/ik_llama.cpp/pull/2966)
* November 20 2026: Fix `dup_same_cont` byte count for quantized types, K-shift with `-khad`, and quantized V overrides without flash attention [PR 2958](https://github.com/ikawrakow/ik_llama.cpp/pull/2958); the MoE cache no longer duplicates merged layers [PR 2950](https://github.com/ikawrakow/ik_llama.cpp/pull/2950); CUDA split-graph input copy synchronization fix [PR 2955](https://github.com/ikawrakow/ik_llama.cpp/pull/2955)
* November 19 2026: The full-window QSA graph is no longer reused for one-token decode [PR 2943](https://github.com/ikawrakow/ik_llama.cpp/pull/2943), recurrent state rows are copied with their own width in `build_s_copy` [PR 2941](https://github.com/ikawrakow/ik_llama.cpp/pull/2941), per-step speculative restore only writes the KV cell position for a recurrent cache [PR 2942](https://github.com/ikawrakow/ik_llama.cpp/pull/2942)
* November 18 2026: Fused up/gate fallback on CUDA no longer reads the unary op as a precision request and falls back to F32 dequant + SGEMM [PR 2937](https://github.com/ikawrakow/ik_llama.cpp/pull/2937), graph split inputs are copied without the scheduler [PR 2921](https://github.com/ikawrakow/ik_llama.cpp/pull/2921) [PR 2948](https://github.com/ikawrakow/ik_llama.cpp/pull/2948)
* November 17 2026: Split mode `attn` removed [PR 2929](https://github.com/ikawrakow/ik_llama.cpp/pull/2929); jinja `unique` filter for arrays restores tool calling for GLM-5.3-Flash [PR 2934](https://github.com/ikawrakow/ik_llama.cpp/pull/2934)
* November 16 2026: CUDA: fix the wmma flash-attention store for `Dk != Dv` (head size 192/128 on Volta/Turing with `-mla 0 -fa 1`) [PR 2927](https://github.com/ikawrakow/ik_llama.cpp/pull/2927)
* November 16 2026: Server: correct context-checkpoint positions and skip the KV scan until a checkpoint is due [PR 2870](https://github.com/ikawrakow/ik_llama.cpp/pull/2870)
* November 16 2026: Server: allocate ban-rewind checkpoints only for requests with effective banned strings/regexes, correct restore position after a failed save [PR 2922](https://github.com/ikawrakow/ik_llama.cpp/pull/2922)
* November 16 2026: Server: accept `input_image` parts in `function_call_output` on `/v1/responses` [PR 2917](https://github.com/ikawrakow/ik_llama.cpp/pull/2917)
* November 11 2026: `llama-quantize` keeps the input scales of `NVFP4_KS` weights [PR 2891](https://github.com/ikawrakow/ik_llama.cpp/pull/2891); fix quantized K-cache `vec_dot` in the generic CPU flash attention (ALiBi models, `-ctk q6_0` gave PPL 937) and multi-head indexer selection with `-ictk q8_KV`/`q8_0` [PR 2887](https://github.com/ikawrakow/ik_llama.cpp/pull/2887)
* November 10 2026: Fix delta-net perplexity when delta-net layers run on the CPU with a visible CUDA device; fix Arm CPU results for `IQ1_BN`, `Q8_0`, `Q5_1` and one-column `MUL_MAT` (also `Q4_0`, `Q4_1`, `Q5_0`, `Q6_0`, `IQ4_NL`, `MXFP4`); CUDA MMVQ no longer reads one row past the last weight row; Metal no longer aborts on models with `NVFP4_KS` tensors [PR 2881](https://github.com/ikawrakow/ik_llama.cpp/pull/2881)
* November 8 2026: Do not disable flash attention when LoRA adaptors are used [PR 2867](https://github.com/ikawrakow/ik_llama.cpp/pull/2867)
* November 5 2026: Server: keep EOG tokens out of generated text with `--special` [PR 2828](https://github.com/ikawrakow/ik_llama.cpp/pull/2828), avoid duplicate tokens when restoring checkpoints [PR 2827](https://github.com/ikawrakow/ik_llama.cpp/pull/2827)
* November 4 2026: `IQ4_KSS` pruning during quantization [PR 2834](https://github.com/ikawrakow/ik_llama.cpp/pull/2834)
* November 2 2026: Banned strings with speculative decoding for recurrent models [PR 2772](https://github.com/ikawrakow/ik_llama.cpp/pull/2772); fix `TQ` quants looping in CUDA GEMV [PR 2821](https://github.com/ikawrakow/ik_llama.cpp/pull/2821)
* November 1 2026: Do not truncate chat content on ambiguous tool-call prefixes [PR 2811](https://github.com/ikawrakow/ik_llama.cpp/pull/2811)
* October 30 2026: Server: hold back a possible stop string in chat streams [PR 2802](https://github.com/ikawrakow/ik_llama.cpp/pull/2802)
* October 29 2026: `-sm graph` abort with Cohere partial drop and uneven splits [PR 2775](https://github.com/ikawrakow/ik_llama.cpp/pull/2775); Server media parts use a random per-process marker, so quoted `<__media__>` text can no longer hijack image chunks or break prompt-cache extension [PR 2800](https://github.com/ikawrakow/ik_llama.cpp/pull/2800)
* October 28 2026: `-sm graph`/`-sm attn`: refuse tensor overrides of router tensors (`ffn_gate_inp`, its bias, `exp_probs_b`, Gemma4 `ffn_gate_inp.scale`) while routed experts stay split; such overrides crashed or silently dropped the router bias. Moving the router with its experts is still allowed. [PR 2778](https://github.com/ikawrakow/ik_llama.cpp/pull/2778)
* October 28 2026: CUDA: fix overlapping logits in top-k MoE fusion [PR 2780](https://github.com/ikawrakow/ik_llama.cpp/pull/2780)
* October 25 2026: Fix `-sm attn` assert for Flint and Qwen3-MoE [PR 2744](https://github.com/ikawrakow/ik_llama.cpp/pull/2744)
* October 22 2026: Fix `IQ5_KS_R16` AVX-512+VNNI GEMM [PR 2731](https://github.com/ikawrakow/ik_llama.cpp/pull/2731)
* October 20 2026: CUDA: two correctness fixes for `IQ1_S_R4` / `IQ1_M_R4` [PR 2708](https://github.com/ikawrakow/ik_llama.cpp/pull/2708)
* October 18 2026: CUDA: fix double-counted KV block in the new MMA FA [PR 2698](https://github.com/ikawrakow/ik_llama.cpp/pull/2698)
* October 14 2026: Fix `--prefetch-experts` being a no-op for CPU-only graphs [PR 2667](https://github.com/ikawrakow/ik_llama.cpp/pull/2667)
* October 13 2026: Fix AVX2 GEMM for `IQ4_XS`, `IQ4_KSS`, `IQ5_KS` [PR 2664](https://github.com/ikawrakow/ik_llama.cpp/pull/2664)
* October 2 2026: Fix V-cache store for 3-D V without flash attention [PR 2581](https://github.com/ikawrakow/ik_llama.cpp/pull/2581)
* March 27 2026: Fix CUDA Hadamard transform bug [PR 1526](https://github.com/ikawrakow/ik_llama.cpp/pull/1526)
* March 26 2026: Fix CPU flash attention with bf16 KV cache [PR 1521](https://github.com/ikawrakow/ik_llama.cpp/pull/1521)
* December 5 2025: CUDA: fix FA on Pascal GPUs [PR 1036](https://github.com/ikawrakow/ik_llama.cpp/pull/1036)
* November 24 2025: Fix `Q6_0` dequantization [PR 1005](https://github.com/ikawrakow/ik_llama.cpp/pull/1005)
* November 6 2025: Fix `iqk_mul_mat` when the number of rows is not a multiple of the repack rows [PR 911](https://github.com/ikawrakow/ik_llama.cpp/pull/911)
* October 13 2025: Fix incomplete UTF-8 characters in streaming completions [PR 810](https://github.com/ikawrakow/ik_llama.cpp/pull/810)
* May 23 2025: Fix bug in MMVQ kernel [PR 446](https://github.com/ikawrakow/ik_llama.cpp/pull/446)
* May 16 2025: Fix AVX2 implementation of `IQ4_K, IQ4_KS, IQ5_K, IQ6_K` [PR 427](https://github.com/ikawrakow/ik_llama.cpp/pull/427)
* May 15 2025: Fix standard attention on the CPU [PR 421](https://github.com/ikawrakow/ik_llama.cpp/pull/421)
* May 13 2025: Fix SER. CPU: [PR 415](https://github.com/ikawrakow/ik_llama.cpp/pull/415) CUDA: [PR 416](https://github.com/ikawrakow/ik_llama.cpp/pull/416)
* May 13 2025: Fix imatrix calculation for MLA models [PR 411](https://github.com/ikawrakow/ik_llama.cpp/pull/411)
* May 12 2025: Fix new CUDA FA on Turing [PR 413](https://github.com/ikawrakow/ik_llama.cpp/pull/413)

## Resources

There is no single reference for all new `ik_llama.cpp` features. Pull requests usually contain the details, so browsing them is often the best way to learn about a feature and how to use it. In addition:
* [The Wiki page](https://github.com/ikawrakow/ik_llama.cpp/wiki) has performance comparisons to mainline `llama.cpp`
* [This guide](https://github.com/ikawrakow/ik_llama.cpp/discussions/258) is a good place to start if you came here because of DeepSeek models
* [This discussion](https://github.com/ikawrakow/ik_llama.cpp/discussions/266) is about running DeepSeek-V3/R1 on a 16 x 3090 setup
* [This discussion](https://github.com/ikawrakow/ik_llama.cpp/discussions/8) describes the new quantization types available in `ik_llama.cpp`

## Testing

### Function Calls Tests

To run the function calls test suite:

```bash
cd build
cmake --build . --target test-function-calls
./bin/test-function-calls
```

The test suite covers parser functionality, streaming, error handling, content cleaning, and server integration. All tests should pass to ensure production readiness.

### Unit Tests

The model and kernel tests added with recent architectures can be run directly with `ctest`:

```bash
cd build
ctest -R 'test-(mamba2|sensenova-loop|dory-loop|quant-scale|moe-cache-shares)' --output-on-failure
```

`test-mamba2` compares chunked Mamba-2 conv/scan prefill with token-by-token decoding, `test-sensenova-loop` and `test-dory-loop` check the partial layer-loop plans (`phys_layer`/`stored_layer`), `test-quant-scale` runs `ggml_scale_row_inplace()` over the quant types used for per-expert folding, and `test-moe-cache-shares` covers cache sharing between layers with the same expert tensors.

With CUDA built, the `test-cuda-router-fusion` and `test-hc-epilogue` build targets compare the DeepSeek-V4 router fusion and the HC rms_norm + mixes epilogue against their reference paths.

## Contributing

Contributions in form of pull requests, issue submissions (bug reports, feature requests), or general discussions, are welcome.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Documentation

- [Server](examples/server/README.md)
- [GBNF grammars](grammars/README.md)
- [How to build](docs/build.md)
- [Speculative decoding](docs/speculative.md)
- [Nemotron-H and Mamba-2](docs/README-nemotron.md)
- [Running on Docker](docker/README.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [Pascal and Volta GPUs](docs/pascal-volta.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)

## Seminal papers and background on the models

Start with the technical report or model card of the model you run. The papers below cover the architecture and techniques implemented here: MoE, MLA, linear/hybrid and sparse attention, MTP, KV-cache compression, quantization, and speculative decoding.

**Foundational background:**
- LLaMA:
    - [Introducing LLaMA: A foundational, 65-billion-parameter large language model](https://ai.facebook.com/blog/large-language-model-llama-meta-ai/)
    - [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- GPT-3
    - [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- GPT-3.5 / InstructGPT / ChatGPT:
    - [Aligning language models to follow instructions](https://openai.com/research/instruction-following)
    - [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)](https://arxiv.org/abs/2104.09864)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-3](https://arxiv.org/abs/2407.08608)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752), [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)](https://arxiv.org/abs/2405.21060)

**Model reports (families with runtime support):**
- [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)
- [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) and [GLM-5.3-Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash)
- [GLM-OCR Technical Report](https://arxiv.org/abs/2603.10910)
- [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320) (Qwen3.8-Flash-Next)
- [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770), including Gemma 4 12B
- [Muse Glimmer 30B: An On-Device Agentic Model](https://arxiv.org/abs/2610.24628)

**Architecture and attention:**
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) (MLA)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (MLA and MTP)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) (DSA)
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) (GDN)
- [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) (MSA)

**Quantization:**
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/abs/2402.04396)
- [QTIP: Quantization with Trellises and Incoherence Processing](https://arxiv.org/abs/2406.11235)
- [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (BitNet b1.58)](https://arxiv.org/abs/2402.17764) and [BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285)

**Inference acceleration:**
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)

## Completions
Command-line completion is available for some environments.

#### Bash Completion
```bash
$ build/bin/llama-cli --completion-bash > ~/.llama-completion.bash
$ source ~/.llama-completion.bash
```
Optionally this can be added to your `.bashrc` or `.bash_profile` to load it
automatically. For example:
```console
$ echo "source ~/.llama-completion.bash" >> ~/.bashrc
```

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
