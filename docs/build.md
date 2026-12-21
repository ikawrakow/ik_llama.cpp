# Build ik_llama.cpp locally

## Qwen4 CPU image on k3s

The published `ghcr.io/ikawrakow/ik-llama-cpp:cpu-server` image supports
Linux amd64 and is built with `GGML_NATIVE=OFF` for portability. However,
build 5325 (revision `64958a55`) cannot load the GGUF below: it reports
`unknown pre-tokenizer type: 'qwen4'`. Architecture recognition alone is
not enough to establish model compatibility.

`docker/qwen4-cpu.k8s.yaml` deploys Qwen4-35B-A3B Q4_K_M on `mckube01`.
It uses a locally built CPU image from upstream revision
`cbccaf356e139553a06ad11f0ff22e77378ab524`, which includes the required
tokenizer support. `.devops/llama-server-zen2.Dockerfile` targets the
Threadripper PRO 3955WX's Zen 2 instruction set explicitly: AVX2, not
AVX-512. To reproduce the image from the repository root:

```powershell
git fetch origin main
$source = Join-Path $env:TEMP "ik-llama-qwen4-cbccaf356e13"
New-Item -ItemType Directory -Path $source -Force
git archive --format=tar --output="$source\source.tar" cbccaf356e139553a06ad11f0ff22e77378ab524
tar -xf "$source\source.tar" -C $source
Remove-Item -LiteralPath "$source\source.tar"
docker build --platform linux/amd64 --build-arg SOURCE_REVISION=cbccaf356e139553a06ad11f0ff22e77378ab524 -f .devops\llama-server-zen2.Dockerfile -t ik-llama-server:qwen4-cbccaf356e13 $source
docker save -o ik-llama-server-qwen4.tar ik-llama-server:qwen4-cbccaf356e13
```

Transfer the archive to `mckube01` and run
`sudo k3s ctr images import ik-llama-server-qwen4.tar` there before applying
the manifest. `imagePullPolicy: Never` requires the image on this specific
node. This is a manual bootstrap, not a GitOps-managed image release.
For GitOps, publish through the approved CI/private-registry flow and replace
both container image references with the published digest and an appropriate
pull policy. Retain the existing model PVC when adopting the resources.

The manifest pins the model revision, verifies the downloaded GGUF's
SHA-256 checksum, and retains it on a 50 GiB local-path PVC.
The GGUF download is approximately 33.6 GiB; allow additional space for
container images and other workloads.

The target VM needs at least 64 GiB RAM for this configuration, with enough
unreserved capacity for a 40 GiB memory request and four CPU cores. The
server has a 48 GiB memory limit, four threads, one inference slot, and an
8192-token context. Its CPU allocation is based on the VM's eight vCPUs,
not the physical host's 16 cores. Benchmark before increasing concurrency
or context length.

With an approved Kubernetes context selected, apply the manifest from the
repository root:

```powershell
kubectl apply -f docker\qwen4-cpu.k8s.yaml
kubectl -n llm logs deployment/qwen4-cpu -c download-model -f
kubectl -n llm rollout status deployment/qwen4-cpu --timeout=20m
```

The model download can take longer than the rollout timeout. A completed
model is reused on subsequent starts after checksum verification.
Local-path storage is tied to the selected node; do not delete the PVC
unless removing the downloaded model is intended.

The private service is `http://qwen4-cpu.llm.svc.cluster.local:8080`,
with OpenAI-compatible endpoints under `/v1`. For workstation access:

```powershell
kubectl -n llm port-forward service/qwen4-cpu 8080:8080
```

This deployment serves text chat; no vision projector is downloaded.
There is no public ingress or API authentication. Do not expose it outside
the trusted cluster without adding appropriate access controls.

### CUDA and CPU hybrid test

The same Dockerfile can build a CUDA-enabled server while retaining the
Zen 2 CPU kernels. From the repository root, with `$source` populated as
above:

```powershell
docker build --platform linux/amd64 --build-arg BUILD_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04 --build-arg RUNTIME_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu24.04 --build-arg ENABLE_CUDA=ON --build-arg SOURCE_REVISION=cbccaf356e139553a06ad11f0ff22e77378ab524 -f .devops\llama-server-zen2.Dockerfile -t ik-llama-server:qwen4-cuda12-cbccaf356e13 $source
docker save -o ik-llama-server-qwen4-cuda.tar ik-llama-server:qwen4-cuda12-cbccaf356e13
```

The default CUDA architectures are SM 75 and SM 86, matching the Quadro
RTX 4000 and GeForce RTX 3060 Ti on the target VM. Each GPU has 8 GiB
VRAM, so this is a hybrid configuration, not a fully GPU-resident model.
CUDA builds use the upstream `docker/nvfatbin.lds` linker script and LLD
to keep large CUDA fatbins from causing x86-64 relocation overflows.
BuildKit retains the CMake build directory between builds.
After importing the image on the node, record the current CPU deployment
revision and apply the strategic-merge test patch:

```powershell
kubectl -n llm rollout history deployment/qwen4-cpu
kubectl -n llm patch deployment qwen4-cpu --type=strategic --patch-file docker\qwen4-cuda-test.patch.yaml
kubectl -n llm rollout status deployment/qwen4-cpu --timeout=20m
```

The test requests both GPUs through the NVIDIA runtime, keeps MoE expert
weights on the CPU using a tensor override, and distributes offloaded
layers across the GPUs. The large Qwen4 n-gram embedding remains in the
loader's CPU input context. CPU threads, model, context size, and service
address stay unchanged. Applying the patch restarts the single server;
do not run a second copy alongside it with the existing RAM allocation.

To restore the CPU pod template, undo to the recorded CPU revision with
`kubectl -n llm rollout undo deployment/qwen4-cpu --to-revision=<CPU_REVISION>`.
This also removes the GPU reservation and NVIDIA runtime selection.
Keep this manual test separate from the eventual CI/private-registry and
GitOps migration.

`ik_llama.cpp` requires has a very minimal set of dependencies: `cmake`, a functional C++-17 compiler, and, if building with Nvidia GPU support, the CUDA toolkit. All these are available from the system package manager on Linux. If you are building on Windows and are worried about messing up your main OS, you may consider building in a virtual machine (VM). In that case, make sure you can copy files between the host OS and the VM.  

**To get the Code:**

```bash
git clone https://github.com/ikawrakow/ik_llama.cpp
cd ik_llama.cpp
```

In order to build `ik_llama.cpp` you have four different options.

- Using `make`:
  - On Linux or MacOS:

      ```bash
      make
      ```

  - On Windows (x86/x64 only, arm64 requires cmake):

    1. Download the latest fortran version of [w64devkit](https://github.com/skeeto/w64devkit/releases).
    2. Extract `w64devkit` on your pc.
    3. Run `w64devkit.exe`.
    4. Use the `cd` command to reach the `llama.cpp` folder.
    5. From here you can run:
        ```bash
        make
        ```

  - Notes:
    - For `Q4_0_4_4` quantization type build, add the `GGML_NO_LLAMAFILE=1` flag. For example, use `make GGML_NO_LLAMAFILE=1`.
    - For faster compilation, add the `-j` argument to run multiple jobs in parallel. For example, `make -j 8` will run 8 jobs in parallel.
    - For faster repeated compilation, install [ccache](https://ccache.dev/).
    - For debug builds, run `make LLAMA_DEBUG=1`

- Using `CMake`:

  ```bash
  cmake -B build
  cmake --build build --config Release
  ```

  **Notes**:

    - For `Q4_0_4_4` quantization type build, add the `-DGGML_LLAMAFILE=OFF` cmake option. For example, use `cmake -B build -DGGML_LLAMAFILE=OFF`.
    - For faster compilation, add the `-j` argument to run multiple jobs in parallel. For example, `cmake --build build --config Release -j 8` will run 8 jobs in parallel.
    - For faster repeated compilation, install [ccache](https://ccache.dev/).
    - `-DGGML_MAX_CONTEXTS=N` no longer limits the number of live GGML contexts. On Windows, values above 512 still raise the model loader's stdio limit for models with more than 512 shards; the limit is capped at 8192.
    - For debug builds, there are two cases:

      1. Single-config generators (e.g. default = `Unix Makefiles`; note that they just ignore the `--config` flag):

      ```bash
      cmake -B build -DCMAKE_BUILD_TYPE=Debug
      cmake --build build
      ```

      2. Multi-config generators (`-G` param set to Visual Studio, XCode...):

      ```bash
      cmake -B build -G "Xcode"
      cmake --build build --config Debug
      ```
    - Building for Windows (x86, x64 and arm64) with MSVC or clang as compilers:
 <ol type="1">
 <li> Download official CUDA 12.6 Toolkit from Nvidia website and Visual Studio Build Tools 2022 from https://aka.ms/vs/17/release/vs_buildtools.exe
 </li>
 <li> CUDA installer doesn't complain about missing Nvidia GPU card in a VM, so pick custom installation and leave out "Driver components" tick and PhysX as ignored and install the rest.
 </li>
 <li> In Visual Studio Build Tools installer, click "Individual components" tab during customization and enter "clang" in filter prompt to pick related tools (since clang is not a default option, add two extra items in this prompt).
 </li>
 <li> Download Portable git from https://git-scm.com/install/windows to C:\Downloads and <code>git.exe clone https://github.com/ggml-org/llama.cpp "C:\Downloads\ik_llama.cpp_git"</code> from cmd and <code>cd "C:\Downloads\ik_llama.cpp_git"</code>
 </li>
 <li> <code>set VS_DIR=c:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools</code>
 </li>
 <li> <code>call "%VS_DIR%\VC\Auxiliary\Build\vcvarsall.bat" x64</code>
 </li>
 <li> <code>set LLVM_DIR=c:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/Llvm/x64</code>
 </li>
 <li> <code>set CUDA_DIR=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6</code>
 </li>
 <li> <code>set "PATH=%LLVM_DIR%/bin;%CUDA_DIR%/bin;%PATH%"</code>
 </li>
 <li> <code>"c:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" ^
    -G Ninja ^
    -S "C:/Downloads/ik_llama.cpp_git" ^
    -B "C:/Downloads/output_compilations" ^
    -DCMAKE_C_COMPILER="%LLVM_DIR%/bin/clang-cl.exe" ^
    -DCMAKE_CXX_COMPILER="%LLVM_DIR%/bin/clang-cl.exe" ^
    -DCMAKE_CUDA_COMPILER="%CUDA_DIR%/bin/nvcc.exe" ^
    -DCUDAToolkit_ROOT="%CUDA_DIR%" ^
    -DCMAKE_CUDA_ARCHITECTURES="89-real" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DGGML_CUDA=ON ^
    -DLLAMA_CURL=OFF ^
    -DCMAKE_C_FLAGS="/clang:-march=znver4 /clang:-fvectorize /clang:-ffp-model=fast /clang:-fno-finite-math-only /clang:-Wno-format /clang:-Wno-unused-variable /clang:-Wno-unused-function /clang:-Wno-gnu-zero-variadic-macro-arguments" ^
    -DCMAKE_CXX_FLAGS="/EHsc /clang:-march=znver4 /clang:-fvectorize /clang:-ffp-model=fast /clang:-fno-finite-math-only /clang:-Wno-format /clang:-Wno-unused-variable /clang:-Wno-unused-function /clang:-Wno-gnu-zero-variadic-macro-arguments" ^
     -DCMAKE_CUDA_STANDARD=17 ^
     -DGGML_AVX512=ON ^
     -DGGML_AVX512_VNNI=ON ^
     -DGGML_AVX512_VBMI=ON ^
     -DGGML_CUDA_USE_GRAPHS=ON ^
     -DGGML_SCHED_MAX_COPIES=1 ^
     -DGGML_OPENMP=ON</code>
 </li>
<li>
    <code>"c:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build "C:/Downloads/output_compilations" --config Release</code>
</li>
<li>
Copy cublas64_12.dll, cublasLt64_12.dll and cudart64_12.dll from c:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin to C:\Downloads\output_compilations\bin and libomp140.x86_64.dll from c:\Windows\System32\ to C:\Downloads\output_compilations\bin
</li>
<li>
Now, ik_llama.cpp is ready-to-use, you have to copy C:\Downloads\output_compilations\bin to your main OS.
</li>
 </ol>

Example of use with very effective RAM + VRAM split scheme for Zen4 AMD CPU with 16 physical cores in most cases (this model has `qwen3moe.block_count` being 48):

`> llama-cli -m ../Qwen3-30B-A3B-Thinking-2507-IQ4_XS.gguf -ot blk.[1-9][0-9].ffn=CPU -fa on  -ctk q8_0 -ctv q4_0 -ngl 99 --threads 16 --ctx-size 64000 --prompt "Tell me 'Good morning' in 3 different languages." -mla 3 -amb 512 -b 64 -ub 64`
During execution, this command will load almost all non-attention (i.e., "fat" ffn tensors which are less sensitive to slow RAM speed) tensors, starting from 10th, to RAM while keeping the rest in VRAM and answer your prompt and report RAM and VRAM usage at 27 t/s (token generation speed):
```
Tensor blk.10.ffn_norm.weight buffer type overridden to CPU
...
Tensor blk.47.ffn_down_exps.weight buffer type overridden to CPU
...
llm_load_tensors:        CPU buffer size = 12026.22 MiB
llm_load_tensors:        CPU buffer size =   166.92 MiB
llm_load_tensors:      CUDA0 buffer size =  3780.44 MiB
...
llama_kv_cache_init:      CUDA0 KV buffer size =  2437.52 MiB
llama_new_context_with_model: KV self size  = 2437.50 MiB, K (q8_0): 1593.75 MiB, V (q4_0):  843.75 MiB
llama_new_context_with_model:  CUDA_Host  output buffer size =     0.58 MiB
llama_new_context_with_model:      CUDA0 compute buffer size =    38.10 MiB
llama_new_context_with_model:  CUDA_Host compute buffer size =     8.31 MiB
```
`llm_load_tensors` says that "fat" tensors from 10th to 47th took 12026.22 MiB of RAM with 167 MB of temporary data on RAM while the rest of tensors took 3780.44 MiB of VRAM (which, in sum, roughly equals the size of Qwen3-30B-A3B-Thinking-2507-IQ4_XS.gguf - 15.9 GB). `llama_kv_cache_init` says that your KV context storage is kept on VRAM and takes ~2.4GB of VRAM. `llama_new_context_with_model` says that temporary data takes ~50 MB of VRAM. Larger values of -b and -ub can increase inference speed by 5-10% while sacrificing 300-600 MB of VRAM.
 
<ul>
    <li>
      For Windows on ARM (arm64, WoA) build with:
        <code>
        bash
        cmake --preset arm64-windows-llvm-release -D GGML_OPENMP=OFF
        cmake --build build-arm64-windows-llvm-release
        </code>
        </li>
    </ul>
        Notes:
        <ul>
            <li>
            Building for arm64 could also be done just with MSVC (with the build-arm64-windows-MSVC preset, or the standard CMake build instructions). But MSVC does not support inline ARM assembly-code, used e.g. for the accelerated Q4_0_4_8 CPU kernels.
            </li>
            <li>
            Developer Command Prompt / PowerShell is not necessary, you can run these commands using usual cmd.exe
            </li>
            <li>
                /clang:-march=znver4 option automatically includes AVX512VL AVX512BW AVX512DQ AVX512VBMI switches during compilation, so it's better to specify your processor type explicitly.
            </li>
            <li>
                Adding /clang:-O3 or /clang:-mprefer-vector-width=512, surprisingly, does not seem to affect TT/TG performance.
            </li>
            <li>
                Make sure you're using normal slash, not a backslash in cmake paths, or you may stumble upon strange errors (cmake on Windows may interpret, e.g. C:\Users, as C:[special escaped character]sers)
            </li>
            <li>
                If you want standard MSVC compiler instead of Clang, put cl.exe in place of clang-cl.exe
            </li>
        </ul>


-   Using `gmake` (FreeBSD):

    1. Install and activate [DRM in FreeBSD](https://wiki.freebsd.org/Graphics)
    2. Add your user to **video** group
    3. Install compilation dependencies.

        ```bash
        sudo pkg install gmake automake autoconf pkgconf llvm15 openblas

        gmake CC=/usr/local/bin/clang15 CXX=/usr/local/bin/clang++15 -j4
        ```

## CPU build flags for AVX-512 (Zen4 / Sapphire Rapids+)

The IQK quantized GEMM kernels in `ggml/src/iqk/iqk_gemm_*.cpp` (the dominant
hot path for quantized prompt processing) are gated by the `HAVE_FANCY_SIMD`
macro defined in
[`ggml/src/iqk/iqk_config.h`](../ggml/src/iqk/iqk_config.h):

```c
#if defined(__AVX512F__)  && defined(__AVX512VNNI__) && \
    defined(__AVX512VL__) && defined(__AVX512BW__)   && defined(__AVX512DQ__)
    #define HAVE_FANCY_SIMD
#endif
```

If these five macros are not defined at compile time, the AVX-512 quantized
matmul path is skipped and the build falls back to AVX2. There is no warning
at build time and no obvious symptom at runtime — performance is simply lower
than what an AVX-512-capable CPU (AMD Zen4 / Intel Sapphire Rapids+) can
deliver. A few related gates are worth knowing about:

- `f16`/`f32` GEMM is gated only by `__AVX512F__`.
- Native `bf16` GEMM and the use of a `bf16` KV cache in flash attention is
  gated by `__AVX512BF16__`.
- A separate `HAVE_VNNI256` path (`iqk_config.h:52-54`) is gated by
  `__AVXVNNI__` *or* (`__AVX512VNNI__ && __AVX512VL__`). This gives a
  meaningful speedup on AVX2-only CPUs that have the VNNI extension
  (e.g. some Alder Lake / Raptor Lake parts), even without full AVX-512.
  VNNI alone (`vpdpbusd`) is responsible for most of the speedup on
  quantized matmul.

### Recommended: high-level CMake options

The standard `GGML_AVX512_*` options work on both MSVC and GCC and are the
shortest path that activates `HAVE_FANCY_SIMD`:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DGGML_AVX512=ON \
    -DGGML_AVX512_VBMI=ON \
    -DGGML_AVX512_VNNI=ON \
    -DGGML_AVX512_BF16=ON
cmake --build build --config Release
```

Mechanics:
- On MSVC, `GGML_AVX512=ON` adds `/arch:AVX512` (which itself defines
  `__AVX512F__`, `__AVX512VL__`, `__AVX512BW__`, `__AVX512DQ__`,
  `__AVX512CD__`), and the `GGML_AVX512_VNNI=ON` / `_VBMI=ON` / `_BF16=ON`
  options add the corresponding `__AVX512VNNI__` / `__AVX512VBMI__` /
  `__AVX512BF16__` definitions explicitly. See
  [`ggml/src/CMakeLists.txt:1157-1174`](../ggml/src/CMakeLists.txt#L1157-L1174).
- With `GGML_NATIVE=ON` the three extension options no longer have to be passed
  by hand on MSVC. `ggml/cmake/FindSIMD.cmake` compiles and runs a small test
  for VNNI, VBMI and BF16 and turns each option on only if the CPU executes it.
  Passing them on the command line still works, but detection has the final
  say: on a CPU that fails the test the option is turned back off, so a machine
  without AVX512-VNNI cannot end up with `__AVX512VNNI__` defined and a binary
  that faults on the first IQK kernel.
- On GCC / Clang, `GGML_NATIVE=ON` resolves `-march=native` to a target
  that defines the macros (on Zen4, `znver4`; on Sapphire Rapids,
  `sapphirerapids`), and the same `GGML_AVX512_*=ON` options add explicit
  `-mavx512vnni` / `-mavx512vbmi` / `-mavx512bf16` flags as belt-and-braces.

Verification — confirm the quantized path is in the binary:

```bash
objdump -d build/bin/llama-cli | grep -c vpdpbusd
# A non-trivial count (hundreds+) means VNNI compiled in.
# Zero means the IQK kernels fell back to AVX2.
```

You can also check the runtime banner: a successful AVX-512 build prints
`HAVE_FANCY_SIMD is defined` and `system_info: AVX512_VNNI = 1 ...`.

### Fallback: explicit `GGML_ARCH_FLAGS`

If the recommended options above do not produce `HAVE_FANCY_SIMD is defined`
on your toolchain (older MSVC versions, exotic compilers, or cross-compiles
to ARM where `-march=native` does not propagate the relevant macros), the
defines can be supplied explicitly via `GGML_ARCH_FLAGS`, which the build
system forwards verbatim to the C/C++ compiler line:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_ARCH_FLAGS="-D__AVX512F__ -D__AVX512VNNI__ -D__AVX512VL__ -D__AVX512BW__ -D__AVX512DQ__ -D__AVX512BF16__"
cmake --build build --config Release
```

For AVX2 CPUs that have VNNI but not AVX-512, the equivalent is:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_ARCH_FLAGS="-D__AVXVNNI__"
```

The same `objdump | grep -c vpdpbusd` check applies.

### Note on Zen4 throughput

On Zen4 the AVX-512 implementation is 256-bit double-pumped: each `_mm512_*`
op issues two micro-ops with throughput of roughly one AVX-512 op per two
cycles. The wider register width and reduced loop overhead still produce
measurable gains over AVX2 on prompt processing for IQK kernels.

## Metal Build

On MacOS, Metal is enabled by default. Using Metal makes the computation run on the GPU.
To disable the Metal build at compile time use the `GGML_NO_METAL=1` flag or the `GGML_METAL=OFF` cmake option.

When built with Metal support, you can explicitly disable GPU inference with the `--n-gpu-layers|-ngl 0` command-line
argument.

## BLAS Build

Building the program with BLAS support may lead to some performance improvements in prompt processing using batch sizes higher than 32 (the default is 512). Support with CPU-only BLAS implementations doesn't affect the normal generation performance. We may see generation performance improvements with GPU-involved BLAS implementations, e.g. cuBLAS, hipBLAS. There are currently several different BLAS implementations available for build and use:

### Accelerate Framework:

This is only available on Mac PCs and it's enabled by default. You can just build using the normal instructions.

### OpenBLAS:

This provides BLAS acceleration using only the CPU. Make sure to have OpenBLAS installed on your machine.

- Using `make`:
  - On Linux:
    ```bash
    make GGML_OPENBLAS=1
    ```

  - On Windows:

    1. Download the latest fortran version of [w64devkit](https://github.com/skeeto/w64devkit/releases).
    2. Download the latest version of [OpenBLAS for Windows](https://github.com/xianyi/OpenBLAS/releases).
    3. Extract `w64devkit` on your pc.
    4. From the OpenBLAS zip that you just downloaded copy `libopenblas.a`, located inside the `lib` folder, inside `w64devkit\x86_64-w64-mingw32\lib`.
    5. From the same OpenBLAS zip copy the content of the `include` folder inside `w64devkit\x86_64-w64-mingw32\include`.
    6. Run `w64devkit.exe`.
    7. Use the `cd` command to reach the `llama.cpp` folder.
    8. From here you can run:

        ```bash
        make GGML_OPENBLAS=1
        ```

- Using `CMake` on Linux:

    ```bash
    cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
    cmake --build build --config Release
    ```

### BLIS

Check [BLIS.md](./backend/BLIS.md) for more information.

### SYCL

SYCL is a higher-level programming model to improve programming productivity on various hardware accelerators.

llama.cpp based on SYCL is used to **support Intel GPU** (Data Center Max series, Flex series, Arc series, Built-in GPU and iGPU).

For detailed info, please refer to [llama.cpp for SYCL](./backend/SYCL.md).

### Intel oneMKL

Building through oneAPI compilers will make avx_vnni instruction set available for intel processors that do not support avx512 and avx512_vnni. Please note that this build config **does not support Intel GPU**. For Intel GPU support, please refer to [llama.cpp for SYCL](./backend/SYCL.md).

- Using manual oneAPI installation:
  By default, `GGML_BLAS_VENDOR` is set to `Generic`, so if you already sourced intel environment script and assign `-DGGML_BLAS=ON` in cmake, the mkl version of Blas will automatically been selected. Otherwise please install oneAPI and follow the below steps:
    ```bash
    source /opt/intel/oneapi/setvars.sh # You can skip this step if  in oneapi-basekit docker image, only required for manual installation
    cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_NATIVE=ON
    cmake --build build --config Release
    ```

- Using oneAPI docker image:
  If you do not want to source the environment vars and install oneAPI manually, you can also build the code using intel docker container: [oneAPI-basekit](https://hub.docker.com/r/intel/oneapi-basekit). Then, you can use the commands given above.

Check [Optimizing and Running LLaMA2 on Intel® CPU](https://www.intel.com/content/www/us/en/content-details/791610/optimizing-and-running-llama2-on-intel-cpu.html) for more information.

### CUDA

This provides GPU acceleration using the CUDA cores of your Nvidia GPU. Make sure to have the CUDA toolkit installed. You can download it from your Linux distro's package manager (e.g. `apt install nvidia-cuda-toolkit`) or from here: [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads).

For Jetson user, if you have Jetson Orin, you can try this: [Official Support](https://www.jetson-ai-lab.com/tutorial_text-generation.html). If you are using an old model(nano/TX2), need some additional operations before compiling.

- Using `make`:
  ```bash
  make GGML_CUDA=1
  ```
- Using `CMake`:

  ```bash
  cmake -B build -DGGML_CUDA=ON
  cmake --build build --config Release
  ```

The environment variable [`CUDA_VISIBLE_DEVICES`](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#env-vars) can be used to specify which GPU(s) will be used.

The environment variable `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` can be used to enable unified memory in Linux. This allows swapping to system RAM instead of crashing when the GPU VRAM is exhausted. In Windows this setting is available in the NVIDIA control panel as `System Memory Fallback`.

The following compilation options are also available to tweak performance:

| Option                        | Legal values           | Default | Description                                                                                                                                                                                                                                                                             |
|-------------------------------|------------------------|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GGML_CUDA_FORCE_DMMV          | Boolean                | false   | Force the use of dequantization + matrix vector multiplication kernels instead of using kernels that do matrix vector multiplication on quantized data. By default the decision is made based on compute capability (MMVQ for 6.1/Pascal/GTX 1000 or higher). Does not affect k-quants. |
| GGML_CUDA_DMMV_X              | Positive integer >= 32 | 32      | Number of values in x direction processed by the CUDA dequantization + matrix vector multiplication kernel per iteration. Increasing this value can improve performance on fast GPUs. Power of 2 heavily recommended. Does not affect k-quants.                                         |
| GGML_CUDA_MMV_Y               | Positive integer       | 1       | Block size in y direction for the CUDA mul mat vec kernels. Increasing this value can improve performance on fast GPUs. Power of 2 recommended.                                                                                                                                         |
| GGML_CUDA_FORCE_MMQ           | Boolean                | false   | Force the use of custom matrix multiplication kernels for quantized models instead of FP16 cuBLAS even if there is no int8 tensor core implementation available (affects V100, RDNA3). MMQ kernels are enabled by default on GPUs with int8 tensor core support. With MMQ force enabled, speed for large batch sizes will be worse but VRAM consumption will be lower.                       |
| GGML_CUDA_FORCE_CUBLAS        | Boolean                | false   | Force the use of FP16 cuBLAS instead of custom matrix multiplication kernels for quantized models                                                                                                                                                                                       |
| GGML_CUDA_F16                 | Boolean                | false   | If enabled, use half-precision floating point arithmetic for the CUDA dequantization + mul mat vec kernels and for the q4_1 and q5_1 matrix-matrix multiplication kernels. Can improve performance on relatively recent GPUs.                                                           |
| GGML_CUDA_KQUANTS_ITER        | 1 or 2                 | 2       | Number of values processed per iteration and per CUDA thread for Q2_K and Q6_K quantization formats. Setting this value to 1 can improve performance for slow GPUs.                                                                                                                     |
| GGML_CUDA_PEER_MAX_BATCH_SIZE | Positive integer       | 128     | Maximum batch size for which to enable peer access between multiple GPUs. Peer access requires either Linux or NVLink. When using NVLink enabling peer access for larger batch sizes is potentially beneficial.                                                                         |
| GGML_CUDA_FA_ALL_QUANTS       | Boolean                | false   | Compile support for all KV cache quantization type (combinations) for the FlashAttention CUDA kernels. More fine-grained control over KV cache size but compilation takes much longer.                                                                                                  |

### MUSA

- Using `make`:
  ```bash
  make GGML_MUSA=1
  ```
- Using `CMake`:

  ```bash
  cmake -B build -DGGML_MUSA=ON
  cmake --build build --config Release
  ```

### hipBLAS

This provides BLAS acceleration on HIP-supported AMD GPUs.
Make sure to have ROCm installed.
You can download it from your Linux distro's package manager or from here: [ROCm Quick Start (Linux)](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/tutorial/quick-start.html#rocm-install-quick).

- Using `make`:
  ```bash
  make GGML_HIPBLAS=1
  ```
- Using `CMake` for Linux (assuming a gfx1030-compatible AMD GPU):
  ```bash
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
      cmake -S . -B build -DGGML_HIPBLAS=ON -DAMDGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release \
      && cmake --build build --config Release -- -j 16
  ```
  On Linux, integrated GPUs automatically use HIP managed memory so the GPU can grow past the GTT aperture into system RAM; no build option is needed.
  `-DGGML_HIP_UMA=ON` forces managed memory for all GPUs, which hurts performance on discrete cards.
  `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` also enables it at runtime, while `GGML_HIP_NO_UMA=1` disables the automatic choice.
  On integrated GPUs the reported free memory comes from `MemAvailable` in `/proc/meminfo` instead of the HIP GTT/TTM aperture. Set `GGML_HIP_NO_MEMINFO_CAP=1` to use the driver-reported value as-is (useful when the GPU has a large dedicated VRAM carveout).

  Note that if you get the following error:
  ```
  clang: error: cannot find ROCm device library; provide its path via '--rocm-path' or '--rocm-device-lib-path', or pass '-nogpulib' to build without ROCm device library
  ```
  Try searching for a directory under `HIP_PATH` that contains the file
  `oclc_abi_version_400.bc`. Then, add the following to the start of the
  command: `HIP_DEVICE_LIB_PATH=<directory-you-just-found>`, so something
  like:
  ```bash
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -p)" \
  HIP_DEVICE_LIB_PATH=<directory-you-just-found> \
      cmake -S . -B build -DGGML_HIPBLAS=ON -DAMDGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release \
      && cmake --build build -- -j 16
  ```

- Using `make` (example for target gfx1030, build with 16 CPU threads):
  ```bash
  make -j16 GGML_HIPBLAS=1 GGML_HIP_UMA=1 AMDGPU_TARGETS=gfx1030
  ```

- Using `CMake` for Windows (using x64 Native Tools Command Prompt for VS, and assuming a gfx1100-compatible AMD GPU):
  ```bash
  set PATH=%HIP_PATH%\bin;%PATH%
  cmake -S . -B build -G Ninja -DAMDGPU_TARGETS=gfx1100 -DGGML_HIPBLAS=ON -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
  cmake --build build
  ```
  Make sure that `AMDGPU_TARGETS` is set to the GPU arch you want to compile for. The above example uses `gfx1100` that corresponds to Radeon RX 7900XTX/XT/GRE. You can find a list of targets [here](https://llvm.org/docs/AMDGPUUsage.html#processors)
  Find your gpu version string by matching the most significant version information from `rocminfo | grep gfx | head -1 | awk '{print $2}'` with the list of processors, e.g. `gfx1035` maps to `gfx1030`.


The environment variable [`HIP_VISIBLE_DEVICES`](https://rocm.docs.amd.com/en/latest/understand/gpu_isolation.html#hip-visible-devices) can be used to specify which GPU(s) will be used.
If your GPU is not officially supported you can use the environment variable [`HSA_OVERRIDE_GFX_VERSION`] set to a similar GPU, for example 10.3.0 on RDNA2 (e.g. gfx1030, gfx1031, or gfx1035) or 11.0.0 on RDNA3.
The following compilation options are also available to tweak performance (yes, they refer to CUDA, not HIP, because it uses the same code as the cuBLAS version above):

| Option                 | Legal values           | Default | Description                                                                                                                                                                                                                                    |
|------------------------|------------------------|---------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GGML_CUDA_DMMV_X       | Positive integer >= 32 | 32      | Number of values in x direction processed by the HIP dequantization + matrix vector multiplication kernel per iteration. Increasing this value can improve performance on fast GPUs. Power of 2 heavily recommended. Does not affect k-quants. |
| GGML_CUDA_MMV_Y        | Positive integer       | 1       | Block size in y direction for the HIP mul mat vec kernels. Increasing this value can improve performance on fast GPUs. Power of 2 recommended. Does not affect k-quants.                                                                       |
| GGML_CUDA_KQUANTS_ITER | 1 or 2                 | 2       | Number of values processed per iteration and per HIP thread for Q2_K and Q6_K quantization formats. Setting this value to 1 can improve performance for slow GPUs.                                                                             |

### Vulkan

**Windows**

#### w64devkit

Download and extract [w64devkit](https://github.com/skeeto/w64devkit/releases).

Download and install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows). When selecting components, only the Vulkan SDK Core is required.

Launch `w64devkit.exe` and run the following commands to copy Vulkan dependencies:
```sh
SDK_VERSION=1.3.283.0
cp /VulkanSDK/$SDK_VERSION/Bin/glslc.exe $W64DEVKIT_HOME/bin/
cp /VulkanSDK/$SDK_VERSION/Lib/vulkan-1.lib $W64DEVKIT_HOME/x86_64-w64-mingw32/lib/
cp -r /VulkanSDK/$SDK_VERSION/Include/* $W64DEVKIT_HOME/x86_64-w64-mingw32/include/
cat > $W64DEVKIT_HOME/x86_64-w64-mingw32/lib/pkgconfig/vulkan.pc <<EOF
Name: Vulkan-Loader
Description: Vulkan Loader
Version: $SDK_VERSION
Libs: -lvulkan-1
EOF

```
Switch into the `llama.cpp` directory and run `make GGML_VULKAN=1`.

#### MSYS2
Install [MSYS2](https://www.msys2.org/) and then run the following commands in a UCRT terminal to install dependencies.
  ```sh
  pacman -S git \
      mingw-w64-ucrt-x86_64-gcc \
      mingw-w64-ucrt-x86_64-cmake \
      mingw-w64-ucrt-x86_64-vulkan-devel \
      mingw-w64-ucrt-x86_64-shaderc
  ```
Switch into `llama.cpp` directory and build using CMake.
```sh
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

**With docker**:

You don't need to install Vulkan SDK. It will be installed inside the container.

```sh
# Build the image
docker build -t llama-cpp-vulkan -f .devops/llama-cli-vulkan.Dockerfile .

# Then, use it:
docker run -it --rm -v "$(pwd):/app:Z" --device /dev/dri/renderD128:/dev/dri/renderD128 --device /dev/dri/card1:/dev/dri/card1 llama-cpp-vulkan -m "/app/models/YOUR_MODEL_FILE" -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 33
```

**Without docker**:

Firstly, you need to make sure you have installed [Vulkan SDK](https://vulkan.lunarg.com/doc/view/latest/linux/getting_started_ubuntu.html)

For example, on Ubuntu 22.04 (jammy), use the command below:

```bash
wget -qO - https://packages.lunarg.com/lunarg-signing-key-pub.asc | apt-key add -
wget -qO /etc/apt/sources.list.d/lunarg-vulkan-jammy.list https://packages.lunarg.com/vulkan/lunarg-vulkan-jammy.list
apt update -y
apt-get install -y vulkan-sdk
# To verify the installation, use the command below:
vulkaninfo
```

Alternatively your package manager might be able to provide the appropriate libraries.
For example for Ubuntu 22.04 you can install `libvulkan-dev` instead.
For Fedora 40, you can install `vulkan-devel`, `glslc` and `glslang` packages.

Then, build llama.cpp using the cmake command below:

```bash
cmake -B build -DGGML_VULKAN=1
cmake --build build --config Release
# Test the output binary (with "-ngl 33" to offload all layers to GPU)
./bin/llama-cli -m "PATH_TO_MODEL" -p "Hi you how are you" -n 50 -e -ngl 33 -t 4

# You should see in the output, ggml_vulkan detected your GPU. For example:
# ggml_vulkan: Using Intel(R) Graphics (ADL GT2) | uma: 1 | fp16: 1 | warp size: 32
```

### Android

To read documentation for how to build on Android, [click here](./android.md)
