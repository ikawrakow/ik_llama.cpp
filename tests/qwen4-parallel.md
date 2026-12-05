# Qwen4 parallel regression

Generate two small deterministic, random F32 models (dense and MoE). They contain
no trained weights and require no model download. Both include recurrent layers,
PLE, and a QSA layer with a deliberately small top-k budget of 8 cells, so a
256-token test exercises sparse selection. These fixtures use token IDs directly;
they are not usable text-generation models.

From the repository root:

```sh
python3 -m venv .venv-qwen4-tests
. .venv-qwen4-tests/bin/activate
pip install -e ./gguf-py
python tests/make-qwen4-fixtures.py build-qwen4-fixtures
cmake -S . -B build-qwen4-tests -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_QWEN4_FIXTURE_DIR="$PWD/build-qwen4-fixtures"
cmake --build build-qwen4-tests --target test-qwen4-parallel -j4
ctest --test-dir build-qwen4-tests -L qwen4 --output-on-failure
```

Alternatively, run `build-qwen4-tests/bin/test-qwen4-parallel <fixture.gguf>`.
The executable returns nonzero on any failed check. CTest registration is opt-in
via `LLAMA_QWEN4_FIXTURE_DIR`; normal test builds do not need NumPy or fixtures.

Each fixture runs 16 numerical cases: ubatches 32 and 7, fused and plain indexer
settings for the isolated reference, and interleaved, contiguous, staggered, and
shared-prefix layouts. Each compares two 128-token sequences against separate
single-sequence contexts, using the same forced tokens and per-sequence batch
sizes. The prefix forks after 19 tokens, inside a ratio-4 QSA block. All 256
logits per token are checked, with absolute tolerance 1e-4 and identical argmax.
In multisequence mode this prototype uses the plain whole-block selection path
regardless of the fused setting.

Additional checks cover partial checkpoint restore without relocating KV cells,
refusing restore after those cells were removed, implicit logits selection with
`logits == nullptr` (including `logits_all`), and a one-position-per-token input
array immediately before a protected page. The protected-page test runs on POSIX
systems and prints an explicit skip on other platforms.

These are CPU correctness tests for two sequences. They do not establish CUDA,
multimodal, MTP, sliding-window/eviction, large-slot-count, or 128K-context support.
