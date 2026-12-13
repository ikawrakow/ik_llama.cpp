# CI

In addition to [Github Actions](https://github.com/ggerganov/llama.cpp/actions) `llama.cpp` uses a custom CI framework:

https://github.com/ggml-org/ci

It monitors the `master` branch for new commits and runs the
[ci/run.sh](https://github.com/ggerganov/llama.cpp/blob/master/ci/run.sh) script on dedicated cloud instances. This allows us
to execute heavier workloads compared to just using Github Actions. Also with time, the cloud instances will be scaled
to cover various hardware architectures, including GPU and Apple Silicon instances.

Collaborators can optionally trigger the CI run by adding the `ggml-ci` keyword to their commit message.
Only the branches of this repo are monitored for this keyword.

Use Python 3.11 for the local CI dependency bootstrap. The [pinned Python
dependencies](../requirements.txt) include NumPy 1.26 and PyTorch 2.2, which do
not provide Python 3.13 wheels. With Python 3.13, bootstrap fails at `pip install`.
`ci/run.sh` creates its own virtual environment using `python3` from `PATH`, so
activate a Python 3.11 environment before running it. Install Python 3.11
separately if needed; the system Python can remain unchanged.

It is a good practice, before publishing changes to execute the full CI locally on your machine:

```bash
mkdir -p tmp
python3.11 -m venv ./tmp/python311
source ./tmp/python311/bin/activate

# CPU-only build
bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with CUDA support
GG_BUILD_CUDA=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with SYCL support
source /opt/intel/oneapi/setvars.sh
GG_BUILD_SYCL=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt
```
