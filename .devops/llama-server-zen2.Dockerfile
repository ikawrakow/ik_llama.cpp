ARG BUILD_IMAGE=ubuntu:24.04
ARG RUNTIME_IMAGE=ubuntu:24.04

FROM ${BUILD_IMAGE} AS build

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build lld libcurl4-openssl-dev ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

ARG BUILD_JOBS=4
ARG ENABLE_CUDA=OFF
ARG CUDA_ARCHITECTURES=75-real;86-real
RUN --mount=type=cache,id=ik-llama-zen2-${ENABLE_CUDA},target=/app/build,sharing=locked \
    if [ "$ENABLE_CUDA" = ON ]; then \
        set -- "-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld -Wl,--script=/app/docker/nvfatbin.lds"; \
    else \
        set --; \
    fi && \
    cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS=-march=znver2 \
        -DCMAKE_CXX_FLAGS=-march=znver2 \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX=ON \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DGGML_AVXVNNI=OFF \
        -DGGML_AVX512=OFF \
        -DGGML_AVX512_VBMI=OFF \
        -DGGML_AVX512_VNNI=OFF \
        -DGGML_AVX512_BF16=OFF \
        -DGGML_CUDA="${ENABLE_CUDA}" \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
        -DGGML_OPENMP=ON \
        -DGGML_IQK_MUL_MAT=ON \
        -DLLAMA_CURL=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=ON "$@" && \
    cmake --build build --target llama-server --parallel "$BUILD_JOBS" && \
    mkdir -p /app/dist && \
    cp build/bin/llama-server /app/dist/

FROM ${RUNTIME_IMAGE} AS runtime

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libcurl4t64 libgomp1 ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

ARG SOURCE_REVISION
LABEL org.opencontainers.image.source="https://github.com/ikawrakow/ik_llama.cpp"
LABEL org.opencontainers.image.revision="${SOURCE_REVISION}"

COPY --from=build /app/dist/llama-server /app/llama-server
ENV LC_ALL=C.utf8
ENV LLAMA_ARG_HOST=0.0.0.0
EXPOSE 8080
HEALTHCHECK CMD curl -f http://localhost:8080/health || exit 1
ENTRYPOINT ["/app/llama-server"]
