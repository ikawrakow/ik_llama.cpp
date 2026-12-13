#include "nt-encoder.cuh"
#include "../iqk/iqk_quantize.h"

#include <cstring>
#include <thread>
#include <vector>

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)


constexpr int kNt4States = 4096, kNt4Ctx = 256, kNt4Sym = 8, kNt4Threads = kNt4Ctx*16/kNt4Sym;

static __global__ void __launch_bounds__(kNt4Threads, 1) nt4_forward(const float * __restrict__ xn, const float * __restrict__ ww, int n,
        unsigned long long * __restrict__ bp, float * __restrict__ final_cost, const float * __restrict__ pq) {
    constexpr int G = kNt4Sym, NG = 16/G;
    __shared__ float cost[2][kNt4States];
    __shared__ unsigned int smin;
    const int row = blockIdx.x, tid = threadIdx.x, r = tid % kNt4Ctx, g = tid / kNt4Ctx;
    const float * x = xn + (size_t)row*n, * w = ww + (size_t)row*n;
    uint32_t * bpr = (uint32_t *)(bp + (size_t)row*n*kNt4Ctx);

    float P[G], Q[16];
#pragma unroll
    for (int k = 0; k < G; ++k) P[k] = pq[r*32 + g*G + k];
#pragma unroll
    for (int u = 0; u < 16; ++u) Q[u] = pq[r*32 + 16 + ((g*G + u) & 15)];

    for (int i = tid; i < kNt4States; i += kNt4Threads) cost[0][i] = 1e30f;
    __syncthreads();
    if (tid == 0) cost[0][0] = 0.f;
    __syncthreads();

    int cur = 0;
    for (int t = 0; t < n; ++t) {
        const float xv = x[t], wv = w[t];
        float old[16];
#pragma unroll
        for (int z = 0; z < 16; z += 4) {
            const float4 a = *reinterpret_cast<const float4 *>(&cost[cur][r*16 + z]);
            old[z] = a.x; old[z + 1] = a.y; old[z + 2] = a.z; old[z + 3] = a.w;
        }
        float best[G];
        uint32_t arg[G];
#pragma unroll
        for (int k = 0; k < G; ++k) { best[k] = 3e38f; arg[k] = 0; }
#pragma unroll
        for (int z = 0; z < 16; ++z) {
#pragma unroll
            for (int k = 0; k < G; ++k) {
                const float d = __fsub_rn(xv, __fadd_rn(P[k], Q[(k + z) & 15]));
                const float e = __fmaf_rn(__fmul_rn(d, d), wv, old[z]);
                if (e < best[k]) { best[k] = e; arg[k] = z; }
            }
        }
        uint32_t word = 0;
        float mine = 3.4e38f;
#pragma unroll
        for (int k = 0; k < G; ++k) {
            cost[cur ^ 1][(g*G + k)*kNt4Ctx + r] = best[k];
            word |= arg[k] << (4*k);
            mine = fminf(mine, best[k]);
        }
        bpr[((size_t)t*kNt4Ctx + r)*NG + g] = word;
        cur ^= 1;
        if ((t & 31) == 31) {
            if (tid == 0) smin = 0x7f800000u;
            __syncthreads();
            atomicMin(&smin, __float_as_uint(mine));
            __syncthreads();
            const float m = __uint_as_float(smin);
#pragma unroll
            for (int k = 0; k < G; ++k) cost[cur][(g*G + k)*kNt4Ctx + r] = __fsub_rn(cost[cur][(g*G + k)*kNt4Ctx + r], m);
        }
        __syncthreads();
    }
    float * fc = final_cost + (size_t)row*kNt4States;
#pragma unroll
    for (int k = 0; k < G; ++k) fc[(g*G + k)*kNt4Ctx + r] = cost[cur][(g*G + k)*kNt4Ctx + r];
}

static __global__ void nt4_backtrack(const unsigned long long * __restrict__ bp, const int * __restrict__ start, int n, int rows,
                                    uint8_t * __restrict__ nib) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const unsigned long long * bpr = bp + (size_t)row*n*kNt4Ctx;
    uint8_t * out = nib + (size_t)row*n;
    int s = start[row];
    for (int t = n - 1; t >= 0; --t) {
        const int r = s & 255, n0 = s >> 8;
        const int z = (int)((bpr[(size_t)t*kNt4Ctx + r] >> (4*n0)) & 15);
        out[t] = (uint8_t)n0;
        s = r*16 + z;
    }
}

static bool nt4_pq(std::vector<float> & pq) {
    const int8_t * lab = iqk_nt4_label_table();
    pq.assign(256*32, 0.f);
    for (int r = 0; r < 256; ++r) {
        const int n1 = r >> 4, n2 = r & 15;
        auto L = [&](int n0, int n3) { return (int)lab[((n0*16 + n1)*16 + n2)*16 + n3]; };
        int P[16], Q[16];
        for (int u = 0; u < 16; ++u) Q[u] = L(0, u);
        for (int n0 = 0; n0 < 16; ++n0) P[n0] = L(n0, 0) - Q[n0];
        for (int n0 = 0; n0 < 16; ++n0) for (int z = 0; z < 16; ++z) if (L(n0, z) != P[n0] + Q[(n0 + z) & 15]) return false;
        for (int u = 0; u < 16; ++u) { pq[r*32 + u] = (float)P[u]; pq[r*32 + 16 + u] = (float)Q[u]; }
    }
    return true;
}

constexpr int kNt3States = 4096, kNt3Threads = 512;

static __global__ void __launch_bounds__(512, 1) nt3_forward(const float * __restrict__ xn, const float * __restrict__ ww, int n,
        uint32_t * __restrict__ bp, float * __restrict__ final_cost, const float * __restrict__ lab) {
    __shared__ float cost[2][kNt3States];
    __shared__ unsigned int smin;
    const int row = blockIdx.x, r = threadIdx.x;
    const float * x = xn + (size_t)row*n, * w = ww + (size_t)row*n;
    uint32_t * bpr = bp + (size_t)row*n*kNt3Threads;
    float L[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) L[u] = lab[r*8 + u];
#pragma unroll
    for (int s0 = 0; s0 < 8; ++s0) cost[0][s0*512 + r] = 1e30f;
    if (r == 0) cost[0][0] = 0.f;
    __syncthreads();
    int cur = 0;
    for (int t = 0; t < n; ++t) {
        const float xv = x[t], wv = w[t];
        float old[8], dd[8];
        {
            const float4 a = *reinterpret_cast<const float4 *>(&cost[cur][r*8]), b = *reinterpret_cast<const float4 *>(&cost[cur][r*8 + 4]);
            old[0] = a.x; old[1] = a.y; old[2] = a.z; old[3] = a.w; old[4] = b.x; old[5] = b.y; old[6] = b.z; old[7] = b.w;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float d = __fsub_rn(xv, L[u]);
            dd[u] = __fmul_rn(d, d);
        }
        uint32_t word = 0;
        float mine = 3.4e38f;
#pragma unroll
        for (int s0 = 0; s0 < 8; ++s0) {
            float best = 3e38f; uint32_t arg = 0;
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                const float e = __fmaf_rn(dd[(s0 + z) & 7], wv, old[z]);
                if (e < best) { best = e; arg = z; }
            }
            cost[cur ^ 1][s0*512 + r] = best;
            word |= arg << (3*s0);
            mine = fminf(mine, best);
        }
        bpr[(size_t)t*kNt3Threads + r] = word;
        cur ^= 1;
        if ((t & 31) == 31) {
            if (r == 0) smin = 0x7f800000u;
            __syncthreads();
            atomicMin(&smin, __float_as_uint(mine));
            __syncthreads();
            const float m = __uint_as_float(smin);
#pragma unroll
            for (int s0 = 0; s0 < 8; ++s0) cost[cur][s0*512 + r] = __fsub_rn(cost[cur][s0*512 + r], m);
        }
        __syncthreads();
    }
    float * fc = final_cost + (size_t)row*kNt3States;
#pragma unroll
    for (int s0 = 0; s0 < 8; ++s0) fc[s0*512 + r] = cost[cur][s0*512 + r];
}

static __global__ void nt3_backtrack(const uint32_t * __restrict__ bp, const int * __restrict__ start, int n, int rows,
                                     uint8_t * __restrict__ sym) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const uint32_t * bpr = bp + (size_t)row*n*kNt3Threads;
    uint8_t * out = sym + (size_t)row*n;
    int s = start[row];
    for (int t = n - 1; t >= 0; --t) {
        const int r = s & 511, s0 = s >> 9;
        const int z = (int)((bpr[(size_t)t*kNt3Threads + r] >> (3*s0)) & 7);
        out[t] = (uint8_t)s0;
        s = r*8 + z;
    }
}

static bool nt3_lab(std::vector<float> & t) {
    const int8_t * l8 = iqk_nt3_label_table();
    t.resize(4096);
    for (int i = 0; i < 4096; ++i) t[i] = (float)l8[i];
    return true;
}

static __global__ void nt_argmin(const float * __restrict__ fc, int states, int * __restrict__ start) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float * N = fc + (size_t)row*states;
    float mn = N[tid];
    int s = tid;
    for (int i = tid + 256; i < states; i += 256) if (N[i] < mn) { mn = N[i]; s = i; }
    sv[tid] = mn; si[tid] = s;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (tid < h) {
            const float v = sv[tid + h];
            const int j = si[tid + h];
            if (v < sv[tid] || (v == sv[tid] && j < si[tid])) { sv[tid] = v; si[tid] = j; }
        }
        __syncthreads();
    }
    if (tid == 0) start[row] = si[0];
}

struct Nt4Gpu {
    using bp_t = unsigned long long;
    static constexpr int kStates = kNt4States, kThreads = kNt4Threads, kBpWords = kNt4Ctx;
    static constexpr ggml_type type = GGML_TYPE_IQ4_NT;
    static bool table(std::vector<float> & t) { return nt4_pq(t); }
    static const void * forward_kernel() { return (const void *)nt4_forward; }
    static void forward(int rows, const float * xn, const float * ww, int n, bp_t * bp, float * fc, const float * tab, cudaStream_t stream) {
        nt4_forward<<<rows, kThreads, 0, stream>>>(xn, ww, n, bp, fc, tab);
    }
    static void backtrack(const bp_t * bp, const int * start, int n, int rows, uint8_t * sym, cudaStream_t stream) {
        nt4_backtrack<<<(rows + 127)/128, 128, 0, stream>>>(bp, start, n, rows, sym);
    }
    static size_t quantize(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix,
            iqk_nt_search_t search, iqk_nt_wait_t wait, void * ctx, int max_rows, int nthread) {
        return iqk_quantize_iq4_nt_batched(src, dst, nrows, n_per_row, imatrix, search, wait, ctx, max_rows, nthread);
    }
};

struct Nt3Gpu {
    using bp_t = uint32_t;
    static constexpr int kStates = kNt3States, kThreads = kNt3Threads, kBpWords = kNt3Threads;
    static constexpr ggml_type type = GGML_TYPE_IQ3_NT;
    static bool table(std::vector<float> & t) { return nt3_lab(t); }
    static const void * forward_kernel() { return (const void *)nt3_forward; }
    static void forward(int rows, const float * xn, const float * ww, int n, bp_t * bp, float * fc, const float * tab, cudaStream_t stream) {
        nt3_forward<<<rows, kThreads, 0, stream>>>(xn, ww, n, bp, fc, tab);
    }
    static void backtrack(const bp_t * bp, const int * start, int n, int rows, uint8_t * sym, cudaStream_t stream) {
        nt3_backtrack<<<(rows + 127)/128, 128, 0, stream>>>(bp, start, n, rows, sym);
    }
    static size_t quantize(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix,
            iqk_nt_search_t search, iqk_nt_wait_t wait, void * ctx, int max_rows, int nthread) {
        return iqk_quantize_iq3_nt_batched(src, dst, nrows, n_per_row, imatrix, search, wait, ctx, max_rows, nthread);
    }
};

template <typename G> struct NtSearch {
    int max_rows = 0, n = 0;
    typename G::bp_t * bp = nullptr;
    float * xn = nullptr, * ww = nullptr, * fc = nullptr, * tab = nullptr;
    int * start = nullptr;
    uint8_t * sym = nullptr;
    float * h_xn = nullptr, * h_ww = nullptr;
    uint8_t * h_sym = nullptr;
    cudaStream_t stream[2] = {nullptr, nullptr};
    uint8_t * out[2] = {nullptr, nullptr};
    int out_row0[2] = {0, 0}, out_rows[2] = {0, 0};
    ~NtSearch() {
        for (auto & st : stream) if (st) { cudaStreamSynchronize(st); cudaStreamDestroy(st); }
        cudaFree(bp); cudaFree(xn); cudaFree(ww); cudaFree(fc); cudaFree(tab); cudaFree(start); cudaFree(sym);
        cudaFreeHost(h_xn); cudaFreeHost(h_ww); cudaFreeHost(h_sym);
    }
    bool alloc(int rows, int n_) {
        max_rows = rows; n = n_;
        const size_t nx = (size_t)rows*n;
        std::vector<float> t;
        if (!G::table(t)) return false;
        for (auto & st : stream) if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
        return cudaMalloc(&bp, nx*G::kBpWords*sizeof(typename G::bp_t)) == cudaSuccess && cudaMalloc(&xn, nx*4) == cudaSuccess &&
               cudaMalloc(&ww, nx*4) == cudaSuccess && cudaMalloc(&sym, nx) == cudaSuccess &&
               cudaMalloc(&fc, (size_t)rows*G::kStates*4) == cudaSuccess && cudaMalloc(&start, (size_t)rows*4) == cudaSuccess &&
               cudaMallocHost(&h_xn, nx*4) == cudaSuccess && cudaMallocHost(&h_ww, nx*4) == cudaSuccess &&
               cudaMallocHost(&h_sym, nx) == cudaSuccess &&
               cudaMalloc(&tab, t.size()*4) == cudaSuccess && cudaMemcpy(tab, t.data(), t.size()*4, cudaMemcpyHostToDevice) == cudaSuccess;
    }
};

template <typename G> static int nt_search(void * vctx, int slot, int row0, const float * xn, const float * ww, int rows, int n, uint8_t * sym) {
    NtSearch<G> & S = *(NtSearch<G> *)vctx;
    if (slot < 0 || slot > 1 || row0 < 0 || rows < 1 || row0 + rows > S.max_rows || n != S.n) return 1;
    cudaStream_t st = S.stream[slot];
    const size_t o = (size_t)row0*n, nx = (size_t)rows*n;
    std::memcpy(S.h_xn + o, xn, nx*4);
    std::memcpy(S.h_ww + o, ww, nx*4);
    if (cudaMemcpyAsync(S.xn + o, S.h_xn + o, nx*4, cudaMemcpyHostToDevice, st) != cudaSuccess) return 1;
    if (cudaMemcpyAsync(S.ww + o, S.h_ww + o, nx*4, cudaMemcpyHostToDevice, st) != cudaSuccess) return 1;
    typename G::bp_t * bp = S.bp + o*G::kBpWords;
    float * fc = S.fc + (size_t)row0*G::kStates;
    G::forward(rows, S.xn + o, S.ww + o, n, bp, fc, S.tab, st);
    nt_argmin<<<rows, 256, 0, st>>>(fc, G::kStates, S.start + row0);
    G::backtrack(bp, S.start + row0, n, rows, S.sym + o, st);
    if (cudaGetLastError() != cudaSuccess) return 1;
    if (cudaMemcpyAsync(S.h_sym + o, S.sym + o, nx, cudaMemcpyDeviceToHost, st) != cudaSuccess) return 1;
    S.out[slot] = sym; S.out_row0[slot] = row0; S.out_rows[slot] = rows;
    return 0;
}

template <typename G> static int nt_wait(void * vctx, int slot) {
    NtSearch<G> & S = *(NtSearch<G> *)vctx;
    if (slot < 0 || slot > 1 || !S.out[slot]) return 1;
    if (cudaStreamSynchronize(S.stream[slot]) != cudaSuccess) return 1;
    const size_t o = (size_t)S.out_row0[slot]*S.n;
    std::memcpy(S.out[slot], S.h_sym + o, (size_t)S.out_rows[slot]*S.n);
    S.out[slot] = nullptr;
    return 0;
}

template <typename G> static size_t nt_quantize_cuda(int device, const float * src, void * dst, int64_t nrows, int64_t n_per_row, int64_t nslice,
        const float * imatrix) {
    if (n_per_row % 128 || n_per_row > 65536 || nrows < 1) return 0;
    ggml_cuda_set_device(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    const size_t reserve = 1024ull << 20;
    const size_t per_row = (size_t)n_per_row*(G::kBpWords*sizeof(typename G::bp_t) + 9) + G::kStates*4 + 4;
    const int64_t max_rows = free_b > reserve ? (int64_t)((free_b - reserve)/per_row) : 0;
    if (max_rows < 1) return 0;
    int nsm = 0, per_sm = 0;
    if (cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, G::forward_kernel(), G::kThreads, 0) != cudaSuccess) return 0;
    const int64_t wave = std::max(1, nsm*per_sm);
    int64_t cap = std::min(max_rows, (int64_t)1024);
    if (cap >= wave) cap -= cap%wave;
    const int rows = (int)std::min(cap, nrows);
    NtSearch<G> S;
    if (!S.alloc(rows, (int)n_per_row)) {
        (void)cudaGetLastError();
        return 0;
    }
    const int nthread = std::max(1, (int)std::thread::hardware_concurrency());
    const size_t row_size = ggml_row_size(G::type, n_per_row);
    size_t total = 0;
    for (int64_t is = 0; is < nslice; ++is) {
        const size_t got = G::quantize(src + is*nrows*n_per_row, (char *)dst + is*nrows*row_size, nrows, n_per_row,
                imatrix ? imatrix + is*n_per_row : nullptr, nt_search<G>, nt_wait<G>, &S, rows, nthread);
        if (got == 0) return 0;
        total += got;
    }
    return total;
}

size_t ggml_cuda_quantize_nt4(int device, const float * src, void * dst, int64_t nrows, int64_t n_per_row, int64_t nslice,
        const float * imatrix) {
    return nt_quantize_cuda<Nt4Gpu>(device, src, dst, nrows, n_per_row, nslice, imatrix);
}

size_t ggml_cuda_quantize_nt3(int device, const float * src, void * dst, int64_t nrows, int64_t n_per_row, int64_t nslice,
        const float * imatrix) {
    return nt_quantize_cuda<Nt3Gpu>(device, src, dst, nrows, n_per_row, nslice, imatrix);
}

#else

size_t ggml_cuda_quantize_nt4(int, const float *, void *, int64_t, int64_t, int64_t, const float *) {
    return 0;
}

size_t ggml_cuda_quantize_nt3(int, const float *, void *, int64_t, int64_t, int64_t, const float *) {
    return 0;
}

#endif
