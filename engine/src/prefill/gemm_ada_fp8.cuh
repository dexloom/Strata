// src/prefill/gemm_ada_fp8.cuh - Clean-room MIT Ada Lovelace (sm_89) cuBLASLt FP8 (E4M3) dense prefill.
//
// Copyright (c) 2026 Dexloom & Strata contributors
// SPDX-License-Identifier: MIT
//
// Targets NVIDIA Ada Lovelace (sm_89: RTX 4090 / RTX 4090 48 GB / RTX 6000 Ada):
//   - Native sm_89 4th-gen Tensor Core FP8 E4M3 x E4M3 -> FP32 (CUBLAS_COMPUTE_32F, TN layout) up to 660 TFLOPS.
//   - Direct Q8_0 -> FP8 E4M3 weight quantization (zero FP16 dequant intermediate) + VRAM-resident FP8 weight cache.
//   - Shared per-HC-step quantized activation (X_fp8, x_scale) reuse across sibling projections (Q/K/V/gate, qkv/z).
//   - Strict shape & alignment guards (T >= 256, T%16==0, N>=1024, K>=1024, N%16==0, K%16==0, ldy==N) with zero-copy
//     output directly into Y, cleanly falling back to unlocked 331 TFLOPS FP16/BF16 cuBLAS otherwise.
//   - Active only in fast mode (STRATA_RTX40_Q4=1 && !EXACT && STRATA_RTX40_Q4_FP8 != 0).
#pragma once

#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "strata/core/rtx40_q4.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::prefill::ada_fp8 {

inline constexpr float kFp8E4M3Max = 448.0f;

inline bool enabled_for_device(int dev) {
    if (!strata::core::rtx40_q4_fast(dev)) return false;
    return strata::core::rtx40_q4_env_sub("STRATA_RTX40_Q4_FP8", true);
}

// STRATA_RTX40_Q4_FP8_TAIL=1 (opt-in, off by default): cuBLASLt's FP8 kernels take row counts that are a multiple of 16
// only, so a product of T rows with T % 16 != 0 never reached this path.  With the switch, gemm.cu splits such a
// product into its first T - T % 16 rows (this path) and the 1..15 rows left (the FP16 path).  Not built or run on a card
// yet: opt-in until it is measured for speed and for KLD.
inline bool tail_split() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RTX40_Q4_FP8_TAIL");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

inline int min_t_threshold() {
    static const int mt = [] {
        const char* v = std::getenv("STRATA_RTX40_Q4_FP8_MIN_T");
        return (v && v[0]) ? std::max(64, std::atoi(v)) : 256;
    }();
    return mt;
}

__device__ __forceinline__ float load_16_as_f32(uint16_t raw, bool is_bf16) {
    return is_bf16 ? __uint_as_float((uint32_t) raw << 16) : __half2float(__ushort_as_half(raw));
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256)
amax_16_kernel(const uint16_t* __restrict__ src, int64_t total, uint32_t* __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const float v = fabsf(load_16_as_f32(__ldg(src + i), IS_BF16));
        if (v > local_max) local_max = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
        }
        if (lane == 0 && bm > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(bm));
        }
    }
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256)
quant_16_to_fp8_kernel(const uint16_t* __restrict__ src, int64_t total, const uint32_t* __restrict__ d_amax_u32,
                       uint8_t* __restrict__ dst_fp8, float* __restrict__ d_scale) {
    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = (amax > 1e-12f) ? (amax * (1.0f / kFp8E4M3Max)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (kFp8E4M3Max / amax) : 0.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_scale = scale;

    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const float v = load_16_as_f32(__ldg(src + i), IS_BF16);
        const __nv_fp8_e4m3 q(v * inv);
        dst_fp8[i] = q.__x;
    }
}

// Direct Q8_0 (34 B per 32 weights) amax scan: avoids FP16 dequant intermediate completely.
__global__ void __launch_bounds__(256)
amax_q8_0_kernel(const uint8_t* __restrict__ w, int64_t n_blocks, uint32_t* __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; b < n_blocks; b += stride) {
        const uint8_t* blk = w + b * 34;
        const uint16_t dbits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = fabsf(__half2float(__ushort_as_half(dbits)));
        int qmax = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int q = abs((int) (int8_t) blk[2 + j]);
            if (q > qmax) qmax = q;
        }
        const float bm = d * (float) qmax;
        if (bm > local_max) local_max = bm;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
        }
        if (lane == 0 && bm > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(bm));
        }
    }
}

// One warp per 32-element Q8_0 block -> 32 FP8 E4M3 bytes directly.
__global__ void __launch_bounds__(256)
quant_q8_0_to_fp8_kernel(const uint8_t* __restrict__ w, int64_t n_blocks, const uint32_t* __restrict__ d_amax_u32,
                         uint8_t* __restrict__ dst_fp8, float* __restrict__ d_scale) {
    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = (amax > 1e-12f) ? (amax * (1.0f / kFp8E4M3Max)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (kFp8E4M3Max / amax) : 0.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_scale = scale;

    const int64_t wi = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wi >= n_blocks) return;

    const uint8_t* blk = w + wi * 34;
    const uint16_t dbits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(dbits));
    const float v = (float) (int8_t) blk[2 + lane] * d;
    const __nv_fp8_e4m3 q(v * inv);
    dst_fp8[wi * 32 + lane] = q.__x;
}

struct CachedWeight {
    uint8_t* fp8 = nullptr;
    float* scale = nullptr;
    int64_t N = 0;
    int64_t K = 0;
    int type = -1;
};

// One cuBLASLt algorithm per GEMM shape, as gemm_mxfp8.cuh and gemm_ampere_i8.cuh keep theirs: the heuristic is asked
// once per (N, T, K), not once per product.  A shape cuBLASLt has no FP8 kernel for is remembered too (ok == false), so
// it costs one query and afterwards falls back before anything is quantized.
struct ShapeKey {
    int64_t n, t, k;
    bool operator==(const ShapeKey& o) const { return n == o.n && t == o.t && k == o.k; }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& s) const {
        size_t h = (size_t) s.n * 2654435761u;
        h ^= (size_t) s.t * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t) s.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedAlgo {
    bool ok = false;
    cublasLtMatmulAlgo_t algo{};
};

struct State {
    cublasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    bool inited = false;
    bool failed = false;
    bool logged = false;

    // Reusable activation staging + per-HC-step cache
    uint8_t* x_fp8 = nullptr;
    size_t x_cap = 0;
    float* d_x_scale = nullptr;
    uint32_t* d_amax = nullptr;

    const void* cached_x = nullptr;
    bool cached_bf16 = false;
    int64_t cached_T = 0;
    int64_t cached_K = 0;
    uint64_t cached_epoch = 0;
    cudaStream_t cached_stream = nullptr;

    // Cached FP8 dense weights (keyed by device weight pointer)
    std::unordered_map<const void*, CachedWeight> w_cache;
    size_t w_cache_bytes = 0;
    // Weights an earlier call found no room for (the budget below, or the free-VRAM reserve): not asked again, so a
    // card whose expert cache fills it pays cudaMemGetInfo once a weight, not once a product.
    std::unordered_set<const void*> w_rejected;
    std::unordered_map<ShapeKey, CachedAlgo, ShapeKeyHash> algos;
    static constexpr size_t kMaxWCacheBytes = 3ull << 30;
    static constexpr size_t kMinFreeReserve = 4ull << 30;

    ~State() {
        for (auto& kv : w_cache) {
            if (kv.second.fp8) (void) cudaFree(kv.second.fp8);
            if (kv.second.scale) (void) cudaFree(kv.second.scale);
        }
        w_cache.clear();
        if (x_fp8) (void) cudaFree(x_fp8);
        if (d_x_scale) (void) cudaFree(d_x_scale);
        if (d_amax) (void) cudaFree(d_amax);
        if (lt) (void) cublasLtDestroy(lt);
    }

    void invalidate_x() {
        cached_x = nullptr;
        cached_epoch = 0;
    }

    // The cached algorithms were chosen under the workspace limit of the time: another size asks the heuristic again.
    void set_ws(void* workspace, size_t bytes) {
        if (bytes != ws_bytes) algos.clear();
        ws = workspace;
        ws_bytes = bytes;
    }

    void rebind_ws(void* workspace, size_t bytes) {
        set_ws(workspace, bytes);
        invalidate_x();
    }

    /// The weight is held as FP8 already: run_fp8 then reads neither the Q8_0 blocks nor an FP16 image of it, so the
    /// caller need not dequantize.
    bool has_weight(const void* key, int ggml_type, int64_t N, int64_t K) const {
        if (key == nullptr) return false;
        const auto it = w_cache.find(key);
        return it != w_cache.end() && it->second.N == N && it->second.K == K && it->second.type == ggml_type;
    }

    /// false: no key (the caller's weight is not cacheable), or an earlier call found no room for this weight.  The
    /// caller then leaves this path before it dequantizes anything for it.
    bool may_cache(const void* key) const { return key != nullptr && w_rejected.count(key) == 0; }

    /// false: cuBLASLt answered an earlier product of this shape with no FP8 algorithm.
    bool shape_ok(int64_t T, int64_t N, int64_t K) const {
        const auto it = algos.find(ShapeKey{N, T, K});
        return it == algos.end() || it->second.ok;
    }

    bool init(void* workspace, size_t bytes) {
        if (failed) return false;
        set_ws(workspace, bytes);
        if (inited) return true;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS ||
            cudaMalloc((void**) &d_x_scale, sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_amax, sizeof(uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            failed = true;
            return false;
        }
        inited = true;
        return true;
    }

    bool ensure_x(const uint16_t* X, bool is_bf16, uint64_t epoch, int64_t T, int64_t K, cudaStream_t stream) {
        if (cached_x == (const void*) X && cached_bf16 == is_bf16 && cached_T == T && cached_K == K &&
            cached_epoch == epoch && cached_stream == stream && x_fp8 != nullptr) {
            return true;
        }
        const size_t need = (size_t) T * (size_t) K;
        if (need > x_cap) {
            if (x_fp8) {
                (void) cudaStreamSynchronize(stream);
                (void) cudaFree(x_fp8);
                x_fp8 = nullptr;
                x_cap = 0;
            }
            const size_t alloc = (need + 65535u) & ~(size_t) 65535u;
            if (cudaMalloc((void**) &x_fp8, alloc) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            x_cap = alloc;
        }
        const int64_t total = T * K;
        const unsigned grid_amax = (unsigned) std::min<int64_t>(512, (total + 255) / 256);
        const unsigned grid_q = (unsigned) std::min<int64_t>(2048, (total + 255) / 256);
        if (cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), stream) != cudaSuccess) return false;
        if (is_bf16) {
            amax_16_kernel<true><<<grid_amax, 256, 0, stream>>>(X, total, d_amax);
            quant_16_to_fp8_kernel<true><<<grid_q, 256, 0, stream>>>(X, total, d_amax, x_fp8, d_x_scale);
        } else {
            amax_16_kernel<false><<<grid_amax, 256, 0, stream>>>(X, total, d_amax);
            quant_16_to_fp8_kernel<false><<<grid_q, 256, 0, stream>>>(X, total, d_amax, x_fp8, d_x_scale);
        }
        cached_x = (const void*) X;
        cached_bf16 = is_bf16;
        cached_T = T;
        cached_K = K;
        cached_epoch = epoch;
        cached_stream = stream;
        return true;
    }

    const CachedWeight* get_or_cache_weight(const void* key, int ggml_type, const void* w_q8_0,
                                            const uint16_t* w_16, bool w_is_bf16, int64_t N, int64_t K,
                                            cudaStream_t stream) {
        auto it = w_cache.find(key);
        if (it != w_cache.end() && it->second.N == N && it->second.K == K && it->second.type == ggml_type) {
            return &it->second;
        }
        if (w_rejected.count(key) != 0) return nullptr;
        if (w_q8_0 == nullptr && w_16 == nullptr) return nullptr;   // a miss needs a source (the caller asked has_weight first)
        if (it != w_cache.end()) {
            // The same address now holds another matrix: emplace below would keep the old entry (and leak the new one).
            (void) cudaStreamSynchronize(stream);
            if (it->second.fp8) (void) cudaFree(it->second.fp8);
            if (it->second.scale) (void) cudaFree(it->second.scale);
            w_cache_bytes -= (size_t) it->second.N * (size_t) it->second.K;
            w_cache.erase(it);
        }
        const size_t bytes = (size_t) N * (size_t) K;
        if (w_cache_bytes + bytes > kMaxWCacheBytes) {
            w_rejected.insert(key);
            return nullptr;
        }
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < bytes + kMinFreeReserve) {
            (void) cudaGetLastError();
            w_rejected.insert(key);
            return nullptr;
        }
        CachedWeight cw{};
        if (cudaMalloc((void**) &cw.fp8, bytes) != cudaSuccess ||
            cudaMalloc((void**) &cw.scale, sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (cw.fp8) (void) cudaFree(cw.fp8);
            if (cw.scale) (void) cudaFree(cw.scale);
            w_rejected.insert(key);
            return nullptr;
        }
        if (cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), stream) != cudaSuccess) {
            (void) cudaFree(cw.fp8);
            (void) cudaFree(cw.scale);
            return nullptr;
        }
        if (w_q8_0 != nullptr) {
            const int64_t n_blocks = (N * K) / 32;
            const unsigned grid_a = (unsigned) std::min<int64_t>(512, (n_blocks + 255) / 256);
            const unsigned grid_q = (unsigned) ((n_blocks + 7) / 8);
            amax_q8_0_kernel<<<grid_a, 256, 0, stream>>>((const uint8_t*) w_q8_0, n_blocks, d_amax);
            quant_q8_0_to_fp8_kernel<<<grid_q, 256, 0, stream>>>((const uint8_t*) w_q8_0, n_blocks, d_amax, cw.fp8, cw.scale);
        } else {
            const int64_t total = N * K;
            const unsigned grid_a = (unsigned) std::min<int64_t>(512, (total + 255) / 256);
            const unsigned grid_q = (unsigned) std::min<int64_t>(2048, (total + 255) / 256);
            if (w_is_bf16) {
                amax_16_kernel<true><<<grid_a, 256, 0, stream>>>(w_16, total, d_amax);
                quant_16_to_fp8_kernel<true><<<grid_q, 256, 0, stream>>>(w_16, total, d_amax, cw.fp8, cw.scale);
            } else {
                amax_16_kernel<false><<<grid_a, 256, 0, stream>>>(w_16, total, d_amax);
                quant_16_to_fp8_kernel<false><<<grid_q, 256, 0, stream>>>(w_16, total, d_amax, cw.fp8, cw.scale);
            }
        }
        cw.N = N;
        cw.K = K;
        cw.type = ggml_type;
        auto [ins, _] = w_cache.emplace(key, cw);
        w_cache_bytes += bytes;
        return &ins->second;
    }

    bool run_fp8(const uint16_t* X, bool x_is_bf16, uint64_t x_epoch,
                 const void* w_key, int ggml_type, const void* w_q8_0, const uint16_t* w_16, bool w_is_bf16,
                 float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t stream) {
        if (!inited || failed) return false;
        if (T < min_t_threshold() || N < 1024 || K < 1024) return false;
        if ((T & 15) != 0 || (N & 15) != 0 || (K & 15) != 0) return false;
        if (ldy != 0 && ldy != N) return false;
        if (w_key == nullptr) return false;

        const ShapeKey skey{N, T, K};
        auto ai = algos.find(skey);
        if (ai != algos.end() && !ai->second.ok) return false;   // no FP8 algorithm for this shape: nothing is quantized

        const CachedWeight* cw = get_or_cache_weight(w_key, ggml_type, w_q8_0, w_16, w_is_bf16, N, K, stream);
        if (cw == nullptr) return false;
        if (!ensure_x(X, x_is_bf16, x_epoch, T, K, stream)) return false;

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;   // made only for a shape the heuristic has not answered yet
        auto cleanup = [&] {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (layC) cublasLtMatrixLayoutDestroy(layC);
            if (layB) cublasLtMatrixLayoutDestroy(layB);
            if (layA) cublasLtMatrixLayoutDestroy(layA);
            if (desc) cublasLtMatmulDescDestroy(desc);
        };

        const cublasOperation_t opA = CUBLAS_OP_T;
        const cublasOperation_t opB = CUBLAS_OP_N;
        const float* a_scale = cw->scale;
        const float* b_scale = d_x_scale;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) N, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, (uint64_t) N, (uint64_t) T, N) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return false;
        }

        if (ai == algos.end()) {
            // The first product of this shape: ask the heuristic (with the scale pointers and layouts of the real
            // product, as before) and keep its answer, a refusal included.
            CachedAlgo ca{};
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
                returned > 0) {
                ca.ok = true;
                ca.algo = heur.algo;
            }
            ai = algos.emplace(skey, ca).first;
            if (!ca.ok) {
                cleanup();
                return false;
            }
        }

        const float alpha = 1.0f;
        const cublasStatus_t st = cublasLtMatmul(lt, desc, &alpha, cw->fp8, layA, x_fp8, layB, &beta, Y, layC, Y, layC,
                                                 &ai->second.algo, ws, ws_bytes, stream);
        cleanup();
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "strata prefill: Ada sm_89 native FP8 (E4M3) cuBLASLt dense prefill active "
                                 "(STRATA_RTX40_Q4_FP8=0 or STRATA_RTX40_Q4_EXACT=1 for bit-exact unlocked FP16)\n");
        }
        return true;
    }
};

}  // namespace strata::prefill::ada_fp8

#endif  // !__HIPCC__ && STRATA_CUBLASLT_MXFP8
