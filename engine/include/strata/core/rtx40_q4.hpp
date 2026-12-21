// Copyright (c) 2026 Dexloom & Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/rtx40_q4.hpp - Per-device NVIDIA Ada Lovelace (sm_89: RTX 4090 / 4090-48GB / RTX 6000 Ada)
// switch for Qwen4-35B-A3B (q4_lite) optimizations.
//
// In q4_lite CUDA builds on discrete sm_89 cards (>= 24 SMs, >= 7 GiB VRAM):
//   STRATA_RTX40_Q4 unset / 1       ON by default in fast mode (unless STRATA_SM89_PERF=0, STRATA_Q4_OPT=0, or STRATA_DEFAULTS=026)
//   STRATA_RTX40_Q4=0               OFF: stock 0.2.36 behavior byte-for-byte
//   STRATA_RTX40_Q4_EXACT=1         EXACT mode (0-ULP bit-exact optimizations only; disables lossy paths like Ada FP8 prefill)
//   STRATA_EXACT=1                  same as STRATA_RTX40_Q4_EXACT=1
//
// High-VRAM (48 GB modded RTX 4090 / RTX 6000 Ada, >= 32 GiB):
//   rtx40_q4_high_vram() unlocks zero-PCIe residency (VRAM-resident embeddings, W16/FP8 dense weight cache, L2 prefetch,
//   and VRAM PLE table eligibility).
#pragma once

#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/q4_opt.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(HIP_VERSION) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_ENABLE_HIP) && !defined(GGML_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_USE_SYCL) && !defined(STRATA_ENABLE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    !defined(STRATA_GPU_METAL) && \
    (defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION))
#define STRATA_RTX40_Q4_CUDA_RUNTIME 1
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#else
#define STRATA_RTX40_Q4_CUDA_RUNTIME 0
#endif

namespace strata::core {

inline constexpr uint64_t kRtx40GiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kRtx40MinVramBytes = 7ULL * kRtx40GiB;
inline constexpr uint64_t kRtx40HighVramBytes = 32ULL * kRtx40GiB;
inline constexpr int kRtx40MinSmCount = 24;

inline bool rtx40_q4_env_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

inline bool rtx40_q4_env_sub(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return rtx40_q4_env_truthy(v);
}

inline int rtx40_q4_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return std::atoi(v);
}

struct Rtx40Request {
    int mode;           // 0 = off, 1 = exact, 2 = fast
    bool explicit_req;
};

inline Rtx40Request rtx40_q4_resolve(const char* q, const char* ex, const char* global_ex,
                                     const char* sm89_perf, bool q4_opt, bool defaults026) {
    const bool q_set = q != nullptr && q[0] != '\0';
    const bool ex_set = ex != nullptr && ex[0] != '\0';
    const bool gex_on = global_ex != nullptr && rtx40_q4_env_truthy(global_ex);
    if (defaults026 || !q4_opt) return {0, q_set || ex_set};
    if (sm89_perf != nullptr && sm89_perf[0] == '0') return {0, q_set || ex_set};
    if (q_set && !rtx40_q4_env_truthy(q)) return {0, true};
    if ((ex_set && rtx40_q4_env_truthy(ex)) || gex_on) return {1, true};
    // Default ON in q4_lite CUDA builds on sm_89 unless explicitly disabled.
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    return {2, q_set};
#else
    return {0, q_set};
#endif
}

/// The request as the environment gives it at this moment.  nv_default_env (the start-up table) reads it this way:
/// its test changes STRATA_RTX40_Q4 between calls.
inline Rtx40Request rtx40_q4_request_now() {
    const char* d = std::getenv("STRATA_DEFAULTS");
    const bool defaults026 = (d != nullptr && d[0] == '0' && d[1] == '2' && d[2] == '6' && d[3] == '\0');
    return rtx40_q4_resolve(
        std::getenv("STRATA_RTX40_Q4"),
        std::getenv("STRATA_RTX40_Q4_EXACT"),
        std::getenv("STRATA_EXACT"),
        std::getenv("STRATA_SM89_PERF"),
        strata::core::q4_opt_enabled(),
        defaults026);
}

/// The request, read once (as rtx30_q4_request is): every rtx40_q4_mode / _active / _fast / _feature_* question asks
/// it, several of them once per prompt GEMM, and it was six getenv calls each time.  Nothing in the engine writes
/// these variables after start.
inline Rtx40Request rtx40_q4_request() {
    static const Rtx40Request r = rtx40_q4_request_now();
    return r;
}

inline bool rtx40_q4_env_enabled() {
    return rtx40_q4_request_now().mode != 0;
}

inline bool rtx40_card_props_ok(int major, int minor, int integrated, uint64_t total_mem, int mp_count) {
    return major == 8 && minor == 9 && integrated == 0 && mp_count >= kRtx40MinSmCount &&
           total_mem >= kRtx40MinVramBytes;
}

struct Rtx40CardInfo {
    bool ok = false;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    int l2_bytes = 0;
    int l2_persist_max_bytes = 0;
    uint64_t vram_bytes = 0;
};

namespace rtx40_detail {

inline Rtx40CardInfo probe_device(int dev) {
    Rtx40CardInfo info{};
    if (dev < 0 || dev >= 64) return info;
    static std::atomic<int> state[64]{};   // 0 = unprobed, 1 = probing, 2 = ready
    static Rtx40CardInfo cached[64]{};

    if (state[dev].load(std::memory_order_acquire) == 2) return cached[dev];

#if STRATA_RTX40_Q4_CUDA_RUNTIME
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void) cudaGetLastError();
    const int maj = got ? strata::cc_major_of(p.major) : 0;
    const int mnr = got ? strata::cc_minor_of(p.minor) : 0;
    info.major = maj;
    info.minor = mnr;
    info.sm_count = got ? p.multiProcessorCount : 0;
    info.l2_bytes = got ? p.l2CacheSize : 0;
    info.l2_persist_max_bytes = got ? p.persistingL2CacheMaxSize : 0;
    info.vram_bytes = got ? static_cast<uint64_t>(p.totalGlobalMem) : 0ULL;
    info.ok = got && rtx40_card_props_ok(maj, mnr, p.integrated, info.vram_bytes, p.multiProcessorCount);

    int exp = 0;
    if (state[dev].compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
        cached[dev] = info;
        state[dev].store(2, std::memory_order_release);
        if (info.ok && rtx40_q4_request().mode != 0) {
            std::fprintf(stderr,
                         "strata: rtx40_q4 (sm_89 Ada): device %d (%s, %d SMs, %.1f GiB VRAM, %d MiB L2, persist max %d MiB) "
                         "mode=%s (STRATA_RTX40_Q4=0 off, STRATA_RTX40_Q4_EXACT=1 exact)\n",
                         dev, p.name, info.sm_count,
                         static_cast<double>(info.vram_bytes) / static_cast<double>(kRtx40GiB),
                         info.l2_bytes / (1024 * 1024),
                         info.l2_persist_max_bytes / (1024 * 1024),
                         rtx40_q4_request().mode == 1 ? "exact" : "fast");
        }
    }
    return info;
#else
    int exp = 0;
    if (state[dev].compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
        cached[dev] = info;
        state[dev].store(2, std::memory_order_release);
    }
    return info;
#endif
}

}  // namespace rtx40_detail

inline int rtx40_q4_mode();
inline Rtx40CardInfo rtx40_q4_card_info();

inline int rtx40_q4_mode(int dev) {
    const int m = rtx40_q4_request().mode;
    if (m == 0) return 0;
    if (dev < 0) return rtx40_q4_mode();
    return rtx40_detail::probe_device(dev).ok ? m : 0;
}

inline int rtx40_q4_mode() {
    if (rtx40_q4_request().mode == 0) return 0;
#if STRATA_RTX40_Q4_CUDA_RUNTIME
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return 0;
    }
    return rtx40_detail::probe_device(dev).ok ? rtx40_q4_request().mode : 0;
#else
    return 0;
#endif
}

inline Rtx40CardInfo rtx40_q4_card_info(int dev) {
    if (rtx40_q4_request().mode == 0) return {};
    if (dev < 0) return rtx40_q4_card_info();
    return rtx40_detail::probe_device(dev);
}

inline Rtx40CardInfo rtx40_q4_card_info() {
    if (rtx40_q4_request().mode == 0) return {};
#if STRATA_RTX40_Q4_CUDA_RUNTIME
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return {};
    }
    return rtx40_detail::probe_device(dev);
#else
    return {};
#endif
}

inline bool rtx40_q4_active(int dev) { return rtx40_q4_mode(dev) != 0; }
inline bool rtx40_q4_active()        { return rtx40_q4_mode() != 0; }
inline bool rtx40_q4_exact(int dev)  { return rtx40_q4_mode(dev) == 1; }
inline bool rtx40_q4_exact()         { return rtx40_q4_mode() == 1; }
inline bool rtx40_q4_fast(int dev)   { return rtx40_q4_mode(dev) == 2; }
inline bool rtx40_q4_fast()          { return rtx40_q4_mode() == 2; }

inline bool rtx40_q4_feature_exact(const char* sub_env, bool dflt_on = true) {
    if (!rtx40_q4_active()) return false;
    return rtx40_q4_env_sub(sub_env, dflt_on);
}

inline bool rtx40_q4_feature_fast(const char* sub_env, bool dflt_on = true) {
    if (!rtx40_q4_fast()) return false;
    return rtx40_q4_env_sub(sub_env, dflt_on);
}

/// True on >= 32 GiB sm_89 cards (48 GB modded RTX 4090 / RTX 6000 Ada) where zero-PCIe residency fits easily.
inline bool rtx40_q4_high_vram(int dev = -1) {
    if (!rtx40_q4_active(dev)) return false;
    return rtx40_q4_card_info(dev).vram_bytes >= kRtx40HighVramBytes;
}

}  // namespace strata::core
