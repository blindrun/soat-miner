// Adaptive L2-Split / H-ZSCP Autolykos v2 CUDA Kernels - Cypherpunk Lab
//
// Three-regime consensus-preserving architecture for modern GPUs (e.g. 8 GB
// Blackwell/Ada laptops under Windows WDDM where full 7.47+ GiB datasets spill
// into slow 64 KB WDDM page-faulted shared memory):
//
//   Regime 0 (Full VRAM, n_vram == N):
//     Division-free Lemire/Barrett Fastmod + Round-0 constant-folded & sparse
//     Blake2b-256 + PTX 8x-u32 hardware carry chain + 64-reg high-occupancy
//     streaming gather (__ldcs).
//
//   Regime 1 (Asymmetric L2-Pinned Split-VRAM, 0 < tail <= 6.5%):
//     Splits dataset into dedicated GDDR7 [0, n_vram) + Zero-Copy Pinned DDR5
//     [n_vram, N) with ZERO WDDM 64 KB page faults. Uses asymmetric cache hints
//     (__ldcs evict-first on GDDR7, __ldca cache-all on DDR5 tail) paired with
//     a hardware Persisting L2 Cache Window pinned exclusively to the DDR5 tail.
//     100% of nonces evaluated; measured >2x speedup over spilled WDDM baseline.
//
//   Regime 2 (H-ZSCP Tail-Bucketed Split-VRAM + PCIe-First Overlap, tail > 6.5%):
//     For strict low-VRAM budgets or future >8 GiB 2027+ Ergo epochs. Stage 1
//     drops i0 >= n_vram at 0 reads and drops heavy-tail nonces (k > K_MAX)
//     before any of the 32 reads, compacting k=0..K_MAX survivors into separate
//     warp-homogeneous buckets via warp-aggregated atomics. Stage 2 runs k=0 on
//     pure GDDR7 and runs k=1..K_MAX with PCIe-First latency hiding (pre-issuing
//     tail __ldca loads at T=0 behind all 29-31 GDDR7 __ldcs reads).
//
// Consensus guarantee: Every evaluated nonce computes the 100% bit-exact Ergo
// Autolykos v2 hit; reported hashrate counts ONLY fully-evaluated valid nonces.

#pragma once

#include "autolykos.cuh"

/** A candidate the kernel found; the host re-verifies before submitting. */
struct AlSolution {
    uint64_t nonce;
    uint64_t hit[4];  // limb[0] least significant
};

/** Compact bucketed survivor records for Regime 2 (H-ZSCP). */
struct AlSurvK0 {
    uint64_t nonce;
    uint64_t h[4];
};

struct AlSurvK1 {
    uint64_t nonce;
    uint64_t h[4];
    uint32_t t0;
    uint32_t skip_mask;
};

struct AlSurvK2 {
    uint64_t nonce;
    uint64_t h[4];
    uint32_t t0;
    uint32_t t1;
    uint32_t skip_mask;
    uint32_t pad;
};

struct AlSurvK3 {
    uint64_t nonce;
    uint64_t h[4];
    uint32_t t0;
    uint32_t t1;
    uint32_t t2;
    uint32_t skip_mask;
};

/** Precomputed reciprocal constants for exact division-free modulo N (2 <= N < 2^31). */
struct AlFastMod {
    uint32_t N;
    uint64_t c32;  // UINT64_MAX / N + 1 (Lemire exact 32-bit fastmod)
    uint64_t m64;  // UINT64_MAX / N     (Barrett multiplier for reduced 64-bit)
};

__host__ __device__ __forceinline__ AlFastMod al_make_fastmod(uint32_t N) {
    AlFastMod fm;
    fm.N = N;
    const uint64_t max64 = 0xffffffffffffffffULL;
    fm.m64 = max64 / (uint64_t)N;
    fm.c32 = fm.m64 + 1ULL;
    return fm;
}

__device__ __forceinline__ uint32_t al_fastmod32(uint32_t v, const AlFastMod &fm) {
    uint64_t lowbits = fm.c32 * (uint64_t)v;
    return (uint32_t)__umul64hi(lowbits, (uint64_t)fm.N);
}

__device__ __forceinline__ uint32_t al_fastmod64(uint64_t v, const AlFastMod &fm) {
    uint32_t hi_mod = al_fastmod32((uint32_t)(v >> 32), fm);
    uint64_t x = ((uint64_t)hi_mod << 32) | (uint64_t)(uint32_t)v;
    uint64_t q = __umul64hi(x, fm.m64);
    uint64_t rem = x - q * (uint64_t)fm.N;
    if (rem >= (uint64_t)fm.N) rem -= (uint64_t)fm.N;
    return (uint32_t)rem;
}

__device__ __forceinline__ bool al_lt256(const uint64_t a[4], const uint64_t b[4]) {
#pragma unroll
    for (int i = 3; i >= 0; i--) {
        if (a[i] != b[i]) return a[i] < b[i];
    }
    return false;
}

/** Hardware carry-chain 256-bit add directly on raw uint4 loads. */
__device__ __forceinline__ void al_add256_u4(uint32_t acc[8], uint4 a, uint4 b) {
    asm volatile(
        "add.cc.u32   %0, %0, %8;\n\t"
        "addc.cc.u32  %1, %1, %9;\n\t"
        "addc.cc.u32  %2, %2, %10;\n\t"
        "addc.cc.u32  %3, %3, %11;\n\t"
        "addc.cc.u32  %4, %4, %12;\n\t"
        "addc.cc.u32  %5, %5, %13;\n\t"
        "addc.cc.u32  %6, %6, %14;\n\t"
        "addc.u32     %7, %7, %15;\n\t"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3]),
          "+r"(acc[4]), "+r"(acc[5]), "+r"(acc[6]), "+r"(acc[7])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w));
}

/** Step-2 digest h2[0..3] from loaded element (ea, eb) + msg_w[4] + nb (71B). */
__device__ __forceinline__ void al_step2_from_elem(uint4 ea, uint4 eb,
                                                   const uint64_t msg_w[4],
                                                   uint64_t nb,
                                                   uint64_t h2[4]) {
    const uint64_t limb0 = ((uint64_t)ea.y << 32) | (uint64_t)ea.x;
    const uint64_t limb1 = ((uint64_t)ea.w << 32) | (uint64_t)ea.z;
    const uint64_t limb2 = ((uint64_t)eb.y << 32) | (uint64_t)eb.x;
    const uint64_t limb3 = ((uint64_t)eb.w << 32) | (uint64_t)eb.z;

    const uint64_t e0 = al_bswap64(limb3);
    const uint64_t e1 = al_bswap64(limb2);
    const uint64_t e2 = al_bswap64(limb1);
    const uint64_t e3 = al_bswap64(limb0);

    uint64_t m[9];
    m[0] = (e0 >> 8) | (e1 << 56);
    m[1] = (e1 >> 8) | (e2 << 56);
    m[2] = (e2 >> 8) | (e3 << 56);
    m[3] = (e3 >> 8) | (msg_w[0] << 56);
    m[4] = (msg_w[0] >> 8) | (msg_w[1] << 56);
    m[5] = (msg_w[1] >> 8) | (msg_w[2] << 56);
    m[6] = (msg_w[2] >> 8) | (msg_w[3] << 56);
    m[7] = (msg_w[3] >> 8) | (nb << 56);
    m[8] = (nb >> 8);

    b2b256_words_k<9>(m, 71ULL, h2);
}

/** Step-2 digest reading E[i0] from pure VRAM via __ldcs. */
__device__ __forceinline__ void al_step2_digest(const uint4 * __restrict__ dataset,
                                                uint32_t i0,
                                                const uint64_t msg_w[4],
                                                uint64_t nb,
                                                uint64_t h2[4]) {
    const uint4 *p0 = dataset + (size_t)i0 * 2;
    al_step2_from_elem(__ldcs(&p0[0]), __ldcs(&p0[1]), msg_w, nb, h2);
}

/** Final 32-byte Blake2b-256 of accumulated sum -> 256-bit hit. */
__device__ __forceinline__ void al_acc_to_hit(const uint32_t acc[8],
                                              uint64_t out_hit[4]) {
    uint64_t m[4];
    m[0] = (uint64_t)al_bswap32(acc[7]) | ((uint64_t)al_bswap32(acc[6]) << 32);
    m[1] = (uint64_t)al_bswap32(acc[5]) | ((uint64_t)al_bswap32(acc[4]) << 32);
    m[2] = (uint64_t)al_bswap32(acc[3]) | ((uint64_t)al_bswap32(acc[2]) << 32);
    m[3] = (uint64_t)al_bswap32(acc[1]) | ((uint64_t)al_bswap32(acc[0]) << 32);

    uint64_t h3[4];
    b2b256_words_k<4>(m, 32ULL, h3);

    out_hit[3] = al_bswap64(h3[0]);
    out_hit[2] = al_bswap64(h3[1]);
    out_hit[1] = al_bswap64(h3[2]);
    out_hit[0] = al_bswap64(h3[3]);
}

__device__ __forceinline__ void al_record_if_win(const uint32_t acc[8],
                                                 uint64_t nonce,
                                                 const uint64_t target[4],
                                                 AlSolution *out,
                                                 uint32_t *out_count,
                                                 uint32_t max_out) {
    uint64_t hit[4];
    al_acc_to_hit(acc, hit);
    if (al_lt256(hit, target)) {
        uint32_t slot = atomicAdd(out_count, 1u);
        if (slot < max_out) {
            out[slot].nonce = nonce;
#pragma unroll
            for (int i = 0; i < 4; i++) out[slot].hit[i] = hit[i];
        }
    }
}

/** Pure-VRAM 32-element gather + PTX add256 + final 32B Blake2b. */
__device__ __forceinline__ void al_gather_and_hash(const uint4 * __restrict__ dataset,
                                                   const uint64_t h2[4],
                                                   const AlFastMod &fm,
                                                   uint64_t out_hit[4]) {
    uint32_t bw[9];
    bw[0] = al_bswap32((uint32_t)h2[0]);
    bw[1] = al_bswap32((uint32_t)(h2[0] >> 32));
    bw[2] = al_bswap32((uint32_t)h2[1]);
    bw[3] = al_bswap32((uint32_t)(h2[1] >> 32));
    bw[4] = al_bswap32((uint32_t)h2[2]);
    bw[5] = al_bswap32((uint32_t)(h2[2] >> 32));
    bw[6] = al_bswap32((uint32_t)h2[3]);
    bw[7] = al_bswap32((uint32_t)(h2[3] >> 32));
    bw[8] = bw[0];

    uint32_t acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

#pragma unroll
    for (int k = 0; k < 8; k++) {
        const uint32_t w_cur = bw[k];
        const uint32_t w_nxt = bw[k + 1];

        const uint32_t idx0 = al_fastmod32(w_cur, fm);
        const uint32_t idx1 = al_fastmod32(__funnelshift_l(w_nxt, w_cur, 8), fm);
        const uint4 *q0 = dataset + (size_t)idx0 * 2;
        const uint4 *q1 = dataset + (size_t)idx1 * 2;
        const uint4 a0 = __ldcs(&q0[0]);
        const uint4 b0 = __ldcs(&q0[1]);
        const uint4 a1 = __ldcs(&q1[0]);
        const uint4 b1 = __ldcs(&q1[1]);
        al_add256_u4(acc, a0, b0);
        al_add256_u4(acc, a1, b1);

        const uint32_t idx2 = al_fastmod32(__funnelshift_l(w_nxt, w_cur, 16), fm);
        const uint32_t idx3 = al_fastmod32(__funnelshift_l(w_nxt, w_cur, 24), fm);
        const uint4 *q2 = dataset + (size_t)idx2 * 2;
        const uint4 *q3 = dataset + (size_t)idx3 * 2;
        const uint4 a2 = __ldcs(&q2[0]);
        const uint4 b2 = __ldcs(&q2[1]);
        const uint4 a3 = __ldcs(&q3[0]);
        const uint4 b3 = __ldcs(&q3[1]);
        al_add256_u4(acc, a2, b2);
        al_add256_u4(acc, a3, b3);
    }

    al_acc_to_hit(acc, out_hit);
}

// ---------------- Regime 0: Full-VRAM Fast Path ----------------------------

__device__ __forceinline__ void al_hit_fast(const uint4 * __restrict__ dataset,
                                            const uint64_t msg_w[4],
                                            const B2bStep1Precomp &precomp,
                                            uint64_t nonce,
                                            const AlFastMod &fm,
                                            uint64_t out_hit[4]) {
    const uint64_t nb = al_bswap64(nonce);
    const uint64_t h1_3 = b2b256_step1_h3(precomp, msg_w, nb);
    const uint32_t i0 = al_fastmod64(al_bswap64(h1_3), fm);
    uint64_t h2[4];
    al_step2_digest(dataset, i0, msg_w, nb, h2);
    al_gather_and_hash(dataset, h2, fm, out_hit);
}

/** Backwards-compatible wrapper used by tests/test_hit.cu and al_verify_one. */
__device__ __forceinline__ void al_hit(const uint4 *dataset, const uint8_t msg[32],
                                       uint64_t nonce, uint32_t N, uint32_t /*height*/,
                                       uint64_t out_hit[4]) {
    uint64_t msg_w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t w = 0ULL;
#pragma unroll
        for (int j = 0; j < 8; j++) w |= ((uint64_t)msg[i * 8 + j]) << (8 * j);
        msg_w[i] = w;
    }
    const AlFastMod fm = al_make_fastmod(N);
    const B2bStep1Precomp precomp = b2b_make_step1_precomp(msg_w);
    al_hit_fast(dataset, msg_w, precomp, nonce, fm, out_hit);
}

__global__ __launch_bounds__(256, 4) void al_search_fast(
    const uint4 * __restrict__ dataset, const uint64_t * __restrict__ msg_w_in,
    B2bStep1Precomp precomp, uint64_t base_nonce, AlFastMod fm,
    const uint64_t * __restrict__ target_in, AlSolution *out,
    uint32_t *out_count, uint32_t max_out) {
    __shared__ uint64_t s_msg[4];
    __shared__ uint64_t s_target[4];
    if (threadIdx.x < 4) {
        s_msg[threadIdx.x] = msg_w_in[threadIdx.x];
        s_target[threadIdx.x] = target_in[threadIdx.x];
    }
    __syncthreads();

    const uint64_t nonce = base_nonce + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t msg_w[4];
    uint64_t target[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        msg_w[i] = s_msg[i];
        target[i] = s_target[i];
    }

    uint64_t hit[4];
    al_hit_fast(dataset, msg_w, precomp, nonce, fm, hit);

    if (al_lt256(hit, target)) {
        uint32_t slot = atomicAdd(out_count, 1u);
        if (slot < max_out) {
            out[slot].nonce = nonce;
#pragma unroll
            for (int i = 0; i < 4; i++) out[slot].hit[i] = hit[i];
        }
    }
}

// ---------------- Regime 1: Asymmetric L2-Pinned Split-VRAM ----------------

/**
 * High-occupancy (64 regs, 4 blocks/SM) single-pass split-VRAM search.
 * Evaluates 100% of nonces with a separate host allocation:
 *   - idx < n_vram : dedicated GDDR7 via __ldcs (evict-first, no L2 pollution)
 *   - idx >= n_vram: Zero-Copy Pinned DDR5 via __ldca (hits Persisting L2 Window)
 */
__global__ __launch_bounds__(256, 4) void al_search_l2split(
    const uint4 * __restrict__ ds_vram, const uint4 * __restrict__ ds_host,
    uint32_t n_vram, const uint64_t * __restrict__ msg_w_in,
    B2bStep1Precomp precomp, uint64_t base_nonce, AlFastMod fm,
    const uint64_t * __restrict__ target_in, AlSolution *out,
    uint32_t *out_count, uint32_t max_out) {
    __shared__ uint64_t s_msg[4];
    __shared__ uint64_t s_target[4];
    if (threadIdx.x < 4) {
        s_msg[threadIdx.x] = msg_w_in[threadIdx.x];
        s_target[threadIdx.x] = target_in[threadIdx.x];
    }
    __syncthreads();

    uint64_t msg_w[4], target[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        msg_w[i] = s_msg[i];
        target[i] = s_target[i];
    }

    const uint64_t nonce = base_nonce + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nb = al_bswap64(nonce);
    const uint32_t i0 = al_fastmod64(al_bswap64(b2b256_step1_h3(precomp, msg_w, nb)), fm);

    uint4 ea, eb;
    if (i0 < n_vram) {
        const uint4 *p = ds_vram + (size_t)i0 * 2;
        ea = __ldcs(&p[0]);
        eb = __ldcs(&p[1]);
    } else {
        const uint4 *p = ds_host + (size_t)(i0 - n_vram) * 2;
        ea = __ldca(&p[0]);
        eb = __ldca(&p[1]);
    }

    uint64_t h2[4];
    al_step2_from_elem(ea, eb, msg_w, nb, h2);

    uint32_t bw[9];
    bw[0] = al_bswap32((uint32_t)h2[0]);
    bw[1] = al_bswap32((uint32_t)(h2[0] >> 32));
    bw[2] = al_bswap32((uint32_t)h2[1]);
    bw[3] = al_bswap32((uint32_t)(h2[1] >> 32));
    bw[4] = al_bswap32((uint32_t)h2[2]);
    bw[5] = al_bswap32((uint32_t)(h2[2] >> 32));
    bw[6] = al_bswap32((uint32_t)h2[3]);
    bw[7] = al_bswap32((uint32_t)(h2[3] >> 32));
    bw[8] = bw[0];

    uint32_t acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const uint32_t w_cur = bw[k];
        const uint32_t w_nxt = bw[k + 1];
        const uint32_t idxs[4] = {
            al_fastmod32(w_cur, fm),
            al_fastmod32(__funnelshift_l(w_nxt, w_cur, 8), fm),
            al_fastmod32(__funnelshift_l(w_nxt, w_cur, 16), fm),
            al_fastmod32(__funnelshift_l(w_nxt, w_cur, 24), fm)
        };
#pragma unroll
        for (int r = 0; r < 4; r++) {
            uint4 a, b;
            if (idxs[r] < n_vram) {
                const uint4 *q = ds_vram + (size_t)idxs[r] * 2;
                a = __ldcs(&q[0]);
                b = __ldcs(&q[1]);
            } else {
                const uint4 *q = ds_host + (size_t)(idxs[r] - n_vram) * 2;
                a = __ldca(&q[0]);
                b = __ldca(&q[1]);
            }
            al_add256_u4(acc, a, b);
        }
    }

    al_record_if_win(acc, nonce, target, out, out_count, max_out);
}

// ---------------- Regime 2: H-ZSCP Tail-Bucketed + PCIe-First Overlap ------

template<int K_MAX>
__global__ __launch_bounds__(256, 4) void al_hzscp_filter(
    const uint4 * __restrict__ ds_vram,
    const uint64_t * __restrict__ msg_w_in,
    B2bStep1Precomp precomp,
    uint64_t base_nonce,
    AlFastMod fm,
    uint32_t n_vram,
    AlSurvK0 * __restrict__ b0, uint32_t * __restrict__ c0, uint32_t max0,
    AlSurvK1 * __restrict__ b1, uint32_t * __restrict__ c1, uint32_t max1,
    AlSurvK2 * __restrict__ b2, uint32_t * __restrict__ c2, uint32_t max2,
    AlSurvK3 * __restrict__ b3, uint32_t * __restrict__ c3, uint32_t max3) {
    __shared__ uint64_t s_msg[4];
    if (threadIdx.x < 4) s_msg[threadIdx.x] = msg_w_in[threadIdx.x];
    __syncthreads();

    uint64_t msg_w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) msg_w[i] = s_msg[i];

    const uint64_t nonce = base_nonce + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nb = al_bswap64(nonce);

    const uint64_t h1_3 = b2b256_step1_h3(precomp, msg_w, nb);
    const uint32_t i0 = al_fastmod64(al_bswap64(h1_3), fm);

    int bucket = -1;
    uint64_t h2[4];
    uint32_t t0 = 0u, t1 = 0u, t2 = 0u;
    uint32_t skip_mask = 0u;
    (void)t0; (void)t1; (void)t2; (void)skip_mask;

    if (i0 < n_vram) {
        al_step2_digest(ds_vram, i0, msg_w, nb, h2);

        uint32_t bw[9];
        bw[0] = al_bswap32((uint32_t)h2[0]);
        bw[1] = al_bswap32((uint32_t)(h2[0] >> 32));
        bw[2] = al_bswap32((uint32_t)h2[1]);
        bw[3] = al_bswap32((uint32_t)(h2[1] >> 32));
        bw[4] = al_bswap32((uint32_t)h2[2]);
        bw[5] = al_bswap32((uint32_t)(h2[2] >> 32));
        bw[6] = al_bswap32((uint32_t)h2[3]);
        bw[7] = al_bswap32((uint32_t)(h2[3] >> 32));
        bw[8] = bw[0];

        int hits = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t w_cur = bw[k];
            const uint32_t w_nxt = bw[k + 1];
            const uint32_t idx[4] = {
                al_fastmod32(w_cur, fm),
                al_fastmod32(__funnelshift_l(w_nxt, w_cur, 8), fm),
                al_fastmod32(__funnelshift_l(w_nxt, w_cur, 16), fm),
                al_fastmod32(__funnelshift_l(w_nxt, w_cur, 24), fm)
            };
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if (idx[r] >= n_vram) {
                    if constexpr (K_MAX >= 1) {
                        const uint32_t off = idx[r] - n_vram;
                        if (hits == 0) t0 = off;
                        if constexpr (K_MAX >= 2) { if (hits == 1) t1 = off; }
                        if constexpr (K_MAX >= 3) { if (hits == 2) t2 = off; }
                        skip_mask |= (1u << (k * 4 + r));
                    }
                    hits++;
                }
            }
        }
        if (hits <= K_MAX) bucket = hits;
    }

    const int lane = threadIdx.x & 31;
    {
        const unsigned m0 = __ballot_sync(0xffffffffu, bucket == 0);
        if (m0) {
            const int leader = __ffs(m0) - 1;
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(c0, (uint32_t)__popc(m0));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (bucket == 0) {
                uint32_t slot = base + (uint32_t)__popc(m0 & ((1u << lane) - 1u));
                if (slot < max0) {
                    b0[slot].nonce = nonce;
                    b0[slot].h[0] = h2[0]; b0[slot].h[1] = h2[1];
                    b0[slot].h[2] = h2[2]; b0[slot].h[3] = h2[3];
                }
            }
        }
    }
    if constexpr (K_MAX >= 1) {
        const unsigned m1 = __ballot_sync(0xffffffffu, bucket == 1);
        if (m1) {
            const int leader = __ffs(m1) - 1;
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(c1, (uint32_t)__popc(m1));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (bucket == 1) {
                uint32_t slot = base + (uint32_t)__popc(m1 & ((1u << lane) - 1u));
                if (slot < max1) {
                    b1[slot].nonce = nonce;
                    b1[slot].h[0] = h2[0]; b1[slot].h[1] = h2[1];
                    b1[slot].h[2] = h2[2]; b1[slot].h[3] = h2[3];
                    b1[slot].t0 = t0;
                    b1[slot].skip_mask = skip_mask;
                }
            }
        }
    }
    if constexpr (K_MAX >= 2) {
        const unsigned m2 = __ballot_sync(0xffffffffu, bucket == 2);
        if (m2) {
            const int leader = __ffs(m2) - 1;
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(c2, (uint32_t)__popc(m2));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (bucket == 2) {
                uint32_t slot = base + (uint32_t)__popc(m2 & ((1u << lane) - 1u));
                if (slot < max2) {
                    b2[slot].nonce = nonce;
                    b2[slot].h[0] = h2[0]; b2[slot].h[1] = h2[1];
                    b2[slot].h[2] = h2[2]; b2[slot].h[3] = h2[3];
                    b2[slot].t0 = t0; b2[slot].t1 = t1;
                    b2[slot].skip_mask = skip_mask;
                }
            }
        }
    }
    if constexpr (K_MAX >= 3) {
        const unsigned m3 = __ballot_sync(0xffffffffu, bucket == 3);
        if (m3) {
            const int leader = __ffs(m3) - 1;
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(c3, (uint32_t)__popc(m3));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (bucket == 3) {
                uint32_t slot = base + (uint32_t)__popc(m3 & ((1u << lane) - 1u));
                if (slot < max3) {
                    b3[slot].nonce = nonce;
                    b3[slot].h[0] = h2[0]; b3[slot].h[1] = h2[1];
                    b3[slot].h[2] = h2[2]; b3[slot].h[3] = h2[3];
                    b3[slot].t0 = t0; b3[slot].t1 = t1; b3[slot].t2 = t2;
                    b3[slot].skip_mask = skip_mask;
                }
            }
        }
    }
}

__device__ __forceinline__ void al_gather_vram_masked(
    const uint4 * __restrict__ ds_vram, const uint64_t h2[4],
    const AlFastMod &fm, uint32_t skip_mask, uint32_t acc[8]) {
    uint32_t bw[9];
    bw[0] = al_bswap32((uint32_t)h2[0]);
    bw[1] = al_bswap32((uint32_t)(h2[0] >> 32));
    bw[2] = al_bswap32((uint32_t)h2[1]);
    bw[3] = al_bswap32((uint32_t)(h2[1] >> 32));
    bw[4] = al_bswap32((uint32_t)h2[2]);
    bw[5] = al_bswap32((uint32_t)(h2[2] >> 32));
    bw[6] = al_bswap32((uint32_t)h2[3]);
    bw[7] = al_bswap32((uint32_t)(h2[3] >> 32));
    bw[8] = bw[0];

#pragma unroll
    for (int k = 0; k < 8; k++) {
        const uint32_t w_cur = bw[k];
        const uint32_t w_nxt = bw[k + 1];
        const uint32_t m = skip_mask >> (k * 4);
        const uint32_t i0 = al_fastmod32(w_cur, fm);
        const uint32_t i1 = al_fastmod32(__funnelshift_l(w_nxt, w_cur, 8), fm);
        if (!(m & 1u)) {
            const uint4 *q = ds_vram + (size_t)i0 * 2;
            al_add256_u4(acc, __ldcs(&q[0]), __ldcs(&q[1]));
        }
        if (!(m & 2u)) {
            const uint4 *q = ds_vram + (size_t)i1 * 2;
            al_add256_u4(acc, __ldcs(&q[0]), __ldcs(&q[1]));
        }
        const uint32_t i2 = al_fastmod32(__funnelshift_l(w_nxt, w_cur, 16), fm);
        const uint32_t i3 = al_fastmod32(__funnelshift_l(w_nxt, w_cur, 24), fm);
        if (!(m & 4u)) {
            const uint4 *q = ds_vram + (size_t)i2 * 2;
            al_add256_u4(acc, __ldcs(&q[0]), __ldcs(&q[1]));
        }
        if (!(m & 8u)) {
            const uint4 *q = ds_vram + (size_t)i3 * 2;
            al_add256_u4(acc, __ldcs(&q[0]), __ldcs(&q[1]));
        }
    }
}

__global__ __launch_bounds__(256, 4) void al_hzscp_gather_k0(
    const uint4 * __restrict__ ds_vram, const AlSurvK0 * __restrict__ surv,
    uint32_t n_surv, AlFastMod fm, const uint64_t * __restrict__ target_in,
    AlSolution *out, uint32_t *out_count, uint32_t max_out) {
    __shared__ uint64_t s_target[4];
    if (threadIdx.x < 4) s_target[threadIdx.x] = target_in[threadIdx.x];
    __syncthreads();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_surv) return;
    const AlSurvK0 s = surv[tid];
    uint64_t target[4];
#pragma unroll
    for (int i = 0; i < 4; i++) target[i] = s_target[i];

    uint64_t hit[4];
    al_gather_and_hash(ds_vram, s.h, fm, hit);
    if (al_lt256(hit, target)) {
        uint32_t slot = atomicAdd(out_count, 1u);
        if (slot < max_out) {
            out[slot].nonce = s.nonce;
#pragma unroll
            for (int i = 0; i < 4; i++) out[slot].hit[i] = hit[i];
        }
    }
}

__global__ __launch_bounds__(256, 4) void al_hzscp_gather_k1(
    const uint4 * __restrict__ ds_vram, const uint4 * __restrict__ ds_host,
    const AlSurvK1 * __restrict__ surv, uint32_t n_surv, AlFastMod fm,
    const uint64_t * __restrict__ target_in,
    AlSolution *out, uint32_t *out_count, uint32_t max_out) {
    __shared__ uint64_t s_target[4];
    if (threadIdx.x < 4) s_target[threadIdx.x] = target_in[threadIdx.x];
    __syncthreads();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_surv) return;
    const AlSurvK1 s = surv[tid];

    // PCIe-First: pre-issue the 1 L2-cached tail read BEFORE the 31 GDDR7 reads
    const uint4 *ph0 = ds_host + (size_t)s.t0 * 2;
    const uint4 pa0 = __ldca(&ph0[0]);
    const uint4 pb0 = __ldca(&ph0[1]);

    uint32_t acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    al_gather_vram_masked(ds_vram, s.h, fm, s.skip_mask, acc);
    al_add256_u4(acc, pa0, pb0);

    uint64_t target[4];
#pragma unroll
    for (int i = 0; i < 4; i++) target[i] = s_target[i];
    al_record_if_win(acc, s.nonce, target, out, out_count, max_out);
}

__global__ __launch_bounds__(256, 3) void al_hzscp_gather_k2(
    const uint4 * __restrict__ ds_vram, const uint4 * __restrict__ ds_host,
    const AlSurvK2 * __restrict__ surv, uint32_t n_surv, AlFastMod fm,
    const uint64_t * __restrict__ target_in,
    AlSolution *out, uint32_t *out_count, uint32_t max_out) {
    __shared__ uint64_t s_target[4];
    if (threadIdx.x < 4) s_target[threadIdx.x] = target_in[threadIdx.x];
    __syncthreads();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_surv) return;
    const AlSurvK2 s = surv[tid];

    const uint4 *ph0 = ds_host + (size_t)s.t0 * 2;
    const uint4 *ph1 = ds_host + (size_t)s.t1 * 2;
    const uint4 pa0 = __ldca(&ph0[0]), pb0 = __ldca(&ph0[1]);
    const uint4 pa1 = __ldca(&ph1[0]), pb1 = __ldca(&ph1[1]);

    uint32_t acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    al_gather_vram_masked(ds_vram, s.h, fm, s.skip_mask, acc);
    al_add256_u4(acc, pa0, pb0);
    al_add256_u4(acc, pa1, pb1);

    uint64_t target[4];
#pragma unroll
    for (int i = 0; i < 4; i++) target[i] = s_target[i];
    al_record_if_win(acc, s.nonce, target, out, out_count, max_out);
}

__global__ __launch_bounds__(256, 3) void al_hzscp_gather_k3(
    const uint4 * __restrict__ ds_vram, const uint4 * __restrict__ ds_host,
    const AlSurvK3 * __restrict__ surv, uint32_t n_surv, AlFastMod fm,
    const uint64_t * __restrict__ target_in,
    AlSolution *out, uint32_t *out_count, uint32_t max_out) {
    __shared__ uint64_t s_target[4];
    if (threadIdx.x < 4) s_target[threadIdx.x] = target_in[threadIdx.x];
    __syncthreads();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_surv) return;
    const AlSurvK3 s = surv[tid];

    const uint4 *ph0 = ds_host + (size_t)s.t0 * 2;
    const uint4 *ph1 = ds_host + (size_t)s.t1 * 2;
    const uint4 *ph2 = ds_host + (size_t)s.t2 * 2;
    const uint4 pa0 = __ldca(&ph0[0]), pb0 = __ldca(&ph0[1]);
    const uint4 pa1 = __ldca(&ph1[0]), pb1 = __ldca(&ph1[1]);
    const uint4 pa2 = __ldca(&ph2[0]), pb2 = __ldca(&ph2[1]);

    uint32_t acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    al_gather_vram_masked(ds_vram, s.h, fm, s.skip_mask, acc);
    al_add256_u4(acc, pa0, pb0);
    al_add256_u4(acc, pa1, pb1);
    al_add256_u4(acc, pa2, pb2);

    uint64_t target[4];
#pragma unroll
    for (int i = 0; i < 4; i++) target[i] = s_target[i];
    al_record_if_win(acc, s.nonce, target, out, out_count, max_out);
}

// ---------------- Backwards-Compatible Entry Points & Verifiers ------------

/** Backwards-compatible search kernel signature for tests/test_hit.cu. */
__global__ __launch_bounds__(256, 4) void al_search(
    const uint4 *dataset, const uint8_t *msg_in, uint64_t base_nonce,
    uint32_t N, uint32_t /*height*/, const uint64_t *target_in, AlSolution *out,
    uint32_t *out_count, uint32_t max_out) {
    __shared__ uint8_t s_msg_bytes[32];
    __shared__ uint64_t s_target[4];
    __shared__ AlFastMod s_fm;
    __shared__ B2bStep1Precomp s_pre;
    if (threadIdx.x < 32) s_msg_bytes[threadIdx.x] = msg_in[threadIdx.x];
    if (threadIdx.x < 4) s_target[threadIdx.x] = target_in[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t mw[4];
        for (int i = 0; i < 4; i++) {
            uint64_t w = 0ULL;
            for (int j = 0; j < 8; j++) w |= ((uint64_t)s_msg_bytes[i * 8 + j]) << (8 * j);
            mw[i] = w;
        }
        s_fm = al_make_fastmod(N);
        s_pre = b2b_make_step1_precomp(mw);
    }
    __syncthreads();

    uint64_t msg_w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t w = 0ULL;
#pragma unroll
        for (int j = 0; j < 8; j++) w |= ((uint64_t)s_msg_bytes[i * 8 + j]) << (8 * j);
        msg_w[i] = w;
    }
    uint64_t target[4];
#pragma unroll
    for (int i = 0; i < 4; i++) target[i] = s_target[i];

    const uint64_t nonce = base_nonce + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t hit[4];
    al_hit_fast(dataset, msg_w, s_pre, nonce, s_fm, hit);

    if (al_lt256(hit, target)) {
        uint32_t slot = atomicAdd(out_count, 1u);
        if (slot < max_out) {
            out[slot].nonce = nonce;
#pragma unroll
            for (int i = 0; i < 4; i++) out[slot].hit[i] = hit[i];
        }
    }
}

/**
 * Split-aware consensus verifier: seamlessly reads from ds_vram [0, n_vram)
 * and ds_host [n_vram, N). When ds_host == nullptr, rejects indices >= n_vram.
 */
__global__ void al_verify_one_split(const uint4 *ds_vram, const uint4 *ds_host,
                                    uint32_t n_vram, const uint8_t *msg_in,
                                    uint64_t nonce, uint32_t N,
                                    uint64_t *out, uint32_t *ok_out) {
    uint64_t msg_w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t w = 0ULL;
#pragma unroll
        for (int j = 0; j < 8; j++) w |= ((uint64_t)msg_in[i * 8 + j]) << (8 * j);
        msg_w[i] = w;
    }
    const AlFastMod fm = al_make_fastmod(N);
    const B2bStep1Precomp pre = b2b_make_step1_precomp(msg_w);
    const uint64_t nb = al_bswap64(nonce);
    const uint32_t i0 = al_fastmod64(al_bswap64(b2b256_step1_h3(pre, msg_w, nb)), fm);

    uint4 ea, eb;
    if (i0 < n_vram) {
        const uint4 *p = ds_vram + (size_t)i0 * 2;
        ea = p[0]; eb = p[1];
    } else if (ds_host != nullptr) {
        const uint4 *p = ds_host + (size_t)(i0 - n_vram) * 2;
        ea = p[0]; eb = p[1];
    } else {
        *ok_out = 0u;
        return;
    }

    uint64_t h2[4];
    al_step2_from_elem(ea, eb, msg_w, nb, h2);

    uint32_t bw[9];
    bw[0] = al_bswap32((uint32_t)h2[0]);
    bw[1] = al_bswap32((uint32_t)(h2[0] >> 32));
    bw[2] = al_bswap32((uint32_t)h2[1]);
    bw[3] = al_bswap32((uint32_t)(h2[1] >> 32));
    bw[4] = al_bswap32((uint32_t)h2[2]);
    bw[5] = al_bswap32((uint32_t)(h2[2] >> 32));
    bw[6] = al_bswap32((uint32_t)h2[3]);
    bw[7] = al_bswap32((uint32_t)(h2[3] >> 32));
    bw[8] = bw[0];

    uint32_t acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (int k = 0; k < 8; k++) {
        const uint32_t w_cur = bw[k];
        const uint32_t w_nxt = bw[k + 1];
        const uint32_t idxs[4] = {
            al_fastmod32(w_cur, fm),
            al_fastmod32(__funnelshift_l(w_nxt, w_cur, 8), fm),
            al_fastmod32(__funnelshift_l(w_nxt, w_cur, 16), fm),
            al_fastmod32(__funnelshift_l(w_nxt, w_cur, 24), fm)
        };
        for (int r = 0; r < 4; r++) {
            uint4 a, b;
            if (idxs[r] < n_vram) {
                const uint4 *q = ds_vram + (size_t)idxs[r] * 2;
                a = q[0]; b = q[1];
            } else if (ds_host != nullptr) {
                const uint4 *q = ds_host + (size_t)(idxs[r] - n_vram) * 2;
                a = q[0]; b = q[1];
            } else {
                *ok_out = 0u;
                return;
            }
            al_add256_u4(acc, a, b);
        }
    }

    uint64_t hit[4];
    al_acc_to_hit(acc, hit);
#pragma unroll
    for (int i = 0; i < 4; i++) out[i] = hit[i];
    *ok_out = 1u;
}

__global__ void al_verify_one(const uint4 *dataset, const uint8_t *msg_in,
                              uint64_t nonce, uint32_t N, uint32_t height,
                              uint64_t *out) {
    uint8_t msg[32];
#pragma unroll
    for (int i = 0; i < 32; i++) msg[i] = msg_in[i];
    uint64_t hit[4];
    al_hit(dataset, msg, nonce, N, height, hit);
#pragma unroll
    for (int i = 0; i < 4; i++) out[i] = hit[i];
}
