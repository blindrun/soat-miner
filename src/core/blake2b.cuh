// Blake2b-256 for CUDA devices.
//
// RFC 7693, unkeyed, 32-byte digest.
// Includes:
//   - Specialized PTX 64-bit rotations (32/24/16/63) via __byte_perm / __funnelshift_l
//   - Compile-time zero-word-omitted single-block compression b2b256_words_k<NWORDS>
//   - Round-0 constant-folded Step-1 compression (msg||nonce, 40B) for ZSCP Stage 1

#pragma once

#include <stdint.h>

#define B2B_ROUNDS 12

__device__ __constant__ uint64_t B2B_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
    0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};

static constexpr uint64_t kB2bIvHost[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
    0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};

__device__ __constant__ uint8_t B2B_SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};

static constexpr uint8_t kB2bSigma[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};

__host__ __device__ __forceinline__ uint64_t b2b_rotr64(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64 - n));
}

__device__ __forceinline__ uint64_t b2b_rotr64_32(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    return ((uint64_t)lo << 32) | (uint64_t)hi;
}

__device__ __forceinline__ uint64_t b2b_rotr64_24(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t rlo = __byte_perm(lo, hi, 0x6543);
    uint32_t rhi = __byte_perm(lo, hi, 0x2107);
    return ((uint64_t)rhi << 32) | (uint64_t)rlo;
}

__device__ __forceinline__ uint64_t b2b_rotr64_16(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t rlo = __byte_perm(lo, hi, 0x5432);
    uint32_t rhi = __byte_perm(lo, hi, 0x1076);
    return ((uint64_t)rhi << 32) | (uint64_t)rlo;
}

__device__ __forceinline__ uint64_t b2b_rotr64_63(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t rlo = __funnelshift_l(hi, lo, 1);
    uint32_t rhi = __funnelshift_l(lo, hi, 1);
    return ((uint64_t)rhi << 32) | (uint64_t)rlo;
}

#define B2B_G(a, b, c, d, x, y)        \
    do {                               \
        a = a + b + (x);               \
        d = b2b_rotr64_32(d ^ a);      \
        c = c + d;                     \
        b = b2b_rotr64_24(b ^ c);      \
        a = a + b + (y);               \
        d = b2b_rotr64_16(d ^ a);      \
        c = c + d;                     \
        b = b2b_rotr64_63(b ^ c);      \
    } while (0)

template <int NWORDS, int IDX>
__device__ __forceinline__ uint64_t b2b_word_or_zero(const uint64_t *m) {
    if constexpr (IDX < NWORDS) return m[IDX];
    else return 0ULL;
}

template <int NWORDS, int IX, int IY>
__device__ __forceinline__ void b2b_g_sparse(uint64_t &a, uint64_t &b,
                                             uint64_t &c, uint64_t &d,
                                             const uint64_t *m) {
    if constexpr (IX < NWORDS) a = a + b + m[IX];
    else a = a + b;
    d = b2b_rotr64_32(d ^ a);
    c = c + d;
    b = b2b_rotr64_24(b ^ c);
    if constexpr (IY < NWORDS) a = a + b + m[IY];
    else a = a + b;
    d = b2b_rotr64_16(d ^ a);
    c = c + d;
    b = b2b_rotr64_63(b ^ c);
}

template <int NWORDS, int R>
__device__ __forceinline__ void b2b_round_sparse(uint64_t v[16],
                                                 const uint64_t *m) {
    b2b_g_sparse<NWORDS, kB2bSigma[R][0],  kB2bSigma[R][1] >(v[0], v[4], v[8],  v[12], m);
    b2b_g_sparse<NWORDS, kB2bSigma[R][2],  kB2bSigma[R][3] >(v[1], v[5], v[9],  v[13], m);
    b2b_g_sparse<NWORDS, kB2bSigma[R][4],  kB2bSigma[R][5] >(v[2], v[6], v[10], v[14], m);
    b2b_g_sparse<NWORDS, kB2bSigma[R][6],  kB2bSigma[R][7] >(v[3], v[7], v[11], v[15], m);
    b2b_g_sparse<NWORDS, kB2bSigma[R][8],  kB2bSigma[R][9] >(v[0], v[5], v[10], v[15], m);
    b2b_g_sparse<NWORDS, kB2bSigma[R][10], kB2bSigma[R][11]>(v[1], v[6], v[11], v[12], m);
    b2b_g_sparse<NWORDS, kB2bSigma[R][12], kB2bSigma[R][13]>(v[2], v[7], v[8],  v[13], m);
    b2b_g_sparse<NWORDS, kB2bSigma[R][14], kB2bSigma[R][15]>(v[3], v[4], v[9],  v[14], m);
}

template <int NWORDS>
__device__ __forceinline__ void b2b_rounds_1_to_11(uint64_t v[16],
                                                   const uint64_t *m) {
    b2b_round_sparse<NWORDS, 1>(v, m);
    b2b_round_sparse<NWORDS, 2>(v, m);
    b2b_round_sparse<NWORDS, 3>(v, m);
    b2b_round_sparse<NWORDS, 4>(v, m);
    b2b_round_sparse<NWORDS, 5>(v, m);
    b2b_round_sparse<NWORDS, 6>(v, m);
    b2b_round_sparse<NWORDS, 7>(v, m);
    b2b_round_sparse<NWORDS, 8>(v, m);
    b2b_round_sparse<NWORDS, 9>(v, m);
    b2b_round_sparse<NWORDS, 10>(v, m);
    b2b_round_sparse<NWORDS, 11>(v, m);
}

/**
 * Full Blake2b compression for 16-word blocks (used by dataset builder).
 */
__device__ __forceinline__ void b2b_compress(uint64_t h[8], const uint64_t m[16],
                                             uint64_t t, bool last) {
    uint64_t v[16];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = h[i];
#pragma unroll
    for (int i = 0; i < 8; i++) v[8 + i] = B2B_IV[i];

    v[12] ^= t;
    if (last) v[14] = ~v[14];

    b2b_round_sparse<16, 0>(v, m);
    b2b_rounds_1_to_11<16>(v, m);

#pragma unroll
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

/** Initial state for an unkeyed 32-byte digest. */
__device__ __forceinline__ void b2b256_init(uint64_t h[8]) {
#pragma unroll
    for (int i = 0; i < 8; i++) h[i] = B2B_IV[i];
    h[0] ^= 0x01010020ULL;
}

/**
 * Compile-time sparse single-block Blake2b-256 where only m[0..NWORDS-1] are
 * non-zero. Eliminates all +0ULL additions across all 12 rounds.
 */
template <int NWORDS>
__device__ __forceinline__ void b2b256_words_k(const uint64_t *m,
                                               uint64_t byte_len,
                                               uint64_t out_h[4]) {
    uint64_t v[16];
    v[0] = B2B_IV[0] ^ 0x01010020ULL;
#pragma unroll
    for (int i = 1; i < 8; i++) v[i] = B2B_IV[i];
#pragma unroll
    for (int i = 0; i < 8; i++) v[8 + i] = B2B_IV[i];

    v[12] ^= byte_len;
    v[14] = ~v[14];

    b2b_round_sparse<NWORDS, 0>(v, m);
    b2b_rounds_1_to_11<NWORDS>(v, m);

    out_h[0] = (B2B_IV[0] ^ 0x01010020ULL) ^ v[0] ^ v[8];
    out_h[1] = B2B_IV[1] ^ v[1] ^ v[9];
    out_h[2] = B2B_IV[2] ^ v[2] ^ v[10];
    out_h[3] = B2B_IV[3] ^ v[3] ^ v[11];
}

/**
 * Host-precomputed Round-0 constant columns (col 0, col 1, col 3) for Step 1
 * H(msg[32] || nonce[8]) = 40 bytes. Constant across all nonces in a block!
 */
struct B2bStep1Precomp {
    uint64_t v0, v4, v8, v12;   // col 0 after G(m0, m1)
    uint64_t v1, v5, v9, v13;   // col 1 after G(m2, m3)
    uint64_t v3, v7, v11, v15;  // col 3 after G(0, 0)
};

__host__ __device__ __forceinline__ void b2b_g_host(uint64_t &a, uint64_t &b,
                                                    uint64_t &c, uint64_t &d,
                                                    uint64_t x, uint64_t y) {
    a = a + b + x;
    d = b2b_rotr64(d ^ a, 32);
    c = c + d;
    b = b2b_rotr64(b ^ c, 24);
    a = a + b + y;
    d = b2b_rotr64(d ^ a, 16);
    c = c + d;
    b = b2b_rotr64(b ^ c, 63);
}

__host__ __device__ __forceinline__ B2bStep1Precomp
b2b_make_step1_precomp(const uint64_t msg_w[4]) {
    constexpr uint64_t iv0 = 0x6a09e667f3bcc908ULL;
    constexpr uint64_t iv1 = 0xbb67ae8584caa73bULL;
    constexpr uint64_t iv3 = 0xa54ff53a5f1d36f1ULL;
    constexpr uint64_t iv4 = 0x510e527fade682d1ULL;
    constexpr uint64_t iv5 = 0x9b05688c2b3e6c1fULL;
    constexpr uint64_t iv7 = 0x5be0cd19137e2179ULL;

    B2bStep1Precomp p;
    p.v0  = iv0 ^ 0x01010020ULL;
    p.v4  = iv4;
    p.v8  = iv0;
    p.v12 = iv4 ^ 40ULL;
    b2b_g_host(p.v0, p.v4, p.v8, p.v12, msg_w[0], msg_w[1]);

    p.v1  = iv1;
    p.v5  = iv5;
    p.v9  = iv1;
    p.v13 = iv5;
    b2b_g_host(p.v1, p.v5, p.v9, p.v13, msg_w[2], msg_w[3]);

    p.v3  = iv3;
    p.v7  = iv7;
    p.v11 = iv3;
    p.v15 = iv7;
    b2b_g_host(p.v3, p.v7, p.v11, p.v15, 0ULL, 0ULL);
    return p;
}

/**
 * Ultra-fast Step-1 hash returning ONLY h[3] (needed for prei8 = bswap64(h[3])).
 * Reuses precomputed Round-0 columns 0, 1, 3 and omits all 11 zero words m[5..15].
 */
__device__ __forceinline__ uint64_t b2b256_step1_h3(const B2bStep1Precomp &p,
                                                    const uint64_t msg_w[4],
                                                    uint64_t nb) {
    uint64_t m[5] = {msg_w[0], msg_w[1], msg_w[2], msg_w[3], nb};
    uint64_t v[16];
    v[0] = p.v0;   v[4] = p.v4;   v[8]  = p.v8;   v[12] = p.v12;
    v[1] = p.v1;   v[5] = p.v5;   v[9]  = p.v9;   v[13] = p.v13;
    v[2] = B2B_IV[2];
    v[6] = B2B_IV[6];
    v[10] = B2B_IV[2];
    v[14] = ~B2B_IV[6];
    v[3] = p.v3;   v[7] = p.v7;   v[11] = p.v11;  v[15] = p.v15;

    // Only col 2 of Round 0 depends on nonce (m[4] = nb, m[5] = 0)
    b2b_g_sparse<5, 4, 5>(v[2], v[6], v[10], v[14], m);

    // Round 0 diagonals: sigma[0][8..15] = 8..15, all >= 5 (zero message words!)
    b2b_g_sparse<5, 8,  9 >(v[0], v[5], v[10], v[15], m);
    b2b_g_sparse<5, 10, 11>(v[1], v[6], v[11], v[12], m);
    b2b_g_sparse<5, 12, 13>(v[2], v[7], v[8],  v[13], m);
    b2b_g_sparse<5, 14, 15>(v[3], v[4], v[9],  v[14], m);

    // Rounds 1..11 with compile-time omission of m[5..15]
    b2b_rounds_1_to_11<5>(v, m);

    return B2B_IV[3] ^ v[3] ^ v[11];
}

/** Backwards-compatible short-message helper used by test_blake2b.cu. */
template <uint32_t LEN>
__device__ __forceinline__ void b2b256_short(const uint8_t *in, uint8_t out[32]) {
    static_assert(LEN <= 128, "single-block helper only");

    uint64_t h[8];
    b2b256_init(h);

    uint64_t m[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t w = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t idx = i * 8 + j;
            if (idx < LEN) w |= ((uint64_t)in[idx]) << (8 * j);
        }
        m[i] = w;
    }

    b2b_compress(h, m, LEN, true);

#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) out[i * 8 + j] = (uint8_t)(h[i] >> (8 * j));
}
