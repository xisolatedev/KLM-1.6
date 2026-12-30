/*
 * klm_ops.c - SIMD compute kernels (AVX2+FMA+F16C, ARM64 NEON, scalar C11 fallback)
 * for Q4_0, Q5_0, Q8_0, F16, F32 matvec, row dequantization, Q8_0 KV cache ops,
 * RMSNorm, and a zero-allocation portable thread pool.
 */
#include "klm_runtime.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KLM_USE_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define KLM_USE_NEON 1
#endif

static inline void cpu_relax(void) {
#if defined(KLM_USE_AVX2)
    _mm_pause();
#elif defined(__aarch64__) || defined(__ARM_NEON)
    __asm__ __volatile__("yield");
#endif
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

/* ------------------------------------------------------------------ IEEE-754 F16 <-> F32 */
float klm_f16_to_f32(uint16_t h) {
#if defined(KLM_USE_AVX2) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

uint16_t klm_f32_to_f16(float f) {
#if defined(KLM_USE_AVX2) && defined(__F16C__)
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        return (uint16_t)(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t h = sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13);
    return (uint16_t)h;
#endif
}

float klm_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* ------------------------------------------------------------------ SIMD Horizontal Sum */
#if defined(KLM_USE_AVX2)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

/* ------------------------------------------------------------------ Dot-Product Kernels */
static float dot_f32_f32(const float *w, const float *x, uint32_t K) {
#if defined(KLM_USE_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t j = 0;
    for (; j + 16 <= K; j += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j),     _mm256_loadu_ps(x + j),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_loadu_ps(x + j + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; j + 8 <= K; j += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; j < K; j++) sum += w[j] * x[j];
    return sum;
#elif defined(KLM_USE_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t j = 0;
    for (; j + 4 <= K; j += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(w + j), vld1q_f32(x + j));
    }
    float sum = vaddvq_f32(acc);
    for (; j < K; j++) sum += w[j] * x[j];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t j = 0; j < K; j++) sum += w[j] * x[j];
    return sum;
#endif
}

static float dot_f16_f32(const uint16_t *w, const float *x, uint32_t K) {
#if defined(KLM_USE_AVX2) && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t j = 0;
    for (; j + 16 <= K; j += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + j)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + j + 8)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j),     acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + j + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; j + 8 <= K; j += 8) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + j)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; j < K; j++) sum += klm_f16_to_f32(w[j]) * x[j];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t j = 0; j < K; j++) sum += klm_f16_to_f32(w[j]) * x[j];
    return sum;
#endif
}

static float dot_bf16_f32(const uint16_t *w, const float *x, uint32_t K) {
#if defined(KLM_USE_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t j = 0;
    for (; j + 16 <= K; j += 16) {
        __m256i u0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + j))), 16);
        __m256i u1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + j + 8))), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(u0), _mm256_loadu_ps(x + j),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(u1), _mm256_loadu_ps(x + j + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; j + 8 <= K; j += 8) {
        __m256i u0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + j))), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(u0), _mm256_loadu_ps(x + j), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; j < K; j++) sum += klm_bf16_to_f32(w[j]) * x[j];
    return sum;
#elif defined(KLM_USE_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t j = 0;
    for (; j + 4 <= K; j += 4) {
        uint32x4_t u = vshlq_n_u32(vmovl_u16(vld1_u16(w + j)), 16);
        acc = vfmaq_f32(acc, vreinterpretq_f32_u32(u), vld1q_f32(x + j));
    }
    float sum = vaddvq_f32(acc);
    for (; j < K; j++) sum += klm_bf16_to_f32(w[j]) * x[j];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t j = 0; j < K; j++) sum += klm_bf16_to_f32(w[j]) * x[j];
    return sum;
#endif
}

static float dot_q8_0_f32_impl(const klm_q8_0_t *blocks, const float *x, uint32_t nblk) {
#if defined(KLM_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nblk; b++) {
        const float d = klm_f16_to_f32(blocks[b].d);
        const int8_t *qs = blocks[b].qs;
        const float *xb = x + (size_t)b * 32;
        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 0))));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8))));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 16))));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 24))));
        __m256 p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        __m256 p1 = _mm256_mul_ps(q1, _mm256_loadu_ps(xb + 8));
        p0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), p0);
        p1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), p1);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc);
    }
    return hsum256_ps(acc);
#elif defined(KLM_USE_NEON)
    float sum = 0.0f;
    for (uint32_t b = 0; b < nblk; b++) {
        float d = klm_f16_to_f32(blocks[b].d);
        const int8_t *qs = blocks[b].qs;
        const float *xb = x + (size_t)b * 32;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + j));
            float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            acc = vfmaq_f32(acc, f0, vld1q_f32(xb + j));
            acc = vfmaq_f32(acc, f1, vld1q_f32(xb + j + 4));
        }
        sum += d * vaddvq_f32(acc);
    }
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t b = 0; b < nblk; b++) {
        float d = klm_f16_to_f32(blocks[b].d);
        const int8_t *qs = blocks[b].qs;
        const float *xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 32; j++) bsum += (float)qs[j] * xb[j];
        sum += d * bsum;
    }
    return sum;
#endif
}

static float dot_q4_0_f32_impl(const klm_q4_0_t *blocks, const float *x, uint32_t nblk) {
#if defined(KLM_USE_AVX2)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8  = _mm_set1_epi8(8);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nblk; b++) {
        const float d = klm_f16_to_f32(blocks[b].d);
        const float *xb = x + (size_t)b * 32;
        __m128i raw = _mm_loadu_si128((const __m128i *)blocks[b].qs);
        __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
        __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);

        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

        __m256 p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        __m256 p1 = _mm256_mul_ps(q1, _mm256_loadu_ps(xb + 8));
        p0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), p0);
        p1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), p1);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc);
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (uint32_t b = 0; b < nblk; b++) {
        float d = klm_f16_to_f32(blocks[b].d);
        const uint8_t *qs = blocks[b].qs;
        const float *xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(qs[j] & 0x0F) - 8;
            int q1 = (int)(qs[j] >> 4)   - 8;
            bsum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        sum += d * bsum;
    }
    return sum;
#endif
}

static float dot_q5_0_f32_impl(const klm_q5_0_t *blocks, const float *x, uint32_t nblk) {
#if defined(KLM_USE_AVX2)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias16 = _mm_set1_epi8(16);
    const __m128i shuf_lo = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i shuf_hi = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m128i bitmask = _mm_setr_epi8(1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nblk; b++) {
        const float d = klm_f16_to_f32(blocks[b].d);
        const float *xb = x + (size_t)b * 32;
        uint32_t qh_u32;
        memcpy(&qh_u32, blocks[b].qh, 4);
        __m128i qh_v = _mm_cvtsi32_si128((int)qh_u32);
        __m128i hb0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh_v, shuf_lo), bitmask), bitmask), bias16);
        __m128i hb1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh_v, shuf_hi), bitmask), bitmask), bias16);

        __m128i raw = _mm_loadu_si128((const __m128i *)blocks[b].qs);
        __m128i lo  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, mask0f), hb0), bias16);
        __m128i hi  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), hb1), bias16);

        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

        __m256 p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        __m256 p1 = _mm256_mul_ps(q1, _mm256_loadu_ps(xb + 8));
        p0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), p0);
        p1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), p1);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc);
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (uint32_t b = 0; b < nblk; b++) {
        float d = klm_f16_to_f32(blocks[b].d);
        uint32_t qh;
        memcpy(&qh, blocks[b].qh, 4);
        const uint8_t *qs = blocks[b].qs;
        const float *xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; j++) {
            int h0 = (int)((qh >> j) & 1u) << 4;
            int h1 = (int)((qh >> (j + 16)) & 1u) << 4;
            int q0 = (int)((qs[j] & 0x0F) | h0) - 16;
            int q1 = (int)((qs[j] >> 4)   | h1) - 16;
            bsum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        sum += d * bsum;
    }
    return sum;
#endif
}

/* ------------------------------------------------------------------ Row Dequantization */
void klm_dequant_row(const klm_tensor_t *t, uint32_t row, float *dst) {
    uint32_t cols = (t->ndim >= 2) ? t->shape[1] : t->shape[0];
    if (t->ndim == 3) cols = t->shape[1] * t->shape[2];

    if (t->dtype == KLM_DTYPE_F32) {
        const float *src = (const float *)t->data + (size_t)row * cols;
        memcpy(dst, src, cols * sizeof(float));
    } else if (t->dtype == KLM_DTYPE_F16) {
        const uint16_t *src = (const uint16_t *)t->data + (size_t)row * cols;
        for (uint32_t i = 0; i < cols; i++) dst[i] = klm_f16_to_f32(src[i]);
    } else if (t->dtype == KLM_DTYPE_BF16) {
        const uint16_t *src = (const uint16_t *)t->data + (size_t)row * cols;
        for (uint32_t i = 0; i < cols; i++) dst[i] = klm_bf16_to_f32(src[i]);
    } else if (t->dtype == KLM_DTYPE_Q8_0) {
        uint32_t nblk = cols / 32;
        const klm_q8_0_t *blks = (const klm_q8_0_t *)t->data + (size_t)row * nblk;
        for (uint32_t b = 0; b < nblk; b++) {
            float d = klm_f16_to_f32(blks[b].d);
            for (int j = 0; j < 32; j++) dst[b * 32 + j] = d * (float)blks[b].qs[j];
        }
    } else if (t->dtype == KLM_DTYPE_Q4_0) {
        uint32_t nblk = cols / 32;
        const klm_q4_0_t *blks = (const klm_q4_0_t *)t->data + (size_t)row * nblk;
        for (uint32_t b = 0; b < nblk; b++) {
            float d = klm_f16_to_f32(blks[b].d);
            for (int j = 0; j < 16; j++) {
                dst[b * 32 + j]      = d * (float)((int)(blks[b].qs[j] & 0x0F) - 8);
                dst[b * 32 + j + 16] = d * (float)((int)(blks[b].qs[j] >> 4) - 8);
            }
        }
    } else if (t->dtype == KLM_DTYPE_Q5_0) {
        uint32_t nblk = cols / 32;
        const klm_q5_0_t *blks = (const klm_q5_0_t *)t->data + (size_t)row * nblk;
        for (uint32_t b = 0; b < nblk; b++) {
            float d = klm_f16_to_f32(blks[b].d);
            uint32_t qh;
            memcpy(&qh, blks[b].qh, 4);
            for (int j = 0; j < 16; j++) {
                int h0 = (int)((qh >> j) & 1u) << 4;
                int h1 = (int)((qh >> (j + 16)) & 1u) << 4;
                dst[b * 32 + j]      = d * (float)((int)((blks[b].qs[j] & 0x0F) | h0) - 16);
                dst[b * 32 + j + 16] = d * (float)((int)((blks[b].qs[j] >> 4)   | h1) - 16);
            }
        }
    }
}

/* ------------------------------------------------------------------ Q8_0 KV Cache Helpers */
void klm_quantize_q8_0_row(void *dst_blocks, const float *src, uint32_t n) {
    klm_q8_0_t *blks = (klm_q8_0_t *)dst_blocks;
    uint32_t nblk = n / 32;
    for (uint32_t b = 0; b < nblk; b++) {
        const float *s = src + (size_t)b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(s[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        blks[b].d = klm_f32_to_f16(d);
        float d_real = klm_f16_to_f32(blks[b].d);
        float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(s[j] * inv_d);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            blks[b].qs[j] = (int8_t)v;
        }
    }
}

float klm_dot_q8_0_f32(const void *q8_blocks, const float *x, uint32_t n) {
    return dot_q8_0_f32_impl((const klm_q8_0_t *)q8_blocks, x, n / 32);
}

void klm_axpy_q8_0_f32(float *acc, const void *q8_blocks, float alpha, uint32_t n) {
    const klm_q8_0_t *blks = (const klm_q8_0_t *)q8_blocks;
    uint32_t nblk = n / 32;
#if defined(KLM_USE_AVX2)
    for (uint32_t b = 0; b < nblk; b++) {
        __m256 ad = _mm256_set1_ps(alpha * klm_f16_to_f32(blks[b].d));
        const int8_t *qs = blks[b].qs;
        float *dst = acc + (size_t)b * 32;
        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 0))));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8))));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 16))));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 24))));
        _mm256_storeu_ps(dst + 0,  _mm256_fmadd_ps(ad, q0, _mm256_loadu_ps(dst + 0)));
        _mm256_storeu_ps(dst + 8,  _mm256_fmadd_ps(ad, q1, _mm256_loadu_ps(dst + 8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(ad, q2, _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(ad, q3, _mm256_loadu_ps(dst + 24)));
    }
#else
    for (uint32_t b = 0; b < nblk; b++) {
        float ad = alpha * klm_f16_to_f32(blks[b].d);
        const int8_t *qs = blks[b].qs;
        float *dst = acc + (size_t)b * 32;
        for (int j = 0; j < 32; j++) dst[j] += ad * (float)qs[j];
    }
#endif
}

/* ------------------------------------------------------------------ RMSNorm */
void klm_rms_norm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = dot_f32_f32(x, x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
#if defined(KLM_USE_AVX2)
        __m256 vinv = _mm256_set1_ps(inv);
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        for (; i < n; i++) out[i] = x[i] * inv * w[i];
#else
        for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
#endif
    } else {
        for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

/* ------------------------------------------------------------------ Portable Persistent Thread Pool */
#define KLM_MAX_THREADS 32

typedef struct {
    float              *y;
    const klm_tensor_t *W;
    const float        *x;
    uint32_t            rows;
    uint32_t            cols;
} matvec_job_t;

static void matvec_slice(const matvec_job_t *job, uint32_t r0, uint32_t r1) {
    const uint32_t K = job->cols;
    const uint32_t dt = job->W->dtype;
    float *y = job->y;
    const float *x = job->x;

    if (dt == KLM_DTYPE_Q4_0) {
        uint32_t nblk = K / 32;
        const klm_q4_0_t *base = (const klm_q4_0_t *)job->W->data;
        for (uint32_t r = r0; r < r1; r++) y[r] = dot_q4_0_f32_impl(base + (size_t)r * nblk, x, nblk);
    } else if (dt == KLM_DTYPE_Q5_0) {
        uint32_t nblk = K / 32;
        const klm_q5_0_t *base = (const klm_q5_0_t *)job->W->data;
        for (uint32_t r = r0; r < r1; r++) y[r] = dot_q5_0_f32_impl(base + (size_t)r * nblk, x, nblk);
    } else if (dt == KLM_DTYPE_Q8_0) {
        uint32_t nblk = K / 32;
        const klm_q8_0_t *base = (const klm_q8_0_t *)job->W->data;
        for (uint32_t r = r0; r < r1; r++) y[r] = dot_q8_0_f32_impl(base + (size_t)r * nblk, x, nblk);
    } else if (dt == KLM_DTYPE_F16) {
        const uint16_t *base = (const uint16_t *)job->W->data;
        for (uint32_t r = r0; r < r1; r++) y[r] = dot_f16_f32(base + (size_t)r * K, x, K);
    } else if (dt == KLM_DTYPE_BF16) {
        const uint16_t *base = (const uint16_t *)job->W->data;
        for (uint32_t r = r0; r < r1; r++) y[r] = dot_bf16_f32(base + (size_t)r * K, x, K);
    } else if (dt == KLM_DTYPE_F32) {
        const float *base = (const float *)job->W->data;
        for (uint32_t r = r0; r < r1; r++) y[r] = dot_f32_f32(base + (size_t)r * K, x, K);
    }
}

typedef struct {
    int                  n_threads;
    int                  n_workers;
    bool                 initialized;
    atomic_bool          shutdown;
    atomic_uint_fast64_t generation;
    atomic_int           done_count;
    atomic_int           sleeping;
    matvec_job_t         job;
    klm_pfor_fn          pfor_fn;
    void                *pfor_ctx;
    uint32_t             pfor_count;
#ifdef _WIN32
    CRITICAL_SECTION   mu;
    CONDITION_VARIABLE cv_start;
    HANDLE             threads[KLM_MAX_THREADS];
#else
    pthread_mutex_t    mu;
    pthread_cond_t     cv_start;
    pthread_t          threads[KLM_MAX_THREADS];
#endif
    int                worker_ids[KLM_MAX_THREADS];
} klm_pool_t;

static klm_pool_t g_pool = { .n_threads = 0, .n_workers = 0, .initialized = false };

int klm_default_threads(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    if (n > 2) n = n / 2; /* physical core estimate on HT CPUs */
    if (n < 1) n = 1;
    if (n > KLM_MAX_THREADS) n = KLM_MAX_THREADS;
    return n;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 2) n = n / 2;
    if (n < 1) n = 1;
    if (n > KLM_MAX_THREADS) n = KLM_MAX_THREADS;
    return (int)n;
#endif
}

#ifdef _WIN32
static DWORD WINAPI pool_worker(LPVOID arg) {
#else
static void *pool_worker(void *arg) {
#endif
    int tid = *(int *)arg; /* 1 .. n_workers */
    uint64_t my_gen = 0;

    for (;;) {
        uint64_t cur_gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire);
        if (cur_gen == my_gen) {
            /* Brief spin-wait avoids OS kernel sleep/wake overhead between matvecs (~160/token) */
            for (int spin = 0; spin < 8192; spin++) {
                cur_gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire);
                if (cur_gen != my_gen || atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) break;
                cpu_relax();
            }
        }
        if (cur_gen == my_gen && !atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) {
#ifdef _WIN32
            EnterCriticalSection(&g_pool.mu);
            atomic_fetch_add_explicit(&g_pool.sleeping, 1, memory_order_seq_cst);
            while (!atomic_load_explicit(&g_pool.shutdown, memory_order_seq_cst) &&
                   atomic_load_explicit(&g_pool.generation, memory_order_seq_cst) == my_gen) {
                SleepConditionVariableCS(&g_pool.cv_start, &g_pool.mu, 10);
            }
            atomic_fetch_sub_explicit(&g_pool.sleeping, 1, memory_order_seq_cst);
            LeaveCriticalSection(&g_pool.mu);
#else
            pthread_mutex_lock(&g_pool.mu);
            atomic_fetch_add_explicit(&g_pool.sleeping, 1, memory_order_seq_cst);
            while (!atomic_load_explicit(&g_pool.shutdown, memory_order_seq_cst) &&
                   atomic_load_explicit(&g_pool.generation, memory_order_seq_cst) == my_gen) {
                pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
            }
            atomic_fetch_sub_explicit(&g_pool.sleeping, 1, memory_order_seq_cst);
            pthread_mutex_unlock(&g_pool.mu);
#endif
            cur_gen = atomic_load_explicit(&g_pool.generation, memory_order_seq_cst);
        }
        if (atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) break;

        my_gen = cur_gen;
        int nt = g_pool.n_threads;
        if (g_pool.pfor_fn) {
            klm_pfor_fn pfn = g_pool.pfor_fn;
            void *pctx = g_pool.pfor_ctx;
            uint32_t pcnt = g_pool.pfor_count;
            uint32_t i0 = (uint32_t)(((uint64_t)pcnt * (uint64_t)tid) / (uint64_t)nt);
            uint32_t i1 = (uint32_t)(((uint64_t)pcnt * (uint64_t)(tid + 1)) / (uint64_t)nt);
            if (i0 < i1) pfn(i0, i1, pctx);
        } else {
            matvec_job_t job = g_pool.job;
            uint32_t r0 = (uint32_t)(((uint64_t)job.rows * (uint64_t)tid) / (uint64_t)nt);
            uint32_t r1 = (uint32_t)(((uint64_t)job.rows * (uint64_t)(tid + 1)) / (uint64_t)nt);
            if (r0 < r1) matvec_slice(&job, r0, r1);
        }

        atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static void pool_ensure_init(void) {
    if (g_pool.n_threads <= 0) g_pool.n_threads = klm_default_threads();
    if (g_pool.initialized || g_pool.n_threads <= 1) return;

    g_pool.n_workers = g_pool.n_threads - 1;
    atomic_init(&g_pool.shutdown, false);
    atomic_init(&g_pool.generation, 0);
    atomic_init(&g_pool.done_count, 0);
    atomic_init(&g_pool.sleeping, 0);
#ifdef _WIN32
    InitializeCriticalSection(&g_pool.mu);
    InitializeConditionVariable(&g_pool.cv_start);
    for (int i = 0; i < g_pool.n_workers; i++) {
        g_pool.worker_ids[i] = i + 1;
        g_pool.threads[i] = CreateThread(NULL, 65536, pool_worker, &g_pool.worker_ids[i], 0, NULL);
    }
#else
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    for (int i = 0; i < g_pool.n_workers; i++) {
        g_pool.worker_ids[i] = i + 1;
        pthread_create(&g_pool.threads[i], NULL, pool_worker, &g_pool.worker_ids[i]);
    }
#endif
    g_pool.initialized = true;
}

void klm_ops_shutdown(void) {
    if (!g_pool.initialized) return;
#ifdef _WIN32
    EnterCriticalSection(&g_pool.mu);
    atomic_store_explicit(&g_pool.shutdown, true, memory_order_release);
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.mu);
    WaitForMultipleObjects((DWORD)g_pool.n_workers, g_pool.threads, TRUE, INFINITE);
    for (int i = 0; i < g_pool.n_workers; i++) CloseHandle(g_pool.threads[i]);
    DeleteCriticalSection(&g_pool.mu);
#else
    pthread_mutex_lock(&g_pool.mu);
    atomic_store_explicit(&g_pool.shutdown, true, memory_order_release);
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 0; i < g_pool.n_workers; i++) pthread_join(g_pool.threads[i], NULL);
    pthread_mutex_destroy(&g_pool.mu);
    pthread_cond_destroy(&g_pool.cv_start);
#endif
    g_pool.initialized = false;
    g_pool.n_workers   = 0;
}

void klm_set_num_threads(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > KLM_MAX_THREADS) n_threads = KLM_MAX_THREADS;
    if (g_pool.initialized && g_pool.n_threads != n_threads) {
        klm_ops_shutdown();
    }
    g_pool.n_threads = n_threads;
}

int klm_get_num_threads(void) {
    if (g_pool.n_threads <= 0) g_pool.n_threads = klm_default_threads();
    return g_pool.n_threads;
}

void klm_parallel_for(uint32_t count, klm_pfor_fn fn, void *ctx) {
    if (!fn || count == 0) return;
    pool_ensure_init();
    if (!g_pool.initialized || count < 2) {
        fn(0, count, ctx);
        return;
    }
    g_pool.pfor_fn    = fn;
    g_pool.pfor_ctx   = ctx;
    g_pool.pfor_count = count;
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.generation, 1, memory_order_seq_cst);

    if (atomic_load_explicit(&g_pool.sleeping, memory_order_seq_cst) > 0) {
#ifdef _WIN32
        EnterCriticalSection(&g_pool.mu);
        WakeAllConditionVariable(&g_pool.cv_start);
        LeaveCriticalSection(&g_pool.mu);
#else
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv_start);
        pthread_mutex_unlock(&g_pool.mu);
#endif
    }

    uint32_t i1 = (uint32_t)((uint64_t)count / (uint64_t)g_pool.n_threads);
    if (i1 > 0) fn(0, i1, ctx);

    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < g_pool.n_workers) {
        cpu_relax();
    }
    g_pool.pfor_fn = NULL;
}

void klm_matvec(float *y, const klm_tensor_t *W, const float *x) {
    uint32_t rows = W->shape[0];
    uint32_t cols = W->shape[1];
    matvec_job_t job = { .y = y, .W = W, .x = x, .rows = rows, .cols = cols };

    pool_ensure_init();
    if (!g_pool.initialized || rows < 128 || (uint64_t)rows * cols < 65536ULL) {
        matvec_slice(&job, 0, rows);
        return;
    }

    g_pool.pfor_fn = NULL;
    g_pool.job     = job;
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.generation, 1, memory_order_seq_cst);

    if (atomic_load_explicit(&g_pool.sleeping, memory_order_seq_cst) > 0) {
#ifdef _WIN32
        EnterCriticalSection(&g_pool.mu);
        WakeAllConditionVariable(&g_pool.cv_start);
        LeaveCriticalSection(&g_pool.mu);
#else
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv_start);
        pthread_mutex_unlock(&g_pool.mu);
#endif
    }

    /* Main thread executes slice 0 */
    uint32_t r1 = (uint32_t)((uint64_t)rows / (uint64_t)g_pool.n_threads);
    if (r1 > 0) matvec_slice(&job, 0, r1);

    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < g_pool.n_workers) {
        cpu_relax();
    }
}
