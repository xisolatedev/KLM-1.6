/*
 * klm_model.c - Exact KLM-1.6-Chat forward pass & sampler in pure C11.
 *
 * Implements:
 *   - Exact sorted-key N-gram memory lookup (bigrams + trigrams)
 *   - Block Attention Residuals (pre-normalized source bank + partial mixer mix)
 *   - 18x Gated DeltaNet-2 (causal conv1d width 4 + SiLU, L2 norm, log-space floored
 *     decay, fused 2-pass L1-cached fp32 state update, sigmoid-gated RMSNorm output)
 *   - 6x GQA Attention (QK-RMSNorm, YaRN half-rotation RoPE, value_mix residual,
 *     Q8_0 or F32 KV cache, sigmoid output gate)
 *   - SwiGLU FFN
 *   - Single 64-byte aligned arena allocation (ZERO malloc/free in decode loop)
 *   - Sampler with repetition penalty, temperature, top-k, top-p, min-p
 */
#include "klm_runtime.h"
#include "klm_cuda.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KLM_MODEL_AVX2 1
#endif

#ifdef _WIN32
#include <malloc.h>
static void *aligned64_alloc(size_t sz) { return _aligned_malloc(sz, 64); }
static void  aligned64_free(void *p)    { _aligned_free(p); }
#else
static void *aligned64_alloc(size_t sz) {
    size_t asz = (sz + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, asz) != 0) return NULL;
    return p;
}
static void aligned64_free(void *p) { free(p); }
#endif

static inline size_t align64(size_t x) { return (x + 63u) & ~(size_t)63u; }

static inline float siluf(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

/* ------------------------------------------------------------------ Arena State Lifecycle */
int klm_state_init(klm_state_t *st, const klm_model_t *m, uint32_t max_ctx, bool kv_f32) {
    memset(st, 0, sizeof(*st));
    st->model   = m;
    st->max_ctx = max_ctx;
    st->kv_f32  = kv_f32;

    const klm_header_t *h = &m->hdr;
    uint32_t D     = h->hidden_size;
    uint32_t L     = h->num_layers;
    uint32_t I     = h->intermediate_size;
    uint32_t gH    = h->gdn_heads;
    uint32_t gK    = h->gdn_head_dim;
    uint32_t inner = gH * gK;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;

    size_t gdn_state_bytes = align64((size_t)m->num_gdn_layers * gH * gK * gK * sizeof(float));
    size_t gdn_conv_bytes  = align64((size_t)m->num_gdn_layers * 3u * (h->conv_kernel - 1u) * inner * sizeof(float));

    st->kv_row_bytes   = kv_f32 ? ((size_t)kv_dim * sizeof(float))
                                : ((size_t)(kv_dim / 32u) * sizeof(klm_q8_0_t));
    st->kv_layer_bytes = (size_t)max_ctx * st->kv_row_bytes;
    size_t kv_total_bytes = align64((size_t)m->num_attn_layers * 2u * st->kv_layer_bytes);
    size_t doc_ids_bytes  = align64((size_t)max_ctx * sizeof(uint32_t));

    size_t ar_bytes     = align64((size_t)(L + 2u) * D * sizeof(float));
    size_t vec_D        = align64((size_t)D * sizeof(float));
    size_t vec_kv       = align64((size_t)kv_dim * sizeof(float));
    size_t vec_gK       = align64((size_t)gK * sizeof(float));
    size_t vec_I        = align64((size_t)I * sizeof(float));
    size_t vec_ng       = align64((size_t)h->ngram_dim * sizeof(float));
    size_t scores_bytes = align64((size_t)max_ctx * sizeof(float));
    size_t logits_bytes = align64((size_t)h->vocab_size * sizeof(float));

    size_t total = gdn_state_bytes + gdn_conv_bytes + kv_total_bytes + doc_ids_bytes
                 + 2u * ar_bytes + vec_kv
                 + 12u * vec_D + 2u * vec_gK + 2u * vec_I + vec_ng + scores_bytes + logits_bytes;

    st->arena_raw = aligned64_alloc(total);
    if (!st->arena_raw) return -1;
    st->arena_bytes = total;

    /* Touch only non-KV metadata at reset; KV cache stays cleanly zero-initialized as needed */
    uint8_t *p = (uint8_t *)st->arena_raw;
    st->gdn_states   = (float *)p;    p += gdn_state_bytes;
    st->gdn_conv_win = (float *)p;    p += gdn_conv_bytes;
    st->kv_cache     = (void *)p;     p += kv_total_bytes;
    st->doc_ids      = (uint32_t *)p; p += doc_ids_bytes;

    st->ar_values    = (float *)p;    p += ar_bytes;
    st->ar_normed    = (float *)p;    p += ar_bytes;
    st->v_first      = (float *)p;    p += vec_kv;

    st->x_buf        = (float *)p;    p += vec_D;
    st->h_buf        = (float *)p;    p += vec_D;
    st->q_buf        = (float *)p;    p += vec_D;
    st->k_buf        = (float *)p;    p += vec_D;
    st->v_buf        = (float *)p;    p += vec_D;
    st->b_buf        = (float *)p;    p += vec_D;
    st->w_buf        = (float *)p;    p += vec_D;
    st->f_out        = (float *)p;    p += vec_D;
    st->g_out        = (float *)p;    p += vec_D;
    st->out_buf      = (float *)p;    p += vec_D;
    st->ffn_out      = (float *)p;    p += vec_D;
    /* spare vec_D used for conv tmp */
    p += vec_D;

    st->f_mid        = (float *)p;    p += vec_gK;
    st->g_mid        = (float *)p;    p += vec_gK;
    st->ffn_gate     = (float *)p;    p += vec_I;
    st->ffn_up       = (float *)p;    p += vec_I;
    st->ngram_emb    = (float *)p;    p += vec_ng;
    st->attn_scores  = (float *)p;    p += scores_bytes;
    st->logits       = (float *)p;    p += logits_bytes;

    klm_state_reset(st);
    return 0;
}

void klm_state_reset(klm_state_t *st) {
    const klm_model_t *m = st->model;
    const klm_header_t *h = &m->hdr;
    st->pos     = 0;
    st->doc_id  = 0;
    st->doc_pos = 0;
    st->hist[0] = 0;
    st->hist[1] = 0;

    size_t gdn_state_bytes = (size_t)m->num_gdn_layers * h->gdn_heads * h->gdn_head_dim * h->gdn_head_dim * sizeof(float);
    size_t gdn_conv_bytes  = (size_t)m->num_gdn_layers * 3u * (h->conv_kernel - 1u) * (h->gdn_heads * h->gdn_head_dim) * sizeof(float);
    memset(st->gdn_states, 0, gdn_state_bytes);
    memset(st->gdn_conv_win, 0, gdn_conv_bytes);
    if (st->cuda_ctx) klm_cuda_reset(st->cuda_ctx);
}

int klm_state_enable_cuda(klm_state_t *st, int device_id) {
    if (!st || !st->model) return -1;
    if (st->cuda_ctx) return 0;
    st->cuda_ctx = klm_cuda_create(st->model, st->max_ctx, st->kv_f32, device_id);
    return st->cuda_ctx ? 0 : -1;
}

bool klm_state_is_cuda(const klm_state_t *st) {
    return st && st->cuda_ctx != NULL;
}

void klm_state_cuda_info(const klm_state_t *st, char *buf, size_t cap) {
    if (st && st->cuda_ctx) klm_cuda_info(st->cuda_ctx, buf, cap);
    else if (buf && cap > 0) snprintf(buf, cap, "CPU");
}

void klm_state_free(klm_state_t *st) {
    if (!st) return;
    if (st->cuda_ctx) klm_cuda_free(st->cuda_ctx);
    aligned64_free(st->arena_raw);
    memset(st, 0, sizeof(*st));
}

/* ------------------------------------------------------------------ Exact N-Gram Memory */
static uint32_t bsearch_i32(const int32_t *keys, uint32_t n, int32_t q) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (keys[mid] < q) lo = mid + 1;
        else hi = mid;
    }
    return (lo < n && keys[lo] == q) ? (lo + 1u) : 0u;
}

static uint32_t bsearch_i64(const int64_t *keys, uint32_t n, int64_t q) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (keys[mid] < q) lo = mid + 1;
        else hi = mid;
    }
    return (lo < n && keys[lo] == q) ? (lo + 1u) : 0u;
}

static void eval_ngram_memory(klm_state_t *st, int32_t tok, float *dst_hidden) {
    const klm_model_t *m = st->model;
    const klm_header_t *h = &m->hdr;
    int32_t eos = (int32_t)h->eos_token_id;
    int64_t V   = (int64_t)h->vocab_size;

    int32_t prev1 = st->hist[1];
    int32_t prev2 = st->hist[0];
    if (prev1 == eos) {
        prev1 = 0;
        prev2 = 0;
    } else if (prev2 == eos) {
        prev2 = 0;
    }

    int32_t bkey = (int32_t)((int64_t)prev1 * V + tok);
    int64_t tkey = ((int64_t)prev2 * V + (int64_t)prev1) * V + (int64_t)tok;

    uint32_t brow = bsearch_i32((const int32_t *)m->bigram_keys.data,  h->n_bigrams,  bkey);
    uint32_t trow = bsearch_i64((const int64_t *)m->trigram_keys.data, h->n_trigrams, tkey);

    klm_dequant_row(&m->bigram_emb, brow, st->ngram_emb);
    klm_matvec(dst_hidden, &m->bigram_proj, st->ngram_emb);

    klm_dequant_row(&m->trigram_emb, trow, st->ngram_emb);
    klm_matvec(st->x_buf, &m->trigram_proj, st->ngram_emb);

    for (uint32_t d = 0; d < h->hidden_size; d++) dst_hidden[d] += st->x_buf[d];
}

/* ------------------------------------------------------------------ Block Attention Residuals */
static inline void ar_add(klm_state_t *st, uint32_t slot, const float *v) {
    const uint32_t D = st->model->hdr.hidden_size;
    float *val_dst = st->ar_values + (size_t)slot * D;
    float *nrm_dst = st->ar_normed + (size_t)slot * D;
    memcpy(val_dst, v, D * sizeof(float));
    klm_rms_norm(nrm_dst, v, NULL, D, st->model->hdr.rms_eps);
}

static inline float dot_f32_local(const float *a, const float *b, uint32_t n) {
#if defined(KLM_MODEL_AVX2)
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehdup_ps(s));
    s = _mm_add_ss(s, _mm_movehl_ps(s, s));
    float sum = _mm_cvtss_f32(s);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
#endif
}

static void ar_mix(klm_state_t *st, uint32_t n_sources, uint32_t consumer_idx,
                   const float *partial, float *out) {
    const klm_model_t *m = st->model;
    const uint32_t D = m->hdr.hidden_size;
    const float *q = m->ar_queries + (size_t)consumer_idx * D;

    float logits[64];
    float max_l = -FLT_MAX;
    for (uint32_t j = 0; j < n_sources; j++) {
        float l = dot_f32_local(st->ar_normed + (size_t)j * D, q, D);
        logits[j] = l;
        if (l > max_l) max_l = l;
    }
    uint32_t total = n_sources;
    if (partial) {
        klm_rms_norm(st->x_buf, partial, NULL, D, m->hdr.rms_eps);
        float l = dot_f32_local(st->x_buf, q, D);
        logits[total++] = l;
        if (l > max_l) max_l = l;
    }

    float sum_e = 0.0f;
    for (uint32_t j = 0; j < total; j++) {
        logits[j] = expf(logits[j] - max_l);
        sum_e += logits[j];
    }
    float inv_e = 1.0f / sum_e;

    memset(out, 0, D * sizeof(float));
    for (uint32_t j = 0; j < n_sources; j++) {
        float w = logits[j] * inv_e;
        const float *v = st->ar_values + (size_t)j * D;
#if defined(KLM_MODEL_AVX2)
        __m256 vw = _mm256_set1_ps(w);
        uint32_t d = 0;
        for (; d + 8 <= D; d += 8) {
            _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
        }
        for (; d < D; d++) out[d] += w * v[d];
#else
        for (uint32_t d = 0; d < D; d++) out[d] += w * v[d];
#endif
    }
    if (partial) {
        float w = logits[n_sources] * inv_e;
        for (uint32_t d = 0; d < D; d++) out[d] += w * partial[d];
    }
}

/* ------------------------------------------------------------------ Attention Layer */
static void apply_rope_head(float *vec, uint32_t head_dim, uint32_t pos,
                            const float *inv_freq, float mscale) {
    uint32_t half = head_dim / 2;
    float fpos = (float)pos;
    for (uint32_t d = 0; d < half; d++) {
        float ang = fpos * inv_freq[d];
        float c = cosf(ang) * mscale;
        float s = sinf(ang) * mscale;
        float x1 = vec[d];
        float x2 = vec[d + half];
        vec[d]        = x1 * c - x2 * s;
        vec[d + half] = x2 * c + x1 * s;
    }
}

static void forward_attention(klm_state_t *st, uint32_t layer_idx, bool *v_first_set,
                              const float *h_in, float *out_dst) {
    const klm_model_t *m = st->model;
    const klm_header_t *hdr = &m->hdr;
    const klm_block_weights_t *bw = &m->blocks[layer_idx];

    uint32_t D      = hdr->hidden_size;
    uint32_t nH     = hdr->num_heads;
    uint32_t nKV    = hdr->num_kv_heads;
    uint32_t hd     = hdr->head_dim;
    uint32_t kv_dim = nKV * hd;
    uint32_t pos    = st->pos;
    uint32_t doc_id = st->doc_id;
    int32_t  aid    = m->attn_layer_id[layer_idx];

    klm_matvec(st->q_buf, &bw->q_proj, h_in);
    klm_matvec(st->k_buf, &bw->k_proj, h_in);
    klm_matvec(st->v_buf, &bw->v_proj, h_in);

    if (!(*v_first_set)) {
        memcpy(st->v_first, st->v_buf, kv_dim * sizeof(float));
        *v_first_set = true;
    }

    /* Value residual mix */
    float vmix[2];
    klm_dequant_row(&bw->value_mix, 0, vmix);
    for (uint32_t i = 0; i < kv_dim; i++) {
        st->v_buf[i] = vmix[0] * st->v_buf[i] + vmix[1] * st->v_first[i];
    }

    /* Per-head QK-RMSNorm + YaRN RoPE */
    const float *qn_w = (const float *)bw->q_norm.data;
    const float *kn_w = (const float *)bw->k_norm.data;
    for (uint32_t h = 0; h < nH; h++) {
        float *qh = st->q_buf + (size_t)h * hd;
        klm_rms_norm(qh, qh, qn_w, hd, hdr->rms_eps);
        apply_rope_head(qh, hd, pos, m->rope_inv_freq, m->rope_mscale);
    }
    for (uint32_t h = 0; h < nKV; h++) {
        float *kh = st->k_buf + (size_t)h * hd;
        klm_rms_norm(kh, kh, kn_w, hd, hdr->rms_eps);
        apply_rope_head(kh, hd, pos, m->rope_inv_freq, m->rope_mscale);
    }

    /* Write K and V into this attention layer's KV cache slot `pos` */
    uint8_t *k_layer = (uint8_t *)st->kv_cache + (size_t)(2 * aid)     * st->kv_layer_bytes;
    uint8_t *v_layer = (uint8_t *)st->kv_cache + (size_t)(2 * aid + 1) * st->kv_layer_bytes;
    uint8_t *k_slot  = k_layer + (size_t)pos * st->kv_row_bytes;
    uint8_t *v_slot  = v_layer + (size_t)pos * st->kv_row_bytes;

    if (st->kv_f32) {
        memcpy(k_slot, st->k_buf, kv_dim * sizeof(float));
        memcpy(v_slot, st->v_buf, kv_dim * sizeof(float));
    } else {
        klm_quantize_q8_0_row(k_slot, st->k_buf, kv_dim);
        klm_quantize_q8_0_row(v_slot, st->v_buf, kv_dim);
    }

    /* GQA Scaled Dot-Product Attention */
    float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
    uint32_t gqa_ratio = nH / nKV;
    size_t head_kv_bytes = st->kv_f32 ? ((size_t)hd * sizeof(float))
                                      : ((size_t)(hd / 32u) * sizeof(klm_q8_0_t));

    /* Find document start index to skip earlier documents cleanly */
    uint32_t t_start = pos;
    while (t_start > 0 && st->doc_ids[t_start - 1] == doc_id) t_start--;

    for (uint32_t h = 0; h < nH; h++) {
        uint32_t kvh = h / gqa_ratio;
        const float *qh = st->q_buf + (size_t)h * hd;
        float max_s = -FLT_MAX;

        for (uint32_t t = t_start; t <= pos; t++) {
            const uint8_t *kt = k_layer + (size_t)t * st->kv_row_bytes + (size_t)kvh * head_kv_bytes;
            float s = st->kv_f32 ? dot_f32_local(qh, (const float *)kt, hd)
                                 : klm_dot_q8_0_f32(kt, qh, hd);
            s *= inv_sqrt_hd;
            st->attn_scores[t] = s;
            if (s > max_s) max_s = s;
        }

        float sum_e = 0.0f;
        for (uint32_t t = t_start; t <= pos; t++) {
            float e = expf(st->attn_scores[t] - max_s);
            st->attn_scores[t] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;

        float *oh = st->x_buf + (size_t)h * hd;
        memset(oh, 0, hd * sizeof(float));
        for (uint32_t t = t_start; t <= pos; t++) {
            float prob = st->attn_scores[t] * inv_e;
            const uint8_t *vt = v_layer + (size_t)t * st->kv_row_bytes + (size_t)kvh * head_kv_bytes;
            if (st->kv_f32) {
                const float *vf = (const float *)vt;
                for (uint32_t d = 0; d < hd; d++) oh[d] += prob * vf[d];
            } else {
                klm_axpy_q8_0_f32(oh, vt, prob, hd);
            }
        }
    }

    /* Output gate * o_proj */
    klm_matvec(st->g_out, &bw->gate_proj, h_in);
    for (uint32_t d = 0; d < D; d++) {
        st->x_buf[d] *= sigmoidf(st->g_out[d]);
    }
    klm_matvec(out_dst, &bw->o_proj, st->x_buf);
}

/* ------------------------------------------------------------------ Gated DeltaNet-2 Layer */
static void short_conv_step(const klm_tensor_t *cw_t, const float *in_vec,
                            float *win, uint32_t channels, uint32_t doc_pos, float *out_vec) {
    /* win holds 3 previous steps: win[0..C-1] = lag3, win[C..2C-1] = lag2, win[2C..3C-1] = lag1 */
    float *w0 = win;
    float *w1 = win + channels;
    float *w2 = win + 2u * channels;

    const bool v3 = (doc_pos >= 3u);
    const bool v2 = (doc_pos >= 2u);
    const bool v1 = (doc_pos >= 1u);

    if (cw_t->dtype == KLM_DTYPE_F32) {
        const float *cw = (const float *)cw_t->data;
        for (uint32_t c = 0; c < channels; c++) {
            const float *k = cw + (size_t)c * 4;
            float acc = in_vec[c] * k[3];
            if (v1) acc += w2[c] * k[2];
            if (v2) acc += w1[c] * k[1];
            if (v3) acc += w0[c] * k[0];
            w0[c] = w1[c];
            w1[c] = w2[c];
            w2[c] = in_vec[c];
            out_vec[c] = siluf(acc);
        }
    } else if (cw_t->dtype == KLM_DTYPE_BF16) {
        const uint16_t *cw = (const uint16_t *)cw_t->data;
        for (uint32_t c = 0; c < channels; c++) {
            const uint16_t *k = cw + (size_t)c * 4;
            float acc = in_vec[c] * klm_bf16_to_f32(k[3]);
            if (v1) acc += w2[c] * klm_bf16_to_f32(k[2]);
            if (v2) acc += w1[c] * klm_bf16_to_f32(k[1]);
            if (v3) acc += w0[c] * klm_bf16_to_f32(k[0]);
            w0[c] = w1[c];
            w1[c] = w2[c];
            w2[c] = in_vec[c];
            out_vec[c] = siluf(acc);
        }
    } else {
        const uint16_t *cw = (const uint16_t *)cw_t->data;
        for (uint32_t c = 0; c < channels; c++) {
            const uint16_t *k = cw + (size_t)c * 4;
            float acc = in_vec[c] * klm_f16_to_f32(k[3]);
            if (v1) acc += w2[c] * klm_f16_to_f32(k[2]);
            if (v2) acc += w1[c] * klm_f16_to_f32(k[1]);
            if (v3) acc += w0[c] * klm_f16_to_f32(k[0]);
            w0[c] = w1[c];
            w1[c] = w2[c];
            w2[c] = in_vec[c];
            out_vec[c] = siluf(acc);
        }
    }
}

static void forward_gdn2(klm_state_t *st, uint32_t layer_idx, bool starts,
                         const float *h_in, float *out_dst) {
    const klm_model_t *m = st->model;
    const klm_header_t *hdr = &m->hdr;
    const klm_block_weights_t *bw = &m->blocks[layer_idx];

    uint32_t gH    = hdr->gdn_heads;
    uint32_t gK    = hdr->gdn_head_dim;
    uint32_t inner = gH * gK;
    int32_t  gid   = m->gdn_layer_id[layer_idx];

    /* 1. Projections + causal short depthwise conv1d + SiLU */
    float *conv_base = st->gdn_conv_win + (size_t)gid * 3u * (hdr->conv_kernel - 1u) * inner;
    klm_matvec(st->x_buf, &bw->q_proj, h_in);
    short_conv_step(&bw->q_conv1d, st->x_buf, conv_base, inner, st->doc_pos, st->q_buf);

    klm_matvec(st->x_buf, &bw->k_proj, h_in);
    short_conv_step(&bw->k_conv1d, st->x_buf, conv_base + 3u * inner, inner, st->doc_pos, st->k_buf);

    klm_matvec(st->x_buf, &bw->v_proj, h_in);
    short_conv_step(&bw->v_conv1d, st->x_buf, conv_base + 6u * inner, inner, st->doc_pos, st->v_buf);

    /* 2. Decay input f_proj(h) + dt_bias, erase gate b_proj(h), write gate w_proj(h) */
    klm_matvec(st->f_mid, &bw->f_proj_0, h_in);
    klm_matvec(st->f_out, &bw->f_proj_1, st->f_mid);
    klm_matvec(st->b_buf, &bw->b_proj, h_in);
    klm_matvec(st->w_buf, &bw->w_proj, h_in);

    /* Output gate g_proj(h) */
    klm_matvec(st->g_mid, &bw->g_proj_0, h_in);
    klm_matvec(st->g_out, &bw->g_proj_1_w, st->g_mid);
    if (bw->g_proj_1_b.dtype == KLM_DTYPE_F32) {
        const float *gb = (const float *)bw->g_proj_1_b.data;
        for (uint32_t i = 0; i < inner; i++) st->g_out[i] += gb[i];
    } else if (bw->g_proj_1_b.dtype == KLM_DTYPE_BF16) {
        const uint16_t *gb = (const uint16_t *)bw->g_proj_1_b.data;
        for (uint32_t i = 0; i < inner; i++) st->g_out[i] += klm_bf16_to_f32(gb[i]);
    } else {
        const uint16_t *gb = (const uint16_t *)bw->g_proj_1_b.data;
        for (uint32_t i = 0; i < inner; i++) st->g_out[i] += klm_f16_to_f32(gb[i]);
    }

    const float *a_log   = (const float *)bw->A_log.data;
    const float *dt_bias = (const float *)bw->dt_bias.data;
    const float *o_norm_w = (const float *)bw->o_norm.data;
    const float  dfloor  = hdr->decay_floor;
    const float  ceiling = logf(-dfloor);
    const float  q_scale = 1.0f / sqrtf((float)gK);

    float *state_base = st->gdn_states + (size_t)gid * gH * gK * gK;

    /* 3. Per-head recurrence (2 cache-friendly L1 sweeps over 64 KB S[gK][gK]) */
    for (uint32_t h = 0; h < gH; h++) {
        float *qh = st->q_buf + (size_t)h * gK;
        float *kh = st->k_buf + (size_t)h * gK;
        const float *vh = st->v_buf + (size_t)h * gK;
        const float *bh = st->b_buf + (size_t)h * gK;
        const float *wh = st->w_buf + (size_t)h * gK;
        const float *fh = st->f_out + (size_t)h * gK;
        const float *db = dt_bias   + (size_t)h * gK;
        float *S = state_base + (size_t)h * gK * gK;

        /* L2-normalize q (scaled by K^-0.5) and k */
        float q_inv = q_scale / sqrtf(dot_f32_local(qh, qh, gK) + 1e-6f);
        float k_inv = 1.0f    / sqrtf(dot_f32_local(kh, kh, gK) + 1e-6f);
        for (uint32_t i = 0; i < gK; i++) {
            qh[i] *= q_inv;
            kh[i] *= k_inv;
        }

        float erase[128];
        float delta[128];
        float oh[128];
        memset(erase, 0, gK * sizeof(float));
        memset(oh,    0, gK * sizeof(float));

        const float al = a_log[h];

        /* Pass 1: decay row r of S and accumulate erase[c] = sum_r (b[r]*k[r]) * S_dec[r][c] */
        for (uint32_t r = 0; r < gK; r++) {
            float df = 0.0f;
            if (!starts) {
                float s = fh[r] + db[r];
                float log_act;
                if (s < -20.0f) {
                    log_act = s;
                } else {
                    float sp = (s > 20.0f) ? s : log1pf(expf(s));
                    log_act = logf(sp);
                }
                float log_mag = al + log_act;
                float g = (log_mag >= ceiling) ? dfloor : -expf(log_mag);
                df = expf(g);
            }
            float bk = sigmoidf(bh[r]) * kh[r];
            float *Sr = S + (size_t)r * gK;

#if defined(KLM_MODEL_AVX2)
            __m256 vdf = _mm256_set1_ps(df);
            __m256 vbk = _mm256_set1_ps(bk);
            for (uint32_t c = 0; c < gK; c += 8) {
                __m256 sv = _mm256_mul_ps(_mm256_loadu_ps(Sr + c), vdf);
                _mm256_storeu_ps(Sr + c, sv);
                __m256 ev = _mm256_fmadd_ps(vbk, sv, _mm256_loadu_ps(erase + c));
                _mm256_storeu_ps(erase + c, ev);
            }
#else
            for (uint32_t c = 0; c < gK; c++) {
                float sv = Sr[c] * df;
                Sr[c] = sv;
                erase[c] += bk * sv;
            }
#endif
        }

        for (uint32_t c = 0; c < gK; c++) {
            delta[c] = sigmoidf(wh[c]) * vh[c] - erase[c];
        }

        /* Pass 2: rank-1 write S[r][c] += k[r]*delta[c] and readout o[c] = sum_r q[r]*S[r][c] */
        for (uint32_t r = 0; r < gK; r++) {
            float kr = kh[r];
            float qr = qh[r];
            float *Sr = S + (size_t)r * gK;
#if defined(KLM_MODEL_AVX2)
            __m256 vkr = _mm256_set1_ps(kr);
            __m256 vqr = _mm256_set1_ps(qr);
            for (uint32_t c = 0; c < gK; c += 8) {
                __m256 sv = _mm256_fmadd_ps(vkr, _mm256_loadu_ps(delta + c), _mm256_loadu_ps(Sr + c));
                _mm256_storeu_ps(Sr + c, sv);
                __m256 ov = _mm256_fmadd_ps(vqr, sv, _mm256_loadu_ps(oh + c));
                _mm256_storeu_ps(oh + c, ov);
            }
#else
            for (uint32_t c = 0; c < gK; c++) {
                float sv = Sr[c] + kr * delta[c];
                Sr[c] = sv;
                oh[c] += qr * sv;
            }
#endif
        }

        /* Per-head RMSNorm * sigmoid(g_proj) -> store in st->x_buf */
        float *o_dst = st->x_buf + (size_t)h * gK;
        klm_rms_norm(o_dst, oh, o_norm_w, gK, hdr->gdn_norm_eps);
        const float *gh = st->g_out + (size_t)h * gK;
        for (uint32_t c = 0; c < gK; c++) {
            o_dst[c] *= sigmoidf(gh[c]);
        }
    }

    klm_matvec(out_dst, &bw->o_proj, st->x_buf);
}

/* ------------------------------------------------------------------ Full One-Token Forward */
int klm_forward_token(klm_state_t *st, int32_t token_id, bool compute_logits) {
    if (st->cuda_ctx) {
        return klm_cuda_forward_token(st->cuda_ctx, st, token_id, compute_logits);
    }
    const klm_model_t *m = st->model;
    const klm_header_t *hdr = &m->hdr;
    if (st->pos >= st->max_ctx) return -1;
    if (token_id < 0 || (uint32_t)token_id >= hdr->vocab_size) token_id = (int32_t)hdr->pad_token_id;

    uint32_t D = hdr->hidden_size;
    uint32_t L = hdr->num_layers;
    uint32_t I = hdr->intermediate_size;

    bool starts = (st->pos == 0) || (st->hist[1] == (int32_t)hdr->eos_token_id);
    if (starts) {
        st->doc_id++;
        st->doc_pos = 0;
    } else {
        st->doc_pos++;
    }
    st->doc_ids[st->pos] = st->doc_id;

    /* Source 0: token embedding */
    klm_dequant_row(&m->embed, (uint32_t)token_id, st->h_buf);
    ar_add(st, 0, st->h_buf);

    /* Source 1: exact N-gram memory */
    eval_ngram_memory(st, token_id, st->h_buf);
    ar_add(st, 1, st->h_buf);

    /* Update 2-token history for next step */
    st->hist[0] = st->hist[1];
    st->hist[1] = token_id;

    uint32_t n_sources = 2;
    bool v_first_set = false;

    for (uint32_t i = 0; i < L; i++) {
        const klm_block_weights_t *bw = &m->blocks[i];

        /* Mixer input */
        ar_mix(st, n_sources, 2u * i, NULL, st->x_buf);
        klm_rms_norm(st->h_buf, st->x_buf, (const float *)bw->mixer_norm.data, D, hdr->rms_eps);

        if (bw->is_attention) {
            forward_attention(st, i, &v_first_set, st->h_buf, st->out_buf);
        } else {
            forward_gdn2(st, i, starts, st->h_buf, st->out_buf);
        }

        /* FFN input (sees current mixer output as extra partial source) */
        ar_mix(st, n_sources, 2u * i + 1u, st->out_buf, st->x_buf);
        klm_rms_norm(st->h_buf, st->x_buf, (const float *)bw->ffn_norm.data, D, hdr->rms_eps);

        /* SwiGLU FFN */
        klm_matvec(st->ffn_gate, &bw->ffn_gate, st->h_buf);
        klm_matvec(st->ffn_up,   &bw->ffn_up,   st->h_buf);
        for (uint32_t j = 0; j < I; j++) {
            st->ffn_gate[j] = siluf(st->ffn_gate[j]) * st->ffn_up[j];
        }
        klm_matvec(st->ffn_out, &bw->ffn_down, st->ffn_gate);

        /* Add residual source = out + ffn */
        for (uint32_t d = 0; d < D; d++) st->out_buf[d] += st->ffn_out[d];
        ar_add(st, n_sources++, st->out_buf);
    }

    st->pos++;

    if (compute_logits) {
        ar_mix(st, n_sources, 2u * L, NULL, st->x_buf);
        klm_rms_norm(st->h_buf, st->x_buf, (const float *)m->norm.data, D, hdr->rms_eps);
        klm_matvec(st->logits, &m->embed, st->h_buf);
    }
    return 0;
}

/* ------------------------------------------------------------------ Sampler */
typedef struct {
    int32_t id;
    float   prob;
} prob_item_t;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const prob_item_t *)a)->prob;
    float pb = ((const prob_item_t *)b)->prob;
    return (pa < pb) ? 1 : ((pa > pb) ? -1 : 0);
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

int32_t klm_sample(klm_sampler_t *sp, float *logits, uint32_t real_vocab,
                   const int32_t *recent_tokens, int32_t recent_len) {
    /* 1. Repetition penalty over recent window */
    if (sp->repeat_penalty > 1.0f && recent_tokens && recent_len > 0) {
        int32_t start = (recent_len > sp->repeat_last_n) ? (recent_len - sp->repeat_last_n) : 0;
        uint8_t seen[4160];
        memset(seen, 0, sizeof(seen));
        for (int32_t i = start; i < recent_len; i++) {
            int32_t tid = recent_tokens[i];
            if (tid >= 0 && (uint32_t)tid < real_vocab && !seen[tid]) {
                seen[tid] = 1;
                if (logits[tid] > 0.0f) logits[tid] /= sp->repeat_penalty;
                else                    logits[tid] *= sp->repeat_penalty;
            }
        }
    }

    /* 2. Greedy shortcut */
    if (sp->temperature <= 1e-6f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < real_vocab; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = (int32_t)i; }
        }
        return best;
    }

    /* 3. Temperature softmax + top-k / min-p / top-p */
    prob_item_t items[4160];
    float max_l = -FLT_MAX;
    float inv_t = 1.0f / sp->temperature;
    for (uint32_t i = 0; i < real_vocab; i++) {
        float v = logits[i] * inv_t;
        logits[i] = v;
        if (v > max_l) max_l = v;
    }
    float sum_e = 0.0f;
    for (uint32_t i = 0; i < real_vocab; i++) {
        float p = expf(logits[i] - max_l);
        items[i].id   = (int32_t)i;
        items[i].prob = p;
        sum_e += p;
    }
    float inv_s = 1.0f / sum_e;
    for (uint32_t i = 0; i < real_vocab; i++) items[i].prob *= inv_s;

    qsort(items, real_vocab, sizeof(prob_item_t), cmp_prob_desc);

    uint32_t n_keep = real_vocab;
    if (sp->top_k > 0 && (uint32_t)sp->top_k < n_keep) n_keep = (uint32_t)sp->top_k;

    if (sp->min_p > 0.0f) {
        float thresh = items[0].prob * sp->min_p;
        uint32_t k = 1;
        while (k < n_keep && items[k].prob >= thresh) k++;
        n_keep = k;
    }

    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        float cum = 0.0f;
        uint32_t k = 0;
        while (k < n_keep) {
            cum += items[k].prob;
            k++;
            if (cum >= sp->top_p) break;
        }
        n_keep = k;
    }

    float norm = 0.0f;
    for (uint32_t i = 0; i < n_keep; i++) norm += items[i].prob;
    double u = (double)(xorshift64(&sp->rng_state) >> 11) * (1.0 / 9007199254740992.0);
    float target = (float)(u * (double)norm);
    float acc = 0.0f;
    for (uint32_t i = 0; i < n_keep; i++) {
        acc += items[i].prob;
        if (acc >= target) return items[i].id;
    }
    return items[0].id;
}
