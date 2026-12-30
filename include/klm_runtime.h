/*
 * klm_runtime.h - Runtime structures, mmap model loader, tokenizer, KV cache,
 * Gated DeltaNet-2 recurrent state, activation arena, and inference API.
 */
#ifndef KLM_RUNTIME_H
#define KLM_RUNTIME_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "klm_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Tensor View */
typedef struct {
    const void *data;
    uint32_t    dtype;
    uint32_t    ndim;
    uint32_t    shape[4];
    uint64_t    byte_size;
} klm_tensor_t;

/* ------------------------------------------------------------------ Embedded BPE Tokenizer */
typedef struct {
    uint32_t left_right; /* (left_id << 16) | right_id */
    uint32_t rank;
    uint16_t merged_id;
    uint16_t used;
} klm_merge_slot_t;

typedef struct {
    uint32_t vocab_size;
    uint32_t num_merges;
    uint32_t num_special;
    uint16_t byte_to_id[256];

    /* Vocab pointers directly into mmap'd tokenizer blob (zero copy) or owned buffer (GGUF) */
    const uint8_t **tok_bytes;
    uint16_t       *tok_lens;
    uint8_t        *tok_is_special;
    uint8_t        *owned_str_pool; /* non-NULL only when decoded from GGUF ByteLevel strings */

    /* Special token table for fast longest-match splitting */
    uint32_t        special_ids[16];
    uint32_t        special_count;

    /* Open-addressed hash table for O(1) merge rank lookup */
    klm_merge_slot_t *merge_ht;
    uint32_t          merge_ht_mask;
} klm_tokenizer_t;

/* ------------------------------------------------------------------ Layer Weights */
typedef struct {
    bool is_attention;
    klm_tensor_t mixer_norm;
    klm_tensor_t ffn_norm;
    klm_tensor_t ffn_gate;
    klm_tensor_t ffn_up;
    klm_tensor_t ffn_down;

    /* Generic N-expert Sparse MoE weights (valid when num_experts >= 2) */
    uint32_t      num_experts;
    klm_tensor_t  ffn_router;      /* legacy linear [N, D] F32 */
    klm_tensor_t  ffn_router_w1;   /* Path A MLP router [R, D] F32 */
    klm_tensor_t  ffn_router_w2;   /* Path A MLP router [N, R] F32 */
    klm_tensor_t  ffn_router_bias; /* Path A aux-loss-free selection bias [N] F32 */
    klm_tensor_t *ffn_e_gate;      /* [N] */
    klm_tensor_t *ffn_e_up;        /* [N] */
    klm_tensor_t *ffn_e_down;      /* [N] */

    /* Attention weights (valid when is_attention == true) */
    klm_tensor_t q_proj;
    klm_tensor_t k_proj;
    klm_tensor_t v_proj;
    klm_tensor_t gate_proj;
    klm_tensor_t o_proj;
    klm_tensor_t q_norm;
    klm_tensor_t k_norm;
    klm_tensor_t value_mix;

    /* Gated DeltaNet-2 weights (valid when is_attention == false) */
    klm_tensor_t q_conv1d;
    klm_tensor_t k_conv1d;
    klm_tensor_t v_conv1d;
    klm_tensor_t f_proj_0;
    klm_tensor_t f_proj_1;
    klm_tensor_t b_proj;
    klm_tensor_t w_proj;
    klm_tensor_t A_log;
    klm_tensor_t dt_bias;
    klm_tensor_t g_proj_0;
    klm_tensor_t g_proj_1_w;
    klm_tensor_t g_proj_1_b;
    klm_tensor_t o_norm;
} klm_block_weights_t;

/* ------------------------------------------------------------------ Loaded Model */
typedef struct {
    /* mmap / MapViewOfFile handle */
    void    *mmap_base;
    size_t   mmap_size;
    void    *os_file;
    void    *os_map;

    klm_header_t         hdr;
    klm_tokenizer_t      tok;
    const char          *chat_template; /* pointer into mmap'd .klmbin (or NULL) */
    size_t               chat_template_len;

    /* Top-level tensors */
    klm_tensor_t         embed;
    klm_tensor_t         norm;
    klm_tensor_t         attn_res_query;
    klm_tensor_t         attn_res_norm;
    klm_tensor_t         bigram_keys;
    klm_tensor_t         trigram_keys;
    klm_tensor_t         bigram_emb;
    klm_tensor_t         trigram_emb;
    klm_tensor_t         bigram_proj;
    klm_tensor_t         trigram_proj;

    klm_block_weights_t *blocks;       /* [num_layers] */
    int32_t             *attn_layer_id;/* [num_layers] -> 0..5 or -1 */
    int32_t             *gdn_layer_id; /* [num_layers] -> 0..17 or -1 */
    uint32_t             num_attn_layers;
    uint32_t             num_gdn_layers;

    /* Precomputed fp32 tables (tiny, < 100 KB) */
    float               *ar_queries;   /* [(2*L+1) * hidden_size] */
    float               *rope_inv_freq;/* [head_dim / 2] */
    float                rope_mscale;
} klm_model_t;

struct klm_cuda_ctx_s;

/* KV cache storage precision */
enum {
    KLM_KV_Q8_0 = 0,
    KLM_KV_F16  = 1,
    KLM_KV_F32  = 2
};

/* ------------------------------------------------------------------ Execution State & Arena */
typedef struct {
    const klm_model_t *model;
    uint32_t           max_ctx;
    uint32_t           pos;            /* next global token index */
    uint32_t           doc_id;
    uint32_t           doc_pos;        /* position within current doc */
    int32_t            hist[2];        /* previous two tokens for n-gram */
    bool               kv_f32;         /* true when kv_type == KLM_KV_F32 */
    uint8_t            kv_type;        /* KLM_KV_Q8_0 (default) | KLM_KV_F16 | KLM_KV_F32 */
    struct klm_cuda_ctx_s *cuda_ctx;   /* non-NULL when -cuda / --cuda acceleration is enabled */

    /* Single contiguous 64-byte aligned buffers allocated ONCE at init */
    void    *arena_raw;
    size_t   arena_bytes;

    /* GDN-2 recurrent states (static, independent of ctx) */
    float   *gdn_states;               /* [num_gdn][H * K * K] */
    float   *gdn_conv_win;             /* [num_gdn][3 * (CONV-1) * inner] */

    /* Attention KV cache (allocated ONLY for the 6 attention layers) */
    void    *kv_cache;                 /* [num_attn][2][max_ctx][kv_row_bytes] */
    size_t   kv_row_bytes;
    size_t   kv_layer_bytes;
    uint32_t *doc_ids;                 /* [max_ctx] */

    /* Scratchpad slices inside arena (zero malloc in decode!) */
    float   *ar_values;                /* [(L+2) * D] */
    float   *ar_normed;                /* [(L+2) * D] */
    float   *v_first;                  /* [kv_dim] */
    float   *x_buf;                    /* [D] */
    float   *h_buf;                    /* [D] */
    float   *q_buf;                    /* [D] */
    float   *k_buf;                    /* [D] */
    float   *v_buf;                    /* [D] */
    float   *b_buf;                    /* [D] */
    float   *w_buf;                    /* [D] */
    float   *f_mid;                    /* [gdn_head_dim] */
    float   *f_out;                    /* [D] */
    float   *g_mid;                    /* [gdn_head_dim] */
    float   *g_out;                    /* [D] */
    float   *out_buf;                  /* [D] */
    float   *ffn_gate;                 /* [intermediate_size] */
    float   *ffn_up;                   /* [intermediate_size] */
    float   *ffn_out;                  /* [D] */
    float   *ngram_emb;                /* [ngram_dim] */
    float   *attn_scores;              /* [max_ctx] */
    float   *logits;                   /* [vocab_size] */

    /* Generic MoE routing telemetry, tag-reset Turn EMA & optional disallow bitmask */
    uint64_t moe_counts[64];
    uint64_t moe_total;
    uint64_t moe_top2_count;
    uint64_t moe_disallow_mask;
    float    router_ema[64][16];
    uint8_t  router_ema_valid[64];
    char     tag_ring[16];
    uint32_t tag_ring_len;
} klm_state_t;

/* Prefix state snapshot (~3-5 MB) for < 20 ms /reset restore of static system+tool prompt */
typedef struct {
    uint32_t  pos;
    uint32_t  doc_id;
    uint32_t  doc_pos;
    int32_t   hist[2];
    size_t    gdn_state_bytes;
    size_t    gdn_conv_bytes;
    size_t    kv_row_bytes;
    uint32_t  num_attn_layers;
    float    *gdn_states;
    float    *gdn_conv_win;
    uint8_t  *kv_prefix;   /* [num_attn][2][pos][kv_row_bytes] */
    uint32_t *doc_ids;     /* [pos] */
    float     router_ema[64][16];
    uint8_t   router_ema_valid[64];
} klm_prefix_snapshot_t;

/* ------------------------------------------------------------------ Sampling Config */
typedef struct {
    float    temperature;      /* 0.0 = greedy */
    float    top_p;            /* 0.9 */
    float    min_p;            /* 0.0 (disabled) */
    int32_t  top_k;            /* 40 (0 = disabled) */
    float    repeat_penalty;   /* 1.05 */
    int32_t  repeat_last_n;    /* 64 */
    uint64_t rng_state;
} klm_sampler_t;

/* ------------------------------------------------------------------ Public API */
/* Loader (klm_loader.c) */
int  klm_model_load(klm_model_t *m, const char *path, bool verify_checksum);
void klm_model_free(klm_model_t *m);
uint64_t klm_xxh64(const void *data, size_t len, uint64_t seed);

/* Tokenizer (klm_tokenizer.c) */
int  klm_tokenizer_init(klm_tokenizer_t *tok, const uint8_t *blob, size_t size);
int  klm_tokenizer_init_from_gguf(klm_tokenizer_t *tok,
                                  const uint8_t *tokens_arr, uint32_t n_tokens,
                                  const uint32_t *token_types, uint32_t n_types,
                                  const uint8_t *merges_arr, uint32_t n_merges);
void klm_tokenizer_free(klm_tokenizer_t *tok);
int  klm_encode(const klm_tokenizer_t *tok, const char *text, size_t text_len,
                int32_t *out_ids, int32_t max_ids);
size_t klm_decode_token(const klm_tokenizer_t *tok, int32_t id, char *buf, size_t buf_cap);
size_t klm_decode(const klm_tokenizer_t *tok, const int32_t *ids, int32_t n_ids,
                  char *buf, size_t buf_cap);

/* Ops & Thread Pool (klm_ops.c) */
typedef void (*klm_pfor_fn)(uint32_t i0, uint32_t i1, void *ctx);
void klm_parallel_for(uint32_t count, klm_pfor_fn fn, void *ctx);
void klm_set_num_threads(int n_threads);
int  klm_get_num_threads(void);
int  klm_default_threads(void);
void klm_ops_shutdown(void);

float klm_f16_to_f32(uint16_t h);
uint16_t klm_f32_to_f16(float f);
float klm_bf16_to_f32(uint16_t b);
void klm_dequant_row(const klm_tensor_t *t, uint32_t row, float *dst);
void klm_matvec(float *y, const klm_tensor_t *W, const float *x);
void klm_rms_norm(float *out, const float *x, const float *w, uint32_t n, float eps);
void klm_quantize_q8_0_row(void *dst_blocks, const float *src, uint32_t n);
float klm_dot_q8_0_f32(const void *q8_blocks, const float *x, uint32_t n);
void klm_axpy_q8_0_f32(float *acc, const void *q8_blocks, float alpha, uint32_t n);

/* Model Forward & Sampling (klm_model.c) */
int  klm_state_init_ex(klm_state_t *st, const klm_model_t *m, uint32_t max_ctx, uint8_t kv_type);
int  klm_state_init(klm_state_t *st, const klm_model_t *m, uint32_t max_ctx, bool kv_f32);
int  klm_state_enable_cuda(klm_state_t *st, int device_id);
bool klm_state_is_cuda(const klm_state_t *st);
void klm_state_cuda_info(const klm_state_t *st, char *buf, size_t cap);
void klm_state_reset(klm_state_t *st);
void klm_state_free(klm_state_t *st);
int  klm_state_snapshot_prefix(const klm_state_t *st, klm_prefix_snapshot_t *snap);
int  klm_state_restore_prefix(klm_state_t *st, const klm_prefix_snapshot_t *snap);
void klm_prefix_snapshot_free(klm_prefix_snapshot_t *snap);
int  klm_forward_token(klm_state_t *st, int32_t token_id, bool compute_logits);
int32_t klm_sample(klm_sampler_t *sp, float *logits, uint32_t real_vocab,
                   const int32_t *recent_tokens, int32_t recent_len);

/* Memory / Timing Utilities */
double klm_now_ms(void);
double klm_peak_rss_mb(void);
double klm_current_rss_mb(void);

#ifdef __cplusplus
}
#endif

#endif /* KLM_RUNTIME_H */
