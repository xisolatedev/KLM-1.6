/*
 * klm_format.h - Binary specification for .klmbin v1 model files.
 *
 * All multi-byte integers are little-endian.
 * Every tensor data payload and the embedded tokenizer blob are 64-byte aligned
 * from the start of the file for zero-copy mmap() / MapViewOfFile() AVX2/NEON loads.
 */
#ifndef KLM_FORMAT_H
#define KLM_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KLM_MAGIC           "KLMBIN01"
#define KLM_GGUF_MAGIC      "GGUF"
#define KLM_FORMAT_VERSION  1u
#define KLM_ALIGNMENT       64u
#define KLM_TOK_MAGIC       0x4B544F4Bu /* "KTOK" */
#define KLM_BLOCK_SIZE      32u

typedef enum {
    KLM_DTYPE_F32  = 0,
    KLM_DTYPE_F16  = 1,
    KLM_DTYPE_Q8_0 = 2,
    KLM_DTYPE_Q5_0 = 3,
    KLM_DTYPE_Q4_0 = 4,
    KLM_DTYPE_I32  = 5,
    KLM_DTYPE_I64  = 6,
    KLM_DTYPE_BF16 = 7
} klm_dtype_t;

/* Fixed 256-byte file header. Every field is naturally aligned (zero implicit padding). */
typedef struct {
    char     magic[8];            /* "KLMBIN01" */
    uint32_t version;             /* 1 */
    uint32_t num_tensors;
    uint32_t vocab_size;          /* padded embedding rows, e.g. 4160 */
    uint32_t hidden_size;         /* 512 */
    uint32_t num_layers;          /* 24 */
    uint32_t num_heads;           /* 8 (attention Q heads) */
    uint32_t num_kv_heads;        /* 4 (attention KV heads) */
    uint32_t head_dim;            /* 64 (attention head dim) */
    uint32_t intermediate_size;   /* 1408 (SwiGLU) */
    uint32_t max_ctx;             /* 32768 */
    uint32_t ngram_size;          /* n_bigrams + n_trigrams */
    float    rope_theta;          /* 10000.0f */
    float    rms_eps;             /* 1e-6f */
    uint32_t real_vocab;          /* 4100 (ids >= real_vocab suppressed) */
    uint64_t layer_type_mask;     /* bit i = 1 for Attention, 0 for Gated DeltaNet-2 */
    uint64_t tokenizer_offset;    /* 64-byte aligned offset of embedded binary tokenizer */
    uint64_t tokenizer_size;      /* byte size of embedded binary tokenizer */
    uint64_t checksum_xxh64;      /* XXH64 of whole file with this field zeroed */

    /* KLM hybrid architecture parameters (stored explicitly; no magic constants in C) */
    uint32_t gdn_heads;           /* 4 */
    uint32_t gdn_head_dim;        /* 128 */
    uint32_t conv_kernel;         /* 4 */
    uint32_t n_bigrams;           /* 125000 */
    uint32_t n_trigrams;          /* 38000 */
    uint32_t ngram_dim;           /* 32 */
    uint32_t bos_token_id;        /* 1 */
    uint32_t eos_token_id;        /* 2 */
    uint32_t pad_token_id;        /* 0 */
    uint32_t im_start_id;         /* 4096 */
    uint32_t im_end_id;           /* 4097 */
    uint32_t think_start_id;      /* 4098 */
    uint32_t think_end_id;        /* 4099 */
    uint32_t yarn_orig_max_pos;   /* 2048 */
    float    yarn_factor;         /* 16.0f */
    float    gdn_norm_eps;        /* 1e-5f */
    float    decay_floor;         /* -20.0f */
    uint32_t tie_word_embeddings; /* 1 */
    uint64_t chat_template_offset;/* 64-byte aligned offset of embedded UTF-8 Jinja2 chat_template (0 if absent) */
    uint64_t chat_template_size;  /* byte length of embedded chat_template */
    uint32_t moe_experts;         /* 0 or 1 = dense SwiGLU, N >= 2 = N-expert Sparse MoE */
    uint32_t moe_top_k;           /* 1 or 2 active experts per token */
    uint32_t moe_shared_expert;   /* 0 = none (Option C), 1 = shared expert */
    uint32_t moe_expert_ff;       /* per-expert SwiGLU intermediate width (e.g. 1408) */
    uint32_t moe_router_type;     /* 0 = linear softmax, 1 = 2-layer Cosine+SiLU+Sigmoid MLP */
    uint32_t moe_router_hidden;   /* bottleneck hidden dim for MLP router (e.g. 64) */
    float    moe_router_ema;      /* light tag-reset Turn EMA inertia (e.g. 0.12f) */
    float    moe_top2_conf_tau;   /* adaptive Top-1/Top-2 threshold on s1/(s1+s2) (e.g. 0.65f) */
    uint8_t  reserved[40];        /* zero-padded to 256 bytes */
} klm_header_t;

/* Fixed 128-byte tensor descriptor. Table starts at file offset 256. */
typedef struct {
    char     name[64];            /* null-terminated tensor name */
    uint32_t dtype;               /* klm_dtype_t */
    uint32_t ndim;                /* 1..4 */
    uint32_t shape[4];
    uint64_t data_offset;         /* 64-byte aligned from file start */
    uint64_t byte_size;
    uint8_t  reserved[24];        /* zero-padded to 128 bytes */
} klm_tensor_desc_t;

/* Group-32 quantized block formats (strict ISO C11, natural alignment 2, exact sizes) */
typedef struct {
    uint16_t d;                   /* IEEE-754 f16 scale */
    int8_t   qs[32];              /* signed int8 [-127..127] */
} klm_q8_0_t;                     /* 34 bytes / 32 weights */

typedef struct {
    uint16_t d;                   /* IEEE-754 f16 scale */
    uint8_t  qh[4];               /* little-endian uint32 bitmask of bit 4 for weights 0..31 */
    uint8_t  qs[16];              /* low nibbles: 0..15, high nibbles: 16..31; bias -16 */
} klm_q5_0_t;                     /* 22 bytes / 32 weights */

typedef struct {
    uint16_t d;                   /* IEEE-754 f16 scale */
    uint8_t  qs[16];              /* low nibbles: 0..15, high nibbles: 16..31; bias -8 */
} klm_q4_0_t;                     /* 18 bytes / 32 weights */

/* Embedded binary tokenizer header */
typedef struct {
    uint32_t magic;               /* KLM_TOK_MAGIC */
    uint32_t vocab_size;          /* 4100 */
    uint32_t num_merges;
    uint32_t num_special;
    uint16_t byte_to_id[256];     /* raw byte 0..255 -> base BPE token id */
} klm_tok_header_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(klm_header_t)      == 256, "klm_header_t must be 256 bytes");
_Static_assert(sizeof(klm_tensor_desc_t) == 128, "klm_tensor_desc_t must be 128 bytes");
_Static_assert(sizeof(klm_q8_0_t)        == 34,  "klm_q8_0_t must be 34 bytes");
_Static_assert(sizeof(klm_q5_0_t)        == 22,  "klm_q5_0_t must be 22 bytes");
_Static_assert(sizeof(klm_q4_0_t)        == 18,  "klm_q4_0_t must be 18 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* KLM_FORMAT_H */
