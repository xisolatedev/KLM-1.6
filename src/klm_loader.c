/*
 * klm_loader.c - Zero-copy mmap()/MapViewOfFile() loader, XXH64 checksum validation,
 * tensor binding, and YaRN RoPE / AttnRes precomputation.
 */
#include "klm_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

/* ------------------------------------------------------------------ Standalone XXH64 */
static const uint64_t XXH_P1 = 11400714785074694791ULL;
static const uint64_t XXH_P2 = 14029467366897019727ULL;
static const uint64_t XXH_P3 =  1609587929392839161ULL;
static const uint64_t XXH_P4 =  9650029242287828579ULL;
static const uint64_t XXH_P5 =  2870177450012600261ULL;

static inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t xxh64_round(uint64_t acc, uint64_t input) {
    acc += input * XXH_P2;
    acc = rotl64(acc, 31);
    acc *= XXH_P1;
    return acc;
}

static inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) {
    val = xxh64_round(0, val);
    acc ^= val;
    acc = acc * XXH_P1 + XXH_P4;
    return acc;
}

uint64_t klm_xxh64(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    const uint8_t *end = p + len;
    uint64_t h64;

    if (len >= 32) {
        const uint8_t *limit = end - 32;
        uint64_t v1 = seed + XXH_P1 + XXH_P2;
        uint64_t v2 = seed + XXH_P2;
        uint64_t v3 = seed + 0;
        uint64_t v4 = seed - XXH_P1;
        do {
            v1 = xxh64_round(v1, read_u64_le(p));      p += 8;
            v2 = xxh64_round(v2, read_u64_le(p));      p += 8;
            v3 = xxh64_round(v3, read_u64_le(p));      p += 8;
            v4 = xxh64_round(v4, read_u64_le(p));      p += 8;
        } while (p <= limit);

        h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = seed + XXH_P5;
    }

    h64 += (uint64_t)len;

    while (p + 8 <= end) {
        uint64_t k1 = xxh64_round(0, read_u64_le(p));
        h64 ^= k1;
        h64 = rotl64(h64, 27) * XXH_P1 + XXH_P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= (uint64_t)read_u32_le(p) * XXH_P1;
        h64 = rotl64(h64, 23) * XXH_P2 + XXH_P3;
        p += 4;
    }
    while (p < end) {
        h64 ^= (uint64_t)(*p++) * XXH_P5;
        h64 = rotl64(h64, 11) * XXH_P1;
    }

    h64 ^= h64 >> 33;
    h64 *= XXH_P2;
    h64 ^= h64 >> 29;
    h64 *= XXH_P3;
    h64 ^= h64 >> 32;
    return h64;
}

/* Compute XXH64 of the mapped file treating bytes [88..95] (checksum_xxh64) as zero without modifying the map. */
static uint64_t xxh64_file_zero_crc(const uint8_t *base, size_t len) {
    /* First 128 bytes copied to stack with [88..95] zeroed, then stream rest through identical 4-lane state */
    if (len < 256) return 0;
    uint8_t first[128];
    memcpy(first, base, 128);
    memset(first + 88, 0, 8);

    const uint8_t *p = first;
    uint64_t v1 = 0 + XXH_P1 + XXH_P2;
    uint64_t v2 = 0 + XXH_P2;
    uint64_t v3 = 0;
    uint64_t v4 = 0 - XXH_P1;
    for (int i = 0; i < 4; i++) {
        v1 = xxh64_round(v1, read_u64_le(p)); p += 8;
        v2 = xxh64_round(v2, read_u64_le(p)); p += 8;
        v3 = xxh64_round(v3, read_u64_le(p)); p += 8;
        v4 = xxh64_round(v4, read_u64_le(p)); p += 8;
    }
    p = base + 128;
    const uint8_t *end = base + len;
    const uint8_t *limit = end - 32;
    while (p <= limit) {
        v1 = xxh64_round(v1, read_u64_le(p)); p += 8;
        v2 = xxh64_round(v2, read_u64_le(p)); p += 8;
        v3 = xxh64_round(v3, read_u64_le(p)); p += 8;
        v4 = xxh64_round(v4, read_u64_le(p)); p += 8;
    }
    uint64_t h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
    h64 = xxh64_merge_round(h64, v1);
    h64 = xxh64_merge_round(h64, v2);
    h64 = xxh64_merge_round(h64, v3);
    h64 = xxh64_merge_round(h64, v4);
    h64 += (uint64_t)len;

    while (p + 8 <= end) {
        uint64_t k1 = xxh64_round(0, read_u64_le(p));
        h64 ^= k1;
        h64 = rotl64(h64, 27) * XXH_P1 + XXH_P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= (uint64_t)read_u32_le(p) * XXH_P1;
        h64 = rotl64(h64, 23) * XXH_P2 + XXH_P3;
        p += 4;
    }
    while (p < end) {
        h64 ^= (uint64_t)(*p++) * XXH_P5;
        h64 = rotl64(h64, 11) * XXH_P1;
    }
    h64 ^= h64 >> 33;
    h64 *= XXH_P2;
    h64 ^= h64 >> 29;
    h64 *= XXH_P3;
    h64 ^= h64 >> 32;
    return h64;
}

/* ------------------------------------------------------------------ Timing & Memory Info */
double klm_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

double klm_peak_rss_mb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
        return (double)ru.ru_maxrss / 1024.0;
#endif
    }
    return 0.0;
#endif
}

double klm_current_rss_mb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return klm_peak_rss_mb();
    long pages = 0, rss = 0;
    if (fscanf(f, "%ld %ld", &pages, &rss) != 2) rss = 0;
    fclose(f);
    return (double)rss * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
#endif
}

/* ------------------------------------------------------------------ Tensor Binding */
static int bind_tensor(klm_model_t *m, const klm_tensor_desc_t *d, const uint8_t *base) {
    klm_tensor_t tv;
    tv.data      = base + d->data_offset;
    tv.dtype     = d->dtype;
    tv.ndim      = d->ndim;
    tv.byte_size = d->byte_size;
    for (int i = 0; i < 4; i++) tv.shape[i] = d->shape[i];

    const char *n = d->name;
    if (strcmp(n, "model.embed.weight") == 0)              { m->embed = tv; return 0; }
    if (strcmp(n, "model.norm.weight") == 0)               { m->norm = tv; return 0; }
    if (strcmp(n, "model.attn_res_query") == 0)            { m->attn_res_query = tv; return 0; }
    if (strcmp(n, "model.attn_res_norm") == 0)             { m->attn_res_norm = tv; return 0; }
    if (strcmp(n, "model.memory.bigram_keys") == 0)        { m->bigram_keys = tv; return 0; }
    if (strcmp(n, "model.memory.trigram_keys") == 0)       { m->trigram_keys = tv; return 0; }
    if (strcmp(n, "model.memory.bigram.weight") == 0)      { m->bigram_emb = tv; return 0; }
    if (strcmp(n, "model.memory.trigram.weight") == 0)     { m->trigram_emb = tv; return 0; }
    if (strcmp(n, "model.memory.bigram_proj.weight") == 0) { m->bigram_proj = tv; return 0; }
    if (strcmp(n, "model.memory.trigram_proj.weight") == 0){ m->trigram_proj = tv; return 0; }

    if (strncmp(n, "model.blocks.", 13) == 0) {
        char *endp = NULL;
        unsigned long idx = strtoul(n + 13, &endp, 10);
        if (!endp || *endp != '.' || idx >= m->hdr.num_layers) return -1;
        const char *sub = endp + 1;
        klm_block_weights_t *b = &m->blocks[idx];

        if (strcmp(sub, "mixer_norm.weight") == 0)      { b->mixer_norm = tv; return 0; }
        if (strcmp(sub, "ffn_norm.weight") == 0)        { b->ffn_norm = tv; return 0; }
        if (strcmp(sub, "ffn.gate.weight") == 0)        { b->ffn_gate = tv; return 0; }
        if (strcmp(sub, "ffn.up.weight") == 0)          { b->ffn_up = tv; return 0; }
        if (strcmp(sub, "ffn.down.weight") == 0)        { b->ffn_down = tv; return 0; }
        if (strcmp(sub, "ffn_router.weight") == 0 || strcmp(sub, "ffn.router.weight") == 0) {
            b->ffn_router = tv;
            return 0;
        }
        if (strcmp(sub, "ffn.router_w1.weight") == 0) { b->ffn_router_w1 = tv; return 0; }
        if (strcmp(sub, "ffn.router_w2.weight") == 0) { b->ffn_router_w2 = tv; return 0; }
        if (strcmp(sub, "ffn.router_bias") == 0 || strcmp(sub, "ffn.router_bias.weight") == 0) {
            b->ffn_router_bias = tv;
            return 0;
        }
        /* Generic N-expert binding: ffn_e{k}_{gate,up,down}.weight or ffn.experts.{k}.{gate,up,down}.weight */
        if (b->num_experts >= 2) {
            unsigned long eidx = 0;
            const char *kind = NULL;
            if (strncmp(sub, "ffn_e", 5) == 0) {
                char *ep = NULL;
                eidx = strtoul(sub + 5, &ep, 10);
                if (ep && *ep == '_') kind = ep + 1;
            } else if (strncmp(sub, "ffn.experts.", 12) == 0) {
                char *ep = NULL;
                eidx = strtoul(sub + 12, &ep, 10);
                if (ep && *ep == '.') kind = ep + 1;
            }
            if (kind && eidx < b->num_experts) {
                if      (strcmp(kind, "gate.weight") == 0 || strcmp(kind, "gate_proj.weight") == 0) { b->ffn_e_gate[eidx] = tv; return 0; }
                else if (strcmp(kind, "up.weight")   == 0 || strcmp(kind, "up_proj.weight")   == 0) { b->ffn_e_up[eidx]   = tv; return 0; }
                else if (strcmp(kind, "down.weight") == 0 || strcmp(kind, "down_proj.weight") == 0) { b->ffn_e_down[eidx] = tv; return 0; }
            }
        }
        if (strcmp(sub, "mixer.q_proj.weight") == 0)    { b->q_proj = tv; return 0; }
        if (strcmp(sub, "mixer.k_proj.weight") == 0)    { b->k_proj = tv; return 0; }
        if (strcmp(sub, "mixer.v_proj.weight") == 0)    { b->v_proj = tv; return 0; }
        if (strcmp(sub, "mixer.o_proj.weight") == 0)    { b->o_proj = tv; return 0; }

        if (b->is_attention) {
            if (strcmp(sub, "mixer.gate_proj.weight") == 0) { b->gate_proj = tv; return 0; }
            if (strcmp(sub, "mixer.q_norm.weight") == 0)    { b->q_norm = tv; return 0; }
            if (strcmp(sub, "mixer.k_norm.weight") == 0)    { b->k_norm = tv; return 0; }
            if (strcmp(sub, "mixer.value_mix") == 0)        { b->value_mix = tv; return 0; }
        } else {
            if (strcmp(sub, "mixer.q_conv1d.weight") == 0)  { b->q_conv1d = tv; return 0; }
            if (strcmp(sub, "mixer.k_conv1d.weight") == 0)  { b->k_conv1d = tv; return 0; }
            if (strcmp(sub, "mixer.v_conv1d.weight") == 0)  { b->v_conv1d = tv; return 0; }
            if (strcmp(sub, "mixer.f_proj.0.weight") == 0)  { b->f_proj_0 = tv; return 0; }
            if (strcmp(sub, "mixer.f_proj.1.weight") == 0)  { b->f_proj_1 = tv; return 0; }
            if (strcmp(sub, "mixer.b_proj.weight") == 0)    { b->b_proj = tv; return 0; }
            if (strcmp(sub, "mixer.w_proj.weight") == 0)    { b->w_proj = tv; return 0; }
            if (strcmp(sub, "mixer.A_log") == 0)            { b->A_log = tv; return 0; }
            if (strcmp(sub, "mixer.dt_bias") == 0)          { b->dt_bias = tv; return 0; }
            if (strcmp(sub, "mixer.g_proj.0.weight") == 0)  { b->g_proj_0 = tv; return 0; }
            if (strcmp(sub, "mixer.g_proj.1.weight") == 0)  { b->g_proj_1_w = tv; return 0; }
            if (strcmp(sub, "mixer.g_proj.1.bias") == 0)    { b->g_proj_1_b = tv; return 0; }
            if (strcmp(sub, "mixer.o_norm.weight") == 0)    { b->o_norm = tv; return 0; }
        }
    }
    fprintf(stderr, "[klm_loader] warning: unbound tensor '%s'\n", n);
    return 0;
}

/* Exact YaRN rope_frequencies matching modeling_klm.py */
static void compute_yarn_rope(klm_model_t *m) {
    uint32_t hd = m->hdr.head_dim;
    uint32_t half = hd / 2;
    double theta = (double)m->hdr.rope_theta;
    double yf = (double)m->hdr.yarn_factor;
    double orig = (double)m->hdr.yarn_orig_max_pos;
    m->rope_inv_freq = (float *)malloc(half * sizeof(float));

    if (yf == 1.0) {
        for (uint32_t i = 0; i < half; i++) {
            m->rope_inv_freq[i] = (float)(1.0 / pow(theta, (double)(2 * i) / (double)hd));
        }
        m->rope_mscale = 1.0f;
        return;
    }

    const double pi = 3.14159265358979323846;
    double turns_fast = (double)hd * log(orig / (32.0 * 2.0 * pi)) / (2.0 * log(theta));
    double turns_slow = (double)hd * log(orig / (1.0  * 2.0 * pi)) / (2.0 * log(theta));
    double low  = floor(turns_fast);
    if (low < 0.0) low = 0.0;
    double high = ceil(turns_slow);
    if (high > (double)(hd - 1)) high = (double)(hd - 1);
    double span = high - low;
    if (span < 1e-3) span = 1e-3;

    for (uint32_t i = 0; i < half; i++) {
        double freq = 1.0 / pow(theta, (double)(2 * i) / (double)hd);
        double ramp = ((double)i - low) / span;
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        m->rope_inv_freq[i] = (float)((freq / yf) * ramp + freq * (1.0 - ramp));
    }
    m->rope_mscale = (float)(0.1 * log(yf) + 1.0);
}

/* ------------------------------------------------------------------ Native GGUF v3 Zero-Copy Loader */
static size_t gguf_skip_scalar(const uint8_t *bytes, size_t size, size_t pos, uint32_t vtype) {
    if (vtype == 0 || vtype == 1 || vtype == 7) return pos + 1;
    if (vtype == 2 || vtype == 3) return pos + 2;
    if (vtype == 4 || vtype == 5 || vtype == 6) return pos + 4;
    if (vtype == 10 || vtype == 11 || vtype == 12) return pos + 8;
    if (vtype == 8) {
        if (pos + 8 > size) return size + 1;
        uint64_t n = read_u64_le(bytes + pos);
        return pos + 8 + (size_t)n;
    }
    return size + 1;
}

static size_t gguf_skip_value(const uint8_t *bytes, size_t size, size_t pos, uint32_t vtype) {
    if (vtype == 9) {
        if (pos + 12 > size) return size + 1;
        uint32_t et = read_u32_le(bytes + pos);
        uint64_t cnt = read_u64_le(bytes + pos + 4);
        pos += 12;
        if (et != 8 && et != 9) {
            size_t esz = (et <= 1 || et == 7) ? 1 : (et <= 3) ? 2 : (et <= 6) ? 4 : 8;
            return pos + (size_t)cnt * esz;
        }
        for (uint64_t i = 0; i < cnt && pos <= size; i++) {
            pos = gguf_skip_value(bytes, size, pos, et);
        }
        return pos;
    }
    return gguf_skip_scalar(bytes, size, pos, vtype);
}

static int ggml_type_to_klm_dtype(uint32_t gt) {
    switch (gt) {
        case 0:  return KLM_DTYPE_F32;
        case 1:  return KLM_DTYPE_F16;
        case 2:  return KLM_DTYPE_Q4_0;
        case 6:  return KLM_DTYPE_Q5_0;
        case 8:  return KLM_DTYPE_Q8_0;
        case 26: return KLM_DTYPE_I32;
        case 27: return KLM_DTYPE_I64;
        case 30: return KLM_DTYPE_BF16;
        default: return -1;
    }
}

static uint64_t klm_tensor_byte_size(uint32_t dtype, uint64_t nelems) {
    switch (dtype) {
        case KLM_DTYPE_F32:  return nelems * 4ULL;
        case KLM_DTYPE_F16:  return nelems * 2ULL;
        case KLM_DTYPE_BF16: return nelems * 2ULL;
        case KLM_DTYPE_I32:  return nelems * 4ULL;
        case KLM_DTYPE_I64:  return nelems * 8ULL;
        case KLM_DTYPE_Q8_0: return (nelems / 32ULL) * 34ULL;
        case KLM_DTYPE_Q5_0: return (nelems / 32ULL) * 22ULL;
        case KLM_DTYPE_Q4_0: return (nelems / 32ULL) * 18ULL;
        default: return 0;
    }
}

static int load_gguf_v3(klm_model_t *m, const uint8_t *bytes, size_t size) {
    if (size < 24) return -2;
    uint32_t version   = read_u32_le(bytes + 4);
    uint64_t n_tensors = read_u64_le(bytes + 8);
    uint64_t n_kv      = read_u64_le(bytes + 16);
    if (version != 3 || n_tensors == 0 || n_tensors > 100000) {
        fprintf(stderr, "[klm_loader] unsupported GGUF version %u\n", version);
        return -2;
    }

    /* Defaults matching KLM-1.6-Chat (overridden by GGUF metadata KVs below) */
    memcpy(m->hdr.magic, KLM_MAGIC, 8);
    m->hdr.version             = 1;
    m->hdr.num_tensors         = (uint32_t)n_tensors;
    m->hdr.real_vocab          = 4100;
    m->hdr.bos_token_id        = 1;
    m->hdr.eos_token_id        = 2;
    m->hdr.pad_token_id        = 0;
    m->hdr.im_start_id         = 4096;
    m->hdr.im_end_id           = 4097;
    m->hdr.think_start_id      = 4098;
    m->hdr.think_end_id        = 4099;
    m->hdr.conv_kernel         = 4;
    m->hdr.yarn_factor         = 16.0f;
    m->hdr.yarn_orig_max_pos   = 2048;
    m->hdr.gdn_norm_eps        = 1e-5f;
    m->hdr.decay_floor         = -20.0f;
    m->hdr.tie_word_embeddings = 1;

    uint32_t alignment = 32;
    const uint8_t  *tok_arr    = NULL; uint32_t tok_cnt    = 0;
    const uint32_t *ttype_arr  = NULL; uint32_t ttype_cnt  = 0;
    const uint8_t  *merges_arr = NULL; uint32_t merges_cnt = 0;

    size_t pos = 24;
    for (uint64_t i = 0; i < n_kv; i++) {
        if (pos + 12 > size) return -4;
        uint64_t klen = read_u64_le(bytes + pos); pos += 8;
        if (pos + klen + 4 > size) return -4;
        const char *kstr = (const char *)(bytes + pos); pos += (size_t)klen;
        uint32_t vtype = read_u32_le(bytes + pos); pos += 4;

        char key[128];
        size_t clen = (klen < sizeof(key) - 1) ? (size_t)klen : (sizeof(key) - 1);
        memcpy(key, kstr, clen);
        key[clen] = '\0';

        size_t vpos = pos;
        size_t next = gguf_skip_value(bytes, size, pos, vtype);
        if (next > size) return -4;

        if (vtype == 4) { /* uint32 */
            uint32_t u = read_u32_le(bytes + vpos);
            if      (strcmp(key, "general.alignment") == 0)                 alignment = u;
            else if (strcmp(key, "klm.context_length") == 0)                m->hdr.max_ctx = u;
            else if (strcmp(key, "klm.embedding_length") == 0)              m->hdr.hidden_size = u;
            else if (strcmp(key, "klm.block_count") == 0)                   m->hdr.num_layers = u;
            else if (strcmp(key, "klm.feed_forward_length") == 0)           m->hdr.intermediate_size = u;
            else if (strcmp(key, "klm.attention.head_count") == 0)          m->hdr.num_heads = u;
            else if (strcmp(key, "klm.attention.head_count_kv") == 0)       m->hdr.num_kv_heads = u;
            else if (strcmp(key, "klm.attention.key_length") == 0)          m->hdr.head_dim = u;
            else if (strcmp(key, "klm.rope.scaling.original_context_length") == 0) m->hdr.yarn_orig_max_pos = u;
            else if (strcmp(key, "klm.gdn.head_count") == 0)                m->hdr.gdn_heads = u;
            else if (strcmp(key, "klm.gdn.head_dim") == 0)                  m->hdr.gdn_head_dim = u;
            else if (strcmp(key, "klm.gdn.conv_kernel") == 0)               m->hdr.conv_kernel = u;
            else if (strcmp(key, "klm.ngram.n_bigrams") == 0)               m->hdr.n_bigrams = u;
            else if (strcmp(key, "klm.ngram.n_trigrams") == 0)              m->hdr.n_trigrams = u;
            else if (strcmp(key, "klm.ngram.dim") == 0)                     m->hdr.ngram_dim = u;
            else if (strcmp(key, "klm.real_vocab") == 0)                    m->hdr.real_vocab = u;
            else if (strcmp(key, "klm.moe_experts") == 0)                   m->hdr.moe_experts = u;
            else if (strcmp(key, "klm.moe_top_k") == 0)                     m->hdr.moe_top_k = u;
            else if (strcmp(key, "klm.moe_shared_expert") == 0)             m->hdr.moe_shared_expert = u;
            else if (strcmp(key, "klm.moe_expert_ff") == 0)                 m->hdr.moe_expert_ff = u;
            else if (strcmp(key, "klm.moe_router_hidden") == 0)             m->hdr.moe_router_hidden = u;
            else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0)       m->hdr.bos_token_id = u;
            else if (strcmp(key, "tokenizer.ggml.padding_token_id") == 0)   m->hdr.pad_token_id = u;
        } else if (vtype == 10) { /* uint64 */
            uint64_t u64 = read_u64_le(bytes + vpos);
            if (strcmp(key, "klm.layer_type_mask") == 0) m->hdr.layer_type_mask = u64;
        } else if (vtype == 6) { /* float32 */
            float f;
            memcpy(&f, bytes + vpos, 4);
            if      (strcmp(key, "klm.attention.layer_norm_rms_epsilon") == 0) m->hdr.rms_eps = f;
            else if (strcmp(key, "klm.rope.freq_base") == 0)                   m->hdr.rope_theta = f;
            else if (strcmp(key, "klm.rope.scaling.factor") == 0)              m->hdr.yarn_factor = f;
            else if (strcmp(key, "klm.gdn.norm_eps") == 0)                     m->hdr.gdn_norm_eps = f;
            else if (strcmp(key, "klm.gdn.decay_floor") == 0)                  m->hdr.decay_floor = f;
            else if (strcmp(key, "klm.moe_router_ema") == 0)                   m->hdr.moe_router_ema = f;
            else if (strcmp(key, "klm.moe_top2_conf_tau") == 0)                m->hdr.moe_top2_conf_tau = f;
        } else if (vtype == 7) { /* bool */
            if (strcmp(key, "klm.tie_word_embeddings") == 0) m->hdr.tie_word_embeddings = bytes[vpos] ? 1u : 0u;
        } else if (vtype == 8) { /* string */
            uint64_t slen = read_u64_le(bytes + vpos);
            const char *sptr = (const char *)(bytes + vpos + 8);
            if (strcmp(key, "general.architecture") == 0) {
                if (slen != 3 || memcmp(sptr, "klm", 3) != 0) {
                    fprintf(stderr, "[klm_loader] GGUF architecture is not 'klm'\n");
                    return -2;
                }
            } else if (strcmp(key, "klm.moe_router_type") == 0) {
                if (slen == 11 && memcmp(sptr, "mlp_sigmoid", 11) == 0) m->hdr.moe_router_type = 1u;
                else m->hdr.moe_router_type = 0u;
            } else if (strcmp(key, "tokenizer.chat_template") == 0) {
                m->chat_template     = sptr;
                m->chat_template_len = (size_t)slen;
            }
        } else if (vtype == 9) { /* array */
            uint32_t et = read_u32_le(bytes + vpos);
            uint64_t cnt = read_u64_le(bytes + vpos + 4);
            if (strcmp(key, "tokenizer.ggml.tokens") == 0 && et == 8) {
                tok_arr = bytes + vpos + 12;
                tok_cnt = (uint32_t)cnt;
                m->hdr.vocab_size = (uint32_t)cnt;
            } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && et == 4) {
                ttype_arr = (const uint32_t *)(bytes + vpos + 12);
                ttype_cnt = (uint32_t)cnt;
            } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && et == 8) {
                merges_arr = bytes + vpos + 12;
                merges_cnt = (uint32_t)cnt;
            }
        }
        pos = next;
    }

    m->hdr.ngram_size = m->hdr.n_bigrams + m->hdr.n_trigrams;
    if (m->hdr.head_dim == 0 && m->hdr.num_heads > 0) m->hdr.head_dim = m->hdr.hidden_size / m->hdr.num_heads;

    if (klm_tokenizer_init_from_gguf(&m->tok, tok_arr, tok_cnt, ttype_arr, ttype_cnt, merges_arr, merges_cnt) != 0) {
        fprintf(stderr, "[klm_loader] GGUF tokenizer init failed\n");
        return -5;
    }

    uint32_t L = m->hdr.num_layers;
    m->blocks        = (klm_block_weights_t *)calloc(L, sizeof(klm_block_weights_t));
    m->attn_layer_id = (int32_t *)malloc(L * sizeof(int32_t));
    m->gdn_layer_id  = (int32_t *)malloc(L * sizeof(int32_t));
    if (!m->blocks || !m->attn_layer_id || !m->gdn_layer_id) return -6;

    uint32_t na = 0, ng = 0;
    uint32_t n_exp = m->hdr.moe_experts;
    if (n_exp >= 2 && m->hdr.moe_top_k == 0) m->hdr.moe_top_k = 1;
    if (n_exp >= 2 && m->hdr.moe_expert_ff == 0) m->hdr.moe_expert_ff = m->hdr.intermediate_size;
    for (uint32_t i = 0; i < L; i++) {
        bool is_attn = ((m->hdr.layer_type_mask >> i) & 1ULL) != 0;
        m->blocks[i].is_attention = is_attn;
        if (n_exp >= 2) {
            m->blocks[i].num_experts = n_exp;
            m->blocks[i].ffn_e_gate  = (klm_tensor_t *)calloc(n_exp, sizeof(klm_tensor_t));
            m->blocks[i].ffn_e_up    = (klm_tensor_t *)calloc(n_exp, sizeof(klm_tensor_t));
            m->blocks[i].ffn_e_down  = (klm_tensor_t *)calloc(n_exp, sizeof(klm_tensor_t));
            if (!m->blocks[i].ffn_e_gate || !m->blocks[i].ffn_e_up || !m->blocks[i].ffn_e_down) return -6;
        }
        if (is_attn) { m->attn_layer_id[i] = (int32_t)(na++); m->gdn_layer_id[i] = -1; }
        else         { m->attn_layer_id[i] = -1; m->gdn_layer_id[i] = (int32_t)(ng++); }
    }
    m->num_attn_layers = na;
    m->num_gdn_layers  = ng;

    /* Parse tensor descriptors into temporary array, then compute data_base and bind zero-copy pointers */
    klm_tensor_desc_t *descs = (klm_tensor_desc_t *)calloc((size_t)n_tensors, sizeof(klm_tensor_desc_t));
    if (!descs) return -6;

    for (uint64_t i = 0; i < n_tensors; i++) {
        if (pos + 8 > size) { free(descs); return -4; }
        uint64_t nlen = read_u64_le(bytes + pos); pos += 8;
        if (pos + nlen + 4 > size) { free(descs); return -4; }
        size_t cp = (nlen < 63) ? (size_t)nlen : 63;
        memcpy(descs[i].name, bytes + pos, cp);
        descs[i].name[cp] = '\0';
        pos += (size_t)nlen;

        uint32_t ndim = read_u32_le(bytes + pos); pos += 4;
        if (ndim == 0 || ndim > 4 || pos + ndim * 8 + 12 > size) { free(descs); return -4; }
        uint64_t ggml_dims[4] = {0};
        uint64_t nelems = 1;
        for (uint32_t d = 0; d < ndim; d++) {
            ggml_dims[d] = read_u64_le(bytes + pos); pos += 8;
            nelems *= ggml_dims[d];
        }
        /* Reverse GGML innermost-first dims back to C row-major shape */
        descs[i].ndim = ndim;
        for (uint32_t d = 0; d < ndim; d++) {
            descs[i].shape[d] = (uint32_t)ggml_dims[ndim - 1 - d];
        }
        uint32_t gtype = read_u32_le(bytes + pos); pos += 4;
        uint64_t rel_off = read_u64_le(bytes + pos); pos += 8;
        int kdt = ggml_type_to_klm_dtype(gtype);
        if (kdt < 0) {
            fprintf(stderr, "[klm_loader] unsupported GGML type %u for '%s'\n", gtype, descs[i].name);
            free(descs);
            return -7;
        }
        descs[i].dtype       = (uint32_t)kdt;
        descs[i].data_offset = rel_off; /* relative for now; data_base added below */
        descs[i].byte_size   = klm_tensor_byte_size((uint32_t)kdt, nelems);
    }

    size_t align_mask = (size_t)(alignment > 0 ? alignment : 32) - 1;
    size_t data_base  = (pos + align_mask) & ~align_mask;

    for (uint64_t i = 0; i < n_tensors; i++) {
        descs[i].data_offset += (uint64_t)data_base;
        if (descs[i].data_offset + descs[i].byte_size > size) {
            fprintf(stderr, "[klm_loader] GGUF tensor '%s' out of bounds\n", descs[i].name);
            free(descs);
            return -7;
        }
        if (bind_tensor(m, &descs[i], bytes) != 0) {
            free(descs);
            return -8;
        }
    }
    free(descs);
    return 0;
}

int klm_model_load(klm_model_t *m, const char *path, bool verify_checksum) {
    memset(m, 0, sizeof(*m));

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[klm_loader] failed to open '%s'\n", path);
        return -1;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(hFile, &fsz) || fsz.QuadPart < 24) {
        CloseHandle(hFile);
        return -1;
    }
    HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) {
        CloseHandle(hFile);
        return -1;
    }
    void *base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        return -1;
    }
    m->os_file = hFile;
    m->os_map  = hMap;
    m->mmap_base = base;
    m->mmap_size = (size_t)fsz.QuadPart;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[klm_loader] failed to open '%s'\n", path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        close(fd);
        return -1;
    }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;
    m->mmap_base = base;
    m->mmap_size = (size_t)st.st_size;
#endif

    const uint8_t *bytes = (const uint8_t *)m->mmap_base;

    if (memcmp(bytes, KLM_GGUF_MAGIC, 4) == 0) {
        int grc = load_gguf_v3(m, bytes, m->mmap_size);
        if (grc != 0) {
            klm_model_free(m);
            return grc;
        }
    } else if (m->mmap_size >= 256 && memcmp(bytes, KLM_MAGIC, 8) == 0) {
        memcpy(&m->hdr, bytes, sizeof(klm_header_t));
        if (m->hdr.version != KLM_FORMAT_VERSION) {
            fprintf(stderr, "[klm_loader] invalid .klmbin version %u\n", m->hdr.version);
            klm_model_free(m);
            return -2;
        }
        if (verify_checksum) {
            uint64_t calc = xxh64_file_zero_crc(bytes, m->mmap_size);
            if (calc != m->hdr.checksum_xxh64) {
                fprintf(stderr, "[klm_loader] XXH64 checksum mismatch: file=%016llx calc=%016llx\n",
                        (unsigned long long)m->hdr.checksum_xxh64, (unsigned long long)calc);
                klm_model_free(m);
                return -3;
            }
        }

        size_t table_end = sizeof(klm_header_t) + (size_t)m->hdr.num_tensors * sizeof(klm_tensor_desc_t);
        if (table_end > m->mmap_size ||
            m->hdr.tokenizer_offset + m->hdr.tokenizer_size > m->mmap_size) {
            fprintf(stderr, "[klm_loader] truncated .klmbin file\n");
            klm_model_free(m);
            return -4;
        }

        if (klm_tokenizer_init(&m->tok, bytes + m->hdr.tokenizer_offset, (size_t)m->hdr.tokenizer_size) != 0) {
            fprintf(stderr, "[klm_loader] tokenizer init failed\n");
            klm_model_free(m);
            return -5;
        }

        if (m->hdr.chat_template_size > 0 &&
            m->hdr.chat_template_offset + m->hdr.chat_template_size <= m->mmap_size) {
            m->chat_template     = (const char *)(bytes + m->hdr.chat_template_offset);
            m->chat_template_len = (size_t)m->hdr.chat_template_size;
        }

        uint32_t L = m->hdr.num_layers;
        m->blocks        = (klm_block_weights_t *)calloc(L, sizeof(klm_block_weights_t));
        m->attn_layer_id = (int32_t *)malloc(L * sizeof(int32_t));
        m->gdn_layer_id  = (int32_t *)malloc(L * sizeof(int32_t));
        if (!m->blocks || !m->attn_layer_id || !m->gdn_layer_id) {
            klm_model_free(m);
            return -6;
        }

        uint32_t na = 0, ng = 0;
        for (uint32_t i = 0; i < L; i++) {
            bool is_attn = ((m->hdr.layer_type_mask >> i) & 1ULL) != 0;
            m->blocks[i].is_attention = is_attn;
            if (is_attn) {
                m->attn_layer_id[i] = (int32_t)(na++);
                m->gdn_layer_id[i]  = -1;
            } else {
                m->attn_layer_id[i] = -1;
                m->gdn_layer_id[i]  = (int32_t)(ng++);
            }
        }
        m->num_attn_layers = na;
        m->num_gdn_layers  = ng;

        const klm_tensor_desc_t *descs = (const klm_tensor_desc_t *)(bytes + sizeof(klm_header_t));
        for (uint32_t i = 0; i < m->hdr.num_tensors; i++) {
            if ((descs[i].data_offset & 63ULL) != 0 ||
                descs[i].data_offset + descs[i].byte_size > m->mmap_size) {
                fprintf(stderr, "[klm_loader] bad offset/alignment for tensor '%s'\n", descs[i].name);
                klm_model_free(m);
                return -7;
            }
            if (bind_tensor(m, &descs[i], bytes) != 0) {
                klm_model_free(m);
                return -8;
            }
        }
    } else {
        fprintf(stderr, "[klm_loader] unrecognized file format (expected GGUF v3 or KLMBIN01)\n");
        klm_model_free(m);
        return -2;
    }

    uint32_t L = m->hdr.num_layers;
    /* Precompute AttnRes combined queries: (2*L + 1) * D */
    uint32_t n_cons = 2 * L + 1;
    uint32_t D = m->hdr.hidden_size;
    m->ar_queries = (float *)malloc((size_t)n_cons * D * sizeof(float));
    float *q_row = (float *)malloc(D * sizeof(float));
    float *n_row = (float *)malloc(D * sizeof(float));
    if (!m->ar_queries || !q_row || !n_row) {
        free(q_row); free(n_row);
        klm_model_free(m);
        return -9;
    }
    for (uint32_t c = 0; c < n_cons; c++) {
        klm_dequant_row(&m->attn_res_query, c, q_row);
        klm_dequant_row(&m->attn_res_norm, c, n_row);
        for (uint32_t d = 0; d < D; d++) {
            m->ar_queries[(size_t)c * D + d] = q_row[d] * n_row[d];
        }
    }
    free(q_row);
    free(n_row);

    /* Verify critical 1D norm/gate tensors are F32 */
    if (m->norm.dtype != KLM_DTYPE_F32) {
        fprintf(stderr, "[klm_loader] model.norm.weight must be F32\n");
        klm_model_free(m);
        return -10;
    }
    for (uint32_t i = 0; i < L; i++) {
        if (m->blocks[i].mixer_norm.dtype != KLM_DTYPE_F32 ||
            m->blocks[i].ffn_norm.dtype   != KLM_DTYPE_F32) {
            fprintf(stderr, "[klm_loader] block %u norm must be F32\n", i);
            klm_model_free(m);
            return -10;
        }
    }

    compute_yarn_rope(m);
    return 0;
}

void klm_model_free(klm_model_t *m) {
    if (!m) return;
    klm_tokenizer_free(&m->tok);
    if (m->blocks) {
        for (uint32_t i = 0; i < m->hdr.num_layers; i++) {
            free(m->blocks[i].ffn_e_gate);
            free(m->blocks[i].ffn_e_up);
            free(m->blocks[i].ffn_e_down);
        }
    }
    free(m->blocks);
    free(m->attn_layer_id);
    free(m->gdn_layer_id);
    free(m->ar_queries);
    free(m->rope_inv_freq);

    if (m->mmap_base) {
#ifdef _WIN32
        UnmapViewOfFile(m->mmap_base);
        if (m->os_map)  CloseHandle((HANDLE)m->os_map);
        if (m->os_file) CloseHandle((HANDLE)m->os_file);
#else
        munmap(m->mmap_base, m->mmap_size);
#endif
    }
    memset(m, 0, sizeof(*m));
}
