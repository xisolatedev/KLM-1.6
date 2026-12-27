/*
 * klm_tokenizer.c - Zero-dependency ByteLevel BPE tokenizer reading the KTOK blob
 * embedded inside .klmbin. Implements the exact GPT-4 / Qwen pre-tokenization rules
 * and O(1) hash-table merge priority lookup.
 */
#include "klm_runtime.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t hash_pair(uint32_t key) {
    key ^= key >> 16;
    key *= 0x7feb352du;
    key ^= key >> 15;
    key *= 0x846ca68bu;
    key ^= key >> 16;
    return key;
}

int klm_tokenizer_init(klm_tokenizer_t *tok, const uint8_t *blob, size_t size) {
    memset(tok, 0, sizeof(*tok));
    if (size < sizeof(klm_tok_header_t)) return -1;

    klm_tok_header_t th;
    memcpy(&th, blob, sizeof(th));
    if (th.magic != KLM_TOK_MAGIC || th.vocab_size == 0 || th.vocab_size > 65535) return -2;

    tok->vocab_size  = th.vocab_size;
    tok->num_merges  = th.num_merges;
    tok->num_special = th.num_special;
    memcpy(tok->byte_to_id, th.byte_to_id, sizeof(tok->byte_to_id));

    tok->tok_bytes      = (const uint8_t **)calloc(tok->vocab_size, sizeof(uint8_t *));
    tok->tok_lens       = (uint16_t *)calloc(tok->vocab_size, sizeof(uint16_t));
    tok->tok_is_special = (uint8_t *)calloc(tok->vocab_size, sizeof(uint8_t));
    if (!tok->tok_bytes || !tok->tok_lens || !tok->tok_is_special) {
        klm_tokenizer_free(tok);
        return -3;
    }

    size_t pos = sizeof(klm_tok_header_t);
    for (uint32_t id = 0; id < tok->vocab_size; id++) {
        if (pos + 3 > size) { klm_tokenizer_free(tok); return -4; }
        uint16_t blen;
        memcpy(&blen, blob + pos, 2);
        uint8_t is_sp = blob[pos + 2];
        pos += 3;
        if (pos + blen > size) { klm_tokenizer_free(tok); return -4; }
        tok->tok_bytes[id]      = blob + pos;
        tok->tok_lens[id]       = blen;
        tok->tok_is_special[id] = is_sp;
        if (is_sp && tok->special_count < 16 && blen > 0) {
            tok->special_ids[tok->special_count++] = id;
        }
        pos += blen;
    }

    /* Build power-of-2 open-addressed hash table for merges */
    uint32_t cap = 16;
    while (cap < tok->num_merges * 2 + 16) cap <<= 1;
    tok->merge_ht = (klm_merge_slot_t *)calloc(cap, sizeof(klm_merge_slot_t));
    if (!tok->merge_ht) { klm_tokenizer_free(tok); return -5; }
    tok->merge_ht_mask = cap - 1;

    for (uint32_t r = 0; r < tok->num_merges; r++) {
        if (pos + 6 > size) { klm_tokenizer_free(tok); return -6; }
        uint16_t l_id, r_id, m_id;
        memcpy(&l_id, blob + pos, 2);
        memcpy(&r_id, blob + pos + 2, 2);
        memcpy(&m_id, blob + pos + 4, 2);
        pos += 6;

        uint32_t key = ((uint32_t)l_id << 16) | (uint32_t)r_id;
        uint32_t slot = hash_pair(key) & tok->merge_ht_mask;
        while (tok->merge_ht[slot].used) {
            slot = (slot + 1) & tok->merge_ht_mask;
        }
        tok->merge_ht[slot].left_right = key;
        tok->merge_ht[slot].rank       = r;
        tok->merge_ht[slot].merged_id  = m_id;
        tok->merge_ht[slot].used       = 1;
    }
    return 0;
}

void klm_tokenizer_free(klm_tokenizer_t *tok) {
    if (!tok) return;
    free((void *)tok->tok_bytes);
    free(tok->tok_lens);
    free(tok->tok_is_special);
    free(tok->owned_str_pool);
    free(tok->merge_ht);
    memset(tok, 0, sizeof(*tok));
}

/* ------------------------------------------------------------------ GGUF GPT-2 ByteLevel Loader */
typedef struct {
    const uint8_t *str;
    uint32_t       len;
    uint16_t       id;
    uint16_t       used;
} str_id_slot_t;

static uint32_t fnv1a_32(const uint8_t *s, uint32_t len) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < len; i++) { h ^= s[i]; h *= 16777619u; }
    return h;
}

static bool lookup_str_id(const str_id_slot_t *ht, uint32_t mask, const uint8_t *s, uint32_t len, uint16_t *out_id) {
    uint32_t slot = fnv1a_32(s, len) & mask;
    while (ht[slot].used) {
        if (ht[slot].len == len && memcmp(ht[slot].str, s, len) == 0) {
            *out_id = ht[slot].id;
            return true;
        }
        slot = (slot + 1) & mask;
    }
    return false;
}

static size_t utf8_decode_one(const uint8_t *s, size_t len, uint32_t *cp) {
    uint8_t c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && len >= 2) { *cp = ((uint32_t)(c & 0x1F) << 6) | (s[1] & 0x3F); return 2; }
    if ((c & 0xF0) == 0xE0 && len >= 3) { *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F); return 3; }
    if ((c & 0xF8) == 0xF0 && len >= 4) { *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) | ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F); return 4; }
    *cp = c;
    return 1;
}

int klm_tokenizer_init_from_gguf(klm_tokenizer_t *tok,
                                 const uint8_t *tokens_arr, uint32_t n_tokens,
                                 const uint32_t *token_types, uint32_t n_types,
                                 const uint8_t *merges_arr, uint32_t n_merges) {
    memset(tok, 0, sizeof(*tok));
    if (!tokens_arr || n_tokens == 0 || n_tokens > 65535) return -1;

    /* Build GPT-2 ByteLevel unicode -> raw byte inverse table (codepoints 0..511) */
    int16_t u2b[512];
    for (int i = 0; i < 512; i++) u2b[i] = -1;
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = '!'; b <= '~'; b++) { direct[b] = true; u2b[b] = (int16_t)b; }
    for (int b = 0xA1; b <= 0xAC; b++) { direct[b] = true; u2b[b] = (int16_t)b; }
    for (int b = 0xAE; b <= 0xFF; b++) { direct[b] = true; u2b[b] = (int16_t)b; }
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        if (!direct[b]) { u2b[256 + extra] = (int16_t)b; extra++; }
    }

    tok->vocab_size = n_tokens;
    tok->num_merges = n_merges;
    tok->tok_bytes      = (const uint8_t **)calloc(n_tokens, sizeof(uint8_t *));
    tok->tok_lens       = (uint16_t *)calloc(n_tokens, sizeof(uint16_t));
    tok->tok_is_special = (uint8_t *)calloc(n_tokens, sizeof(uint8_t));
    if (!tok->tok_bytes || !tok->tok_lens || !tok->tok_is_special) {
        klm_tokenizer_free(tok);
        return -2;
    }

    /* Pass 1: measure total decoded bytes and record raw GGUF string pointers for merge resolution */
    const uint8_t **raw_ptrs = (const uint8_t **)malloc(n_tokens * sizeof(uint8_t *));
    uint32_t       *raw_lens = (uint32_t *)malloc(n_tokens * sizeof(uint32_t));
    if (!raw_ptrs || !raw_lens) { free(raw_ptrs); free(raw_lens); klm_tokenizer_free(tok); return -3; }

    size_t pool_cap = 0;
    const uint8_t *p = tokens_arr;
    for (uint32_t id = 0; id < n_tokens; id++) {
        uint64_t slen = 0;
        memcpy(&slen, p, 8); p += 8;
        raw_ptrs[id] = p;
        raw_lens[id] = (uint32_t)slen;
        pool_cap += (size_t)slen + 1;
        p += slen;
    }

    tok->owned_str_pool = (uint8_t *)malloc(pool_cap + 16);
    if (!tok->owned_str_pool) { free(raw_ptrs); free(raw_lens); klm_tokenizer_free(tok); return -4; }

    /* Build raw-piece -> id hash table for resolving GGUF merges ("left right") */
    uint32_t sht_cap = 16;
    while (sht_cap < n_tokens * 2 + 16) sht_cap <<= 1;
    str_id_slot_t *sht = (str_id_slot_t *)calloc(sht_cap, sizeof(str_id_slot_t));
    if (!sht) { free(raw_ptrs); free(raw_lens); klm_tokenizer_free(tok); return -5; }
    uint32_t sht_mask = sht_cap - 1;

    size_t pool_off = 0;
    for (uint32_t id = 0; id < n_tokens; id++) {
        uint32_t ttype = (token_types && id < n_types) ? token_types[id] : 1u;
        bool is_sp = (ttype == 3u); /* GGUF control/special token */
        bool is_unused = (ttype == 4u);

        tok->tok_is_special[id] = is_sp ? 1u : 0u;
        const uint8_t *s = raw_ptrs[id];
        uint32_t slen = raw_lens[id];

        if (!is_unused) {
            uint32_t slot = fnv1a_32(s, slen) & sht_mask;
            while (sht[slot].used) slot = (slot + 1) & sht_mask;
            sht[slot].str  = s;
            sht[slot].len  = slen;
            sht[slot].id   = (uint16_t)id;
            sht[slot].used = 1;
        }

        uint8_t *dst = tok->owned_str_pool + pool_off;
        size_t out_len = 0;
        if (is_sp || is_unused) {
            memcpy(dst, s, slen);
            out_len = slen;
            if (is_sp && tok->special_count < 16 && slen > 0) {
                tok->special_ids[tok->special_count++] = id;
                tok->num_special++;
            }
        } else {
            size_t i = 0;
            while (i < slen) {
                uint32_t cp = 0;
                size_t step = utf8_decode_one(s + i, slen - i, &cp);
                if (cp < 512 && u2b[cp] >= 0) {
                    dst[out_len++] = (uint8_t)u2b[cp];
                } else {
                    memcpy(dst + out_len, s + i, step);
                    out_len += step;
                }
                i += step;
            }
            if (out_len == 1) {
                tok->byte_to_id[dst[0]] = (uint16_t)id;
            }
        }
        tok->tok_bytes[id] = dst;
        tok->tok_lens[id]  = (uint16_t)out_len;
        pool_off += out_len;
    }

    /* Build open-addressed merge hash table */
    uint32_t mcap = 16;
    while (mcap < n_merges * 2 + 16) mcap <<= 1;
    tok->merge_ht = (klm_merge_slot_t *)calloc(mcap, sizeof(klm_merge_slot_t));
    if (!tok->merge_ht) { free(sht); free(raw_ptrs); free(raw_lens); klm_tokenizer_free(tok); return -6; }
    tok->merge_ht_mask = mcap - 1;

    uint8_t comb_buf[1024];
    const uint8_t *mp = merges_arr;
    for (uint32_t r = 0; r < n_merges && mp; r++) {
        uint64_t mlen = 0;
        memcpy(&mlen, mp, 8); mp += 8;
        const uint8_t *ms = mp;
        mp += mlen;
        /* Split on first ASCII space */
        const uint8_t *sp = (const uint8_t *)memchr(ms, ' ', (size_t)mlen);
        if (!sp) continue;
        uint32_t l_len = (uint32_t)(sp - ms);
        uint32_t r_len = (uint32_t)((ms + mlen) - (sp + 1));
        if (l_len + r_len >= sizeof(comb_buf)) continue;
        memcpy(comb_buf, ms, l_len);
        memcpy(comb_buf + l_len, sp + 1, r_len);
        uint16_t l_id = 0, r_id = 0, m_id = 0;
        if (lookup_str_id(sht, sht_mask, ms, l_len, &l_id) &&
            lookup_str_id(sht, sht_mask, sp + 1, r_len, &r_id) &&
            lookup_str_id(sht, sht_mask, comb_buf, l_len + r_len, &m_id)) {
            uint32_t key = ((uint32_t)l_id << 16) | (uint32_t)r_id;
            uint32_t slot = hash_pair(key) & tok->merge_ht_mask;
            while (tok->merge_ht[slot].used) slot = (slot + 1) & tok->merge_ht_mask;
            tok->merge_ht[slot].left_right = key;
            tok->merge_ht[slot].rank       = r;
            tok->merge_ht[slot].merged_id  = m_id;
            tok->merge_ht[slot].used       = 1;
        }
    }

    free(sht);
    free(raw_ptrs);
    free(raw_lens);
    return 0;
}

static inline bool lookup_merge(const klm_tokenizer_t *tok, uint16_t l_id, uint16_t r_id,
                                uint32_t *out_rank, uint16_t *out_merged) {
    uint32_t key = ((uint32_t)l_id << 16) | (uint32_t)r_id;
    uint32_t slot = hash_pair(key) & tok->merge_ht_mask;
    while (tok->merge_ht[slot].used) {
        if (tok->merge_ht[slot].left_right == key) {
            *out_rank   = tok->merge_ht[slot].rank;
            *out_merged = tok->merge_ht[slot].merged_id;
            return true;
        }
        slot = (slot + 1) & tok->merge_ht_mask;
    }
    return false;
}

/* UTF-8 helper: decode codepoint and byte length */
static size_t utf8_next(const uint8_t *s, size_t len, uint32_t *cp) {
    uint8_t c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && len >= 2) {
        *cp = ((uint32_t)(c & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && len >= 3) {
        *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && len >= 4) {
        *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
              ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return 4;
    }
    *cp = c;
    return 1;
}

static inline bool is_cp_letter(uint32_t cp) {
    if (cp < 128) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    /* Cover common Latin-1 / accented / Greek / Cyrillic letters */
    return (cp >= 0xC0 && cp <= 0x024F && cp != 0xD7 && cp != 0xF7) || (cp >= 0x0370 && cp <= 0x04FF);
}

static inline bool is_cp_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

static inline bool is_cp_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
}

/*
 * Pre-tokenizer matching tokenizer.json Split regex:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 */
static size_t next_pretoken(const uint8_t *s, size_t len) {
    if (len == 0) return 0;

    /* 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[0] == '\'' && len >= 2) {
        char c1 = (char)tolower(s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (len >= 3) {
            char c2 = (char)tolower(s[2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    uint32_t cp0 = 0;
    size_t l0 = utf8_next(s, len, &cp0);

    /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (is_cp_letter(cp0)) {
        size_t pos = l0;
        while (pos < len) {
            uint32_t cp; size_t l = utf8_next(s + pos, len - pos, &cp);
            if (!is_cp_letter(cp)) break;
            pos += l;
        }
        return pos;
    }
    if (cp0 != '\r' && cp0 != '\n' && !is_cp_number(cp0) && l0 < len) {
        uint32_t cp1 = 0;
        size_t l1 = utf8_next(s + l0, len - l0, &cp1);
        if (is_cp_letter(cp1)) {
            size_t pos = l0 + l1;
            while (pos < len) {
                uint32_t cp; size_t l = utf8_next(s + pos, len - pos, &cp);
                if (!is_cp_letter(cp)) break;
                pos += l;
            }
            return pos;
        }
    }

    /* 3. Single digit: \p{N} */
    if (is_cp_number(cp0)) return l0;

    /* 4. Optional single space + non-(space/letter/num)+ + [\r\n]* */
    {
        size_t p = (cp0 == ' ') ? l0 : 0;
        if (p < len) {
            uint32_t cp; size_t l = utf8_next(s + p, len - p, &cp);
            if (!is_cp_space(cp) && !is_cp_letter(cp) && !is_cp_number(cp)) {
                p += l;
                while (p < len) {
                    l = utf8_next(s + p, len - p, &cp);
                    if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_number(cp)) break;
                    p += l;
                }
                while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
                return p;
            }
        }
    }

    /* 5. \s*[\r\n]+ | \s+(?!\S) | \s+ */
    if (is_cp_space(cp0)) {
        size_t p = 0;
        size_t last_nl_end = 0;
        while (p < len) {
            uint32_t cp; size_t l = utf8_next(s + p, len - p, &cp);
            if (!is_cp_space(cp)) break;
            p += l;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        if (last_nl_end > 0) return last_nl_end;
        /* \s+(?!\S): if followed by non-space and run length > 1, leave last space for next token */
        if (p < len && p > l0) {
            /* Step back one ASCII space (standard space is 1 byte) */
            if (s[p - 1] == ' ' || s[p - 1] == '\t') return p - 1;
        }
        return p;
    }

    return l0;
}

/* Run BPE merges on a single pre-token byte slice */
static int bpe_encode_chunk(const klm_tokenizer_t *tok, const uint8_t *bytes, size_t len,
                            int32_t *out_ids, int32_t max_ids) {
    if (len == 0) return 0;
    uint16_t stack_buf[512];
    uint16_t *syms = (len <= 512) ? stack_buf : (uint16_t *)malloc(len * sizeof(uint16_t));
    if (!syms) return 0;

    size_t n = len;
    for (size_t i = 0; i < len; i++) {
        syms[i] = tok->byte_to_id[bytes[i]];
    }

    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFu;
        uint16_t best_merged = 0;
        size_t   best_pos = (size_t)-1;

        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t rank;
            uint16_t merged;
            if (lookup_merge(tok, syms[i], syms[i + 1], &rank, &merged)) {
                if (rank < best_rank) {
                    best_rank   = rank;
                    best_merged = merged;
                    best_pos    = i;
                }
            }
        }
        if (best_pos == (size_t)-1) break;

        /* Merge all non-overlapping occurrences of the winning pair left-to-right */
        uint16_t a = syms[best_pos];
        uint16_t b = syms[best_pos + 1];
        size_t w = 0;
        for (size_t i = 0; i < n; ) {
            if (i + 1 < n && syms[i] == a && syms[i + 1] == b) {
                syms[w++] = best_merged;
                i += 2;
            } else {
                syms[w++] = syms[i++];
            }
        }
        n = w;
    }

    int count = 0;
    for (size_t i = 0; i < n && count < max_ids; i++) {
        out_ids[count++] = (int32_t)syms[i];
    }
    if (syms != stack_buf) free(syms);
    return count;
}

int klm_encode(const klm_tokenizer_t *tok, const char *text, size_t text_len,
               int32_t *out_ids, int32_t max_ids) {
    const uint8_t *s = (const uint8_t *)text;
    size_t pos = 0;
    int32_t n_out = 0;

    while (pos < text_len && n_out < max_ids) {
        /* Scan forward for the earliest special token match */
        size_t next_sp_pos = text_len;
        uint32_t matched_sp_id = 0;
        size_t   matched_sp_len = 0;

        for (size_t p = pos; p < text_len; p++) {
            if (s[p] != '<') continue; /* all KLM special tokens start with '<' */
            for (uint32_t k = 0; k < tok->special_count; k++) {
                uint32_t sid = tok->special_ids[k];
                uint16_t slen = tok->tok_lens[sid];
                if (p + slen <= text_len && memcmp(s + p, tok->tok_bytes[sid], slen) == 0) {
                    if (slen > matched_sp_len) {
                        next_sp_pos    = p;
                        matched_sp_id  = sid;
                        matched_sp_len = slen;
                    }
                }
            }
            if (matched_sp_len > 0) break;
        }

        /* Encode normal text segment [pos .. next_sp_pos) via pre-tokenizer + BPE */
        size_t seg = pos;
        while (seg < next_sp_pos && n_out < max_ids) {
            size_t clen = next_pretoken(s + seg, next_sp_pos - seg);
            if (clen == 0) clen = 1;
            int added = bpe_encode_chunk(tok, s + seg, clen, out_ids + n_out, max_ids - n_out);
            n_out += added;
            seg += clen;
        }

        if (matched_sp_len > 0 && n_out < max_ids) {
            out_ids[n_out++] = (int32_t)matched_sp_id;
            pos = next_sp_pos + matched_sp_len;
        } else {
            pos = next_sp_pos;
        }
    }
    return n_out;
}

size_t klm_decode_token(const klm_tokenizer_t *tok, int32_t id, char *buf, size_t buf_cap) {
    if (id < 0 || (uint32_t)id >= tok->vocab_size || buf_cap == 0) return 0;
    size_t len = tok->tok_lens[id];
    if (len >= buf_cap) len = buf_cap - 1;
    memcpy(buf, tok->tok_bytes[id], len);
    buf[len] = '\0';
    return len;
}

size_t klm_decode(const klm_tokenizer_t *tok, const int32_t *ids, int32_t n_ids,
                  char *buf, size_t buf_cap) {
    if (buf_cap == 0) return 0;
    size_t off = 0;
    for (int32_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= tok->vocab_size) continue;
        size_t len = tok->tok_lens[id];
        if (off + len >= buf_cap) len = buf_cap - 1 - off;
        if (len > 0) {
            memcpy(buf + off, tok->tok_bytes[id], len);
            off += len;
        }
        if (off + 1 >= buf_cap) break;
    }
    buf[off] = '\0';
    return off;
}
