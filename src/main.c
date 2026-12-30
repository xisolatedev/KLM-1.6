/*
 * main.c - Standalone Pure-C11 KLM-1.6-Chat CPU Inference Engine CLI.
 *
 * Modes:
 *   --chat            : Interactive CLI chat REPL with dim <think>, live tool-call
 *                       display (QuickJS big_calculator & run_javascript + builtins),
 *                       and per-turn prefill/decode tk/s + Peak RSS telemetry
 *   -p <prompt>       : Single-turn non-interactive prompt (supports multi-step tools)
 *   --bench           : Prefill + decode throughput + Peak RSS benchmark
 *   --ppl-tokens <f>  : Compute validation perplexity on token sequences file
 *   --dump-logits <s> : Dump fp32 logits for numerical parity check vs PyTorch
 *   --encode <text>   : Print encoded token IDs (tokenizer parity check)
 *   --test-calc <e>   : Run big_calculator sandbox unit test directly
 *   --test-js <code > : Run run_javascript sandbox unit test directly
 */
#include "klm_runtime.h"
#include "klm_tools.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static void enable_vt_ansi(void) {
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut != INVALID_HANDLE_VALUE) {
        DWORD mode = 0;
        if (GetConsoleMode(hOut, &mode)) {
            SetConsoleMode(hOut, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }
    HANDLE hErr = GetStdHandle(STD_ERROR_HANDLE);
    if (hErr != INVALID_HANDLE_VALUE) {
        DWORD mode = 0;
        if (GetConsoleMode(hErr, &mode)) {
            SetConsoleMode(hErr, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }
}
#else
static void enable_vt_ansi(void) {}
#endif

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s -m <model.klmbin> [options]\n"
        "  -m, --model <path>        Path to .klmbin model file (required except --test-calc/--test-js)\n"
        "  --chat                    Launch interactive CLI chat REPL with dim <think> & per-turn stats\n"
        "  -p, --prompt <text>       Single prompt (non-interactive); supports autonomous multi-step tools\n"
        "  -s, --system <text>       Custom system prompt\n"
        "  --ctx <N>                 Max context length (default: 4096)\n"
        "  -n, --max-tokens <N>      Max generated tokens per step (default: 512)\n"
        "  -t, --threads <N>         Worker threads (default: physical core count)\n"
        "  -cuda, --cuda             Enable NVIDIA CUDA GPU acceleration (dynamic nvcuda/libcuda)\n"
        "  --cuda-device <N>         Select CUDA GPU index (default: 0; implies -cuda)\n"
        "  --temp <F>                Sampling temperature (0.0 = greedy, default: 0.0)\n"
        "  --top-p <F>               Top-p nucleus sampling (default: 0.9)\n"
        "  --min-p <F>               Min-p sampling (default: 0.0)\n"
        "  --top-k <N>               Top-k sampling (default: 40)\n"
        "  --rep-penalty <F>         Repetition penalty (default: 1.05)\n"
        "  --seed <N>                RNG seed (default: 42)\n"
        "  --no-think                Disable <think> reasoning\n"
        "  --hide-think              Hide <think>...</think> blocks from output\n"
        "  --fixed-time <str>        Override get_current_time tool return value (deterministic testing)\n"
        "  --no-time                 Legacy flag (accepted as no-op; time is now queried via get_current_time tool)\n"
        "  --test-time               Direct unit test for get_current_time tool\n"
        "  --render-system           Print rendered system turn and exit (chat template parity test)\n"
        "  --tools <spec>            'none', 'builtin' (big_calculator, run_javascript, web_search, run_command,\n"
        "                            read_file, http_get), '<custom.json>', or 'builtin,<custom.json>'\n"
        "  --search-url <url>        Custom SearXNG/JSON search endpoint (or set KLM_SEARCH_URL)\n"
        "  --mcp-exa                 Use Exa Streamable HTTP MCP for web_search (or set KLM_EXA_URL)\n"
        "  --mcp-context7            Enable Context7 MCP lookup_docs tool (set CONTEXT7_API_KEY)\n"
        "  --mock-docs <json|file>   Deterministic mock JSON response for lookup_docs tests\n"
        "  --memory-db <path>        Enable SQLite3 FTS5 notebook (memory_save / memory_search)\n"
        "  --safe-shell              Block destructive run_command patterns (default ON in --chat)\n"
        "  --allow-destructive       Disable --safe-shell guard\n"
        "  --cache-prefix            Snapshot static system+tool prefix state for <20ms /reset\n"
        "  --astra-bin <path>        Enable launch_astra bridge to sibling Astra engine binary\n"
        "  --moe-stats               Print MoE expert routing distribution on exit\n"
        "  --offline                 Disable network calls for air-gapped / deterministic testing\n"
        "  --mock-search <json|file> Deterministic mock JSON response for web_search tests\n"
        "  --test-search <query>     Direct unit test for native web_search tool\n"
        "  --test-weather <city>     Direct unit test for live Open-Meteo get_weather tool\n"
        "  --test-docs <lib:topic>   Direct unit test for Context7 lookup_docs tool\n"
        "  --test-memory <db_path>   Direct unit test for SQLite3 FTS5 memory_save/memory_search\n"
        "  --test-safe-shell <cmd>   Direct unit test for --safe-shell guard\n"
        "  --builtin-tools           Alias for --tools builtin\n"
        "  --auto-approve            Auto-approve shell commands (sandboxed JS/calc always auto-run)\n"
        "  --no-tool-exec            Emit <tool_call> without executing it\n"
        "  --kv-f32                  Use F32 KV cache instead of Q8_0 (parity debug)\n"
        "  --no-checksum             Skip XXH64 file checksum on startup\n"
        "  --rss                     Print Peak & Current RSS (MB) report to stderr\n"
        "  --bench                   Run prefill + 512-tok decode benchmark + RSS gate\n"
        "  --bench-gen <N>           Number of tokens to decode in --bench (default: 512)\n"
        "  --ppl-tokens <file>       Compute validation PPL on text token sequences file\n"
        "  --dump-logits <ids>       Comma-separated token IDs -> write final logits to --out-bin\n"
        "  --out-bin <file>          Output binary float32 file for --dump-logits\n"
        "  --encode <text>           Encode text and print token IDs\n"
        "  --test-calc <expr>        Direct unit test for embedded QuickJS big_calculator\n"
        "  --test-js <code>          Direct unit test for embedded QuickJS run_javascript\n",
        prog);
}

static int prefill_tokens(klm_state_t *st, const int32_t *ids, int32_t n_ids, bool need_last_logits) {
    for (int32_t i = 0; i < n_ids; i++) {
        bool last = (i + 1 == n_ids) && need_last_logits;
        if (klm_forward_token(st, ids[i], last) != 0) return -1;
    }
    return 0;
}

static int run_bench(klm_state_t *st, int bench_gen, bool show_rss) {
    const klm_model_t *m = st->model;
    const char *prompt =
        "<|im_start|>system\nYou are a helpful local assistant.\n\n/think<|im_end|>\n"
        "<|im_start|>user\nExplain how a hybrid attention and recurrent neural network works in detail.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    int32_t ids[512];
    int n_prompt = klm_encode(&m->tok, prompt, strlen(prompt), ids, 512);

    klm_state_reset(st);
    double t0 = klm_now_ms();
    if (prefill_tokens(st, ids, n_prompt, true) != 0) return -1;
    double t1 = klm_now_ms();

    klm_sampler_t sp = { .temperature = 0.0f, .top_p = 0.9f, .min_p = 0.0f, .top_k = 40,
                         .repeat_penalty = 1.05f, .repeat_last_n = 64, .rng_state = 42 };
    int32_t *recent = (int32_t *)malloc((size_t)(n_prompt + bench_gen) * sizeof(int32_t));
    if (!recent) return -1;
    memcpy(recent, ids, (size_t)n_prompt * sizeof(int32_t));
    int32_t rlen = n_prompt;

    double t2 = klm_now_ms();
    int generated = 0;
    for (int i = 0; i < bench_gen; i++) {
        int32_t tok = klm_sample(&sp, st->logits, m->hdr.real_vocab, recent, rlen);
        if (tok == (int32_t)m->hdr.im_end_id || tok == (int32_t)m->hdr.eos_token_id) {
            st->logits[tok] = -1e9f;
            tok = klm_sample(&sp, st->logits, m->hdr.real_vocab, recent, rlen);
        }
        recent[rlen++] = tok;
        if (klm_forward_token(st, tok, true) != 0) break;
        generated++;
    }
    double t3 = klm_now_ms();
    free(recent);

    double prefill_s = (t1 - t0) / 1000.0;
    double decode_s  = (t3 - t2) / 1000.0;
    double peak_rss  = klm_peak_rss_mb();
    double cur_rss   = klm_current_rss_mb();

    printf("BENCH_RESULT prefill_tokens=%d prefill_s=%.3f prefill_tps=%.2f "
           "decode_tokens=%d decode_s=%.3f decode_tps=%.2f "
           "ctx=%u threads=%d backend=%s file_mb=%.2f peak_rss_mb=%.2f cur_rss_mb=%.2f\n",
           n_prompt, prefill_s, (double)n_prompt / (prefill_s > 1e-6 ? prefill_s : 1e-6),
           generated, decode_s, (double)generated / (decode_s > 1e-6 ? decode_s : 1e-6),
           st->max_ctx, klm_get_num_threads(), klm_state_is_cuda(st) ? "cuda" : "cpu",
           (double)m->mmap_size / 1e6, peak_rss, cur_rss);
    if (show_rss) {
        fprintf(stderr, "[RSS] Peak=%.2f MB, Current=%.2f MB (Arena=%.2f MB, File=%.2f MB)\n",
                peak_rss, cur_rss, (double)st->arena_bytes / (1024.0 * 1024.0),
                (double)m->mmap_size / (1024.0 * 1024.0));
    }
    return 0;
}

static int run_ppl_file(klm_state_t *st, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    const klm_model_t *m = st->model;
    uint32_t V = m->hdr.vocab_size;

    uint32_t max_tok = st->max_ctx > 4096u ? st->max_ctx : 4096u;
    size_t line_cap  = (size_t)max_tok * 8u + 4096u;
    char *line   = (char *)malloc(line_cap);
    int32_t *ids = (int32_t *)malloc((size_t)max_tok * sizeof(int32_t));
    if (!line || !ids) { free(line); free(ids); fclose(f); return -1; }
    double total_nll = 0.0;
    uint64_t total_toks = 0;
    int n_seqs = 0;
    double t0 = klm_now_ms();

    while (fgets(line, (int)line_cap, f)) {
        int n = 0;
        char *p = line;
        while (*p && n < (int)max_tok) {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            if (!*p) break;
            char *endp = NULL;
            long v = strtol(p, &endp, 10);
            if (endp == p) break;
            ids[n++] = (int32_t)v;
            p = endp;
        }
        if (n < 2) continue;

        klm_state_reset(st);
        for (int i = 0; i + 1 < n; i++) {
            if (klm_forward_token(st, ids[i], true) != 0) break;
            int32_t target = ids[i + 1];
            float max_l = st->logits[0];
            for (uint32_t v = 1; v < V; v++) {
                if (st->logits[v] > max_l) max_l = st->logits[v];
            }
            double sum_e = 0.0;
            for (uint32_t v = 0; v < V; v++) {
                sum_e += exp((double)(st->logits[v] - max_l));
            }
            double lse = (double)max_l + log(sum_e);
            total_nll += lse - (double)st->logits[target];
            total_toks++;
        }
        n_seqs++;
    }
    fclose(f);
    free(line);
    free(ids);

    double elapsed_s = (klm_now_ms() - t0) / 1000.0;
    double avg_nll = total_nll / (double)(total_toks ? total_toks : 1);
    double ppl = exp(avg_nll);
    printf("PPL_RESULT seqs=%d tokens=%llu avg_nll=%.6f ppl=%.4f elapsed_s=%.2f peak_rss_mb=%.2f\n",
           n_seqs, (unsigned long long)total_toks, avg_nll, ppl, elapsed_s, klm_peak_rss_mb());
    return 0;
}

static int generate_turn(klm_state_t *st, const klm_tool_registry_t *reg, klm_sampler_t *sp,
                         int max_new, bool think, bool hide_think, bool ansi_style, bool stream_stdout,
                         char *reply_buf, size_t reply_cap, int32_t *recent, int32_t *recent_len) {
    const klm_model_t *m = st->model;
    size_t rpos = 0;
    if (think) {
        rpos += (size_t)snprintf(reply_buf, reply_cap, "<think>\n");
        if (stream_stdout && !hide_think) {
            if (ansi_style) printf("\x1b[2m<think>\n");
            else            printf("<think>\n");
            fflush(stdout);
        }
    } else {
        reply_buf[0] = '\0';
    }

    bool in_think = think;
    int generated = 0;
    char tbuf[256];

    for (int i = 0; i < max_new; i++) {
        /* Engine Guard: while inside <think>, forbid emitting nested/repeated <think> tokens */
        if (in_think && m->hdr.think_start_id < m->hdr.real_vocab) {
            st->logits[m->hdr.think_start_id] = -1e30f;
        }
        /* Constrained tool-name mask + runaway numeric/repetition detector inside <tool_call> */
        if (reg && reg->count > 0) {
            if (klm_tool_decode_guard(reg, &m->tok, reply_buf, st->logits, m->hdr.real_vocab) != 0) {
                break;
            }
        }
        int32_t tok = klm_sample(sp, st->logits, m->hdr.real_vocab, recent, *recent_len);
        if (tok == (int32_t)m->hdr.im_end_id || tok == (int32_t)m->hdr.eos_token_id) {
            break;
        }
        if (*recent_len < 8192) recent[(*recent_len)++] = tok;

        size_t tlen = klm_decode_token(&m->tok, tok, tbuf, sizeof(tbuf));
        if (rpos + tlen < reply_cap) {
            memcpy(reply_buf + rpos, tbuf, tlen);
            rpos += tlen;
            reply_buf[rpos] = '\0';
        }

        if (tok == (int32_t)m->hdr.think_end_id) {
            in_think = false;
            if (stream_stdout && !hide_think) {
                if (ansi_style) printf("</think>\x1b[0m");
                else            printf("</think>");
                fflush(stdout);
            }
        } else {
            if (tok == (int32_t)m->hdr.think_start_id) in_think = true;
            if (stream_stdout && (!in_think || !hide_think)) {
                fwrite(tbuf, 1, tlen, stdout);
                fflush(stdout);
            }
        }

        generated++;
        if (st->pos + 1 >= st->max_ctx) break;
        if (klm_forward_token(st, tok, true) != 0) break;
    }

    if (stream_stdout) {
        if (in_think && !hide_think && ansi_style) printf("\x1b[0m");
        printf("\n");
        fflush(stdout);
    }

    const char *close_str = "<|im_end|>\n";
    int32_t cids[8];
    int nc = klm_encode(&m->tok, close_str, strlen(close_str), cids, 8);
    prefill_tokens(st, cids, nc, false);
    return generated;
}

typedef struct {
    char *user_msg;
    char *assistant_clean; /* final answer with <think>...</think> stripped */
    char *assistant_full;  /* full last assistant reply for recent 2 turns */
} chat_turn_t;

static void chat_turns_free(chat_turn_t *turns, int *n_turns) {
    for (int i = 0; i < *n_turns; i++) {
        free(turns[i].user_msg);
        free(turns[i].assistant_clean);
        free(turns[i].assistant_full);
    }
    *n_turns = 0;
}

static char *dup_str_local(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static int run_turn_with_tools(klm_state_t *st, const klm_tool_registry_t *reg,
                               klm_sampler_t *sp, const char *user_msg,
                               int max_new, bool think, bool hide_think,
                               bool ansi_style, bool exec_tools, bool show_stats,
                               int32_t *recent, int32_t *recent_len,
                               char *final_reply_out, size_t final_reply_cap) {
    const klm_model_t *m = st->model;
    size_t turn_cap = strlen(user_msg) + 256u;
    char *turn_buf = (char *)malloc(turn_cap);
    int32_t ids_cap = (int32_t)(st->max_ctx > 4096u ? st->max_ctx : 4096u);
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    if (!turn_buf || !ids) { free(turn_buf); free(ids); return -1; }
    snprintf(turn_buf, turn_cap,
             "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
             user_msg, think ? "<think>\n" : "<think>\n\n</think>\n\n");

    int n = klm_encode(&m->tok, turn_buf, strlen(turn_buf), ids, ids_cap);
    free(turn_buf);
    for (int i = 0; i < n && *recent_len < 8192; i++) recent[(*recent_len)++] = ids[i];

    double prefill_ms = 0.0;
    double decode_ms  = 0.0;
    int total_prefill = n;
    int total_decode  = 0;

    double t0 = klm_now_ms();
    if (prefill_tokens(st, ids, n, true) != 0) { free(ids); return -1; }
    prefill_ms += klm_now_ms() - t0;

    klm_turn_guard_t guard;
    klm_turn_guard_reset(&guard);

    char reply[16384];
    reply[0] = '\0';
    for (int step = 0; step < 6; step++) {
        double td0 = klm_now_ms();
        int gen = generate_turn(st, reg, sp, max_new, think, hide_think, ansi_style, true,
                                reply, sizeof(reply), recent, recent_len);
        decode_ms += klm_now_ms() - td0;
        total_decode += gen;

        if (!exec_tools || reg->count == 0 || guard.stop_retries) break;

        klm_tool_call_t calls[KLM_MAX_PARALLEL_CALLS];
        int n_calls = klm_parse_tool_calls(reply, calls, KLM_MAX_PARALLEL_CALLS);
        if (n_calls <= 0) break;

        char inject[16384];
        size_t ipos = 0;
        for (int ci = 0; ci < n_calls; ci++) {
            if (ansi_style) {
                fprintf(stderr, "\x1b[36m[tool_call:%s]\x1b[0m %s\n", calls[ci].name, calls[ci].args_json);
            }
            char tool_res[8192];
            klm_tools_execute_guarded(reg, &calls[ci], &guard, tool_res, sizeof(tool_res));
            if (ansi_style) {
                fprintf(stderr, "\x1b[33m[tool_result:%s]\x1b[0m %s\n", calls[ci].name, tool_res);
            } else {
                fprintf(stderr, "[tool_result:%s] %s\n", calls[ci].name, tool_res);
            }
            klm_tool_call_free(&calls[ci]);
            ipos += (size_t)snprintf(inject + ipos, sizeof(inject) - ipos,
                                     "<|im_start|>tool\n%s<|im_end|>\n", tool_res);
        }
        snprintf(inject + ipos, sizeof(inject) - ipos,
                 "<|im_start|>assistant\n%s",
                 think ? "<think>\n" : "<think>\n\n</think>\n\n");
        int nt = klm_encode(&m->tok, inject, strlen(inject), ids, ids_cap);
        for (int i = 0; i < nt && *recent_len < 8192; i++) recent[(*recent_len)++] = ids[i];
        total_prefill += nt;
        double tp0 = klm_now_ms();
        if (prefill_tokens(st, ids, nt, true) != 0) break;
        prefill_ms += klm_now_ms() - tp0;
    }
    free(ids);

    if (final_reply_out && final_reply_cap > 0) {
        snprintf(final_reply_out, final_reply_cap, "%s", reply);
    }

    if (show_stats) {
        double p_tps = (prefill_ms > 0.1) ? ((double)total_prefill / (prefill_ms / 1000.0)) : 0.0;
        double d_tps = (decode_ms  > 0.1) ? ((double)total_decode  / (decode_ms  / 1000.0)) : 0.0;
        if (ansi_style) {
            fprintf(stderr, "\x1b[2m[stats] prefill=%d tok (%.1f tk/s) | decode=%d tok (%.1f tk/s) | ctx=%u/%u | RSS=%.2f MB (peak %.2f MB)\x1b[0m\n",
                    total_prefill, p_tps, total_decode, d_tps,
                    st->pos, st->max_ctx, klm_current_rss_mb(), klm_peak_rss_mb());
        } else {
            fprintf(stderr, "[stats] prefill=%d tok (%.1f tk/s) | decode=%d tok (%.1f tk/s) | ctx=%u/%u | RSS=%.2f MB (peak %.2f MB)\n",
                    total_prefill, p_tps, total_decode, d_tps,
                    st->pos, st->max_ctx, klm_current_rss_mb(), klm_peak_rss_mb());
        }
    }
    return 0;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    const char *model_path      = NULL;
    const char *prompt_arg      = NULL;
    const char *prompt_file     = NULL;
    char       *prompt_file_buf = NULL;
    const char *system_arg      = NULL;
    const char *tools_arg       = NULL;
    const char *ppl_file        = NULL;
    const char *dump_ids_str    = NULL;
    const char *out_bin         = NULL;
    const char *encode_arg      = NULL;
    const char *test_calc       = NULL;
    const char *test_js         = NULL;
    const char *test_search     = NULL;
    const char *test_weather    = NULL;
    const char *test_docs       = NULL;
    const char *test_memory     = NULL;
    const char *test_safe_shell = NULL;
    const char *search_url      = NULL;
    const char *mock_search     = NULL;
    const char *mock_docs       = NULL;
    const char *memory_db_path  = NULL;
    const char *astra_bin       = NULL;
    const char *fixed_time      = NULL;
    bool        offline_mode    = false;
    bool        mcp_exa         = false;
    bool        mcp_context7    = false;
    bool        safe_shell_set  = false;
    bool        safe_shell      = false;
    bool        cache_prefix    = false;
    bool        show_moe_stats  = false;
    bool        test_time       = false;

    uint32_t max_ctx       = 4096;
    int      max_tokens    = 512;
    int      n_threads     = 0;
    int      bench_gen     = 512;
    bool     use_cuda      = false;
    int      cuda_device   = 0;
    float    temp          = 0.0f;
    float    top_p         = 0.9f;
    float    min_p         = 0.0f;
    int      top_k         = 40;
    float    rep_pen       = 1.05f;
    uint64_t seed          = 42;
    bool     think         = true;
    bool     hide_think    = false;
    bool     builtin_tools = false;
    bool     auto_approve  = false;
    bool     exec_tools    = true;
    uint8_t  kv_type       = KLM_KV_Q8_0;
    bool     verify_crc    = true;
    bool     show_rss      = false;
    bool     do_bench      = false;
    bool     chat_mode     = false;
    bool     no_time       = false;
    bool     render_sys    = false;
    uint64_t moe_disallow  = 0ULL;
    bool     moe_mask_set  = false;
    int      force_expert  = -1;
    float    top2_tau_ovr  = -1.0f;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if      ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(a, "--chat") == 0)                         chat_mode = true;
        else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && i + 1 < argc) prompt_arg = argv[++i];
        else if (strcmp(a, "--prompt-file") == 0 && i + 1 < argc)  prompt_file = argv[++i];
        else if ((strcmp(a, "-s") == 0 || strcmp(a, "--system") == 0) && i + 1 < argc) system_arg = argv[++i];
        else if (strcmp(a, "--ctx") == 0 && i + 1 < argc)          max_ctx = (uint32_t)atoi(argv[++i]);
        else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && i + 1 < argc)    n_threads = atoi(argv[++i]);
        else if (strcmp(a, "-cuda") == 0 || strcmp(a, "--cuda") == 0)                      use_cuda = true;
        else if (strcmp(a, "--cuda-device") == 0 && i + 1 < argc) { use_cuda = true; cuda_device = atoi(argv[++i]); }
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc)         temp = (float)atof(argv[++i]);
        else if (strcmp(a, "--top-p") == 0 && i + 1 < argc)        top_p = (float)atof(argv[++i]);
        else if (strcmp(a, "--min-p") == 0 && i + 1 < argc)        min_p = (float)atof(argv[++i]);
        else if (strcmp(a, "--top-k") == 0 && i + 1 < argc)        top_k = atoi(argv[++i]);
        else if (strcmp(a, "--rep-penalty") == 0 && i + 1 < argc)  rep_pen = (float)atof(argv[++i]);
        else if (strcmp(a, "--seed") == 0 && i + 1 < argc)         seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--no-think") == 0)                     think = false;
        else if (strcmp(a, "--hide-think") == 0)                   hide_think = true;
        else if (strcmp(a, "--fixed-time") == 0 && i + 1 < argc)   fixed_time = argv[++i];
        else if (strcmp(a, "--no-time") == 0)                      no_time = true;
        else if (strcmp(a, "--render-system") == 0)                render_sys = true;
        else if (strcmp(a, "--tools") == 0 && i + 1 < argc)        tools_arg = argv[++i];
        else if (strcmp(a, "--builtin-tools") == 0)                builtin_tools = true;
        else if (strcmp(a, "--auto-approve") == 0)                 auto_approve = true;
        else if (strcmp(a, "--no-tool-exec") == 0)                 exec_tools = false;
        else if (strcmp(a, "--kv-f32") == 0)                       kv_type = KLM_KV_F32;
        else if (strcmp(a, "--kv-type") == 0 && i + 1 < argc) {
            const char *kt = argv[++i];
            if      (strcmp(kt, "q8_0") == 0) kv_type = KLM_KV_Q8_0;
            else if (strcmp(kt, "f16")  == 0) kv_type = KLM_KV_F16;
            else if (strcmp(kt, "f32")  == 0) kv_type = KLM_KV_F32;
            else { fprintf(stderr, "Unknown --kv-type '%s' (expected q8_0|f16|f32)\n", kt); return 1; }
        }
        else if (strcmp(a, "--no-checksum") == 0)                  verify_crc = false;
        else if (strcmp(a, "--rss") == 0)                          show_rss = true;
        else if (strcmp(a, "--bench") == 0)                        do_bench = true;
        else if (strcmp(a, "--bench-gen") == 0 && i + 1 < argc)    bench_gen = atoi(argv[++i]);
        else if (strcmp(a, "--ppl-tokens") == 0 && i + 1 < argc)   ppl_file = argv[++i];
        else if (strcmp(a, "--dump-logits") == 0 && i + 1 < argc)  dump_ids_str = argv[++i];
        else if (strcmp(a, "--out-bin") == 0 && i + 1 < argc)      out_bin = argv[++i];
        else if (strcmp(a, "--encode") == 0 && i + 1 < argc)       encode_arg = argv[++i];
        else if (strcmp(a, "--test-calc") == 0 && i + 1 < argc)    test_calc = argv[++i];
        else if (strcmp(a, "--test-js") == 0 && i + 1 < argc)      test_js = argv[++i];
        else if (strcmp(a, "--test-search") == 0 && i + 1 < argc)     test_search = argv[++i];
        else if (strcmp(a, "--test-weather") == 0 && i + 1 < argc)    test_weather = argv[++i];
        else if (strcmp(a, "--test-time") == 0)                       test_time = true;
        else if (strcmp(a, "--test-docs") == 0 && i + 1 < argc)       test_docs = argv[++i];
        else if (strcmp(a, "--test-memory") == 0 && i + 1 < argc)     test_memory = argv[++i];
        else if (strcmp(a, "--test-safe-shell") == 0 && i + 1 < argc) test_safe_shell = argv[++i];
        else if (strcmp(a, "--search-url") == 0 && i + 1 < argc)      search_url = argv[++i];
        else if (strcmp(a, "--mock-search") == 0 && i + 1 < argc)     mock_search = argv[++i];
        else if (strcmp(a, "--mock-docs") == 0 && i + 1 < argc)       mock_docs = argv[++i];
        else if (strcmp(a, "--memory-db") == 0 && i + 1 < argc)       memory_db_path = argv[++i];
        else if (strcmp(a, "--astra-bin") == 0 && i + 1 < argc)       astra_bin = argv[++i];
        else if (strcmp(a, "--mcp-exa") == 0)                         mcp_exa = true;
        else if (strcmp(a, "--mcp-context7") == 0)                    mcp_context7 = true;
        else if (strcmp(a, "--safe-shell") == 0)                      { safe_shell = true; safe_shell_set = true; }
        else if (strcmp(a, "--allow-destructive") == 0)               { safe_shell = false; safe_shell_set = true; }
        else if (strcmp(a, "--cache-prefix") == 0)                    cache_prefix = true;
        else if (strcmp(a, "--moe-stats") == 0)                       show_moe_stats = true;
        else if ((strcmp(a, "--moe-mask") == 0 || strcmp(a, "--expert-mask") == 0) && i + 1 < argc) {
            moe_disallow = (uint64_t)strtoull(argv[++i], NULL, 0);
            moe_mask_set = true;
        }
        else if (strcmp(a, "--force-expert") == 0 && i + 1 < argc)    force_expert = atoi(argv[++i]);
        else if (strcmp(a, "--top2-tau") == 0 && i + 1 < argc)        top2_tau_ovr = (float)atof(argv[++i]);
        else if (strcmp(a, "--offline") == 0)                         offline_mode = true;
        else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", a); print_usage(argv[0]); return 1; }
    }

    /* Direct QuickJS sandbox tests (no model required) */
    if (test_calc) {
        char out[4096];
        klm_eval_big_calculator(test_calc, out, sizeof(out));
        printf("%s\n", out);
        return 0;
    }
    if (test_js) {
        char out[8192];
        klm_eval_javascript(test_js, out, sizeof(out));
        printf("%s\n", out);
        return 0;
    }
    if (test_time) {
        char out[512];
        klm_eval_current_time(fixed_time, NULL, out, sizeof(out));
        printf("%s\n", out);
        return 0;
    }
    if (test_weather) {
        klm_search_cfg_t scfg = { .offline = offline_mode, .mock_weather = getenv("KLM_MOCK_WEATHER") };
        char out[2048];
        klm_get_weather(&scfg, test_weather, out, sizeof(out));
        printf("%s\n", out);
        return 0;
    }
    if (test_search) {
        klm_search_cfg_t scfg = { .offline = offline_mode, .search_url = search_url,
                                  .mock_response = mock_search ? mock_search : getenv("KLM_MOCK_SEARCH"),
                                  .use_exa_mcp = mcp_exa, .exa_url = getenv("KLM_EXA_URL") };
        char out[2048];
        klm_web_search(&scfg, test_search, 3, out, sizeof(out));
        printf("%s\n", out);
        return 0;
    }
    if (test_docs) {
        klm_search_cfg_t scfg = { .offline = offline_mode, .use_context7_mcp = true,
                                  .context7_url = NULL, .context7_api_key = getenv("CONTEXT7_API_KEY"),
                                  .mock_docs = mock_docs ? mock_docs : getenv("KLM_MOCK_DOCS") };
        char lib[256] = {0}, topic[256] = "overview";
        const char *colon = strchr(test_docs, ':');
        if (colon) {
            size_t ll = (size_t)(colon - test_docs);
            if (ll >= sizeof(lib)) ll = sizeof(lib) - 1;
            memcpy(lib, test_docs, ll);
            snprintf(topic, sizeof(topic), "%s", colon + 1);
        } else {
            snprintf(lib, sizeof(lib), "%s", test_docs);
        }
        char out[2048];
        klm_mcp_context7_lookup(&scfg, lib, topic, out, sizeof(out));
        printf("%s\n", out);
        return 0;
    }
    if (test_memory) {
        klm_memory_db_t *db = klm_memory_open(test_memory);
        if (!db) { fprintf(stderr, "Failed to open memory DB: %s\n", test_memory); return 1; }
        char out[2048];
        klm_memory_save(db, "wifi", "Office WiFi SSID is KLM-Lab-5G on channel 44", out, sizeof(out));
        printf("SAVE1: %s\n", out);
        klm_memory_save(db, "proot", "Run proot -r rootfs -0 -w /root -b /dev -b /proc -b /sys", out, sizeof(out));
        printf("SAVE2: %s\n", out);
        klm_memory_search(db, "proot rootfs", out, sizeof(out));
        printf("SEARCH: %s\n", out);
        klm_memory_close(db);
        return 0;
    }
    if (test_safe_shell) {
        printf("%s\n", klm_is_destructive_shell_cmd(test_safe_shell) ? "BLOCKED" : "ALLOWED");
        return 0;
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }

    if (n_threads > 0) klm_set_num_threads(n_threads);

    klm_model_t model;
    if (klm_model_load(&model, model_path, verify_crc) != 0) {
        return 2;
    }
    if (top2_tau_ovr > 0.0f) {
        model.hdr.moe_top2_conf_tau = top2_tau_ovr;
    }

    if (encode_arg) {
        int32_t ids[4096];
        int n = klm_encode(&model.tok, encode_arg, strlen(encode_arg), ids, 4096);
        for (int i = 0; i < n; i++) printf("%s%d", i ? " " : "", ids[i]);
        printf("\n");
        klm_model_free(&model);
        klm_ops_shutdown();
        return 0;
    }

    if (prompt_file) {
        FILE *pf = fopen(prompt_file, "rb");
        if (!pf) { fprintf(stderr, "Cannot open --prompt-file '%s'\n", prompt_file); return 1; }
        fseek(pf, 0, SEEK_END);
        long psz = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        if (psz < 0 || psz > 16 * 1024 * 1024) { fclose(pf); fprintf(stderr, "Invalid --prompt-file size\n"); return 1; }
        prompt_file_buf = (char *)malloc((size_t)psz + 1u);
        if (!prompt_file_buf) { fclose(pf); return 1; }
        size_t rd = fread(prompt_file_buf, 1, (size_t)psz, pf);
        prompt_file_buf[rd] = '\0';
        fclose(pf);
        prompt_arg = prompt_file_buf;
    }

    klm_state_t state;
    if (klm_state_init_ex(&state, &model, max_ctx, kv_type) != 0) {
        fprintf(stderr, "Failed to allocate runtime state arena\n");
        free(prompt_file_buf);
        klm_model_free(&model);
        return 3;
    }
    if (force_expert >= 0 && (uint32_t)force_expert < model.hdr.moe_experts) {
        state.moe_disallow_mask = (~(1ULL << (uint32_t)force_expert));
    } else {
        state.moe_disallow_mask = moe_disallow;
    }

    if (use_cuda) {
        if (klm_state_enable_cuda(&state, cuda_device) != 0) {
            fprintf(stderr, "CUDA acceleration initialization failed (omit -cuda to run on CPU).\n");
            klm_state_free(&state);
            klm_model_free(&model);
            klm_ops_shutdown();
            return 6;
        }
        char gpu_info[256];
        klm_state_cuda_info(&state, gpu_info, sizeof(gpu_info));
        fprintf(stderr, "[CUDA] Accelerated on %s\n", gpu_info);
    }

    int rc = 0;

    if (dump_ids_str) {
        int32_t dcap = (int32_t)(max_ctx > 4096u ? max_ctx : 4096u);
        int32_t *ids = (int32_t *)malloc((size_t)dcap * sizeof(int32_t));
        int n = 0;
        const char *p = dump_ids_str;
        if (ids) {
            while (*p && n < dcap) {
                char *endp = NULL;
                long v = strtol(p, &endp, 10);
                if (endp == p) break;
                ids[n++] = (int32_t)v;
                p = endp;
                while (*p == ',' || *p == ' ') p++;
            }
            prefill_tokens(&state, ids, n, true);
            free(ids);
        }
        if (out_bin) {
            FILE *f = fopen(out_bin, "wb");
            if (f) {
                fwrite(state.logits, sizeof(float), model.hdr.vocab_size, f);
                fclose(f);
            } else {
                rc = 4;
            }
        } else {
            for (int i = 0; i < 8; i++) printf("%.6f ", state.logits[i]);
            printf("\n");
        }
    } else if (do_bench) {
        rc = run_bench(&state, bench_gen, show_rss);
    } else if (ppl_file) {
        rc = run_ppl_file(&state, ppl_file);
    } else {
        klm_tool_registry_t reg;
        klm_tools_init(&reg, auto_approve);
        reg.safe_shell               = safe_shell_set ? safe_shell : chat_mode;
        reg.fixed_time               = fixed_time;
        reg.search_cfg.offline       = offline_mode;
        reg.search_cfg.search_url    = search_url;
        reg.search_cfg.mock_response = mock_search ? mock_search : getenv("KLM_MOCK_SEARCH");
        reg.search_cfg.use_exa_mcp      = mcp_exa || (getenv("KLM_EXA_URL") != NULL);
        reg.search_cfg.exa_url          = getenv("KLM_EXA_URL");
        reg.search_cfg.use_context7_mcp = mcp_context7 || (mock_docs != NULL) || (getenv("CONTEXT7_API_KEY") != NULL);
        reg.search_cfg.context7_api_key = getenv("CONTEXT7_API_KEY");
        reg.search_cfg.mock_docs        = mock_docs ? mock_docs : getenv("KLM_MOCK_DOCS");
        reg.astra_bin                   = astra_bin;
        if (memory_db_path) {
            reg.mem_db = klm_memory_open(memory_db_path);
            if (!reg.mem_db) {
                fprintf(stderr, "[klm] warning: failed to open SQLite memory DB '%s'\n", memory_db_path);
            }
        }
        if (builtin_tools) {
            klm_tools_register_builtins(&reg);
        }
        if (tools_arg) {
            if (klm_tools_load_spec(&reg, tools_arg) != 0) {
                if (reg.mem_db) klm_memory_close(reg.mem_db);
                klm_tools_free(&reg);
                klm_state_free(&state);
                klm_model_free(&model);
                klm_ops_shutdown();
                return 5;
            }
        }
        if (reg.mem_db || mcp_context7 || mock_docs || astra_bin) {
            klm_tools_register_paper_tools(&reg, reg.mem_db != NULL,
                                           mcp_context7 || mock_docs != NULL,
                                           astra_bin != NULL);
        }
        /* Engine Guard: when --tools none (reg.count == 0) on 4-expert MoE, automatically mask E3 (Tools/MCP expert)
         * unless the user explicitly passed --moe-mask / --expert-mask / --force-expert. */
        if (model.hdr.moe_experts == 4u && reg.count == 0 && !moe_mask_set && force_expert < 0) {
            state.moe_disallow_mask = (1ULL << 3);
        }

        (void)no_time;
        char sys_body[8192];
        /* Pure static schema-agnostic system prompt (time is queried via get_current_time JSON tool,
         * so --cache-prefix stays 100% static forever and casual greetings never dump the clock!). */
        klm_tools_format_system_prompt_ex(&reg, system_arg, NULL, think, sys_body, sizeof(sys_body));
        char sys_turn[8500];
        snprintf(sys_turn, sizeof(sys_turn), "<|im_start|>system\n%s<|im_end|>\n", sys_body);

        if (render_sys) {
            printf("%s", sys_turn);
            if (reg.mem_db) klm_memory_close(reg.mem_db);
            klm_tools_free(&reg);
            klm_state_free(&state);
            klm_model_free(&model);
            klm_ops_shutdown();
            return 0;
        }

        int32_t sys_ids[4096];
        int n_sys = klm_encode(&model.tok, sys_turn, strlen(sys_turn), sys_ids, 4096);
        prefill_tokens(&state, sys_ids, n_sys, false);

        klm_prefix_snapshot_t prefix_snap;
        memset(&prefix_snap, 0, sizeof(prefix_snap));
        if (cache_prefix) {
            if (klm_state_snapshot_prefix(&state, &prefix_snap) != 0) {
                fprintf(stderr, "[klm] warning: failed to snapshot prefix cache\n");
                cache_prefix = false;
            } else if (prompt_arg && !chat_mode) {
                double tr0 = klm_now_ms();
                klm_state_restore_prefix(&state, &prefix_snap);
                double tr1 = klm_now_ms();
                fprintf(stderr, "[prefix_cache] pos=%u restore_ms=%.2f\n", prefix_snap.pos, tr1 - tr0);
            }
        }

        klm_sampler_t sp = { .temperature = temp, .top_p = top_p, .min_p = min_p, .top_k = top_k,
                             .repeat_penalty = rep_pen, .repeat_last_n = 64, .rng_state = seed };
        int32_t *recent = (int32_t *)malloc(8192 * sizeof(int32_t));
        int32_t recent_len = 0;

        if (prompt_arg && !chat_mode) {
            rc = run_turn_with_tools(&state, &reg, &sp, prompt_arg, max_tokens, think, hide_think,
                                     false, exec_tools, show_rss, recent, &recent_len, NULL, 0);
        } else {
            enable_vt_ansi();
            char backend_str[256] = "CPU";
            if (klm_state_is_cuda(&state)) {
                char gi[220];
                klm_state_cuda_info(&state, gi, sizeof(gi));
                snprintf(backend_str, sizeof(backend_str), "CUDA: %s", gi);
            }
            fprintf(stderr,
                "\x1b[1mKLM-1.6-Chat v6 Pure-C11 Engine\x1b[0m (%s, ctx=%u, threads=%d, experts=%u, tools=%d, model=%.2f MB, RSS=%.2f MB%s)\n"
                "Commands: /reset (clear context), /think (toggle reasoning), /quit (exit)\n",
                backend_str, max_ctx, klm_get_num_threads(),
                model.hdr.moe_experts ? model.hdr.moe_experts : 1u,
                reg.count, (double)model.mmap_size / 1e6, klm_current_rss_mb(),
                cache_prefix ? ", prefix-cache=ON" : "");
            chat_turn_t history[64];
            int n_hist = 0;
            char line[4096];
            char last_reply[16384];
            for (;;) {
                fprintf(stderr, "\n\x1b[1;32mYou>\x1b[0m ");
                fflush(stderr);
                if (!fgets(line, sizeof(line), stdin)) break;
                size_t len = strlen(line);
                while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
                if (len == 0) continue;
                if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
                if (strcmp(line, "/think") == 0) {
                    think = !think;
                    fprintf(stderr, "[mode] thinking=%s\n", think ? "ON" : "OFF");
                    continue;
                }
                if (strcmp(line, "/reset") == 0) {
                    chat_turns_free(history, &n_hist);
                    recent_len = 0;
                    if (cache_prefix && prefix_snap.pos > 0) {
                        double tr0 = klm_now_ms();
                        klm_state_restore_prefix(&state, &prefix_snap);
                        double tr1 = klm_now_ms();
                        fprintf(stderr, "[context reset (prefix cache restored in %.2f ms)]\n", tr1 - tr0);
                    } else {
                        klm_state_reset(&state);
                        klm_tools_format_system_prompt_ex(&reg, system_arg, NULL, think, sys_body, sizeof(sys_body));
                        snprintf(sys_turn, sizeof(sys_turn), "<|im_start|>system\n%s<|im_end|>\n", sys_body);
                        n_sys = klm_encode(&model.tok, sys_turn, strlen(sys_turn), sys_ids, 4096);
                        prefill_tokens(&state, sys_ids, n_sys, false);
                        fprintf(stderr, "[context reset]\n");
                    }
                    continue;
                }
                last_reply[0] = '\0';
                run_turn_with_tools(&state, &reg, &sp, line, max_tokens, think, hide_think,
                                    true, exec_tools, true, recent, &recent_len,
                                    last_reply, sizeof(last_reply));
                if (n_hist < 64) {
                    char ans_clean[8192];
                    klm_parse_think_block(last_reply, NULL, 0, ans_clean, sizeof(ans_clean));
                    history[n_hist].user_msg        = dup_str_local(line);
                    history[n_hist].assistant_clean = dup_str_local(ans_clean);
                    history[n_hist].assistant_full  = dup_str_local(last_reply);
                    n_hist++;
                }
                /* Auto-compact old <think> blocks & stale web_search payloads when ctx > 75% */
                if (state.pos >= (state.max_ctx * 3u) / 4u && n_hist > 2) {
                    uint32_t prev_pos = state.pos;
                    klm_state_reset(&state);
                    recent_len = 0;
                    n_sys = klm_encode(&model.tok, sys_turn, strlen(sys_turn), sys_ids, 4096);
                    prefill_tokens(&state, sys_ids, n_sys, false);
                    for (int hi = 0; hi < n_hist; hi++) {
                        bool keep_full = (hi >= n_hist - 2);
                        char cbuf[8192];
                        snprintf(cbuf, sizeof(cbuf),
                                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n",
                                 history[hi].user_msg,
                                 keep_full ? history[hi].assistant_full : history[hi].assistant_clean);
                        int32_t hids[2048];
                        int nh = klm_encode(&model.tok, cbuf, strlen(cbuf), hids, 2048);
                        if (state.pos + (uint32_t)nh + 256u < state.max_ctx) {
                            prefill_tokens(&state, hids, nh, false);
                        }
                    }
                    fprintf(stderr, "\x1b[2m[compact] ctx %u/%u (>75%%) -> compacted to %u/%u (stripped old <think> & stale search results)\x1b[0m\n",
                            prev_pos, state.max_ctx, state.pos, state.max_ctx);
                }
            }
            chat_turns_free(history, &n_hist);
        }
        klm_prefix_snapshot_free(&prefix_snap);
        free(recent);
        if (reg.mem_db) klm_memory_close(reg.mem_db);
        klm_tools_free(&reg);
    }

    if (show_moe_stats && model.hdr.moe_experts > 1 && state.moe_total > 0) {
        fprintf(stderr, "MOE_STATS total=%llu", (unsigned long long)state.moe_total);
        uint32_t ne = model.hdr.moe_experts < 64u ? model.hdr.moe_experts : 64u;
        for (uint32_t e = 0; e < ne; e++) {
            double pct = 100.0 * (double)state.moe_counts[e] / (double)state.moe_total;
            fprintf(stderr, " E%u=%llu(%.1f%%)", e, (unsigned long long)state.moe_counts[e], pct);
        }
        if (state.moe_top2_count > 0) {
            double t2p = 100.0 * (double)state.moe_top2_count / (double)state.moe_total;
            fprintf(stderr, " top2=%.1f%%", t2p);
        }
        fprintf(stderr, "\n");
    }

    if (show_rss && !do_bench) {
        fprintf(stderr, "[RSS] Peak=%.2f MB, Current=%.2f MB\n", klm_peak_rss_mb(), klm_current_rss_mb());
    }

    free(prompt_file_buf);
    klm_state_free(&state);
    klm_model_free(&model);
    klm_ops_shutdown();
    return rc;
}
