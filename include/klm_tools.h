/*
 * klm_tools.h - Extensible user-defined tool registry, <think> parser,
 * <tool_call>{...}</tool_call> JSON parser, embedded QuickJS sandboxed
 * big_calculator & run_javascript tools, and local command/file/http handlers.
 */
#ifndef KLM_TOOLS_H
#define KLM_TOOLS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "klm_http.h"
#include "klm_mcp.h"
#include "klm_memory.h"

struct klm_tokenizer_s;

#ifdef __cplusplus
extern "C" {
#endif

#define KLM_MAX_TOOLS          64
#define KLM_MAX_PARALLEL_CALLS 8

typedef struct {
    char *name;
    char *schema_json; /* compact JSON line emitted in system prompt */
    char *shell_cmd;   /* optional custom external command template, or NULL */
} klm_tool_def_t;

typedef struct {
    klm_tool_def_t   tools[KLM_MAX_TOOLS];
    int              count;
    bool             auto_approve;
    bool             safe_shell;
    klm_search_cfg_t search_cfg;
    klm_memory_db_t *mem_db;
    const char      *astra_bin;
    const char      *fixed_time; /* --fixed-time override solely for get_current_time tool */
} klm_tool_registry_t;

typedef struct {
    char  name[128];
    char *args_json; /* heap-allocated JSON object string for arguments */
} klm_tool_call_t;

/* Per-turn guard preventing duplicate tool loops, stateless JS retry loops, and >6 tool calls/turn. */
typedef struct {
    uint64_t last_fail_hash;
    int      consecutive_dup_fails;
    int      total_consec_fails;
    bool     had_prior_js_error;
    bool     stop_retries;
    uint64_t seen_call_hashes[16];
    int      seen_call_count;
    int      total_calls_this_turn;
} klm_turn_guard_t;

/* Constrained <tool_call> tool-name logit mask & runaway sequence detector.
 * Returns 1 if runaway repetition/numeric spiral detected inside <tool_call> (caller should abort), 0 otherwise. */
int  klm_tool_decode_guard(const klm_tool_registry_t *reg, const void *tok_ptr,
                           const char *reply_so_far, float *logits, uint32_t real_vocab);

void klm_turn_guard_reset(klm_turn_guard_t *g);

void klm_tools_init(klm_tool_registry_t *reg, bool auto_approve);
void klm_tools_free(klm_tool_registry_t *reg);
int  klm_tools_register_builtins(klm_tool_registry_t *reg);
int  klm_tools_register_paper_tools(klm_tool_registry_t *reg, bool enable_memory,
                                    bool enable_docs, bool enable_astra);
bool klm_is_destructive_shell_cmd(const char *cmd);
int  klm_tools_load_json_file(klm_tool_registry_t *reg, const char *path);
/* Load comma-separated tool specs: "none", "builtin", "path.json", or "builtin,path.json". */
int  klm_tools_load_spec(klm_tool_registry_t *reg, const char *spec);

/* Build the ChatML system prompt including optional live date/time, tool schemas, and /think flag. */
size_t klm_tools_format_system_prompt(const klm_tool_registry_t *reg,
                                      const char *base_system, bool think,
                                      char *out, size_t out_cap);
size_t klm_tools_format_system_prompt_ex(const klm_tool_registry_t *reg,
                                         const char *base_system, const char *current_time,
                                         bool think, char *out, size_t out_cap);
void   klm_format_local_time(char *buf, size_t cap);

/* Extract <think>...</think> and the post-think answer from an assistant reply. */
void klm_parse_think_block(const char *reply, char *think_out, size_t think_cap,
                           char *answer_out, size_t answer_cap);

/* Find first <tool_call>{...}</tool_call> in reply (after </think> if present). Returns 1 if found, 0 if none. */
int  klm_parse_tool_call(const char *reply, klm_tool_call_t *out_call);
/* Find all <tool_call>{...}</tool_call> blocks in reply (up to max_calls). Returns number of calls found. */
int  klm_parse_tool_calls(const char *reply, klm_tool_call_t *out_calls, int max_calls);
void klm_tool_call_free(klm_tool_call_t *call);

/* Extract a JSON string field value from a flat JSON object (handles escapes). Returns 1 if found. */
int  klm_json_get_string(const char *json, const char *key, char *out, size_t out_cap);

/* Direct sandboxed QuickJS runners (4 MB RAM cap, 500 ms CPU timeout, zero OS/FS/net access). */
int  klm_eval_big_calculator(const char *expr, char *json_out, size_t json_cap);
int  klm_eval_javascript(const char *code, char *json_out, size_t json_cap);
int  klm_eval_current_time(const char *fixed_time, const char *tz_arg, char *json_out, size_t json_cap);

/* Execute a parsed tool call. Prompts [y/N] before shell commands unless reg->auto_approve is true. */
int  klm_tools_execute(const klm_tool_registry_t *reg, const klm_tool_call_t *call,
                       char *result_out, size_t result_cap);
int  klm_tools_execute_guarded(const klm_tool_registry_t *reg, const klm_tool_call_t *call,
                               klm_turn_guard_t *guard, char *result_out, size_t result_cap);

#ifdef __cplusplus
}
#endif

#endif /* KLM_TOOLS_H */
