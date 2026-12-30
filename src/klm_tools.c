/*
 * klm_tools.c - <think> parser, <tool_call>{...}</tool_call> JSON parser,
 * extensible --tools JSON loader, embedded QuickJS sandboxed big_calculator &
 * run_javascript tools (4 MB RAM cap, 500 ms CPU timeout, zero OS/FS/net access),
 * interactive [y/N] confirmation gate, and run_command / read_file / http_get.
 */
#include "klm_tools.h"
#include "klm_runtime.h"
#include "quickjs.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define popen  _popen
#define pclose _pclose
#endif

#define KLM_JS_MEM_LIMIT_BYTES (4u * 1024u * 1024u) /* 4 MB hard RAM cap */
#define KLM_JS_STACK_LIMIT     (256u * 1024u)       /* 256 KB stack cap */
#define KLM_JS_TIMEOUT_MS      500.0                /* 500 ms CPU timeout */
#define KLM_JS_STDOUT_CAP      4096u

static char *xstrdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static size_t json_escape_append(char *dst, size_t cap, size_t pos, const char *src) {
    for (const char *p = src; *p && pos + 8 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if      (c == '"')  { dst[pos++] = '\\'; dst[pos++] = '"'; }
        else if (c == '\\') { dst[pos++] = '\\'; dst[pos++] = '\\'; }
        else if (c == '\n') { dst[pos++] = '\\'; dst[pos++] = 'n'; }
        else if (c == '\r') { dst[pos++] = '\\'; dst[pos++] = 'r'; }
        else if (c == '\t') { dst[pos++] = '\\'; dst[pos++] = 't'; }
        else if (c >= 0x20) { dst[pos++] = (char)c; }
    }
    if (pos < cap) dst[pos] = '\0';
    return pos;
}

/* ------------------------------------------------------------------ Sandboxed QuickJS Engine */
typedef struct {
    double deadline_ms;
    bool   timed_out;
    char   out_buf[KLM_JS_STDOUT_CAP];
    size_t out_len;
} qjs_sandbox_t;

static int qjs_interrupt_handler(JSContext *ctx, void *opaque) {
    (void)ctx;
    qjs_sandbox_t *sb = (qjs_sandbox_t *)opaque;
    if (klm_now_ms() >= sb->deadline_ms) {
        sb->timed_out = true;
        return 1; /* abort JS execution */
    }
    return 0;
}

static void sb_append(qjs_sandbox_t *sb, const char *s, size_t len) {
    if (sb->out_len + 1 >= KLM_JS_STDOUT_CAP) return;
    size_t avail = KLM_JS_STDOUT_CAP - 1 - sb->out_len;
    if (len > avail) len = avail;
    memcpy(sb->out_buf + sb->out_len, s, len);
    sb->out_len += len;
    sb->out_buf[sb->out_len] = '\0';
}

static JSValue js_console_log(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;
    qjs_sandbox_t *sb = (qjs_sandbox_t *)JS_GetContextOpaque(ctx);
    if (!sb) return JS_UNDEFINED;
    for (int i = 0; i < argc; i++) {
        if (i > 0) sb_append(sb, " ", 1);
        size_t len = 0;
        const char *str = JS_ToCStringLen(ctx, &len, argv[i]);
        if (str) {
            sb_append(sb, str, len);
            JS_FreeCString(ctx, str);
        }
    }
    sb_append(sb, "\n", 1);
    return JS_UNDEFINED;
}

static void attach_sandbox_console(JSContext *ctx) {
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue console = JS_NewObject(ctx);
    JSValue log_fn = JS_NewCFunction(ctx, js_console_log, "log", 1);
    JS_SetPropertyStr(ctx, console, "log",   JS_DupValue(ctx, log_fn));
    JS_SetPropertyStr(ctx, console, "info",  JS_DupValue(ctx, log_fn));
    JS_SetPropertyStr(ctx, console, "warn",  JS_DupValue(ctx, log_fn));
    JS_SetPropertyStr(ctx, console, "error", JS_DupValue(ctx, log_fn));
    JS_SetPropertyStr(ctx, global,  "console", console);
    JS_SetPropertyStr(ctx, global,  "print",   log_fn);
    JS_FreeValue(ctx, global);
}

static void format_js_value(JSContext *ctx, JSValueConst val, char *buf, size_t cap, bool *is_null) {
    *is_null = false;
    buf[0] = '\0';
    if (JS_IsUndefined(val) || JS_IsNull(val)) {
        *is_null = true;
        return;
    }
    if (JS_IsObject(val)) {
        JSValue jstr = JS_JSONStringify(ctx, val, JS_UNDEFINED, JS_UNDEFINED);
        if (!JS_IsException(jstr) && !JS_IsUndefined(jstr)) {
            const char *s = JS_ToCString(ctx, jstr);
            if (s) {
                snprintf(buf, cap, "%s", s);
                JS_FreeCString(ctx, s);
                JS_FreeValue(ctx, jstr);
                return;
            }
        }
        JS_FreeValue(ctx, jstr);
        /* Clear any exception from JSON.stringify on BigInt/circular object */
        JSValue exc = JS_GetException(ctx);
        JS_FreeValue(ctx, exc);
    }
    const char *s = JS_ToCString(ctx, val);
    if (s) {
        snprintf(buf, cap, "%s", s);
        JS_FreeCString(ctx, s);
    } else {
        *is_null = true;
    }
}

int klm_eval_javascript(const char *code, char *json_out, size_t json_cap) {
    if (!code || !json_out || json_cap < 64) return -1;

    qjs_sandbox_t sb;
    memset(&sb, 0, sizeof(sb));
    sb.deadline_ms = klm_now_ms() + KLM_JS_TIMEOUT_MS;

    JSRuntime *rt = JS_NewRuntime();
    if (!rt) {
        snprintf(json_out, json_cap, "{\"stdout\": \"\", \"result\": null, \"error\": \"failed to init QuickJS\"}");
        return -1;
    }
    JS_SetMemoryLimit(rt, KLM_JS_MEM_LIMIT_BYTES);
    JS_SetMaxStackSize(rt, KLM_JS_STACK_LIMIT);
    JS_SetInterruptHandler(rt, qjs_interrupt_handler, &sb);

    JSContext *ctx = JS_NewContext(rt);
    if (!ctx) {
        JS_FreeRuntime(rt);
        snprintf(json_out, json_cap, "{\"stdout\": \"\", \"result\": null, \"error\": \"failed to create JS context\"}");
        return -1;
    }
    JS_SetContextOpaque(ctx, &sb);
    attach_sandbox_console(ctx);

    JSValue val = JS_Eval(ctx, code, strlen(code), "<run_javascript>", JS_EVAL_TYPE_GLOBAL);

    char res_str[2048] = {0};
    char err_str[512]  = {0};
    bool res_is_null = true;
    bool has_error   = false;

    if (JS_IsException(val)) {
        has_error = true;
        JSValue exc = JS_GetException(ctx);
        if (sb.timed_out) {
            snprintf(err_str, sizeof(err_str), "Execution timed out (>500ms)");
        } else {
            const char *es = JS_ToCString(ctx, exc);
            snprintf(err_str, sizeof(err_str), "%s", es ? es : "JS exception");
            if (es) JS_FreeCString(ctx, es);
        }
        JS_FreeValue(ctx, exc);
    } else {
        format_js_value(ctx, val, res_str, sizeof(res_str), &res_is_null);
    }
    JS_FreeValue(ctx, val);
    JS_FreeContext(ctx);
    JS_FreeRuntime(rt);

    /* Trim trailing newline from stdout for compact JSON */
    while (sb.out_len > 0 && (sb.out_buf[sb.out_len - 1] == '\n' || sb.out_buf[sb.out_len - 1] == '\r')) {
        sb.out_buf[--sb.out_len] = '\0';
    }

    size_t pos = (size_t)snprintf(json_out, json_cap, "{\"stdout\": \"");
    pos = json_escape_append(json_out, json_cap - 48, pos, sb.out_buf);
    if (res_is_null) {
        pos += (size_t)snprintf(json_out + pos, json_cap - pos, "\", \"result\": null, ");
    } else {
        pos += (size_t)snprintf(json_out + pos, json_cap - pos, "\", \"result\": \"");
        pos = json_escape_append(json_out, json_cap - 48, pos, res_str);
        pos += (size_t)snprintf(json_out + pos, json_cap - pos, "\", ");
    }
    if (has_error) {
        pos += (size_t)snprintf(json_out + pos, json_cap - pos, "\"error\": \"");
        pos = json_escape_append(json_out, json_cap - 8, pos, err_str);
        snprintf(json_out + pos, json_cap - pos, "\"}");
    } else {
        snprintf(json_out + pos, json_cap - pos, "\"error\": null}");
    }
    return 0;
}

/* Pure-JS arbitrary-precision calculator prelude (runs inside 4 MB / 500 ms QuickJS sandbox) */
static const char *KLM_CALC_PRELUDE =
    "function modpow(base, exp, mod) {\n"
    "  let b = BigInt(base), e = BigInt(exp), m = BigInt(mod);\n"
    "  if (m === 1n) return 0n;\n"
    "  if (e < 0n) throw new Error('negative exponent in modpow');\n"
    "  let r = 1n; b = ((b % m) + m) % m;\n"
    "  while (e > 0n) { if (e & 1n) r = (r * b) % m; e >>= 1n; b = (b * b) % m; }\n"
    "  return r;\n"
    "}\n"
    "function factorial(n) {\n"
    "  let k = Number(n);\n"
    "  if (!Number.isInteger(k) || k < 0 || k > 5000) throw new Error('factorial domain: 0..5000');\n"
    "  let r = 1n; for (let i = 2n; i <= BigInt(k); i++) r *= i; return r;\n"
    "}\n"
    "const fact = factorial;\n"
    "function gcd(a, b) {\n"
    "  a = BigInt(a); b = BigInt(b); if (a < 0n) a = -a; if (b < 0n) b = -b;\n"
    "  while (b !== 0n) { let t = a % b; a = b; b = t; } return a;\n"
    "}\n"
    "function lcm(a, b) { a = BigInt(a); b = BigInt(b); return (a === 0n || b === 0n) ? 0n : (a / gcd(a, b)) * b; }\n"
    "function nCr(n, r) {\n"
    "  n = BigInt(n); r = BigInt(r); if (r < 0n || r > n) return 0n;\n"
    "  if (r > n - r) r = n - r; let res = 1n;\n"
    "  for (let i = 1n; i <= r; i++) res = (res * (n - r + i)) / i; return res;\n"
    "}\n"
    "const comb = nCr;\n"
    "function nPr(n, r) {\n"
    "  n = BigInt(n); r = BigInt(r); if (r < 0n || r > n) return 0n;\n"
    "  let res = 1n; for (let i = 0n; i < r; i++) res *= (n - i); return res;\n"
    "}\n"
    "function isPrime(n) {\n"
    "  let x = BigInt(n); if (x < 2n) return false; if (x === 2n || x === 3n) return true;\n"
    "  if (x % 2n === 0n || x % 3n === 0n) return false;\n"
    "  for (let i = 5n; i * i <= x; i += 6n) if (x % i === 0n || x % (i + 2n) === 0n) return false;\n"
    "  return true;\n"
    "}\n"
    "function bigSqrt(n) {\n"
    "  let x = BigInt(n); if (x < 0n) throw new Error('sqrt of negative'); if (x < 2n) return x;\n"
    "  let y = x, z = (y + 1n) >> 1n; while (z < y) { y = z; z = (x / z + z) >> 1n; } return y;\n"
    "}\n"
    "function toBase(n, b) { return BigInt(n).toString(Number(b)); }\n"
    "function fromBase(s, b) {\n"
    "  s = String(s).trim().toLowerCase(); b = Number(b);\n"
    "  let r = 0n, bb = BigInt(b);\n"
    "  for (const ch of s) { const d = parseInt(ch, b); if (Number.isNaN(d)) throw new Error('bad digit'); r = r * bb + BigInt(d); }\n"
    "  return r;\n"
    "}\n"
    "function convert(val, from, to) {\n"
    "  const f = from.toLowerCase(), t = to.toLowerCase();\n"
    "  if (f === 'c' && t === 'f') return val * 9 / 5 + 32;\n"
    "  if (f === 'f' && t === 'c') return (val - 32) * 5 / 9;\n"
    "  if (f === 'c' && t === 'k') return val + 273.15;\n"
    "  if (f === 'k' && t === 'c') return val - 273.15;\n"
    "  const L = {m:1, km:1000, cm:0.01, mm:0.001, mi:1609.344, ft:0.3048, in:0.0254, yd:0.9144};\n"
    "  if (L[f] && L[t]) return val * L[f] / L[t];\n"
    "  const M = {kg:1, g:0.001, mg:1e-6, lb:0.45359237, oz:0.028349523125, ton:1000};\n"
    "  if (M[f] && M[t]) return val * M[f] / M[t];\n"
    "  const B = {b:1, kb:1024, mb:1048576, gb:1073741824, tb:1099511627776};\n"
    "  if (B[f] && B[t]) return val * B[f] / B[t];\n"
    "  throw new Error('unsupported unit conversion: ' + from + ' -> ' + to);\n"
    "}\n"
    "const {sin,cos,tan,asin,acos,atan,atan2,sinh,cosh,tanh,sqrt,cbrt,log,log10,log2,exp,abs,floor,ceil,round,min,max,PI,E} = Math;\n"
    "function pow(a, b) {\n"
    "  if ((typeof a === 'bigint' || Number.isInteger(a)) && (typeof b === 'bigint' || Number.isInteger(b)) && Number(b) >= 0) {\n"
    "    return BigInt(a) ** BigInt(b);\n"
    "  }\n"
    "  return Math.pow(Number(a), Number(b));\n"
    "}\n"
    "function __eval_calc(raw) {\n"
    "  let s = String(raw).trim();\n"
    "  // 1) a ^ b mod m  or  a ** b mod m  or  (a^b) % m\n"
    "  s = s.replace(/\\(?\\s*(\\d+)\\s*(?:\\^|\\*\\*)\\s*(\\d+)\\s*\\)?\\s*(?:mod|%)\\s*(\\d+)/gi, 'modpow($1n,$2n,$3n)');\n"
    "  // 2) n! -> factorial(n)\n"
    "  s = s.replace(/(\\d+)\\s*!/g, 'factorial($1)');\n"
    "  // 3) a mod b -> ((BigInt(a) % BigInt(b) + BigInt(b)) % BigInt(b))\n"
    "  s = s.replace(/\\bmod\\b/gi, '%');\n"
    "  // 4) integer a^b or a**b -> (BigInt(a)**BigInt(b))\n"
    "  s = s.replace(/(?<![\\w.])(\\d+)\\s*(?:\\^|\\*\\*)\\s*(\\d+)(?![\\w.])/g, '(BigInt($1)**BigInt($2))');\n"
    "  // 5) remaining ^ -> **\n"
    "  s = s.replace(/\\^/g, '**');\n"
    "  // 6) If expression mixes BigInt(...) with plain integer literals (no decimals/functions), promote ints to BigInt\n"
    "  if ((s.includes('BigInt(') || s.includes('modpow(') || s.includes('factorial(') || /\\d{16,}/.test(s)) && !/[.]|sin|cos|tan|log|sqrt|exp|PI|E|convert/.test(s)) {\n"
    "    const bigExpr = s.replace(/BigInt\\((\\d+)\\)/g, '$1n').replace(/(?<![\\w.])(\\d+)(?!n|\\w)/g, '$1n');\n"
    "    try { return (0, eval)(bigExpr); } catch (_) {}\n"
    "  }\n"
    "  return (0, eval)(s);\n"
    "}\n";

int klm_eval_big_calculator(const char *expr, char *json_out, size_t json_cap) {
    if (!expr || !json_out || json_cap < 64) return -1;

    qjs_sandbox_t sb;
    memset(&sb, 0, sizeof(sb));
    sb.deadline_ms = klm_now_ms() + KLM_JS_TIMEOUT_MS;

    JSRuntime *rt = JS_NewRuntime();
    if (!rt) {
        snprintf(json_out, json_cap, "{\"result\": null, \"error\": \"failed to init QuickJS\"}");
        return -1;
    }
    JS_SetMemoryLimit(rt, KLM_JS_MEM_LIMIT_BYTES);
    JS_SetMaxStackSize(rt, KLM_JS_STACK_LIMIT);
    JS_SetInterruptHandler(rt, qjs_interrupt_handler, &sb);

    JSContext *ctx = JS_NewContext(rt);
    if (!ctx) {
        JS_FreeRuntime(rt);
        snprintf(json_out, json_cap, "{\"result\": null, \"error\": \"failed to create JS context\"}");
        return -1;
    }
    JS_SetContextOpaque(ctx, &sb);

    JSValue init_v = JS_Eval(ctx, KLM_CALC_PRELUDE, strlen(KLM_CALC_PRELUDE), "<calc_prelude>", JS_EVAL_TYPE_GLOBAL);
    JS_FreeValue(ctx, init_v);

    JSValue global = JS_GetGlobalObject(ctx);
    JSValue fn = JS_GetPropertyStr(ctx, global, "__eval_calc");
    JSValue arg = JS_NewString(ctx, expr);
    JSValue val = JS_Call(ctx, fn, global, 1, &arg);
    JS_FreeValue(ctx, arg);
    JS_FreeValue(ctx, fn);
    JS_FreeValue(ctx, global);

    char res_str[2048] = {0};
    char err_str[512]  = {0};
    bool res_is_null = true;
    bool has_error   = false;

    if (JS_IsException(val)) {
        has_error = true;
        JSValue exc = JS_GetException(ctx);
        if (sb.timed_out) {
            snprintf(err_str, sizeof(err_str), "Calculation timed out (>500ms)");
        } else {
            const char *es = JS_ToCString(ctx, exc);
            snprintf(err_str, sizeof(err_str), "%s", es ? es : "calculation error");
            if (es) JS_FreeCString(ctx, es);
        }
        JS_FreeValue(ctx, exc);
    } else {
        format_js_value(ctx, val, res_str, sizeof(res_str), &res_is_null);
    }
    JS_FreeValue(ctx, val);
    JS_FreeContext(ctx);
    JS_FreeRuntime(rt);

    if (has_error) {
        size_t pos = (size_t)snprintf(json_out, json_cap, "{\"result\": null, \"error\": \"");
        pos = json_escape_append(json_out, json_cap - 8, pos, err_str);
        snprintf(json_out + pos, json_cap - pos, "\"}");
    } else if (res_is_null) {
        snprintf(json_out, json_cap, "{\"result\": null, \"error\": null}");
    } else {
        size_t pos = (size_t)snprintf(json_out, json_cap, "{\"result\": \"");
        pos = json_escape_append(json_out, json_cap - 24, pos, res_str);
        snprintf(json_out + pos, json_cap - pos, "\", \"error\": null}");
    }
    return 0;
}

/* ------------------------------------------------------------------ Tool Registry */
void klm_tools_init(klm_tool_registry_t *reg, bool auto_approve) {
    memset(reg, 0, sizeof(*reg));
    reg->auto_approve = auto_approve;
}

void klm_tools_free(klm_tool_registry_t *reg) {
    if (!reg) return;
    for (int i = 0; i < reg->count; i++) {
        free(reg->tools[i].name);
        free(reg->tools[i].schema_json);
        free(reg->tools[i].shell_cmd);
    }
    memset(reg, 0, sizeof(*reg));
}

static int add_tool(klm_tool_registry_t *reg, const char *name, const char *schema_json, const char *shell_cmd) {
    if (reg->count >= KLM_MAX_TOOLS) return -1;
    for (int i = 0; i < reg->count; i++) {
        if (reg->tools[i].name && strcmp(reg->tools[i].name, name) == 0) return 0; /* already registered */
    }
    klm_tool_def_t *t = &reg->tools[reg->count++];
    t->name        = xstrdup(name);
    t->schema_json = xstrdup(schema_json);
    t->shell_cmd   = shell_cmd ? xstrdup(shell_cmd) : NULL;
    return 0;
}

int klm_tools_register_paper_tools(klm_tool_registry_t *reg, bool enable_memory,
                                   bool enable_docs, bool enable_astra) {
    if (!reg) return -1;
    if (enable_memory) {
        add_tool(reg, "memory_save",
                 "{\"name\": \"memory_save\", \"description\": \"Save a persistent note into the local SQLite FTS5 notebook.\", \"parameters\": {\"topic\": \"short topic title\", \"note\": \"note content\"}}",
                 NULL);
        add_tool(reg, "memory_search",
                 "{\"name\": \"memory_search\", \"description\": \"Search saved notes in the local SQLite FTS5 notebook (returns top 3 matches).\", \"parameters\": {\"query\": \"search keywords\"}}",
                 NULL);
    }
    if (enable_docs) {
        add_tool(reg, "lookup_docs",
                 "{\"name\": \"lookup_docs\", \"description\": \"Look up up-to-date library or framework documentation via Context7 MCP.\", \"parameters\": {\"library\": \"library name\", \"topic\": \"API or topic query\"}}",
                 NULL);
    }
    if (enable_astra) {
        add_tool(reg, "launch_astra",
                 "{\"name\": \"launch_astra\", \"description\": \"Delegate heavy multi-file C/Rust/CUDA coding or KiCad/PCB schematic tasks to Astra engine.\", \"parameters\": {\"task\": \"detailed engineering task\", \"repo_path\": \"optional workspace path\"}}",
                 NULL);
    }
    return 0;
}

static bool str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return true;
    }
    return false;
}

bool klm_is_destructive_shell_cmd(const char *cmd) {
    if (!cmd) return false;
    /* Normalize multiple spaces to single space in a lowercase scratch copy */
    char norm[1024];
    size_t w = 0;
    bool prev_sp = false;
    for (const char *p = cmd; *p && w + 1 < sizeof(norm); p++) {
        unsigned char c = (unsigned char)*p;
        if (isspace(c)) {
            if (!prev_sp && w > 0) norm[w++] = ' ';
            prev_sp = true;
        } else {
            norm[w++] = (char)tolower(c);
            prev_sp = false;
        }
    }
    norm[w] = '\0';

    static const char *const bad_patterns[] = {
        "rm -rf /",
        "rm -fr /",
        "rm -r -f /",
        "rm -f -r /",
        "--no-preserve-root",
        "mkfs",
        "dd of=/dev/",
        ":(){ :|:& };:",
        ":(){:|:&};:",
        "> /dev/sd",
        ">/dev/sd",
        "> /dev/nvme",
        ">/dev/nvme",
        "> /dev/hd",
        "> /dev/mmcblk",
        "format c:",
        "rd /s /q c:\\",
        "del /f /s /q c:\\",
        "diskpart",
        "chmod -r 777 /",
        "shutdown -h",
        "shutdown /s",
        "poweroff",
        NULL
    };
    for (int i = 0; bad_patterns[i]; i++) {
        if (str_contains_ci(norm, bad_patterns[i])) {
            /* Special case: allow `rm -rf /tmp/...` or `rm -rf /var/tmp/...` */
            if (strncmp(bad_patterns[i], "rm -", 4) == 0) {
                const char *hit = strstr(norm, bad_patterns[i]);
                if (hit) {
                    const char *after = hit + strlen(bad_patterns[i]);
                    if (strncmp(after, "tmp/", 4) == 0 || strncmp(after, "var/tmp/", 8) == 0) {
                        continue;
                    }
                    /* If followed by a non-space path segment like /home/user/foo, only block root or root-glob */
                    if (*after != '\0' && *after != ' ' && *after != '*' && *after != ';') {
                        continue;
                    }
                }
            }
            return true;
        }
    }
    /* Catch `dd ... of=/dev/...` even with intervening flags */
    if (str_contains_ci(norm, "dd ") && str_contains_ci(norm, "of=/dev/")) return true;
    return false;
}

static void compact_head_tail(const char *src, char *dst, size_t max_chars) {
    size_t len = strlen(src);
    if (len <= max_chars) {
        memcpy(dst, src, len + 1);
        return;
    }
    size_t head = (max_chars > 120) ? (max_chars / 2 - 40) : (max_chars / 2);
    size_t tail = (max_chars > 120) ? (max_chars / 2 - 40) : (max_chars - head);
    size_t omitted = len - head - tail;
    int n = snprintf(dst, max_chars + 64, "%.*s\n...[truncated %zu chars]...\n%.*s",
                     (int)head, src, omitted, (int)tail, src + len - tail);
    if (n < 0) dst[0] = '\0';
}

int klm_tools_register_builtins(klm_tool_registry_t *reg) {
    add_tool(reg, "get_current_time",
             "{\"name\": \"get_current_time\", \"description\": \"Get the current local date, time, weekday, and Unix timestamp.\", \"parameters\": {\"timezone\": \"optional timezone label\"}}",
             NULL);
    add_tool(reg, "big_calculator",
             "{\"name\": \"big_calculator\", \"description\": \"Exact BigInt math, modpow (a^b mod m), factorials (n!), nCr, gcd, roots, trig, base/unit conversion.\", \"parameters\": {\"expression\": \"math expression\"}}",
             NULL);
    add_tool(reg, "run_javascript",
             "{\"name\": \"run_javascript\", \"description\": \"Run sandboxed ES2023 JS (BigInt, Math, loops, strings, arrays; 4MB/500ms cap). Returns stdout and result.\", \"parameters\": {\"code\": \"JavaScript code\"}}",
             NULL);
    add_tool(reg, "web_search",
             "{\"name\": \"web_search\", \"description\": \"Search the web for up-to-date facts and verify knowledge (returns up to 3 concise snippets).\", \"parameters\": {\"query\": \"search query\", \"max_results\": \"optional max results (1-3)\"}}",
             NULL);
    add_tool(reg, "get_weather",
             "{\"name\": \"get_weather\", \"description\": \"Get live, accurate current weather and daily high/low forecast for any city via Open-Meteo.\", \"parameters\": {\"city\": \"city name, e.g. Tokyo or New York\"}}",
             NULL);
    add_tool(reg, "run_command",
             "{\"name\": \"run_command\", \"description\": \"Run a shell command and return stdout and exit_code.\", \"parameters\": {\"cmd\": \"command line\"}}",
             NULL);
    add_tool(reg, "read_file",
             "{\"name\": \"read_file\", \"description\": \"Read a local text file.\", \"parameters\": {\"path\": \"file path\"}}",
             NULL);
    add_tool(reg, "http_get",
             "{\"name\": \"http_get\", \"description\": \"HTTP GET a URL and return response text.\", \"parameters\": {\"url\": \"http(s) URL\"}}",
             NULL);
    return 0;
}

/* Minimal JSON string extractor: locates `"key" : "value"` inside an object, decoding escapes */
int klm_json_get_string(const char *json, const char *key, char *out, size_t out_cap) {
    if (!json || !key || !out || out_cap == 0) return 0;
    size_t klen = strlen(key);
    const char *p = json;

    while (*p) {
        if (*p != '"') { p++; continue; }
        const char *kstart = p + 1;
        const char *kend = kstart;
        while (*kend && *kend != '"') {
            if (*kend == '\\' && kend[1]) kend += 2;
            else kend++;
        }
        if (*kend != '"') break;
        size_t found_len = (size_t)(kend - kstart);
        p = kend + 1;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p != ':') continue;
        p++;
        while (*p && isspace((unsigned char)*p)) p++;

        if (found_len == klen && memcmp(kstart, key, klen) == 0) {
            if (*p == '"') {
                p++;
                size_t w = 0;
                while (*p && *p != '"') {
                    char ch = *p++;
                    if (ch == '\\' && *p) {
                        char esc = *p++;
                        if      (esc == 'n')  ch = '\n';
                        else if (esc == 'r')  ch = '\r';
                        else if (esc == 't')  ch = '\t';
                        else if (esc == '"')  ch = '"';
                        else if (esc == '\\') ch = '\\';
                        else if (esc == '/')  ch = '/';
                        else ch = esc;
                    }
                    if (w + 1 < out_cap) out[w++] = ch;
                }
                out[w] = '\0';
                return 1;
            }
            size_t w = 0;
            while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) {
                if (w + 1 < out_cap) out[w++] = *p;
                p++;
            }
            out[w] = '\0';
            return w > 0 ? 1 : 0;
        }
    }
    return 0;
}

static const char *find_matching_delim(const char *start, char open_c, char close_c) {
    if (*start != open_c) return NULL;
    int depth = 0;
    bool in_str = false;
    for (const char *p = start; *p; p++) {
        if (in_str) {
            if (*p == '\\' && p[1]) { p++; continue; }
            if (*p == '"') in_str = false;
            continue;
        }
        if (*p == '"') { in_str = true; continue; }
        if (*p == open_c) depth++;
        else if (*p == close_c) {
            depth--;
            if (depth == 0) return p;
        }
    }
    return NULL;
}

/* Normalize a JSON object string into Python json.dumps / Jinja2 tojson compact canonical spacing:
 * `": "` after colons and `", "` after commas, stripping extra whitespace outside string literals.
 * If the object is OpenAI-style `{"type": "function", "function": {...}}`, unwrap the inner `function` object. */
static char *canonicalize_tool_schema(const char *raw_obj, size_t raw_len) {
    const char *src = raw_obj;
    size_t slen = raw_len;

    /* Check for OpenAI wrapper: `"function"` key pointing to `{...}` */
    char *tmp = (char *)malloc(raw_len + 1);
    if (!tmp) return NULL;
    memcpy(tmp, raw_obj, raw_len);
    tmp[raw_len] = '\0';

    const char *scan = tmp;
    const char *fn_key = NULL;
    while ((fn_key = strstr(scan, "\"function\"")) != NULL) {
        const char *q = fn_key + 10;
        while (*q && isspace((unsigned char)*q)) q++;
        if (*q == ':') {
            q++;
            while (*q && isspace((unsigned char)*q)) q++;
            if (*q == '{') {
                const char *fn_end = find_matching_delim(q, '{', '}');
                if (fn_end) {
                    src = raw_obj + (size_t)(q - tmp);
                    slen = (size_t)(fn_end - q + 1);
                    break;
                }
            }
        }
        scan = fn_key + 10;
    }

    char *out = (char *)malloc(slen * 2 + 16);
    if (!out) { free(tmp); return NULL; }
    size_t w = 0;
    bool in_str = false;
    for (size_t i = 0; i < slen; i++) {
        char c = src[i];
        if (in_str) {
            out[w++] = c;
            if (c == '\\' && i + 1 < slen) out[w++] = src[++i];
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') {
                in_str = true;
                out[w++] = c;
            } else if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
                continue;
            } else if (c == ':') {
                out[w++] = ':';
                out[w++] = ' ';
            } else if (c == ',') {
                out[w++] = ',';
                out[w++] = ' ';
            } else {
                out[w++] = c;
            }
        }
    }
    out[w] = '\0';
    free(tmp);
    return out;
}

int klm_tools_load_json_file(klm_tool_registry_t *reg, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[klm_tools] failed to open tools file '%s'\n", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 1024 * 1024) { fclose(f); return -2; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -3; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);

    const char *p = buf;
    while (*p && *p != '[') p++;
    if (*p != '[') { free(buf); return -4; }
    p++;
    while (*p) {
        while (*p && *p != '{' && *p != ']') p++;
        if (*p != '{') break;
        const char *end = find_matching_delim(p, '{', '}');
        if (!end) break;
        size_t olen = (size_t)(end - p + 1);
        char *obj = canonicalize_tool_schema(p, olen);
        if (!obj) break;

        char name[128] = {0};
        char shell_cmd[512] = {0};
        if (klm_json_get_string(obj, "name", name, sizeof(name))) {
            int has_cmd = klm_json_get_string(obj, "command", shell_cmd, sizeof(shell_cmd));
            add_tool(reg, name, obj, has_cmd ? shell_cmd : NULL);
        }
        free(obj);
        p = end + 1;
    }

    free(buf);
    return 0;
}

int klm_tools_load_spec(klm_tool_registry_t *reg, const char *spec) {
    if (!spec || !spec[0] || strcmp(spec, "none") == 0) return 0;
    char *copy = xstrdup(spec);
    if (!copy) return -1;
    int rc = 0;
    char *p = copy;
    while (p && *p) {
        char *comma = strchr(p, ',');
        if (comma) *comma = '\0';
        while (*p && isspace((unsigned char)*p)) p++;
        size_t len = strlen(p);
        while (len > 0 && isspace((unsigned char)p[len - 1])) p[--len] = '\0';
        if (len > 0 && strcmp(p, "none") != 0) {
            if (strcmp(p, "builtin") == 0) {
                klm_tools_register_builtins(reg);
            } else {
                if (klm_tools_load_json_file(reg, p) != 0) {
                    rc = -1;
                    break;
                }
            }
        }
        p = comma ? (comma + 1) : NULL;
    }
    free(copy);
    return rc;
}

void klm_format_local_time(char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    time_t now = time(NULL);
    struct tm *lt = localtime(&now);
    if (!lt || strftime(buf, cap, "%Y-%m-%d %H:%M:%S %Z", lt) == 0) {
        snprintf(buf, cap, "unknown");
    }
}

size_t klm_tools_format_system_prompt(const klm_tool_registry_t *reg,
                                      const char *base_system, bool think,
                                      char *out, size_t out_cap) {
    return klm_tools_format_system_prompt_ex(reg, base_system, NULL, think, out, out_cap);
}

size_t klm_tools_format_system_prompt_ex(const klm_tool_registry_t *reg,
                                         const char *base_system, const char *current_time,
                                         bool think, char *out, size_t out_cap) {
    /* Pure static schema-agnostic system turn (current_time is NOT injected into system prompt;
     * models query get_current_time as an ordinary JSON tool, keeping --cache-prefix 100% static!). */
    (void)current_time;
    size_t pos = 0;
    bool has_text = false;
    if (base_system && base_system[0]) {
        pos += (size_t)snprintf(out + pos, out_cap - pos, "%s", base_system);
        has_text = true;
    }
    if (reg && reg->count > 0) {
        if (has_text && pos + 2 < out_cap) {
            pos += (size_t)snprintf(out + pos, out_cap - pos, "\n\n");
        }
        pos += (size_t)snprintf(out + pos, out_cap - pos, "You can use these tools:");
        for (int i = 0; i < reg->count && pos + 8 < out_cap; i++) {
            pos += (size_t)snprintf(out + pos, out_cap - pos, "\n%s", reg->tools[i].schema_json);
        }
        pos += (size_t)snprintf(out + pos, out_cap - pos,
            "\n\nTo call a tool, write <tool_call>{\"name\": \"<tool name>\", \"arguments\": {...}}</tool_call> and stop. "
            "You may emit multiple <tool_call>...</tool_call> blocks in one turn when sub-tasks are independent. "
            "Each tool result will be returned in a tool message.\n"
            "Only call a tool when needed; if no declared tool applies or the answer is already known, answer directly without calling any tool.\n"
            "Always reason step by step inside <think>...</think> BEFORE calling any tool AND AFTER reading every tool result to verify the answer.");
        has_text = true;
    }
    while (pos > 0 && (out[pos - 1] == ' ' || out[pos - 1] == '\n' || out[pos - 1] == '\r' || out[pos - 1] == '\t')) {
        out[--pos] = '\0';
    }
    if (has_text && pos + 2 < out_cap) {
        pos += (size_t)snprintf(out + pos, out_cap - pos, "\n\n");
    }
    pos += (size_t)snprintf(out + pos, out_cap - pos, "%s", think ? "/think" : "/no_think");
    return pos;
}

int klm_eval_current_time(const char *fixed_time, const char *tz_arg, char *json_out, size_t json_cap) {
    (void)tz_arg;
    if (!json_out || json_cap < 64) return -1;
    static const char *const wdays[7] = {
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
    };
    if (fixed_time && fixed_time[0]) {
        int Y = 0, Mo = 0, D = 0, h = 0, m = 0, s = 0;
        const char *wd = "Unknown";
        long long unix_ts = 0;
        if (sscanf(fixed_time, "%d-%d-%d %d:%d:%d", &Y, &Mo, &D, &h, &m, &s) >= 3) {
            struct tm tmv;
            memset(&tmv, 0, sizeof(tmv));
            tmv.tm_year = Y - 1900;
            tmv.tm_mon  = Mo - 1;
            tmv.tm_mday = D;
            tmv.tm_hour = h;
            tmv.tm_min  = m;
            tmv.tm_sec  = s;
            tmv.tm_isdst = -1;
            time_t tt = mktime(&tmv);
            if (tt != (time_t)-1) {
                unix_ts = (long long)tt;
                if (tmv.tm_wday >= 0 && tmv.tm_wday < 7) wd = wdays[tmv.tm_wday];
            }
        }
        size_t pos = (size_t)snprintf(json_out, json_cap, "{\"datetime\": \"");
        pos = json_escape_append(json_out, json_cap - 64, pos, fixed_time);
        snprintf(json_out + pos, json_cap - pos, "\", \"weekday\": \"%s\", \"unix\": %lld}", wd, unix_ts);
        return 0;
    }
    time_t now = time(NULL);
    struct tm *lt = localtime(&now);
    char dt_buf[128] = "unknown";
    const char *wd = "Unknown";
    if (lt) {
        strftime(dt_buf, sizeof(dt_buf), "%Y-%m-%d %H:%M:%S %Z", lt);
        if (lt->tm_wday >= 0 && lt->tm_wday < 7) wd = wdays[lt->tm_wday];
    }
    size_t pos = (size_t)snprintf(json_out, json_cap, "{\"datetime\": \"");
    pos = json_escape_append(json_out, json_cap - 64, pos, dt_buf);
    snprintf(json_out + pos, json_cap - pos, "\", \"weekday\": \"%s\", \"unix\": %lld}", wd, (long long)now);
    return 0;
}

void klm_parse_think_block(const char *reply, char *think_out, size_t think_cap,
                           char *answer_out, size_t answer_cap) {
    if (think_out && think_cap) think_out[0] = '\0';
    if (answer_out && answer_cap) answer_out[0] = '\0';
    if (!reply) return;

    const char *end_tag = strstr(reply, "</think>");
    if (end_tag) {
        const char *t_start = reply;
        const char *open_tag = strstr(reply, "<think>");
        if (open_tag && open_tag < end_tag) t_start = open_tag + 7;
        while (t_start < end_tag && isspace((unsigned char)*t_start)) t_start++;
        const char *t_end = end_tag;
        while (t_end > t_start && isspace((unsigned char)t_end[-1])) t_end--;
        if (think_out && think_cap) {
            size_t len = (size_t)(t_end - t_start);
            if (len >= think_cap) len = think_cap - 1;
            memcpy(think_out, t_start, len);
            think_out[len] = '\0';
        }
        const char *ans = end_tag + 8;
        while (*ans && isspace((unsigned char)*ans)) ans++;
        if (answer_out && answer_cap) {
            snprintf(answer_out, answer_cap, "%s", ans);
        }
    } else {
        if (answer_out && answer_cap) {
            snprintf(answer_out, answer_cap, "%s", reply);
        }
    }
}

int klm_parse_tool_calls(const char *reply, klm_tool_call_t *out_calls, int max_calls) {
    if (!reply || !out_calls || max_calls <= 0) return 0;

    const char *scan = strstr(reply, "</think>");
    scan = scan ? (scan + 8) : reply;

    int count = 0;
    while (count < max_calls) {
        const char *tc = strstr(scan, "<tool_call>");
        if (!tc) break;
        const char *tc_end = strstr(tc + 11, "</tool_call>");
        if (!tc_end) break;

        const char *obj_start = tc + 11;
        while (obj_start < tc_end && *obj_start != '{') obj_start++;
        scan = tc_end + 12;
        if (obj_start >= tc_end) continue;
        const char *obj_end = find_matching_delim(obj_start, '{', '}');
        if (!obj_end || obj_end > tc_end) continue;

        size_t jlen = (size_t)(obj_end - obj_start + 1);
        char *jbuf = (char *)malloc(jlen + 1);
        if (!jbuf) break;
        memcpy(jbuf, obj_start, jlen);
        jbuf[jlen] = '\0';

        klm_tool_call_t *cur = &out_calls[count];
        memset(cur, 0, sizeof(*cur));
        if (!klm_json_get_string(jbuf, "name", cur->name, sizeof(cur->name))) {
            free(jbuf);
            continue;
        }

        const char *ap = strstr(jbuf, "\"arguments\"");
        if (ap) {
            const char *brace = strchr(ap + 11, '{');
            if (brace) {
                const char *bend = find_matching_delim(brace, '{', '}');
                if (bend) {
                    size_t alen = (size_t)(bend - brace + 1);
                    cur->args_json = (char *)malloc(alen + 1);
                    if (cur->args_json) {
                        memcpy(cur->args_json, brace, alen);
                        cur->args_json[alen] = '\0';
                    }
                }
            }
        }
        if (!cur->args_json) cur->args_json = xstrdup("{}");
        free(jbuf);
        count++;
    }
    return count;
}

int klm_parse_tool_call(const char *reply, klm_tool_call_t *out_call) {
    memset(out_call, 0, sizeof(*out_call));
    return klm_parse_tool_calls(reply, out_call, 1) > 0 ? 1 : 0;
}

void klm_tool_call_free(klm_tool_call_t *call) {
    if (!call) return;
    free(call->args_json);
    call->args_json = NULL;
}

static int run_shell_capture(const char *cmd, char *out, size_t cap, int *exit_code) {
    char wrapped[2048];
    snprintf(wrapped, sizeof(wrapped), "%s 2>&1", cmd);
    FILE *fp = popen(wrapped, "r");
    if (!fp) {
        *exit_code = -1;
        snprintf(out, cap, "failed to launch shell command");
        return -1;
    }
    size_t total = 0;
    while (total + 1 < cap) {
        size_t n = fread(out + total, 1, cap - 1 - total, fp);
        total += n;
        if (n == 0) break;
    }
    out[total] = '\0';
    int status = pclose(fp);
#ifdef _WIN32
    *exit_code = status;
#else
    *exit_code = (status >> 8) & 0xFF;
#endif
    return 0;
}

static bool confirm_command(const char *cmd, bool auto_approve) {
    if (auto_approve) return true;
    fprintf(stderr, "\n[tool:run_command] Execute: %s\nAllow? [y/N]: ", cmd);
    fflush(stderr);
    char ans[32] = {0};
    if (!fgets(ans, sizeof(ans), stdin)) return false;
    return (ans[0] == 'y' || ans[0] == 'Y');
}

void klm_turn_guard_reset(klm_turn_guard_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
}

static uint64_t fnv1a_hash_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* Context-aware JS hint builder (never emits misleading .reverse() advice unless .reverse is in code) */
static const char *build_context_js_hint(const char *code, const char *result_json, bool is_dup) {
    if (strstr(result_json, "timed out") != NULL) {
        return "Hint: Execution exceeded the 500ms timeout. Avoid infinite loops or explain the timeout directly without retrying.";
    }
    if (strstr(code, ".reverse") != NULL && strstr(result_json, "TypeError") != NULL) {
        return "Hint: Strings do not have .reverse(); use [...text].reverse().join('') and redeclare all variables (sandbox is stateless).";
    }
    if (strstr(result_json, "read-only") != NULL || strstr(result_json, "assignment to constant") != NULL ||
        strstr(result_json, "invalid assignment") != NULL) {
        return "Hint: Do not mutate or increment a const variable; declare mutable counters with let and redeclare all variables.";
    }
    if (strstr(result_json, "SyntaxError") != NULL) {
        return "Hint: Fix the JavaScript syntax error and write a clean, self-contained snippet returning JSON.stringify({...}).";
    }
    if (strstr(result_json, "ReferenceError") != NULL) {
        return "Hint: Every run_javascript call runs in a fresh, stateless sandbox. Redeclare all variables in this snippet.";
    }
    if (is_dup) {
        return "Hint: The same snippet failed twice. Change the logic or answer without repeating the failing code.";
    }
    return "Hint: Check your JavaScript logic, redeclare all variables cleanly, and return JSON.stringify({...}).";
}

/* Constrained tool-name logit mask + runaway numeric/repetition guard inside <tool_call>...</tool_call>. */
int klm_tool_decode_guard(const klm_tool_registry_t *reg, const void *tok_ptr,
                          const char *reply_so_far, float *logits, uint32_t real_vocab) {
    if (!reg || reg->count <= 0 || !reply_so_far || !logits) return 0;
    const klm_tokenizer_t *tok = (const klm_tokenizer_t *)tok_ptr;

    /* Locate last unclosed <tool_call> after </think> (if present) */
    const char *scan = strstr(reply_so_far, "</think>");
    scan = scan ? (scan + 8) : reply_so_far;
    const char *last_open = NULL;
    for (const char *p = scan; (p = strstr(p, "<tool_call>")) != NULL; p += 11) {
        last_open = p;
    }
    if (!last_open) return 0;
    if (strstr(last_open + 11, "</tool_call>") != NULL) return 0;

    const char *tc_body = last_open + 11;
    size_t body_len = strlen(tc_body);

    /* 1. Runaway numeric-list or repeating-cycle detector inside <tool_call> */
    if (body_len > 120) {
        int comma_nums = 0;
        const char *q = tc_body;
        while (*q) {
            if (*q == ',') {
                const char *r = q + 1;
                while (*r == ' ') r++;
                if (isdigit((unsigned char)*r)) {
                    comma_nums++;
                    if (comma_nums >= 18) return 1; /* runaway numeric list like [2,3,5,...,99 */
                } else {
                    comma_nums = 0;
                }
            }
            q++;
        }
        /* Detect exact repeating suffix cycle (period 6..40 repeated 4x) */
        for (size_t per = 6; per <= 40 && per * 4 <= body_len; per++) {
            const char *tail = tc_body + body_len - per;
            if (memcmp(tail, tail - per, per) == 0 &&
                memcmp(tail, tail - 2 * per, per) == 0 &&
                memcmp(tail, tail - 3 * per, per) == 0) {
                return 1;
            }
        }
    }

    /* 2. Constrained tool-name guard: right after `"name": "` (or `"name":"`) before closing `"` */
    const char *nk = strstr(tc_body, "\"name\"");
    if (!nk || !tok) return 0;
    const char *p = nk + 6;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != ':') return 0;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '"') return 0;
    const char *name_start = p + 1;
    /* If closing quote already emitted, tool name is complete */
    if (strchr(name_start, '"') != NULL) return 0;

    size_t plen = strlen(name_start);
    if (plen >= 120) return 0;

    /* Mask logits so only tokens continuing a registered tool name (or closing it with `"`) survive */
    uint8_t allowed[4160];
    memset(allowed, 0, sizeof(allowed));
    int n_allowed = 0;
    char tbuf[256];
    char cand[384];

    uint32_t limit_v = (real_vocab < 4160u) ? real_vocab : 4160u;
    for (uint32_t v = 0; v < limit_v; v++) {
        size_t tlen = klm_decode_token(tok, (int32_t)v, tbuf, sizeof(tbuf));
        if (tlen == 0 || plen + tlen >= sizeof(cand)) continue;
        memcpy(cand, name_start, plen);
        memcpy(cand + plen, tbuf, tlen);
        cand[plen + tlen] = '\0';

        const char *qpos = strchr(cand, '"');
        bool ok = false;
        for (int ti = 0; ti < reg->count; ti++) {
            const char *tname = reg->tools[ti].name;
            size_t tnlen = strlen(tname);
            if (!qpos) {
                /* Still inside tool name string: cand must be a prefix of tname */
                if (plen + tlen <= tnlen && memcmp(tname, cand, plen + tlen) == 0) {
                    ok = true;
                    break;
                }
            } else {
                /* Closing quote appears inside this token: prefix before `"` must EQUAL tname,
                 * and anything after `"` must be valid JSON continuation (`,`, ` `, `}`, etc.) */
                size_t before_q = (size_t)(qpos - cand);
                if (before_q == tnlen && memcmp(tname, cand, tnlen) == 0) {
                    const char *after_q = qpos + 1;
                    bool valid_tail = true;
                    for (const char *a = after_q; *a; a++) {
                        if (*a != ',' && *a != ' ' && *a != '}' && *a != '\n' && *a != '"') {
                            valid_tail = false;
                            break;
                        }
                    }
                    if (valid_tail) { ok = true; break; }
                }
            }
        }
        if (ok) {
            allowed[v] = 1;
            n_allowed++;
        }
    }

    if (n_allowed > 0) {
        for (uint32_t v = 0; v < limit_v; v++) {
            if (!allowed[v]) logits[v] = -1e30f;
        }
    }
    return 0;
}

static void append_json_hint(char *json_buf, size_t cap, const char *hint) {
    size_t len = strlen(json_buf);
    if (len < 2 || json_buf[len - 1] != '}') return;
    /* Insert `, "hint": "..."` right before the closing brace */
    size_t pos = len - 1;
    pos += (size_t)snprintf(json_buf + pos, cap - pos, ", \"hint\": \"");
    pos = json_escape_append(json_buf, cap - 4, pos, hint);
    snprintf(json_buf + pos, cap - pos, "\"}");
}

int klm_tools_execute(const klm_tool_registry_t *reg, const klm_tool_call_t *call,
                      char *result_out, size_t result_cap) {
    return klm_tools_execute_guarded(reg, call, NULL, result_out, result_cap);
}

int klm_tools_execute_guarded(const klm_tool_registry_t *reg, const klm_tool_call_t *call,
                              klm_turn_guard_t *guard, char *result_out, size_t result_cap) {
    if (!call || !result_out || result_cap < 64) return -1;

    /* Global per-turn identical-call loop guard (even when error == null!) + hard <= 6 calls/turn cap */
    if (guard) {
        if (guard->total_calls_this_turn >= 6) {
            guard->stop_retries = true;
            snprintf(result_out, result_cap,
                     "{\"error\": \"tool_call_limit_reached\", "
                     "\"hint\": \"Maximum of 6 tool calls per turn reached. Stop calling tools and answer the user directly now.\"}");
            return 0;
        }
        uint64_t ch = fnv1a_hash_str(call->name) ^ (fnv1a_hash_str(call->args_json ? call->args_json : "{}") * 1099511628211ULL);
        bool is_dup_call = false;
        for (int i = 0; i < guard->seen_call_count; i++) {
            if (guard->seen_call_hashes[i] == ch) {
                is_dup_call = true;
                break;
            }
        }
        guard->total_calls_this_turn++;
        if (is_dup_call) {
            guard->stop_retries = true;
            snprintf(result_out, result_cap,
                     "{\"error\": \"duplicate_call: already executed with identical arguments; answer the user or choose a different tool\"}");
            return 0;
        }
        if (guard->seen_call_count < 16) {
            guard->seen_call_hashes[guard->seen_call_count++] = ch;
        }
    }

    if (strcmp(call->name, "get_current_time") == 0) {
        char tz[64] = {0};
        klm_json_get_string(call->args_json, "timezone", tz, sizeof(tz));
        return klm_eval_current_time(reg ? reg->fixed_time : NULL, tz, result_out, result_cap);
    }

    /* Sandboxed QuickJS tools: safe to execute directly (4 MB RAM, 500 ms CPU, zero OS access) */
    if (strcmp(call->name, "big_calculator") == 0) {
        char expr[2048] = {0};
        if (!klm_json_get_string(call->args_json, "expression", expr, sizeof(expr)) &&
            !klm_json_get_string(call->args_json, "expr", expr, sizeof(expr))) {
            snprintf(result_out, result_cap, "{\"result\": null, \"error\": \"missing expression argument\"}");
            return -1;
        }
        return klm_eval_big_calculator(expr, result_out, result_cap);
    }

    if (strcmp(call->name, "get_weather") == 0) {
        char city[256] = {0};
        if (!klm_json_get_string(call->args_json, "city", city, sizeof(city)) &&
            !klm_json_get_string(call->args_json, "location", city, sizeof(city))) {
            snprintf(result_out, result_cap, "{\"error\": \"missing city argument\"}");
            return -1;
        }
        return klm_get_weather(&reg->search_cfg, city, result_out, result_cap);
    }

    if (strcmp(call->name, "web_search") == 0) {
        char query[512] = {0};
        char max_r_s[16] = {0};
        int max_r = 3;
        if (!klm_json_get_string(call->args_json, "query", query, sizeof(query)) &&
            !klm_json_get_string(call->args_json, "q", query, sizeof(query))) {
            snprintf(result_out, result_cap, "{\"results\": [], \"error\": \"missing query argument\"}");
            return -1;
        }
        if (klm_json_get_string(call->args_json, "max_results", max_r_s, sizeof(max_r_s))) {
            int parsed = atoi(max_r_s);
            if (parsed >= 1 && parsed <= 3) max_r = parsed;
        }
        return klm_web_search(&reg->search_cfg, query, max_r, result_out, result_cap);
    }

    if (strcmp(call->name, "run_javascript") == 0) {
        char code[6144] = {0};
        if (!klm_json_get_string(call->args_json, "code", code, sizeof(code)) &&
            !klm_json_get_string(call->args_json, "script", code, sizeof(code))) {
            snprintf(result_out, result_cap, "{\"stdout\": \"\", \"result\": null, \"error\": \"missing code argument\"}");
            return -1;
        }
        uint64_t code_hash = fnv1a_hash_str(code);

        /* Strict hard 2-retry cap on consecutive identical OR total consecutive JS failures */
        if (guard && ((guard->last_fail_hash == code_hash && guard->consecutive_dup_fails >= 2) ||
                      guard->total_consec_fails >= 2)) {
            guard->stop_retries = true;
            snprintf(result_out, result_cap,
                     "{\"stdout\": \"\", \"result\": null, "
                     "\"error\": \"Retry limit reached (hard cap 2 retries). Stop calling run_javascript and explain or answer directly.\"}");
            return 0;
        }

        int rc = klm_eval_javascript(code, result_out, result_cap);
        bool failed = (strstr(result_out, "\"error\": null") == NULL);
        if (guard) {
            if (failed) {
                bool is_dup = (guard->last_fail_hash == code_hash);
                bool is_to  = (strstr(result_out, "timed out") != NULL);
                guard->total_consec_fails++;
                if (is_dup) {
                    guard->consecutive_dup_fails++;
                } else {
                    guard->last_fail_hash        = code_hash;
                    guard->consecutive_dup_fails = 1;
                }
                append_json_hint(result_out, result_cap, build_context_js_hint(code, result_out, is_dup));
                if (guard->consecutive_dup_fails >= 2 || guard->total_consec_fails >= 2 || is_to) {
                    guard->stop_retries = true;
                }
                guard->had_prior_js_error = true;
            } else {
                guard->last_fail_hash        = 0;
                guard->consecutive_dup_fails = 0;
                guard->total_consec_fails    = 0;
            }
        }
        return rc;
    }

    if (strcmp(call->name, "memory_save") == 0) {
        char topic[256] = {0};
        char note[2048] = {0};
        if (!klm_json_get_string(call->args_json, "topic", topic, sizeof(topic))) {
            snprintf(topic, sizeof(topic), "general");
        }
        if (!klm_json_get_string(call->args_json, "note", note, sizeof(note)) &&
            !klm_json_get_string(call->args_json, "content", note, sizeof(note))) {
            snprintf(result_out, result_cap, "{\"ok\": false, \"error\": \"missing note argument\"}");
            return -1;
        }
        return klm_memory_save(reg->mem_db, topic, note, result_out, result_cap);
    }

    if (strcmp(call->name, "memory_search") == 0) {
        char query[512] = {0};
        if (!klm_json_get_string(call->args_json, "query", query, sizeof(query)) &&
            !klm_json_get_string(call->args_json, "q", query, sizeof(query))) {
            snprintf(result_out, result_cap, "{\"results\": [], \"error\": \"missing query argument\"}");
            return -1;
        }
        return klm_memory_search(reg->mem_db, query, result_out, result_cap);
    }

    if (strcmp(call->name, "lookup_docs") == 0) {
        char library[256] = {0};
        char topic[512]   = {0};
        if (!klm_json_get_string(call->args_json, "library", library, sizeof(library)) &&
            !klm_json_get_string(call->args_json, "lib", library, sizeof(library))) {
            snprintf(result_out, result_cap, "{\"docs\": \"\", \"error\": \"missing library argument\"}");
            return -1;
        }
        if (!klm_json_get_string(call->args_json, "topic", topic, sizeof(topic)) &&
            !klm_json_get_string(call->args_json, "query", topic, sizeof(topic))) {
            snprintf(topic, sizeof(topic), "overview");
        }
        return klm_mcp_context7_lookup(&reg->search_cfg, library, topic, result_out, result_cap);
    }

    if (strcmp(call->name, "launch_astra") == 0) {
        char task[1024] = {0};
        char repo[512]  = {0};
        if (!klm_json_get_string(call->args_json, "task", task, sizeof(task))) {
            snprintf(result_out, result_cap, "{\"error\": \"missing task argument\"}");
            return -1;
        }
        klm_json_get_string(call->args_json, "repo_path", repo, sizeof(repo));
        if (!reg->astra_bin || !reg->astra_bin[0]) {
            snprintf(result_out, result_cap, "{\"error\": \"Astra bridge not configured (pass --astra-bin <path>)\"}");
            return 0;
        }
        char cmd[2048];
        if (repo[0]) {
            snprintf(cmd, sizeof(cmd), "\"%s\" --json-task \"%s\" --repo \"%s\"", reg->astra_bin, task, repo);
        } else {
            snprintf(cmd, sizeof(cmd), "\"%s\" --json-task \"%s\"", reg->astra_bin, task);
        }
        if (!confirm_command(cmd, reg->auto_approve)) {
            snprintf(result_out, result_cap, "{\"error\": \"launch_astra denied by user\", \"exit_code\": 1}");
            return 0;
        }
        char raw_out[8192];
        char compact_out[1400];
        int rc = 0;
        run_shell_capture(cmd, raw_out, sizeof(raw_out), &rc);
        compact_head_tail(raw_out, compact_out, 1200);
        size_t pos = (size_t)snprintf(result_out, result_cap, "{\"summary\": \"");
        pos = json_escape_append(result_out, result_cap - 32, pos, compact_out);
        snprintf(result_out + pos, result_cap - pos, "\", \"exit_code\": %d}", rc);
        return 0;
    }

    if (strcmp(call->name, "run_command") == 0) {
        char cmd[1024] = {0};
        if (!klm_json_get_string(call->args_json, "cmd", cmd, sizeof(cmd)) &&
            !klm_json_get_string(call->args_json, "command", cmd, sizeof(cmd))) {
            snprintf(result_out, result_cap, "{\"error\": \"missing cmd argument\"}");
            return -1;
        }
        if (reg->safe_shell && klm_is_destructive_shell_cmd(cmd)) {
            snprintf(result_out, result_cap,
                     "{\"error\": \"Blocked by --safe-shell: destructive command pattern detected (pass --allow-destructive to override)\", \"exit_code\": 126}");
            return 0;
        }
        if (!confirm_command(cmd, reg->auto_approve)) {
            snprintf(result_out, result_cap, "{\"error\": \"command denied by user\", \"exit_code\": 1}");
            return 0;
        }
        char raw_out[8192];
        char compact_out[1400];
        int rc = 0;
        run_shell_capture(cmd, raw_out, sizeof(raw_out), &rc);
        compact_head_tail(raw_out, compact_out, 1200);
        size_t pos = (size_t)snprintf(result_out, result_cap, "{\"stdout\": \"");
        pos = json_escape_append(result_out, result_cap - 32, pos, compact_out);
        snprintf(result_out + pos, result_cap - pos, "\", \"exit_code\": %d}", rc);
        return 0;
    }

    if (strcmp(call->name, "read_file") == 0) {
        char path[512] = {0};
        if (!klm_json_get_string(call->args_json, "path", path, sizeof(path))) {
            snprintf(result_out, result_cap, "{\"error\": \"missing path argument\"}");
            return -1;
        }
        FILE *f = fopen(path, "rb");
        if (!f) {
            snprintf(result_out, result_cap, "{\"error\": \"cannot open file\"}");
            return 0;
        }
        char raw_out[4096];
        size_t n = fread(raw_out, 1, sizeof(raw_out) - 1, f);
        raw_out[n] = '\0';
        fclose(f);
        size_t pos = (size_t)snprintf(result_out, result_cap, "{\"content\": \"");
        pos = json_escape_append(result_out, result_cap - 16, pos, raw_out);
        snprintf(result_out + pos, result_cap - pos, "\"}");
        return 0;
    }

    if (strcmp(call->name, "http_get") == 0) {
        char url[512] = {0};
        if (!klm_json_get_string(call->args_json, "url", url, sizeof(url))) {
            snprintf(result_out, result_cap, "{\"error\": \"missing url argument\"}");
            return -1;
        }
        if (!confirm_command(url, reg->auto_approve)) {
            snprintf(result_out, result_cap, "{\"error\": \"http_get denied by user\"}");
            return 0;
        }
        char cmd[700];
        snprintf(cmd, sizeof(cmd), "curl -fsSL --max-time 10 \"%s\"", url);
        char raw_out[4096];
        int rc = 0;
        run_shell_capture(cmd, raw_out, sizeof(raw_out), &rc);
        size_t pos = (size_t)snprintf(result_out, result_cap, "{\"body\": \"");
        pos = json_escape_append(result_out, result_cap - 32, pos, raw_out);
        snprintf(result_out + pos, result_cap - pos, "\", \"exit_code\": %d}", rc);
        return 0;
    }

    for (int i = 0; i < reg->count; i++) {
        if (strcmp(reg->tools[i].name, call->name) == 0) {
            if (reg->tools[i].shell_cmd) {
                char cmd[1536];
                snprintf(cmd, sizeof(cmd), "%s", reg->tools[i].shell_cmd);
                if (!confirm_command(cmd, reg->auto_approve)) {
                    snprintf(result_out, result_cap, "{\"error\": \"tool denied by user\"}");
                    return 0;
                }
                char raw_out[4096];
                int rc = 0;
                run_shell_capture(cmd, raw_out, sizeof(raw_out), &rc);
                size_t pos = (size_t)snprintf(result_out, result_cap, "{\"result\": \"");
                pos = json_escape_append(result_out, result_cap - 32, pos, raw_out);
                snprintf(result_out + pos, result_cap - pos, "\", \"exit_code\": %d}", rc);
                return 0;
            }
            snprintf(result_out, result_cap, "{\"tool\": \"%s\", \"status\": \"no local handler configured\"}", call->name);
            return 0;
        }
    }

    snprintf(result_out, result_cap, "{\"error\": \"unknown tool '%s'\"}", call->name);
    return 0;
}
