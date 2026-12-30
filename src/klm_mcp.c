/*
 * klm_mcp.c - Streamable HTTP MCP (JSON-RPC 2.0) client for Exa & Context7.
 */
#include "klm_mcp.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KLM_MCP_MAX_RESP  (256u * 1024u)
#define KLM_MCP_MAX_JSON  1200u

static size_t mcp_json_esc(char *dst, size_t cap, size_t pos, const char *src, size_t max_chars) {
    size_t n = 0;
    if (!src) return pos;
    for (const unsigned char *p = (const unsigned char *)src; *p && n < max_chars && pos + 8 < cap; p++) {
        unsigned char c = *p;
        if      (c == '"')  { dst[pos++] = '\\'; dst[pos++] = '"'; }
        else if (c == '\\') { dst[pos++] = '\\'; dst[pos++] = '\\'; }
        else if (c == '\n' || c == '\r' || c == '\t') { dst[pos++] = ' '; }
        else if (c >= 0x20) { dst[pos++] = (char)c; }
        n++;
    }
    if (pos < cap) dst[pos] = '\0';
    return pos;
}

/* Extract first JSON string value for key `"text"` from an MCP JSON-RPC / SSE payload */
static int extract_mcp_text_field(const char *raw, char *out, size_t cap) {
    const char *p = strstr(raw, "\"text\"");
    if (!p) return 0;
    p += 6;
    while (*p && (*p == ' ' || *p == '\t' || *p == ':')) p++;
    if (*p != '"') return 0;
    p++;
    size_t w = 0;
    while (*p && *p != '"' && w + 2 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if      (*p == 'n') out[w++] = '\n';
            else if (*p == 't') out[w++] = ' ';
            else if (*p == 'r') { /* skip */ }
            else out[w++] = *p;
            p++;
        } else {
            out[w++] = *p++;
        }
    }
    out[w] = '\0';
    return w > 0 ? 1 : 0;
}

int klm_mcp_exa_search(const klm_search_cfg_t *cfg, const char *query, int max_results,
                       char *json_out, size_t json_cap) {
    if (!cfg || !cfg->use_exa_mcp) return -1;
    if (cfg->mock_response && cfg->mock_response[0]) {
        size_t n = strlen(cfg->mock_response);
        if (n >= json_cap) n = json_cap - 1;
        memcpy(json_out, cfg->mock_response, n);
        json_out[n] = '\0';
        return 0;
    }
    if (cfg->offline) {
        snprintf(json_out, json_cap, "{\"results\": [], \"error\": \"web_search disabled (--offline)\"}");
        return 0;
    }
    if (max_results < 1) max_results = 3;
    if (max_results > 3) max_results = 3;

    const char *url = (cfg->exa_url && cfg->exa_url[0]) ? cfg->exa_url : "https://mcp.exa.ai/mcp";
    char q_esc[512];
    q_esc[0] = '\0';
    mcp_json_esc(q_esc, sizeof(q_esc), 0, query ? query : "", 300);

    char body[1024];
    snprintf(body, sizeof(body),
             "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\","
             "\"params\":{\"name\":\"web_search_exa\",\"arguments\":{\"query\":\"%s\",\"numResults\":%d}}}",
             q_esc, max_results);

    char *resp = (char *)malloc(KLM_MCP_MAX_RESP);
    if (!resp) return -1;
    char err[256] = {0};
    int rc = klm_http_post_json(url, NULL, body, resp, KLM_MCP_MAX_RESP, err, sizeof(err));
    if (rc != 0) {
        free(resp);
        return -1; /* allow fallback to SearXNG / Wikipedia+DDG */
    }

    char text_buf[1400];
    text_buf[0] = '\0';
    int got = extract_mcp_text_field(resp, text_buf, sizeof(text_buf));
    free(resp);
    if (!got) return -1;

    size_t lim = json_cap < KLM_MCP_MAX_JSON ? json_cap : KLM_MCP_MAX_JSON;
    size_t pos = (size_t)snprintf(json_out, lim, "{\"results\": [{\"title\": \"Exa Search\", \"snippet\": \"");
    pos = mcp_json_esc(json_out, lim - 64, pos, text_buf, 900);
    snprintf(json_out + pos, lim - pos, "\", \"url\": \"https://exa.ai\"}], \"error\": null}");
    return 0;
}

int klm_mcp_context7_lookup(const klm_search_cfg_t *cfg, const char *library, const char *topic,
                            char *json_out, size_t json_cap) {
    if (cfg && cfg->mock_docs && cfg->mock_docs[0]) {
        size_t n = strlen(cfg->mock_docs);
        if (n >= json_cap) n = json_cap - 1;
        memcpy(json_out, cfg->mock_docs, n);
        json_out[n] = '\0';
        return 0;
    }
    if (!cfg || !cfg->use_context7_mcp) {
        snprintf(json_out, json_cap, "{\"docs\": \"\", \"error\": \"Context7 MCP not enabled (pass --mcp-context7)\"}");
        return -1;
    }
    if (cfg->offline) {
        snprintf(json_out, json_cap, "{\"docs\": \"\", \"error\": \"lookup_docs disabled (--offline)\"}");
        return 0;
    }

    const char *url = (cfg->context7_url && cfg->context7_url[0]) ? cfg->context7_url : "https://mcp.context7.com/mcp";
    const char *api_key = cfg->context7_api_key;
    char lib_esc[256], top_esc[256];
    lib_esc[0] = top_esc[0] = '\0';
    mcp_json_esc(lib_esc, sizeof(lib_esc), 0, library ? library : "", 128);
    mcp_json_esc(top_esc, sizeof(top_esc), 0, topic ? topic : "", 160);

    char *resp = (char *)malloc(KLM_MCP_MAX_RESP);
    if (!resp) {
        snprintf(json_out, json_cap, "{\"docs\": \"\", \"error\": \"out of memory\"}");
        return -1;
    }
    char body[1024];
    char err[256] = {0};

    /* Step 1: resolve library ID */
    snprintf(body, sizeof(body),
             "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\","
             "\"params\":{\"name\":\"resolve-library-id\",\"arguments\":{\"libraryName\":\"%s\"}}}",
             lib_esc);
    if (klm_http_post_json(url, api_key, body, resp, KLM_MCP_MAX_RESP, err, sizeof(err)) != 0) {
        free(resp);
        snprintf(json_out, json_cap, "{\"docs\": \"\", \"error\": \"Context7 HTTP failed: %s\"}", err);
        return -1;
    }
    char resolved[256];
    resolved[0] = '\0';
    const char *slash = strstr(resp, "\"/");
    if (slash) {
        slash++;
        size_t w = 0;
        while (*slash && *slash != '"' && *slash != ' ' && *slash != '\n' && w + 1 < sizeof(resolved)) {
            resolved[w++] = *slash++;
        }
        resolved[w] = '\0';
    }
    if (!resolved[0]) snprintf(resolved, sizeof(resolved), "/%s", lib_esc);

    /* Step 2: fetch focused docs */
    snprintf(body, sizeof(body),
             "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\","
             "\"params\":{\"name\":\"get-library-docs\",\"arguments\":{\"context7CompatibleLibraryID\":\"%s\",\"topic\":\"%s\",\"tokens\":400}}}",
             resolved, top_esc);
    if (klm_http_post_json(url, api_key, body, resp, KLM_MCP_MAX_RESP, err, sizeof(err)) != 0) {
        free(resp);
        snprintf(json_out, json_cap, "{\"docs\": \"\", \"error\": \"Context7 docs HTTP failed: %s\"}", err);
        return -1;
    }

    char docs_buf[1400];
    docs_buf[0] = '\0';
    int got = extract_mcp_text_field(resp, docs_buf, sizeof(docs_buf));
    free(resp);
    if (!got) {
        snprintf(json_out, json_cap, "{\"docs\": \"\", \"error\": \"no documentation found\"}");
        return 0;
    }

    size_t lim = json_cap < KLM_MCP_MAX_JSON ? json_cap : KLM_MCP_MAX_JSON;
    size_t pos = (size_t)snprintf(json_out, lim, "{\"library\": \"");
    pos = mcp_json_esc(json_out, lim - 96, pos, resolved, 64);
    pos += (size_t)snprintf(json_out + pos, lim - pos, "\", \"docs\": \"");
    pos = mcp_json_esc(json_out, lim - 32, pos, docs_buf, 920);
    snprintf(json_out + pos, lim - pos, "\", \"error\": null}");
    return 0;
}
