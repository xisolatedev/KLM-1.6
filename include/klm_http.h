/*
 * klm_http.h - Native pure-C HTTP transport & web_search tool backend.
 * Uses WinHTTP (-lwinhttp) on Windows and libcurl (-lcurl) on Linux/macOS.
 * Enforces hard 5s timeout, 256 KB max response buffer (freed immediately),
 * HTML tag/script stripping, and compact <= 1,200 char JSON output.
 */
#ifndef KLM_HTTP_H
#define KLM_HTTP_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool        offline;          /* --offline: disable all network calls */
    const char *search_url;       /* --search-url or KLM_SEARCH_URL (SearXNG JSON) */
    const char *mock_response;    /* --mock-search or KLM_MOCK_SEARCH (deterministic test hook) */
    bool        use_exa_mcp;      /* --mcp-exa: route web_search through Exa Streamable HTTP MCP */
    const char *exa_url;          /* KLM_EXA_URL (default https://mcp.exa.ai/mcp) */
    bool        use_context7_mcp; /* --mcp-context7: enable lookup_docs via Context7 MCP */
    const char *context7_url;     /* default https://mcp.context7.com/mcp */
    const char *context7_api_key; /* CONTEXT7_API_KEY (optional) */
    const char *mock_docs;        /* --mock-docs or KLM_MOCK_DOCS (deterministic test hook) */
    const char *mock_weather;     /* --mock-weather or KLM_MOCK_WEATHER (deterministic test hook) */
} klm_search_cfg_t;

/* Low-level HTTP POST JSON helper (WinHTTP / libcurl, 5s timeout, 256 KB max response).
 * Returns 0 on HTTP 2xx/3xx, -1 on error (with err_buf populated). */
int klm_http_post_json(const char *url, const char *auth_bearer, const char *body_json,
                       char *resp_out, size_t resp_cap, char *err_buf, size_t err_cap);

/* Execute web_search(query, max_results) and write compact JSON (<= 1,200 chars):
 * {"results": [{"title": "...", "snippet": "...", "url": "..."}], "error": null}
 * Returns 0 on completion (even on graceful offline/network error encoded in JSON). */
int klm_web_search(const klm_search_cfg_t *cfg, const char *query, int max_results,
                   char *json_out, size_t json_cap);

/* Execute get_weather(city) via Open-Meteo Geocoding + Forecast APIs (zero API key, ECMWF/NOAA/DWD).
 * Returns compact JSON with live temp_c, temp_f, feels_like_c, humidity_pct, wind_kmh, condition, high/low. */
int klm_get_weather(const klm_search_cfg_t *cfg, const char *city,
                    char *json_out, size_t json_cap);

#ifdef __cplusplus
}
#endif

#endif /* KLM_HTTP_H */
