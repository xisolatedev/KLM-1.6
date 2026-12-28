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
} klm_search_cfg_t;

/* Execute web_search(query, max_results) and write compact JSON (<= 1,200 chars):
 * {"results": [{"title": "...", "snippet": "...", "url": "..."}], "error": null}
 * Returns 0 on completion (even on graceful offline/network error encoded in JSON). */
int klm_web_search(const klm_search_cfg_t *cfg, const char *query, int max_results,
                   char *json_out, size_t json_cap);

#ifdef __cplusplus
}
#endif

#endif /* KLM_HTTP_H */
