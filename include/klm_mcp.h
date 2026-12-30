/*
 * klm_mcp.h - Lightweight Streamable HTTP MCP (JSON-RPC 2.0) client for Exa & Context7.
 * Reuses klm_http_post_json() (WinHTTP / libcurl, 5s timeout, 256 KB cap freed immediately).
 * Outputs are strictly capped at <= 1,200 chars for ctx=4096 safety.
 */
#ifndef KLM_MCP_H
#define KLM_MCP_H

#include <stddef.h>
#include "klm_http.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Call Exa MCP web_search_exa over Streamable HTTP (or return mock / graceful error).
 * Returns 0 on valid results written to json_out, -1 if caller should fall back to SearXNG/Wiki. */
int klm_mcp_exa_search(const klm_search_cfg_t *cfg, const char *query, int max_results,
                       char *json_out, size_t json_cap);

/* Call Context7 MCP lookup_docs(library, topic) over Streamable HTTP (or mock / offline error). */
int klm_mcp_context7_lookup(const klm_search_cfg_t *cfg, const char *library, const char *topic,
                            char *json_out, size_t json_cap);

#ifdef __cplusplus
}
#endif

#endif /* KLM_MCP_H */
