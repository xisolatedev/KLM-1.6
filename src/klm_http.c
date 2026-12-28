/*
 * klm_http.c - Native WinHTTP (Windows) / libcurl (POSIX) web_search implementation.
 * Hard limits: 5s timeout, 256 KB max download buffer (freed immediately after parse),
 * strict HTML/script stripping, max_results <= 3, compact JSON <= 1,200 chars total.
 */
#include "klm_http.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winhttp.h>
#else
#include <curl/curl.h>
#endif

#define KLM_HTTP_MAX_BYTES   (256u * 1024u)
#define KLM_HTTP_TIMEOUT_MS  5000
#define KLM_SEARCH_MAX_JSON  1200u

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} http_buf_t;

static void http_buf_free(http_buf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static size_t url_encode(const char *src, char *dst, size_t cap) {
    static const char hex[] = "0123456789ABCDEF";
    size_t pos = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && pos + 4 < cap; p++) {
        unsigned char c = *p;
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            dst[pos++] = (char)c;
        } else if (c == ' ') {
            dst[pos++] = '+';
        } else {
            dst[pos++] = '%';
            dst[pos++] = hex[c >> 4];
            dst[pos++] = hex[c & 0xF];
        }
    }
    dst[pos] = '\0';
    return pos;
}

static size_t json_esc_append(char *dst, size_t cap, size_t pos, const char *src, size_t max_chars) {
    size_t emitted = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && emitted < max_chars && pos + 8 < cap; p++) {
        unsigned char c = *p;
        if      (c == '"')  { dst[pos++] = '\\'; dst[pos++] = '"'; }
        else if (c == '\\') { dst[pos++] = '\\'; dst[pos++] = '\\'; }
        else if (c == '\n' || c == '\r' || c == '\t') { dst[pos++] = ' '; }
        else if (c >= 0x20) { dst[pos++] = (char)c; }
        emitted++;
    }
    if (pos < cap) dst[pos] = '\0';
    return pos;
}

/* Strip HTML tags, <script>/<style> blocks, decode basic entities, collapse whitespace */
static void strip_html_clean(const char *in, char *out, size_t cap) {
    size_t w = 0;
    bool in_tag = false;
    bool last_space = true;
    for (const char *p = in; *p && w + 2 < cap; ) {
        if (!in_tag && strncmp(p, "<script", 7) == 0) {
            const char *e = strstr(p + 7, "</script>");
            p = e ? (e + 9) : (p + strlen(p));
            continue;
        }
        if (!in_tag && strncmp(p, "<style", 6) == 0) {
            const char *e = strstr(p + 6, "</style>");
            p = e ? (e + 8) : (p + strlen(p));
            continue;
        }
        if (*p == '<') { in_tag = true; p++; continue; }
        if (*p == '>') { in_tag = false; p++; if (!last_space && w + 1 < cap) { out[w++] = ' '; last_space = true; } continue; }
        if (in_tag) { p++; continue; }

        char ch = *p++;
        if (ch == '&') {
            if      (strncmp(p, "amp;",  4) == 0) { ch = '&';  p += 4; }
            else if (strncmp(p, "lt;",   3) == 0) { ch = '<';  p += 3; }
            else if (strncmp(p, "gt;",   3) == 0) { ch = '>';  p += 3; }
            else if (strncmp(p, "quot;", 5) == 0) { ch = '"';  p += 5; }
            else if (strncmp(p, "#39;",  4) == 0) { ch = '\''; p += 4; }
            else if (strncmp(p, "apos;", 5) == 0) { ch = '\''; p += 5; }
            else if (strncmp(p, "nbsp;", 5) == 0) { ch = ' ';  p += 5; }
        }
        if (isspace((unsigned char)ch)) {
            if (!last_space) { out[w++] = ' '; last_space = true; }
        } else if ((unsigned char)ch >= 0x20) {
            out[w++] = ch;
            last_space = false;
        }
    }
    while (w > 0 && out[w - 1] == ' ') w--;
    out[w] = '\0';
}

/* ------------------------------------------------------------------ Native HTTP GET */
#ifdef _WIN32
static int http_get_raw(const char *url, http_buf_t *out, char *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    wchar_t wurl[2048];
    int wlen = MultiByteToWideChar(CP_UTF8, 0, url, -1, wurl, (int)(sizeof(wurl) / sizeof(wurl[0])));
    if (wlen <= 0) {
        snprintf(err_buf, err_cap, "invalid URL encoding");
        return -1;
    }

    URL_COMPONENTS uc;
    memset(&uc, 0, sizeof(uc));
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256] = {0};
    wchar_t path[1536] = {0};
    uc.lpszHostName     = host;
    uc.dwHostNameLength = (DWORD)(sizeof(host) / sizeof(host[0]));
    uc.lpszUrlPath      = path;
    uc.dwUrlPathLength  = (DWORD)(sizeof(path) / sizeof(path[0]));
    if (!WinHttpCrackUrl(wurl, 0, 0, &uc)) {
        snprintf(err_buf, err_cap, "failed to parse search URL");
        return -1;
    }

    HINTERNET hSession = WinHttpOpen(L"KLM-v5-Engine/1.0 (https://huggingface.co)",
                                     WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) {
        snprintf(err_buf, err_cap, "WinHttpOpen failed");
        return -1;
    }
    WinHttpSetTimeouts(hSession, KLM_HTTP_TIMEOUT_MS, KLM_HTTP_TIMEOUT_MS,
                       KLM_HTTP_TIMEOUT_MS, KLM_HTTP_TIMEOUT_MS);

    HINTERNET hConnect = WinHttpConnect(hSession, host, uc.nPort, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        snprintf(err_buf, err_cap, "connection failed (offline or host unreachable)");
        return -1;
    }

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", path[0] ? path : L"/",
                                            NULL, WINHTTP_NO_REFERER,
                                            WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        snprintf(err_buf, err_cap, "WinHttpOpenRequest failed");
        return -1;
    }

    BOOL ok = WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                 WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
              WinHttpReceiveResponse(hRequest, NULL);
    if (!ok) {
        DWORD ec = GetLastError();
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        snprintf(err_buf, err_cap, "HTTP request failed (WinHTTP error %lu)", (unsigned long)ec);
        return -1;
    }

    DWORD status = 0, ssz = sizeof(status);
    WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &ssz, WINHTTP_NO_HEADER_INDEX);
    if (status < 200 || status >= 400) {
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        snprintf(err_buf, err_cap, "HTTP status %lu", (unsigned long)status);
        return -1;
    }

    out->cap  = KLM_HTTP_MAX_BYTES;
    out->data = (char *)malloc(out->cap + 1);
    if (!out->data) {
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        snprintf(err_buf, err_cap, "out of memory");
        return -1;
    }

    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hRequest, &avail) || avail == 0) break;
        if (out->len >= out->cap) break;
        DWORD to_read = avail;
        if (out->len + to_read > out->cap) to_read = (DWORD)(out->cap - out->len);
        DWORD got = 0;
        if (!WinHttpReadData(hRequest, out->data + out->len, to_read, &got) || got == 0) break;
        out->len += (size_t)got;
    }
    out->data[out->len] = '\0';

    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return 0;
}
#else
static size_t curl_write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    http_buf_t *b = (http_buf_t *)userdata;
    size_t n = size * nmemb;
    if (b->len >= b->cap) return 0; /* stop at 256 KB hard cap */
    size_t take = (b->len + n > b->cap) ? (b->cap - b->len) : n;
    memcpy(b->data + b->len, ptr, take);
    b->len += take;
    b->data[b->len] = '\0';
    return take;
}

static int http_get_raw(const char *url, http_buf_t *out, char *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    CURL *c = curl_easy_init();
    if (!c) { snprintf(err_buf, err_cap, "curl_easy_init failed"); return -1; }
    out->cap  = KLM_HTTP_MAX_BYTES;
    out->data = (char *)malloc(out->cap + 1);
    if (!out->data) { curl_easy_cleanup(c); snprintf(err_buf, err_cap, "out of memory"); return -1; }
    out->data[0] = '\0';

    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "KLM-v5-Engine/1.0");
    curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, (long)KLM_HTTP_TIMEOUT_MS);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, out);
    CURLcode res = curl_easy_perform(c);
    long status = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &status);
    curl_easy_cleanup(c);

    if (res != CURLE_OK && res != CURLE_WRITE_ERROR) {
        http_buf_free(out);
        snprintf(err_buf, err_cap, "HTTP error: %s", curl_easy_strerror(res));
        return -1;
    }
    if (status < 200 || status >= 400) {
        http_buf_free(out);
        snprintf(err_buf, err_cap, "HTTP status %ld", status);
        return -1;
    }
    return 0;
}
#endif

/* ------------------------------------------------------------------ Lightweight JSON / HTML Parsers */
typedef struct {
    char title[128];
    char snippet[280];
    char url[200];
} search_item_t;

/* Extract next JSON string value for key starting from *cursor; advances *cursor past value */
static int next_json_str(const char **cursor, const char *limit, const char *key, char *out, size_t cap) {
    size_t klen = strlen(key);
    const char *p = *cursor;
    while (p < limit) {
        if (*p != '"') { p++; continue; }
        const char *ks = p + 1;
        const char *ke = ks;
        while (ke < limit && *ke != '"') {
            if (*ke == '\\' && ke + 1 < limit) ke += 2;
            else ke++;
        }
        if (ke >= limit) break;
        p = ke + 1;
        while (p < limit && isspace((unsigned char)*p)) p++;
        if (p >= limit || *p != ':') continue;
        p++;
        while (p < limit && isspace((unsigned char)*p)) p++;
        if ((size_t)(ke - ks) == klen && memcmp(ks, key, klen) == 0 && p < limit && *p == '"') {
            p++;
            size_t w = 0;
            while (p < limit && *p != '"') {
                char ch = *p++;
                if (ch == '\\' && p < limit) {
                    char esc = *p++;
                    if      (esc == 'n' || esc == 'r' || esc == 't') ch = ' ';
                    else if (esc == 'u' && p + 3 < limit) {
                        /* Basic ASCII \u00XX decode */
                        char hx[5] = {p[0], p[1], p[2], p[3], '\0'};
                        unsigned int cp = (unsigned int)strtoul(hx, NULL, 16);
                        p += 4;
                        ch = (cp >= 0x20 && cp < 0x7F) ? (char)cp : ' ';
                    } else ch = esc;
                }
                if (w + 1 < cap) out[w++] = ch;
            }
            out[w] = '\0';
            if (p < limit && *p == '"') p++;
            *cursor = p;
            return 1;
        }
    }
    return 0;
}

static const char *find_obj_end(const char *s, const char *limit) {
    int depth = 0;
    bool in_str = false;
    for (const char *p = s; p < limit; p++) {
        if (in_str) {
            if (*p == '\\' && p + 1 < limit) { p++; continue; }
            if (*p == '"') in_str = false;
            continue;
        }
        if (*p == '"') in_str = true;
        else if (*p == '{') depth++;
        else if (*p == '}') { if (--depth == 0) return p; }
    }
    return NULL;
}

static int parse_searxng_json(const char *body, search_item_t *items, int max_n) {
    const char *arr = strstr(body, "\"results\"");
    if (!arr) return 0;
    arr = strchr(arr, '[');
    if (!arr) return 0;
    const char *lim = body + strlen(body);
    const char *p = arr + 1;
    int n = 0;
    while (p < lim && n < max_n) {
        while (p < lim && *p != '{' && *p != ']') p++;
        if (p >= lim || *p != '{') break;
        const char *end = find_obj_end(p, lim);
        if (!end) break;
        memset(&items[n], 0, sizeof(items[n]));
        const char *c1 = p, *c2 = p, *c3 = p;
        char raw_snip[512] = {0};
        next_json_str(&c1, end, "title", items[n].title, sizeof(items[n].title));
        if (!next_json_str(&c2, end, "content", raw_snip, sizeof(raw_snip))) {
            c2 = p;
            next_json_str(&c2, end, "snippet", raw_snip, sizeof(raw_snip));
        }
        next_json_str(&c3, end, "url", items[n].url, sizeof(items[n].url));
        strip_html_clean(raw_snip, items[n].snippet, sizeof(items[n].snippet));
        if (items[n].title[0] || items[n].snippet[0]) n++;
        p = end + 1;
    }
    return n;
}

static int parse_wikipedia_json(const char *body, search_item_t *items, int max_n) {
    const char *arr = strstr(body, "\"search\"");
    if (!arr) return 0;
    arr = strchr(arr, '[');
    if (!arr) return 0;
    const char *lim = body + strlen(body);
    const char *p = arr + 1;
    int n = 0;
    while (p < lim && n < max_n) {
        while (p < lim && *p != '{' && *p != ']') p++;
        if (p >= lim || *p != '{') break;
        const char *end = find_obj_end(p, lim);
        if (!end) break;
        memset(&items[n], 0, sizeof(items[n]));
        const char *c1 = p, *c2 = p;
        char raw_snip[512] = {0};
        next_json_str(&c1, end, "title", items[n].title, sizeof(items[n].title));
        next_json_str(&c2, end, "snippet", raw_snip, sizeof(raw_snip));
        strip_html_clean(raw_snip, items[n].snippet, sizeof(items[n].snippet));
        if (items[n].title[0]) {
            char slug[160] = {0};
            size_t si = 0;
            for (size_t k = 0; items[n].title[k] && si + 1 < sizeof(slug); k++) {
                slug[si++] = (items[n].title[k] == ' ') ? '_' : items[n].title[k];
            }
            snprintf(items[n].url, sizeof(items[n].url), "https://en.wikipedia.org/wiki/%s", slug);
            n++;
        }
        p = end + 1;
    }
    return n;
}

static int parse_ddg_lite_html(const char *html, search_item_t *items, int max_n) {
    const char *p = html;
    int n = 0;
    while (n < max_n) {
        const char *lnk = strstr(p, "result-link");
        if (!lnk) break;
        const char *gt = strchr(lnk, '>');
        if (!gt) break;
        const char *aend = strstr(gt + 1, "</a>");
        if (!aend) break;

        memset(&items[n], 0, sizeof(items[n]));
        size_t tlen = (size_t)(aend - (gt + 1));
        char raw_t[256];
        if (tlen >= sizeof(raw_t)) tlen = sizeof(raw_t) - 1;
        memcpy(raw_t, gt + 1, tlen);
        raw_t[tlen] = '\0';
        strip_html_clean(raw_t, items[n].title, sizeof(items[n].title));

        /* Look backwards briefly for href="..." */
        const char *hback = (lnk > html + 200) ? (lnk - 200) : html;
        const char *href = strstr(hback, "href=\"");
        if (href && href < lnk) {
            href += 6;
            const char *hend = strchr(href, '"');
            if (hend) {
                size_t ulen = (size_t)(hend - href);
                if (ulen >= sizeof(items[n].url)) ulen = sizeof(items[n].url) - 1;
                memcpy(items[n].url, href, ulen);
                items[n].url[ulen] = '\0';
            }
        }

        const char *snip = strstr(aend, "result-snippet");
        if (snip) {
            const char *sgt = strchr(snip, '>');
            const char *send = sgt ? strstr(sgt + 1, "</td>") : NULL;
            if (sgt && send) {
                size_t slen = (size_t)(send - (sgt + 1));
                char raw_s[512];
                if (slen >= sizeof(raw_s)) slen = sizeof(raw_s) - 1;
                memcpy(raw_s, sgt + 1, slen);
                raw_s[slen] = '\0';
                strip_html_clean(raw_s, items[n].snippet, sizeof(items[n].snippet));
            }
        }
        if (items[n].title[0]) n++;
        p = aend + 4;
    }
    return n;
}

static void format_results_json(const search_item_t *items, int n, const char *err,
                                char *out, size_t out_cap) {
    size_t cap = (out_cap < KLM_SEARCH_MAX_JSON) ? out_cap : KLM_SEARCH_MAX_JSON;
    size_t pos = (size_t)snprintf(out, cap, "{\"results\": [");
    for (int i = 0; i < n && pos + 64 < cap; i++) {
        if (i > 0) pos += (size_t)snprintf(out + pos, cap - pos, ", ");
        pos += (size_t)snprintf(out + pos, cap - pos, "{\"title\": \"");
        pos = json_esc_append(out, cap - 48, pos, items[i].title, 80);
        pos += (size_t)snprintf(out + pos, cap - pos, "\", \"snippet\": \"");
        pos = json_esc_append(out, cap - 48, pos, items[i].snippet, 220);
        pos += (size_t)snprintf(out + pos, cap - pos, "\", \"url\": \"");
        pos = json_esc_append(out, cap - 36, pos, items[i].url, 120);
        pos += (size_t)snprintf(out + pos, cap - pos, "\"}");
    }
    if (err && err[0]) {
        pos += (size_t)snprintf(out + pos, cap - pos, "], \"error\": \"");
        pos = json_esc_append(out, cap - 4, pos, err, 120);
        snprintf(out + pos, cap - pos, "\"}");
    } else {
        snprintf(out + pos, cap - pos, "], \"error\": null}");
    }
}

int klm_web_search(const klm_search_cfg_t *cfg, const char *query, int max_results,
                   char *json_out, size_t json_cap) {
    if (!query || !query[0] || !json_out || json_cap < 128) return -1;
    if (max_results <= 0) max_results = 3;
    if (max_results > 3)  max_results = 3;

    /* Offline / deterministic mock-response hook */
    if (cfg && cfg->mock_response && cfg->mock_response[0]) {
        const char *m = cfg->mock_response;
        if (m[0] == '{') {
            snprintf(json_out, (json_cap < KLM_SEARCH_MAX_JSON) ? json_cap : KLM_SEARCH_MAX_JSON, "%s", m);
            return 0;
        }
        FILE *f = fopen(m, "rb");
        if (f) {
            size_t cap = (json_cap < KLM_SEARCH_MAX_JSON) ? json_cap : KLM_SEARCH_MAX_JSON;
            size_t nr = fread(json_out, 1, cap - 1, f);
            json_out[nr] = '\0';
            fclose(f);
            return 0;
        }
    }
    if (cfg && cfg->offline) {
        format_results_json(NULL, 0, "offline mode enabled; web_search disabled", json_out, json_cap);
        return 0;
    }

    char q_enc[512];
    url_encode(query, q_enc, sizeof(q_enc));

    search_item_t items[3];
    http_buf_t buf;
    char err_buf[256] = {0};

    /* Backend 1: Custom SearXNG / JSON endpoint (--search-url or KLM_SEARCH_URL) */
    const char *endpoint = (cfg && cfg->search_url && cfg->search_url[0]) ? cfg->search_url : getenv("KLM_SEARCH_URL");
    if (endpoint && endpoint[0]) {
        char url[1536];
        const char *sep = strchr(endpoint, '?') ? "&" : "?";
        snprintf(url, sizeof(url), "%s%sq=%s&format=json", endpoint, sep, q_enc);
        if (http_get_raw(url, &buf, err_buf, sizeof(err_buf)) == 0) {
            int n = parse_searxng_json(buf.data, items, max_results);
            http_buf_free(&buf);
            format_results_json(items, n, n > 0 ? NULL : "no results returned from search endpoint", json_out, json_cap);
            return 0;
        }
        format_results_json(NULL, 0, err_buf, json_out, json_cap);
        return 0;
    }

    /* Backend 2a: Zero-key Wikipedia Search JSON API */
    char wiki_url[1024];
    snprintf(wiki_url, sizeof(wiki_url),
             "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=%s&srlimit=%d&format=json&utf8=1",
             q_enc, max_results);
    if (http_get_raw(wiki_url, &buf, err_buf, sizeof(err_buf)) == 0) {
        int n = parse_wikipedia_json(buf.data, items, max_results);
        http_buf_free(&buf);
        if (n > 0) {
            format_results_json(items, n, NULL, json_out, json_cap);
            return 0;
        }
    }

    /* Backend 2b: DuckDuckGo Lite HTML fallback */
    char ddg_url[1024];
    snprintf(ddg_url, sizeof(ddg_url), "https://lite.duckduckgo.com/lite/?q=%s", q_enc);
    if (http_get_raw(ddg_url, &buf, err_buf, sizeof(err_buf)) == 0) {
        int n = parse_ddg_lite_html(buf.data, items, max_results);
        http_buf_free(&buf);
        format_results_json(items, n, n > 0 ? NULL : "no search results found", json_out, json_cap);
        return 0;
    }

    format_results_json(NULL, 0, err_buf[0] ? err_buf : "web search unreachable (offline)", json_out, json_cap);
    return 0;
}
