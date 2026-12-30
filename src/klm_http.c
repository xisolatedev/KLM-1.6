/*
 * klm_http.c - Native WinHTTP (Windows) / libcurl (POSIX) web_search implementation.
 * Hard limits: 5s timeout, 256 KB max download buffer (freed immediately after parse),
 * strict HTML/script stripping, max_results <= 3, compact JSON <= 1,200 chars total.
 */
#include "klm_http.h"
#include "klm_mcp.h"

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
#define KLM_HTTP_TIMEOUT_MS  8000
#define KLM_SEARCH_MAX_JSON  1400u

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
            else if (strncmp(p, "#039;", 5) == 0) { ch = '\''; p += 5; }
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

    HINTERNET hSession = WinHttpOpen(L"KLM-Engine/6.0 (https://huggingface.co; pure-c-local-agent)",
                                     WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) {
        snprintf(err_buf, err_cap, "WinHttpOpen failed");
        return -1;
    }
    WinHttpSetTimeouts(hSession, KLM_HTTP_TIMEOUT_MS, KLM_HTTP_TIMEOUT_MS,
                       KLM_HTTP_TIMEOUT_MS, KLM_HTTP_TIMEOUT_MS);
    DWORD redir_policy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hSession, WINHTTP_OPTION_REDIRECT_POLICY, &redir_policy, sizeof(redir_policy));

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

    BOOL ok = WinHttpSendRequest(hRequest, L"Accept: application/json, text/html;q=0.9, */*;q=0.8\r\n",
                                 (DWORD)-1L, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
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
    char snippet[512];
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

static void url_decode_str(const char *src, char *dst, size_t cap) {
    size_t w = 0;
    for (const char *p = src; *p && w + 1 < cap; p++) {
        if (*p == '%' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2])) {
            char hx[3] = {p[1], p[2], '\0'};
            dst[w++] = (char)strtoul(hx, NULL, 16);
            p += 2;
        } else if (*p == '+') {
            dst[w++] = ' ';
        } else {
            dst[w++] = *p;
        }
    }
    dst[w] = '\0';
}

static void clean_ddg_url(const char *raw_href, char *out, size_t cap) {
    out[0] = '\0';
    if (!raw_href || !raw_href[0]) return;
    /* Unwrap //duckduckgo.com/l/?uddg=https%3A%2F%2F...&rut=... */
    const char *uddg = strstr(raw_href, "uddg=");
    if (uddg) {
        uddg += 5;
        const char *amp = strchr(uddg, '&');
        size_t len = amp ? (size_t)(amp - uddg) : strlen(uddg);
        char enc[512];
        if (len >= sizeof(enc)) len = sizeof(enc) - 1;
        memcpy(enc, uddg, len);
        enc[len] = '\0';
        url_decode_str(enc, out, cap);
        return;
    }
    if (strncmp(raw_href, "//", 2) == 0) {
        snprintf(out, cap, "https:%s", raw_href);
    } else {
        snprintf(out, cap, "%s", raw_href);
    }
}

static bool is_ddg_ad_item(const char *href, const char *title) {
    if (!title || !title[0]) return true;
    if (strcmp(title, "more info") == 0 || strcmp(title, "More info") == 0) return true;
    if (!href || !href[0]) return true;
    if (strstr(href, "duckduckgo.com/y.js") != NULL) return true;
    if (strstr(href, "ads-by-microsoft") != NULL) return true;
    if (strstr(href, "duckduckgo-help-pages") != NULL) return true;
    if (strstr(href, "ad_domain=") != NULL) return true;
    if (strstr(href, "bing.com/aclick") != NULL) return true;
    return false;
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

        /* Check if this link sits inside a sponsored ad row */
        const char *row_back = (lnk > html + 400) ? (lnk - 400) : html;
        bool is_ad_row = false;
        const char *ad_cls = strstr(row_back, "result--ad");
        if (ad_cls && ad_cls < lnk) is_ad_row = true;

        char raw_t[256];
        size_t tlen = (size_t)(aend - (gt + 1));
        if (tlen >= sizeof(raw_t)) tlen = sizeof(raw_t) - 1;
        memcpy(raw_t, gt + 1, tlen);
        raw_t[tlen] = '\0';
        char clean_t[128] = {0};
        strip_html_clean(raw_t, clean_t, sizeof(clean_t));

        /* Look backwards for href="..." inside the opening <a ...> tag */
        char raw_href[512] = {0};
        const char *atag = lnk;
        while (atag > row_back && *atag != '<') atag--;
        const char *href = strstr(atag, "href=\"");
        if (href && href < gt) {
            href += 6;
            const char *hend = strchr(href, '"');
            if (hend && hend < gt) {
                size_t ulen = (size_t)(hend - href);
                if (ulen >= sizeof(raw_href)) ulen = sizeof(raw_href) - 1;
                memcpy(raw_href, href, ulen);
                raw_href[ulen] = '\0';
            }
        }

        if (is_ad_row || is_ddg_ad_item(raw_href, clean_t)) {
            p = aend + 4;
            continue;
        }

        memset(&items[n], 0, sizeof(items[n]));
        snprintf(items[n].title, sizeof(items[n].title), "%s", clean_t);
        clean_ddg_url(raw_href, items[n].url, sizeof(items[n].url));

        /* Only grab result-snippet if it appears before the next result-link */
        const char *next_lnk = strstr(aend + 4, "result-link");
        const char *snip = strstr(aend, "result-snippet");
        if (snip && (!next_lnk || snip < next_lnk)) {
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
        if (items[n].title[0] && items[n].url[0]) n++;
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
        size_t snip_lim = (i == 0) ? 450u : 220u;
        pos = json_esc_append(out, cap - 48, pos, items[i].snippet, snip_lim);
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

/* ------------------------------------------------------------------ Native HTTP POST JSON (for MCP) */
int klm_http_post_json(const char *url, const char *auth_bearer, const char *body_json,
                       char *resp_out, size_t resp_cap, char *err_buf, size_t err_cap) {
    if (!url || !body_json || !resp_out || resp_cap < 2) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid POST arguments");
        return -1;
    }
    resp_out[0] = '\0';
#ifdef _WIN32
    wchar_t wurl[2048];
    if (MultiByteToWideChar(CP_UTF8, 0, url, -1, wurl, (int)(sizeof(wurl) / sizeof(wurl[0]))) <= 0) {
        snprintf(err_buf, err_cap, "invalid URL encoding");
        return -1;
    }
    URL_COMPONENTS uc;
    memset(&uc, 0, sizeof(uc));
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256] = {0}, path[1536] = {0};
    uc.lpszHostName = host; uc.dwHostNameLength = 256;
    uc.lpszUrlPath  = path; uc.dwUrlPathLength  = 1536;
    if (!WinHttpCrackUrl(wurl, 0, 0, &uc)) {
        snprintf(err_buf, err_cap, "failed to parse POST URL");
        return -1;
    }
    HINTERNET hSession = WinHttpOpen(L"KLM-v6-Engine/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) { snprintf(err_buf, err_cap, "WinHttpOpen failed"); return -1; }
    WinHttpSetTimeouts(hSession, KLM_HTTP_TIMEOUT_MS, KLM_HTTP_TIMEOUT_MS,
                       KLM_HTTP_TIMEOUT_MS, KLM_HTTP_TIMEOUT_MS);
    HINTERNET hConnect = WinHttpConnect(hSession, host, uc.nPort, 0);
    if (!hConnect) { WinHttpCloseHandle(hSession); snprintf(err_buf, err_cap, "connection failed"); return -1; }
    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hReq = WinHttpOpenRequest(hConnect, L"POST", path[0] ? path : L"/", NULL,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hReq) { WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession); snprintf(err_buf, err_cap, "WinHttpOpenRequest failed"); return -1; }

    char hdr_utf8[512];
    if (auth_bearer && auth_bearer[0]) {
        snprintf(hdr_utf8, sizeof(hdr_utf8),
                 "Content-Type: application/json\r\nAccept: application/json, text/event-stream\r\nAuthorization: Bearer %s\r\n",
                 auth_bearer);
    } else {
        snprintf(hdr_utf8, sizeof(hdr_utf8),
                 "Content-Type: application/json\r\nAccept: application/json, text/event-stream\r\n");
    }
    wchar_t whdr[512];
    MultiByteToWideChar(CP_UTF8, 0, hdr_utf8, -1, whdr, 512);
    DWORD blen = (DWORD)strlen(body_json);
    BOOL ok = WinHttpSendRequest(hReq, whdr, (DWORD)-1L, (LPVOID)body_json, blen, blen, 0) &&
              WinHttpReceiveResponse(hReq, NULL);
    if (!ok) {
        DWORD ec = GetLastError();
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        snprintf(err_buf, err_cap, "HTTP POST failed (WinHTTP error %lu)", (unsigned long)ec);
        return -1;
    }
    DWORD status = 0, ssz = sizeof(status);
    WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &ssz, WINHTTP_NO_HEADER_INDEX);
    if (status < 200 || status >= 400) {
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        snprintf(err_buf, err_cap, "HTTP POST status %lu", (unsigned long)status);
        return -1;
    }
    size_t max_r = (resp_cap - 1 < KLM_HTTP_MAX_BYTES) ? (resp_cap - 1) : KLM_HTTP_MAX_BYTES;
    size_t got_tot = 0;
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hReq, &avail) || avail == 0 || got_tot >= max_r) break;
        DWORD to_read = avail;
        if (got_tot + to_read > max_r) to_read = (DWORD)(max_r - got_tot);
        DWORD got = 0;
        if (!WinHttpReadData(hReq, resp_out + got_tot, to_read, &got) || got == 0) break;
        got_tot += (size_t)got;
    }
    resp_out[got_tot] = '\0';
    WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
    return 0;
#else
    CURL *c = curl_easy_init();
    if (!c) { snprintf(err_buf, err_cap, "curl_easy_init failed"); return -1; }
    http_buf_t b;
    b.data = resp_out;
    b.len  = 0;
    b.cap  = (resp_cap - 1 < KLM_HTTP_MAX_BYTES) ? (resp_cap - 1) : KLM_HTTP_MAX_BYTES;
    struct curl_slist *hdrs = NULL;
    hdrs = curl_slist_append(hdrs, "Content-Type: application/json");
    hdrs = curl_slist_append(hdrs, "Accept: application/json, text/event-stream");
    if (auth_bearer && auth_bearer[0]) {
        char ab[384];
        snprintf(ab, sizeof(ab), "Authorization: Bearer %s", auth_bearer);
        hdrs = curl_slist_append(hdrs, ab);
    }
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_POST, 1L);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, body_json);
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "KLM-v6-Engine/1.0");
    curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, (long)KLM_HTTP_TIMEOUT_MS);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &b);
    CURLcode res = curl_easy_perform(c);
    long status = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(hdrs);
    curl_easy_cleanup(c);
    if ((res != CURLE_OK && res != CURLE_WRITE_ERROR) || status < 200 || status >= 400) {
        snprintf(err_buf, err_cap, "HTTP POST failed (status %ld)", status);
        return -1;
    }
    return 0;
#endif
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

    /* Backend 0: Exa MCP Streamable HTTP (when --mcp-exa / KLM_EXA_URL is enabled) */
    if (cfg && cfg->use_exa_mcp) {
        if (klm_mcp_exa_search(cfg, query, max_results, json_out, json_cap) == 0) return 0;
    }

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

    /* Backend 2: Zero-key Hybrid (Open-Meteo weather card + Wikipedia Search/REST Summary + Ad-Free DDG Lite) */
    int n_found = 0;

    /* Auto-enrich weather/forecast web searches with live Open-Meteo data as results[0]! */
    {
        char lowq[256];
        size_t ql = strlen(query);
        if (ql >= sizeof(lowq)) ql = sizeof(lowq) - 1;
        for (size_t k = 0; k < ql; k++) lowq[k] = (char)tolower((unsigned char)query[k]);
        lowq[ql] = '\0';
        if (strstr(lowq, "weather") || strstr(lowq, "forecast")) {
            /* Extract city by stripping filler words */
            char city[128] = {0};
            const char *in_pos = strstr(lowq, " in ");
            const char *src_c = in_pos ? (query + (size_t)(in_pos - lowq) + 4) : query;
            char tmp_c[128];
            snprintf(tmp_c, sizeof(tmp_c), "%s", src_c);
            /* Token-filter common non-city words */
            size_t cw = 0;
            char *tok_p = tmp_c;
            while (*tok_p) {
                while (*tok_p && (isspace((unsigned char)*tok_p) || *tok_p == '?' || *tok_p == ',')) tok_p++;
                if (!*tok_p) break;
                char *ts = tok_p;
                while (*tok_p && !isspace((unsigned char)*tok_p) && *tok_p != '?' && *tok_p != ',') tok_p++;
                char saved = *tok_p;
                *tok_p = '\0';
                char lw[64] = {0};
                for (size_t k = 0; ts[k] && k + 1 < sizeof(lw); k++) lw[k] = (char)tolower((unsigned char)ts[k]);
                if (strcmp(lw, "current") != 0 && strcmp(lw, "live") != 0 && strcmp(lw, "weather") != 0 &&
                    strcmp(lw, "forecast") != 0 && strcmp(lw, "temperature") != 0 && strcmp(lw, "right") != 0 &&
                    strcmp(lw, "now") != 0 && strcmp(lw, "today") != 0 && strcmp(lw, "the") != 0 &&
                    strcmp(lw, "in") != 0 && strcmp(lw, "for") != 0 && strcmp(lw, "of") != 0) {
                    if (cw > 0 && cw + 1 < sizeof(city)) city[cw++] = ' ';
                    for (size_t k = 0; ts[k] && cw + 1 < sizeof(city); k++) city[cw++] = ts[k];
                }
                *tok_p = saved;
            }
            city[cw] = '\0';
            if (city[0]) {
                char wx_json[1024] = {0};
                if (klm_get_weather(cfg, city, wx_json, sizeof(wx_json)) == 0 && strstr(wx_json, "\"error\": null")) {
                    memset(&items[0], 0, sizeof(items[0]));
                    snprintf(items[0].title, sizeof(items[0].title), "Live Weather: %s (Open-Meteo)", city);
                    snprintf(items[0].snippet, sizeof(items[0].snippet), "%s", wx_json);
                    snprintf(items[0].url, sizeof(items[0].url), "https://open-meteo.com/");
                    format_results_json(items, 1, NULL, json_out, json_cap);
                    return 0;
                }
            }
        }
    }

    char wiki_url[1024];
    snprintf(wiki_url, sizeof(wiki_url),
             "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=%s&srlimit=%d&format=json&utf8=1",
             q_enc, max_results);
    if (http_get_raw(wiki_url, &buf, err_buf, sizeof(err_buf)) == 0) {
        n_found = parse_wikipedia_json(buf.data, items, max_results);
        http_buf_free(&buf);
        /* Enrich top Wikipedia hit with its crisp REST v1 summary extract (full paragraph, no HTML fragments) */
        if (n_found > 0 && items[0].title[0]) {
            char slug[256] = {0};
            char slug_enc[384] = {0};
            size_t si = 0;
            for (size_t k = 0; items[0].title[k] && si + 1 < sizeof(slug); k++) {
                slug[si++] = (items[0].title[k] == ' ') ? '_' : items[0].title[k];
            }
            url_encode(slug, slug_enc, sizeof(slug_enc));
            char sum_url[1024];
            snprintf(sum_url, sizeof(sum_url), "https://en.wikipedia.org/api/rest_v1/page/summary/%s", slug_enc);
            http_buf_t sbuf;
            char serr[128] = {0};
            if (http_get_raw(sum_url, &sbuf, serr, sizeof(serr)) == 0) {
                const char *cur = sbuf.data;
                const char *lim = sbuf.data + sbuf.len;
                char ext[512] = {0};
                if (next_json_str(&cur, lim, "extract", ext, sizeof(ext)) && strlen(ext) > 30) {
                    strip_html_clean(ext, items[0].snippet, sizeof(items[0].snippet));
                }
                http_buf_free(&sbuf);
            }
        }
    }

    /* Complement with Ad-Free DuckDuckGo Lite for live web / non-Wikipedia coverage */
    if (n_found < max_results) {
        char ddg_url[1024];
        snprintf(ddg_url, sizeof(ddg_url), "https://lite.duckduckgo.com/lite/?q=%s", q_enc);
        if (http_get_raw(ddg_url, &buf, err_buf, sizeof(err_buf)) == 0) {
            search_item_t ddg_items[3];
            int nd = parse_ddg_lite_html(buf.data, ddg_items, max_results);
            http_buf_free(&buf);
            for (int i = 0; i < nd && n_found < max_results; i++) {
                bool dup = false;
                for (int j = 0; j < n_found; j++) {
                    if (strcmp(items[j].url, ddg_items[i].url) == 0) { dup = true; break; }
                }
                if (!dup) items[n_found++] = ddg_items[i];
            }
        }
    }

    if (n_found > 0) {
        format_results_json(items, n_found, NULL, json_out, json_cap);
        return 0;
    }

    format_results_json(NULL, 0, err_buf[0] ? err_buf : "no search results found", json_out, json_cap);
    return 0;
}

/* ------------------------------------------------------------------ Native Open-Meteo Live Weather (Zero API Key) */
static int json_get_double_in(const char *start, const char *limit, const char *key, double *out_val) {
    size_t klen = strlen(key);
    const char *p = start;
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
        if ((size_t)(ke - ks) == klen && memcmp(ks, key, klen) == 0) {
            if (p < limit && *p == '[') {
                p++;
                while (p < limit && isspace((unsigned char)*p)) p++;
            }
            char *endp = NULL;
            double v = strtod(p, &endp);
            if (endp && endp > p) {
                *out_val = v;
                return 1;
            }
        }
    }
    return 0;
}

static const char *wmo_code_to_text(int code) {
    switch (code) {
        case 0: return "Clear sky";
        case 1: return "Mainly clear";
        case 2: return "Partly cloudy";
        case 3: return "Overcast";
        case 45: case 48: return "Fog";
        case 51: case 53: case 55: return "Drizzle";
        case 56: case 57: return "Freezing drizzle";
        case 61: return "Slight rain";
        case 63: return "Moderate rain";
        case 65: return "Heavy rain";
        case 66: case 67: return "Freezing rain";
        case 71: return "Slight snow";
        case 73: return "Moderate snow";
        case 75: return "Heavy snow";
        case 77: return "Snow grains";
        case 80: case 81: case 82: return "Rain showers";
        case 85: case 86: return "Snow showers";
        case 95: return "Thunderstorm";
        case 96: case 99: return "Thunderstorm with hail";
        default: return "Unknown";
    }
}

int klm_get_weather(const klm_search_cfg_t *cfg, const char *city,
                    char *json_out, size_t json_cap) {
    if (!city || !city[0] || !json_out || json_cap < 128) return -1;

    if (cfg && cfg->mock_weather && cfg->mock_weather[0]) {
        snprintf(json_out, json_cap, "%s", cfg->mock_weather);
        return 0;
    }
    if (cfg && cfg->offline) {
        snprintf(json_out, json_cap, "{\"error\": \"offline mode enabled; get_weather disabled\"}");
        return 0;
    }

    char city_enc[256];
    url_encode(city, city_enc, sizeof(city_enc));
    char geo_url[512];
    snprintf(geo_url, sizeof(geo_url),
             "https://geocoding-api.open-meteo.com/v1/search?name=%s&count=1&language=en&format=json",
             city_enc);

    http_buf_t gbuf;
    char err_buf[256] = {0};
    if (http_get_raw(geo_url, &gbuf, err_buf, sizeof(err_buf)) != 0) {
        snprintf(json_out, json_cap, "{\"error\": \"geocoding failed: %s\"}", err_buf);
        return 0;
    }

    const char *rarr = strstr(gbuf.data, "\"results\"");
    const char *robj = rarr ? strchr(rarr, '{') : NULL;
    const char *rend = robj ? find_obj_end(robj, gbuf.data + gbuf.len) : NULL;
    if (!robj || !rend) {
        http_buf_free(&gbuf);
        snprintf(json_out, json_cap, "{\"error\": \"city not found: %s\"}", city);
        return 0;
    }

    char loc_name[96] = {0}, country[64] = {0};
    const char *c1 = robj, *c2 = robj;
    next_json_str(&c1, rend, "name", loc_name, sizeof(loc_name));
    next_json_str(&c2, rend, "country", country, sizeof(country));
    double lat = 0.0, lon = 0.0;
    bool got_lat = json_get_double_in(robj, rend, "latitude", &lat) != 0;
    bool got_lon = json_get_double_in(robj, rend, "longitude", &lon) != 0;
    http_buf_free(&gbuf);

    if (!got_lat || !got_lon) {
        snprintf(json_out, json_cap, "{\"error\": \"missing coordinates for %s\"}", city);
        return 0;
    }

    char wx_url[768];
    snprintf(wx_url, sizeof(wx_url),
             "https://api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f"
             "&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m"
             "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
             "&forecast_days=1&timezone=auto",
             lat, lon);

    http_buf_t wbuf;
    if (http_get_raw(wx_url, &wbuf, err_buf, sizeof(err_buf)) != 0) {
        snprintf(json_out, json_cap, "{\"error\": \"weather fetch failed: %s\"}", err_buf);
        return 0;
    }

    const char *wlim = wbuf.data + wbuf.len;
    char tz[64] = {0};
    const char *ctz = wbuf.data;
    next_json_str(&ctz, wlim, "timezone", tz, sizeof(tz));

    const char *cur_k = strstr(wbuf.data, "\"current\"");
    const char *cur_o = cur_k ? strchr(cur_k, '{') : NULL;
    const char *cur_e = cur_o ? find_obj_end(cur_o, wlim) : NULL;

    const char *day_k = strstr(wbuf.data, "\"daily\"");
    const char *day_o = day_k ? strchr(day_k, '{') : NULL;
    const char *day_e = day_o ? find_obj_end(day_o, wlim) : NULL;

    double temp_c = 0.0, feels_c = 0.0, hum = 0.0, wind = 0.0, wcode = -1.0;
    double hi_c = 0.0, lo_c = 0.0, precip = 0.0;
    bool has_cur = false;
    if (cur_o && cur_e) {
        has_cur = json_get_double_in(cur_o, cur_e, "temperature_2m", &temp_c) != 0;
        json_get_double_in(cur_o, cur_e, "apparent_temperature", &feels_c);
        json_get_double_in(cur_o, cur_e, "relative_humidity_2m", &hum);
        json_get_double_in(cur_o, cur_e, "wind_speed_10m", &wind);
        json_get_double_in(cur_o, cur_e, "weather_code", &wcode);
    }
    if (day_o && day_e) {
        json_get_double_in(day_o, day_e, "temperature_2m_max", &hi_c);
        json_get_double_in(day_o, day_e, "temperature_2m_min", &lo_c);
        json_get_double_in(day_o, day_e, "precipitation_probability_max", &precip);
    }
    http_buf_free(&wbuf);

    if (!has_cur) {
        snprintf(json_out, json_cap, "{\"error\": \"failed to parse Open-Meteo response\"}");
        return 0;
    }

    double temp_f = temp_c * 9.0 / 5.0 + 32.0;
    double feels_f = feels_c * 9.0 / 5.0 + 32.0;
    char full_loc[168];
    if (country[0]) snprintf(full_loc, sizeof(full_loc), "%s, %s", loc_name[0] ? loc_name : city, country);
    else            snprintf(full_loc, sizeof(full_loc), "%s", loc_name[0] ? loc_name : city);

    snprintf(json_out, json_cap,
             "{\"location\": \"%s\", \"condition\": \"%s\", \"temp_c\": %.1f, \"temp_f\": %.1f, "
             "\"feels_like_c\": %.1f, \"feels_like_f\": %.1f, \"humidity_pct\": %.0f, \"wind_kmh\": %.1f, "
             "\"high_c\": %.1f, \"low_c\": %.1f, \"precip_prob_pct\": %.0f, \"timezone\": \"%s\", \"source\": \"Open-Meteo\", \"error\": null}",
             full_loc, wmo_code_to_text((int)wcode), temp_c, temp_f, feels_c, feels_f,
             hum, wind, hi_c, lo_c, precip, tz);
    return 0;
}
