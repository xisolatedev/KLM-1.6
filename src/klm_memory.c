/*
 * klm_memory.c - Embedded SQLite3 + FTS5 persistent notebook (WAL mode).
 */
#include "klm_memory.h"
#include "sqlite3.h"

#include <ctype.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KLM_MEM_MAX_JSON 1000u

struct klm_memory_db_s {
    sqlite3 *conn;
};

static size_t mem_json_esc(char *dst, size_t cap, size_t pos, const char *src, size_t max_chars) {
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

klm_memory_db_t *klm_memory_open(const char *db_path) {
    if (!db_path || !db_path[0]) return NULL;
    sqlite3 *conn = NULL;
    if (sqlite3_open(db_path, &conn) != SQLITE_OK) {
        if (conn) sqlite3_close(conn);
        return NULL;
    }
    const char *init_sql =
        "PRAGMA journal_mode=WAL;"
        "PRAGMA synchronous=NORMAL;"
        "CREATE TABLE IF NOT EXISTS notes ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  topic TEXT NOT NULL,"
        "  note TEXT NOT NULL,"
        "  created_at TEXT DEFAULT (datetime('now'))"
        ");"
        "CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5("
        "  topic, note, content='notes', content_rowid='id'"
        ");"
        "CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN "
        "  INSERT INTO notes_fts(rowid, topic, note) VALUES (new.id, new.topic, new.note); "
        "END;"
        "CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN "
        "  INSERT INTO notes_fts(notes_fts, rowid, topic, note) VALUES('delete', old.id, old.topic, old.note); "
        "END;";
    char *errmsg = NULL;
    if (sqlite3_exec(conn, init_sql, NULL, NULL, &errmsg) != SQLITE_OK) {
        fprintf(stderr, "[klm_memory] init error: %s\n", errmsg ? errmsg : "unknown");
        sqlite3_free(errmsg);
        sqlite3_close(conn);
        return NULL;
    }
    klm_memory_db_t *db = (klm_memory_db_t *)calloc(1, sizeof(*db));
    if (!db) { sqlite3_close(conn); return NULL; }
    db->conn = conn;
    return db;
}

void klm_memory_close(klm_memory_db_t *db) {
    if (!db) return;
    if (db->conn) sqlite3_close(db->conn);
    free(db);
}

int klm_memory_save(klm_memory_db_t *db, const char *topic, const char *note,
                    char *json_out, size_t json_cap) {
    if (!db || !db->conn) {
        snprintf(json_out, json_cap, "{\"saved\": false, \"error\": \"memory DB not configured (pass --memory-db <path>)\"}");
        return -1;
    }
    if (!topic) topic = "";
    if (!note || !note[0]) {
        snprintf(json_out, json_cap, "{\"saved\": false, \"error\": \"empty note\"}");
        return -1;
    }
    sqlite3_stmt *stmt = NULL;
    const char *sql = "INSERT INTO notes (topic, note) VALUES (?, ?);";
    if (sqlite3_prepare_v2(db->conn, sql, -1, &stmt, NULL) != SQLITE_OK) {
        snprintf(json_out, json_cap, "{\"saved\": false, \"error\": \"prepare failed\"}");
        return -1;
    }
    sqlite3_bind_text(stmt, 1, topic, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, note, -1, SQLITE_TRANSIENT);
    int rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        snprintf(json_out, json_cap, "{\"saved\": false, \"error\": \"insert failed\"}");
        return -1;
    }
    sqlite3_int64 rowid = sqlite3_last_insert_rowid(db->conn);
    snprintf(json_out, json_cap, "{\"saved\": true, \"id\": %lld, \"error\": null}", (long long)rowid);
    return 0;
}

/* Build safe FTS5 OR-query from alphanumeric tokens so punctuation never causes FTS5 syntax errors */
static void sanitize_fts_query(const char *src, char *dst, size_t cap) {
    size_t w = 0;
    bool in_tok = false;
    bool need_or = false;
    for (const unsigned char *p = (const unsigned char *)src; *p && w + 8 < cap; p++) {
        if (isalnum(*p) || *p == '_') {
            if (!in_tok) {
                if (need_or) { memcpy(dst + w, " OR ", 4); w += 4; }
                dst[w++] = '"';
                in_tok = true;
            }
            dst[w++] = (char)*p;
        } else {
            if (in_tok) { dst[w++] = '"'; in_tok = false; need_or = true; }
        }
    }
    if (in_tok && w + 2 < cap) dst[w++] = '"';
    dst[w] = '\0';
}

int klm_memory_search(klm_memory_db_t *db, const char *query,
                      char *json_out, size_t json_cap) {
    if (!db || !db->conn) {
        snprintf(json_out, json_cap, "{\"notes\": [], \"error\": \"memory DB not configured (pass --memory-db <path>)\"}");
        return -1;
    }
    if (!query || !query[0]) {
        snprintf(json_out, json_cap, "{\"notes\": [], \"error\": \"empty query\"}");
        return -1;
    }
    size_t lim = json_cap < KLM_MEM_MAX_JSON ? json_cap : KLM_MEM_MAX_JSON;
    char fts_q[256];
    sanitize_fts_query(query, fts_q, sizeof(fts_q));

    sqlite3_stmt *stmt = NULL;
    int rc = SQLITE_ERROR;
    if (fts_q[0]) {
        const char *sql =
            "SELECT n.id, n.topic, n.note FROM notes_fts f "
            "JOIN notes n ON n.id = f.rowid "
            "WHERE notes_fts MATCH ? ORDER BY bm25(notes_fts) LIMIT 3;";
        rc = sqlite3_prepare_v2(db->conn, sql, -1, &stmt, NULL);
        if (rc == SQLITE_OK) sqlite3_bind_text(stmt, 1, fts_q, -1, SQLITE_TRANSIENT);
    }
    if (rc != SQLITE_OK) {
        const char *sql_like =
            "SELECT id, topic, note FROM notes "
            "WHERE topic LIKE '%' || ? || '%' OR note LIKE '%' || ? || '%' "
            "ORDER BY id DESC LIMIT 3;";
        if (sqlite3_prepare_v2(db->conn, sql_like, -1, &stmt, NULL) != SQLITE_OK) {
            snprintf(json_out, json_cap, "{\"notes\": [], \"error\": \"search prepare failed\"}");
            return -1;
        }
        sqlite3_bind_text(stmt, 1, query, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, query, -1, SQLITE_TRANSIENT);
    }

    size_t pos = (size_t)snprintf(json_out, lim, "{\"notes\": [");
    int count = 0;
    while (sqlite3_step(stmt) == SQLITE_ROW && count < 3) {
        int id = sqlite3_column_int(stmt, 0);
        const char *topic = (const char *)sqlite3_column_text(stmt, 1);
        const char *note  = (const char *)sqlite3_column_text(stmt, 2);
        if (pos + 96 >= lim) break;
        if (count > 0) pos += (size_t)snprintf(json_out + pos, lim - pos, ", ");
        pos += (size_t)snprintf(json_out + pos, lim - pos, "{\"id\": %d, \"topic\": \"", id);
        pos = mem_json_esc(json_out, lim - 48, pos, topic ? topic : "", 64);
        pos += (size_t)snprintf(json_out + pos, lim - pos, "\", \"note\": \"");
        pos = mem_json_esc(json_out, lim - 32, pos, note ? note : "", 220);
        pos += (size_t)snprintf(json_out + pos, lim - pos, "\"}");
        count++;
    }
    sqlite3_finalize(stmt);
    snprintf(json_out + pos, lim - pos, "], \"error\": null}");
    return 0;
}
