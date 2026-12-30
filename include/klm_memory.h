/*
 * klm_memory.h - Embedded SQLite3 + FTS5 persistent notebook (WAL mode).
 * Exposes memory_save(topic, note) and memory_search(query) (top 3 ranked notes, <= 1,000 chars).
 */
#ifndef KLM_MEMORY_H
#define KLM_MEMORY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct klm_memory_db_s klm_memory_db_t;

klm_memory_db_t *klm_memory_open(const char *db_path);
void             klm_memory_close(klm_memory_db_t *db);

/* Save a note into SQLite + FTS5 index; writes JSON {"saved": true, "id": N, "error": null}. */
int klm_memory_save(klm_memory_db_t *db, const char *topic, const char *note,
                    char *json_out, size_t json_cap);

/* Query top 3 FTS5-ranked notes (<= 1,000 chars JSON); writes {"notes": [...], "error": null}. */
int klm_memory_search(klm_memory_db_t *db, const char *query,
                      char *json_out, size_t json_cap);

#ifdef __cplusplus
}
#endif

#endif /* KLM_MEMORY_H */
