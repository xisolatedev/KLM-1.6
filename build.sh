#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CC="${CC:-clang}"
if ! command -v "$CC" >/dev/null 2>&1; then CC="gcc"; fi
QJS_DIR="third_party/quickjs"
SQ_DIR="third_party/sqlite3"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) OUT="klm_v6.exe"; EXTRA="-D_CRT_SECURE_NO_WARNINGS"; LIBS="-lpsapi -lwinhttp" ;;
    *) OUT="klm_v6"; EXTRA=""; LIBS="-lm -lpthread -ldl -lcurl" ;;
esac
for f in quickjs dtoa libregexp libunicode; do
    if [ ! -f "$QJS_DIR/${f}.o" ]; then
        "$CC" -std=c11 -O2 -DNDEBUG -w $EXTRA -I"$QJS_DIR" -c "$QJS_DIR/${f}.c" -o "$QJS_DIR/${f}.o"
    fi
done
if [ ! -f "$SQ_DIR/sqlite3.o" ]; then
    "$CC" -std=c11 -O2 -DNDEBUG -w -DSQLITE_ENABLE_FTS5 -DSQLITE_THREADSAFE=1 $EXTRA -I"$SQ_DIR" -c "$SQ_DIR/sqlite3.c" -o "$SQ_DIR/sqlite3.o"
fi
"$CC" -std=c11 -O3 -march=native -DNDEBUG -Wall -Wextra -Werror $EXTRA \
    -Iinclude -I"$QJS_DIR" -I"$SQ_DIR" \
    src/main.c src/klm_loader.c src/klm_ops.c src/klm_model.c src/klm_tokenizer.c src/klm_tools.c src/klm_cuda.c src/klm_http.c src/klm_mcp.c src/klm_memory.c \
    "$QJS_DIR/quickjs.o" "$QJS_DIR/dtoa.o" "$QJS_DIR/libregexp.o" "$QJS_DIR/libunicode.o" \
    "$SQ_DIR/sqlite3.o" \
    -o "$OUT" $LIBS
echo "Built $OUT (64K MoE + Q8_0 KV + QuickJS + SQLite3 FTS5 + MCP + dynamic -cuda) successfully!"
