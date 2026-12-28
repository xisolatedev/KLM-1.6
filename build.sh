#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CC="${CC:-clang}"
if ! command -v "$CC" >/dev/null 2>&1; then CC="gcc"; fi
QJS_DIR="third_party/quickjs"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) OUT="klm_v5.exe"; EXTRA="-D_CRT_SECURE_NO_WARNINGS"; LIBS="-lpsapi -lwinhttp" ;;
    *) OUT="klm_v5"; EXTRA=""; LIBS="-lm -lpthread -ldl -lcurl" ;;
esac
for f in quickjs dtoa libregexp libunicode; do
    if [ ! -f "$QJS_DIR/${f}.o" ]; then
        "$CC" -std=c11 -O2 -DNDEBUG -w $EXTRA -I"$QJS_DIR" -c "$QJS_DIR/${f}.c" -o "$QJS_DIR/${f}.o"
    fi
done
"$CC" -std=c11 -O3 -march=native -DNDEBUG -Wall -Wextra -Werror $EXTRA \
    -Iinclude -I"$QJS_DIR" \
    src/main.c src/klm_loader.c src/klm_ops.c src/klm_model.c src/klm_tokenizer.c src/klm_tools.c src/klm_cuda.c src/klm_http.c \
    "$QJS_DIR/quickjs.o" "$QJS_DIR/dtoa.o" "$QJS_DIR/libregexp.o" "$QJS_DIR/libunicode.o" \
    -o "$OUT" $LIBS
echo "Built $OUT (CPU SIMD + dynamic -cuda CUDA Graphs) successfully!"
