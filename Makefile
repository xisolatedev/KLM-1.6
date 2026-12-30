CC       ?= clang
CFLAGS   := -std=c11 -O3 -march=native -DNDEBUG -Wall -Wextra -Werror -Iinclude -Ithird_party/quickjs -Ithird_party/sqlite3
QJS_FLG  := -std=c11 -O2 -DNDEBUG -w -Ithird_party/quickjs
SQ_FLG   := -std=c11 -O2 -DNDEBUG -w -DSQLITE_ENABLE_FTS5 -DSQLITE_THREADSAFE=1 -Ithird_party/sqlite3
SRCS     := src/main.c src/klm_loader.c src/klm_ops.c src/klm_model.c src/klm_tokenizer.c src/klm_tools.c src/klm_cuda.c src/klm_http.c src/klm_mcp.c src/klm_memory.c
QJS_DIR  := third_party/quickjs
QJS_OBJS := $(QJS_DIR)/quickjs.o $(QJS_DIR)/dtoa.o $(QJS_DIR)/libregexp.o $(QJS_DIR)/libunicode.o
SQ_DIR   := third_party/sqlite3
SQ_OBJ   := $(SQ_DIR)/sqlite3.o

ifeq ($(OS),Windows_NT)
  TARGET  := klm_v6.exe
  CFLAGS  += -D_CRT_SECURE_NO_WARNINGS
  QJS_FLG += -D_CRT_SECURE_NO_WARNINGS
  SQ_FLG  += -D_CRT_SECURE_NO_WARNINGS
  LDFLAGS := -lpsapi -lwinhttp
else
  TARGET  := klm_v6
  LDFLAGS := -lm -lpthread -ldl -lcurl
endif

all: $(TARGET)

$(QJS_DIR)/%.o: $(QJS_DIR)/%.c
	$(CC) $(QJS_FLG) -c $< -o $@

$(SQ_OBJ): $(SQ_DIR)/sqlite3.c $(SQ_DIR)/sqlite3.h
	$(CC) $(SQ_FLG) -c $(SQ_DIR)/sqlite3.c -o $(SQ_OBJ)

$(TARGET): $(SRCS) $(QJS_OBJS) $(SQ_OBJ) include/klm_format.h include/klm_runtime.h include/klm_tools.h include/klm_cuda.h include/klm_http.h include/klm_mcp.h include/klm_memory.h
	$(CC) $(CFLAGS) $(SRCS) $(QJS_OBJS) $(SQ_OBJ) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f klm_v6 klm_v6.exe $(QJS_OBJS) $(SQ_OBJ)
