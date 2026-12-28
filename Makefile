CC       ?= clang
CFLAGS   := -std=c11 -O3 -march=native -DNDEBUG -Wall -Wextra -Werror -Iinclude -Ithird_party/quickjs
QJS_FLG  := -std=c11 -O2 -DNDEBUG -w -Ithird_party/quickjs
SRCS     := src/main.c src/klm_loader.c src/klm_ops.c src/klm_model.c src/klm_tokenizer.c src/klm_tools.c src/klm_cuda.c src/klm_http.c
INCS     := include/klm_format.h include/klm_runtime.h include/klm_tools.h include/klm_cuda.h include/klm_cuda_ptx.h include/klm_http.h
QJS_DIR  := third_party/quickjs
QJS_OBJS := $(QJS_DIR)/quickjs.o $(QJS_DIR)/dtoa.o $(QJS_DIR)/libregexp.o $(QJS_DIR)/libunicode.o

ifeq ($(OS),Windows_NT)
  TARGET  := klm_v5.exe
  CFLAGS  += -D_CRT_SECURE_NO_WARNINGS
  QJS_FLG += -D_CRT_SECURE_NO_WARNINGS
  LDFLAGS := -lpsapi -lwinhttp
else
  TARGET  := klm_v5
  LDFLAGS := -lm -lpthread -ldl -lcurl
endif

all: $(TARGET)

$(QJS_DIR)/%.o: $(QJS_DIR)/%.c
	$(CC) $(QJS_FLG) -c $< -o $@

$(TARGET): $(SRCS) $(QJS_OBJS) $(INCS)
	$(CC) $(CFLAGS) $(SRCS) $(QJS_OBJS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f klm_v5 klm_v5.exe $(QJS_OBJS)
