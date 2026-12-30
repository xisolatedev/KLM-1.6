@echo off
setlocal
set CC=clang
where clang >nul 2>&1
if errorlevel 1 (
    if exist "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang.exe" (
        set "CC=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang.exe"
    ) else if exist "C:\Program Files\LLVM\bin\clang.exe" (
        set "CC=C:\Program Files\LLVM\bin\clang.exe"
    )
)
for %%F in (quickjs dtoa libregexp libunicode) do (
    if not exist "third_party\quickjs\%%F.o" (
        "%CC%" -std=c11 -O2 -DNDEBUG -w -D_CRT_SECURE_NO_WARNINGS -Ithird_party\quickjs -c third_party\quickjs\%%F.c -o third_party\quickjs\%%F.o
        if errorlevel 1 exit /b 1
    )
)
if not exist "third_party\sqlite3\sqlite3.o" (
    "%CC%" -std=c11 -O2 -DNDEBUG -w -DSQLITE_ENABLE_FTS5 -DSQLITE_THREADSAFE=1 -Ithird_party\sqlite3 -c third_party\sqlite3\sqlite3.c -o third_party\sqlite3\sqlite3.o
    if errorlevel 1 exit /b 1
)
"%CC%" -std=c11 -O3 -march=native -DNDEBUG -Wall -Wextra -Werror -D_CRT_SECURE_NO_WARNINGS ^
    -Iinclude -Ithird_party\quickjs -Ithird_party\sqlite3 ^
    src\main.c src\klm_loader.c src\klm_ops.c src\klm_model.c src\klm_tokenizer.c src\klm_tools.c src\klm_cuda.c src\klm_http.c src\klm_mcp.c src\klm_memory.c ^
    third_party\quickjs\quickjs.o third_party\quickjs\dtoa.o third_party\quickjs\libregexp.o third_party\quickjs\libunicode.o ^
    third_party\sqlite3\sqlite3.o ^
    -o klm_v6.exe -lpsapi -lwinhttp
if errorlevel 1 exit /b 1
echo Built klm_v6.exe (64K MoE + Q8_0 KV + QuickJS + SQLite3 FTS5 + MCP + dynamic -cuda) successfully!
