cmake_minimum_required(VERSION 3.16)
project(klm_v5_engine C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(quickjs_sandbox STATIC
    third_party/quickjs/quickjs.c
    third_party/quickjs/dtoa.c
    third_party/quickjs/libregexp.c
    third_party/quickjs/libunicode.c
)
target_include_directories(quickjs_sandbox PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/quickjs)
if(MSVC)
    target_compile_options(quickjs_sandbox PRIVATE /O2 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /W0)
else()
    target_compile_options(quickjs_sandbox PRIVATE -O2 -DNDEBUG -w)
    if(WIN32)
        target_compile_definitions(quickjs_sandbox PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
endif()

add_executable(klm_v5
    src/main.c
    src/klm_loader.c
    src/klm_ops.c
    src/klm_model.c
    src/klm_tokenizer.c
    src/klm_tools.c
    src/klm_cuda.c
    src/klm_http.c
)

target_include_directories(klm_v5 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(klm_v5 PRIVATE quickjs_sandbox)

if(MSVC)
    target_compile_options(klm_v5 PRIVATE /O2 /arch:AVX2 /DNDEBUG /W4 /WX /D_CRT_SECURE_NO_WARNINGS)
    target_link_libraries(klm_v5 PRIVATE psapi winhttp)
else()
    target_compile_options(klm_v5 PRIVATE -O3 -march=native -DNDEBUG -Wall -Wextra -Werror)
    if(WIN32)
        target_compile_definitions(klm_v5 PRIVATE _CRT_SECURE_NO_WARNINGS)
        target_link_libraries(klm_v5 PRIVATE psapi winhttp)
    else()
        target_link_libraries(klm_v5 PRIVATE m pthread dl curl)
    endif()
endif()
