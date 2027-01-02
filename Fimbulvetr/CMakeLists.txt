cmake_minimum_required(VERSION 3.20)
project(Fimbulvetr C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# P1 工程化选项：/W4 默认开启；ASan 只影响 Debug 配置（Release 吞吐不受影响）
option(FIMBULVETR_W4 "MSVC /W4 warning level" ON)
option(FIMBULVETR_ASAN "AddressSanitizer (MSVC, Debug config only)" OFF)

# x86_64 detection for the AVX2 translation unit (32-bit x86 and non-x86
# hosts build scalar-only).
# Single source of truth: FIMBULVETR_X86 is injected as a compile definition
# into fimbulvetr_core and kernels.h only falls back to compiler predefines
# when built outside CMake, so flags and preprocessor guard never disagree.
set(FIMBULVETR_X86 OFF)
set(_fv_arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _fv_osx_arch_count)
    if(_fv_osx_arch_count EQUAL 1)
        set(_fv_arch "${CMAKE_OSX_ARCHITECTURES}")
    else()
        # Universal binary: one flag set must serve every slice, stay scalar.
        set(_fv_arch "")
    endif()
endif()
string(TOLOWER "${_fv_arch}" _fv_arch)
if(_fv_arch MATCHES "^(x86_64|amd64)$")
    set(FIMBULVETR_X86 ON)
endif()

if(MSVC)
    add_compile_options(/utf-8)
    # A/B 开关按设计使用 getenv（只读、启动期/每请求读取），/W4 下 C4996 属噪音
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_options($<IF:$<BOOL:${FIMBULVETR_W4}>,/W4,/W3>)
    if(FIMBULVETR_ASAN)
        # cl 端插桩 + link 端推断 ASan 运行库；运行时需要 clang_rt.asan*.dll 在 PATH
        add_compile_options($<$<CONFIG:Debug>:/fsanitize=address>)
        add_link_options($<$<CONFIG:Debug>:/INFERASANLIBS> $<$<CONFIG:Debug>:/INCREMENTAL:NO>)
    endif()
else()
    add_compile_options(-O2 -Wall -Wextra)
endif()

# 推理核心：全部引擎逻辑；对外稳定边界是 src/fimbulvetr.h 的纯 C ABI
add_library(fimbulvetr_core STATIC
    src/gguf.cpp
    src/tokenizer.cpp
    src/model.cpp
    src/kernels.cpp
    src/kernelsAvx2.cpp
    src/fimbulvetr.cpp
)
target_include_directories(fimbulvetr_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
# ThreadPool uses std::thread; Linux needs -pthread through Threads::Threads.
find_package(Threads REQUIRED)
target_link_libraries(fimbulvetr_core PUBLIC Threads::Threads)
if(FIMBULVETR_X86)
    target_compile_definitions(fimbulvetr_core PUBLIC FIMBULVETR_X86=1)
else()
    target_compile_definitions(fimbulvetr_core PUBLIC FIMBULVETR_X86=0)
endif()

# Shared ABI library for external hosts that load at runtime (Python ctypes
# server, UE plugin without static linking). Same sources as fimbulvetr_core;
# WINDOWS_EXPORT_ALL_SYMBOLS exports the extern "C" fv* functions on MSVC.
add_library(fimbulvetr_shared SHARED
    src/gguf.cpp
    src/tokenizer.cpp
    src/model.cpp
    src/kernels.cpp
    src/kernelsAvx2.cpp
    src/fimbulvetr.cpp
)
target_include_directories(fimbulvetr_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(fimbulvetr_shared PUBLIC Threads::Threads)
set_target_properties(fimbulvetr_shared PROPERTIES
    OUTPUT_NAME fimbulvetr
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(FIMBULVETR_X86)
    target_compile_definitions(fimbulvetr_shared PUBLIC FIMBULVETR_X86=1)
else()
    target_compile_definitions(fimbulvetr_shared PUBLIC FIMBULVETR_X86=0)
endif()

# CLI 只是 fimbulvetr_core 的一个调用方；后续 UE 插件 FimbulvetrRuntime 同样直接链 fimbulvetr_core
add_executable(fimbulvetr src/main.cpp)
target_link_libraries(fimbulvetr PRIVATE fimbulvetr_core)

# C ABI 宿主嵌入自验：纯 C 编译（证明头文件真正 C 兼容），链静态库即完整宿主
add_executable(host_selftest examples/hostSelftest.c)
target_link_libraries(host_selftest PRIVATE fimbulvetr_core)

if(MSVC)
    target_compile_options(fimbulvetr_core PRIVATE $<$<CONFIG:Release>:/O2>)
    target_compile_options(fimbulvetr PRIVATE $<$<CONFIG:Release>:/O2>)
    target_compile_options(host_selftest PRIVATE $<$<CONFIG:Release>:/O2>)
    # AVX2 kernels are an x86_64-only TU; ARM / 32-bit x86 hosts build scalar-only.
    if(FIMBULVETR_X86)
        set_source_files_properties(src/kernelsAvx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
else()
    if(FIMBULVETR_X86)
        set_source_files_properties(src/kernelsAvx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
endif()
