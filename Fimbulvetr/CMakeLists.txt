cmake_minimum_required(VERSION 3.20)
project(Fimbulvetr CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8 /W3)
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

# CLI 只是 fimbulvetr_core 的一个调用方；后续 UE 插件 FimbulvetrRuntime 同样直接链 fimbulvetr_core
add_executable(fimbulvetr src/main.cpp)
target_link_libraries(fimbulvetr PRIVATE fimbulvetr_core)

if(MSVC)
    target_compile_options(fimbulvetr_core PRIVATE $<$<CONFIG:Release>:/O2>)
    target_compile_options(fimbulvetr PRIVATE $<$<CONFIG:Release>:/O2>)
    # AVX2 内核单独编译单元；运行期检测不通过时不会调用
    set_source_files_properties(src/kernelsAvx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    set_source_files_properties(src/kernelsAvx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
