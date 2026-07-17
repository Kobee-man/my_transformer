# ============================================================================
# transformerrr — 从零手写深度学习框架
# 顶层 CMake 构建入口
# ============================================================================
#
# 用法（见 docs/03-dev-environment.md）：
#   配置:  cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
#   编译:  cmake --build build -j 16
#   测试:  cd build && ctest --output-on-failure
#
# 注：CMake 版本要求写 3.20，兼容老环境；本机是 4.4.0，向下兼容。
# ============================================================================

cmake_minimum_required(VERSION 3.20)

project(transformerrr
    VERSION 0.1.0
    DESCRIPTION "从零手写的微型深度学习框架 (CPU / AVX2)"
    LANGUAGES CXX)

# ----------------------------------------------------------------------------
# 语言标准：C++17（见 docs/00-project-overview.md 决策 3）
# ----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)          # 用标准 C++17，不用 GNU 扩展

# 若用户没指定 build type，默认 Release（否则 CMake 默认是空的、不优化）
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "构建类型" FORCE)
endif()

message(STATUS "构建类型: ${CMAKE_BUILD_TYPE}")

# ----------------------------------------------------------------------------
# 编译选项（见 docs/03-dev-environment.md 第 3 节）
# ----------------------------------------------------------------------------
# 目标 CPU: Intel i7-14650HX (Raptor Lake) —— 有 AVX2 + FMA，但【没有 AVX-512】
# 所以只开 -mavx2 -mfma，绝不开 AVX-512 相关。
# ----------------------------------------------------------------------------

# 公共选项（Debug / Release 都要）
add_compile_options(
    -Wall           # 打开常规警告
    -Wextra         # 打开额外警告
)

# Release: 性能优先
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mavx2 -mfma -funroll-loops -DNDEBUG")

# Debug: 调试优先（配合 gdb）
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -mavx2 -mfma")
# 说明：Debug 也开 -mavx2 -mfma，因为 SIMD 代码在 Debug 下也要能编译运行；
#       只是不做 -O3 优化，方便单步调试。

# ----------------------------------------------------------------------------
# 静态链接 MinGW 运行时（关键）
# ----------------------------------------------------------------------------
# MinGW 编出的 exe 默认动态依赖 libstdc++-6.dll / libgcc_s_seh-1.dll /
# libwinpthread-1.dll。如果运行时这些 DLL 不在 PATH 上，会报 0xc0000139
# (STATUS_ENTRYPOINT_NOT_FOUND)。
# 静态链接把它们打进 exe，生成自包含的可执行文件，ctest 直接能跑。
# ----------------------------------------------------------------------------
add_link_options(-static -static-libgcc -static-libstdc++)

# ----------------------------------------------------------------------------
# 头文件搜索路径
# ----------------------------------------------------------------------------
# core/ ops/ nn/ models/ 里的头文件用 #include "core/xxx.h" 形式，
# 所以把项目根目录加进搜索路径。
include_directories(${CMAKE_SOURCE_DIR})
# 第三方 header-only 库（doctest）
include_directories(${CMAKE_SOURCE_DIR}/third_party)

# ----------------------------------------------------------------------------
# 测试
# ----------------------------------------------------------------------------
enable_testing()
add_subdirectory(tests)
add_subdirectory(examples)
add_subdirectory(benchmarks)

# ----------------------------------------------------------------------------
# 后续阶段会在这里加：
#   add_subdirectory(benchmarks)
#   以及 core/ops/nn 的库目标（等有 .cpp 文件后）
# ----------------------------------------------------------------------------
