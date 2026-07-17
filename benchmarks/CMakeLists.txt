# ============================================================================
# benchmarks/ 的构建配置 —— 性能测试（必须 Release 编译）
# ============================================================================

add_executable(bench_gemm bench_gemm.cpp)   # 阶段 4：GEMM 加速比 benchmark
add_executable(bench_flash_attention bench_flash_attention.cpp) # 阶段 6：Flash vs 朴素注意力
