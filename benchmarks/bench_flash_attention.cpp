// ============================================================================
// benchmarks/bench_flash_attention.cpp —— Flash vs 朴素注意力（阶段 6 压轴）
// ============================================================================
// 铁律"数据说话"：对比朴素注意力（显式 [T,T] 打分矩阵）与 Flash（分块+在线
// softmax，无 [T,T] 矩阵）在不同序列长度下的速度，并报告打分矩阵的显存占用。
//
// 显存对比是本优化的核心卖点：
//   朴素：完整 [T,T] float 矩阵 = T²·4 字节，随 T 平方增长。
//   Flash：只需一个 key 块的打分 = block·4 字节，与 T 无关。
//
// 必须 Release (-O3) 编译。
// ============================================================================

#include "core/flash_attention.h"
#include "core/tensor.h"
#include "core/timer.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace ttr;

static Tensor rand_mat(std::size_t T, std::size_t d, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    Tensor t({T, d});
    for (std::size_t i = 0; i < t.numel(); ++i) t.data()[i] = dist(rng);
    return t;
}

int main() {
    const std::size_t d = 64;          // 头维度
    const std::size_t block = 32;      // Flash 块大小
    std::vector<std::size_t> seqlens = {128, 256, 512, 1024, 2048};

    printf("Flash vs naive attention (single head, d=%zu, causal, flash block=%zu)\n", d, block);
    printf("======================================================================\n");
    printf("%-8s %14s %14s %10s %16s %14s\n",
           "T", "naive(ms)", "flash(ms)", "speedup", "naive score MB", "flash score KB");
    printf("----------------------------------------------------------------------\n");

    for (std::size_t T : seqlens) {
        Tensor Q = rand_mat(T, d, 1);
        Tensor K = rand_mat(T, d, 2);
        Tensor V = rand_mat(T, d, 3);

        int iters = T >= 1024 ? 5 : 20;
        auto r_naive = benchmark([&]{ volatile auto o = attention_naive_forward(Q, K, V, true); (void)o; }, iters, 2);
        auto r_flash = benchmark([&]{ volatile auto o = flash_attention_forward(Q, K, V, true, block); (void)o; }, iters, 2);

        // 打分矩阵显存：朴素 O(T²)，flash O(block)。
        double naive_mb = (double)T * T * sizeof(float) / (1024.0 * 1024.0);
        double flash_kb = (double)block * sizeof(float) / 1024.0;

        printf("%-8zu %14.3f %14.3f %9.2fx %16.2f %14.4f\n",
               T, r_naive.min_ms, r_flash.min_ms,
               r_naive.min_ms / r_flash.min_ms, naive_mb, flash_kb);
    }

    printf("----------------------------------------------------------------------\n");
    printf("note: 'naive score MB' = the full [T,T] matrix that the graph-based training\n");
    printf("      path (MHA via matmul+softmax) materializes; grows O(T^2).\n");
    printf("      flash keeps only one key block of scores (O(block), independent of T).\n");
    return 0;
}
