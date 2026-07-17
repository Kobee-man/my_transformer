// ============================================================================
// benchmarks/bench_gemm.cpp —— GEMM 加速比 benchmark（阶段 4 步骤 1）
// ============================================================================
// 铁律"数据说话"：测优化 GEMM 相比朴素 matmul2d 的加速比。
// 三条对比：朴素 vs 优化(单线程) vs 优化(多线程)。
// 报告 GFLOP/s（矩阵乘 FLOP = 2*M*N*K）。
//
// 必须 Release (-O3) 编译，否则数字无意义。
// ============================================================================

#include "core/tensor.h"
#include "core/matmul.h"
#include "core/gemm.h"
#include "core/timer.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace ttr;

static Tensor rand_tensor(std::size_t r, std::size_t c, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    Tensor t({r, c});
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) p[i] = d(rng);
    return t;
}

static double gflops(std::size_t M, std::size_t N, std::size_t K, double ms) {
    double flop = 2.0 * M * N * K;
    return flop / (ms * 1e-3) / 1e9;
}

int main() {
    struct Sz { std::size_t M, N, K; };
    std::vector<Sz> sizes = {
        {128, 128, 128},
        {256, 256, 256},
        {512, 512, 512},
        {1024, 1024, 1024},
    };

    printf("GEMM benchmark (naive vs optimized 1-thread vs optimized multi-thread)\n");
    printf("======================================================================\n");
    printf("%-16s %12s %12s %12s %10s\n", "size", "naive(ms)", "opt1T(ms)", "optMT(ms)", "speedup");
    printf("----------------------------------------------------------------------\n");

    for (auto s : sizes) {
        Tensor A = rand_tensor(s.M, s.K, 1);
        Tensor B = rand_tensor(s.K, s.N, 2);

        // 大矩阵朴素版很慢，迭代次数少些
        int iters = s.M >= 1024 ? 3 : (s.M >= 512 ? 5 : 20);

        auto r_naive = benchmark([&]{ volatile auto c = matmul2d(A, B); (void)c; }, iters, 2);
        auto r_1t    = benchmark([&]{ volatile auto c = gemm(A, B, false); (void)c; }, iters, 2);
        auto r_mt    = benchmark([&]{ volatile auto c = gemm(A, B, true); (void)c; }, iters, 2);

        char szbuf[32];
        std::snprintf(szbuf, sizeof(szbuf), "%zux%zux%zu", s.M, s.N, s.K);
        printf("%-16s %12.3f %12.3f %12.3f %9.1fx\n",
               szbuf, r_naive.min_ms, r_1t.min_ms, r_mt.min_ms,
               r_naive.min_ms / r_mt.min_ms);
    }

    printf("----------------------------------------------------------------------\n");
    printf("peak GFLOP/s (1024^3):\n");
    {
        Tensor A = rand_tensor(1024, 1024, 1);
        Tensor B = rand_tensor(1024, 1024, 2);
        auto r_naive = benchmark([&]{ volatile auto c = matmul2d(A, B); (void)c; }, 3, 1);
        auto r_mt    = benchmark([&]{ volatile auto c = gemm(A, B, true); (void)c; }, 5, 2);
        printf("  naive:    %7.2f GFLOP/s\n", gflops(1024,1024,1024, r_naive.min_ms));
        printf("  opt(MT):  %7.2f GFLOP/s\n", gflops(1024,1024,1024, r_mt.min_ms));
    }
    return 0;
}
