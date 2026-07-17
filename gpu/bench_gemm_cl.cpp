// ============================================================================
// gpu/bench_gemm_cl.cpp —— GPU GEMM vs CPU GEMM 性能对比
// ============================================================================
// 铁律"数据说话"。对比三条：
//   CPU 优化 GEMM（core/gemm.h，AVX2+分块+多线程）
//   GPU 纯计算（buffer 已在显存，只测 kernel）—— GPU 的算力上限
//   GPU 端到端（含 host<->device 传输）—— 实际使用时的耗时
//
// 分离"纯计算"和"端到端"很关键：小矩阵时 PCIe 传输会盖过 GPU 的算力优势，
// 这正是"GPU 不是万能加速"的真实教训——数据说话。
// ============================================================================

#include "gpu/gemm_cl.h"
#include "core/tensor.h"
#include "core/gemm.h"
#include "core/timer.h"

#include <cstdio>
#include <random>
#include <vector>
#include <functional>

using namespace ttr;

static Tensor rand_mat(std::size_t r, std::size_t c, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    Tensor t({r, c});
    for (std::size_t i = 0; i < t.numel(); ++i) t.data()[i] = d(rng);
    return t;
}

static double gflops(int M, int N, int K, double ms) {
    return (2.0 * M * N * K) / (ms * 1e-3) / 1e9;
}

// 简易计时：跑 iters 次取最小值（最干净）。
static double bench_min_ms(const std::function<void()>& fn, int iters, int warmup) {
    for (int i = 0; i < warmup; ++i) fn();
    double best = 1e30;
    for (int i = 0; i < iters; ++i) {
        long long t0 = now_ns();
        fn();
        double ms = (now_ns() - t0) / 1.0e6;
        if (ms < best) best = ms;
    }
    return best;
}

int main() {
    try {
        cl::Device dev;
        printf("GPU: %s\n", dev.name().c_str());
        cl::GpuGemm gpu(dev);

        printf("\nGEMM: CPU(AVX2+MT) vs GPU(compute-only) vs GPU(end-to-end incl. transfer)\n");
        printf("==========================================================================\n");
        printf("%-10s %14s %16s %16s %14s\n",
               "size", "CPU(GFLOP/s)", "GPU-comp(GFLOP/s)", "GPU-e2e(GFLOP/s)", "comp speedup");
        printf("--------------------------------------------------------------------------\n");

        std::vector<int> ns = {128, 256, 512, 1024, 2048};
        for (int n : ns) {
            int M = n, N = n, K = n;
            Tensor A = rand_mat(M, K, 1);
            Tensor B = rand_mat(K, N, 2);
            Tensor C = Tensor::zeros({(std::size_t)M, (std::size_t)N});

            int iters = n >= 1024 ? 5 : 20;

            // CPU 优化 GEMM
            double cpu_ms = bench_min_ms([&]{ volatile auto c = gemm(A, B, true); (void)c; }, iters, 2);

            // GPU 端到端（含传输）
            double gpu_e2e_ms = bench_min_ms([&]{ gpu.run(A.data(), B.data(), M, N, K, C.data()); }, iters, 2);

            // GPU 纯计算：buffer 预上传，只测 kernel + finish
            size_t bA = (size_t)M*K*4, bB = (size_t)K*N*4, bC = (size_t)M*N*4;
            cl::Buffer bufA(dev, bA, TTR_CL_MEM_READ_ONLY);
            cl::Buffer bufB(dev, bB, TTR_CL_MEM_READ_ONLY);
            cl::Buffer bufC(dev, bC, TTR_CL_MEM_WRITE_ONLY);
            bufA.write(A.data(), bA); bufB.write(B.data(), bB);
            double gpu_comp_ms = bench_min_ms([&]{
                gpu.dispatch(bufA, bufB, bufC, M, N, K); dev.finish();
            }, iters, 3);

            printf("%-10d %14.1f %16.1f %16.1f %13.1fx\n",
                   n, gflops(M,N,K,cpu_ms), gflops(M,N,K,gpu_comp_ms),
                   gflops(M,N,K,gpu_e2e_ms), cpu_ms / gpu_comp_ms);
        }
        printf("--------------------------------------------------------------------------\n");
        printf("note: GPU-comp = kernel only (data already on device);\n");
        printf("      GPU-e2e includes host<->device PCIe transfer each call.\n");
        return 0;
    } catch (const std::exception& e) {
        printf("异常: %s\n", e.what());
        return 1;
    }
}
