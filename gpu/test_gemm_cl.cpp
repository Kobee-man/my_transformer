// ============================================================================
// gpu/test_gemm_cl.cpp —— GPU GEMM 对拍 CPU（正确性验证）
// ============================================================================
// 铁律"先做对再做快"：GPU kernel 必须先和 CPU 的 matmul2d 对拍一致，再谈性能。
// 用多种尺寸（含非 TS 倍数的边界）随机矩阵对比，最大绝对/相对误差应在 float 容差内。
// ============================================================================

#include "gpu/gemm_cl.h"
#include "core/tensor.h"
#include "core/matmul.h"

#include <cstdio>
#include <random>
#include <cmath>
#include <vector>

using namespace ttr;

static Tensor rand_mat(std::size_t r, std::size_t c, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    Tensor t({r, c});
    for (std::size_t i = 0; i < t.numel(); ++i) t.data()[i] = d(rng);
    return t;
}

int main() {
    try {
        cl::Device dev;
        printf("GPU: %s\n", dev.name().c_str());
        cl::GpuGemm gemm(dev);

        struct Sz { int M, N, K; };
        std::vector<Sz> sizes = {
            {16, 16, 16}, {32, 48, 64}, {17, 31, 23},   // 含非 16 倍数的边界
            {128, 128, 128}, {100, 200, 150}, {256, 256, 256}
        };

        bool all_ok = true;
        for (auto s : sizes) {
            Tensor A = rand_mat(s.M, s.K, 1);
            Tensor B = rand_mat(s.K, s.N, 2);
            Tensor cpu = matmul2d(A, B);   // golden

            auto compare = [&](const Tensor& g) {
                float mr = 0.0f;
                for (std::size_t i = 0; i < cpu.numel(); ++i) {
                    float diff = std::fabs(g.data()[i] - cpu.data()[i]);
                    float denom = std::max(1.0f, std::fabs(cpu.data()[i]));
                    mr = std::max(mr, diff / denom);
                }
                return mr;
            };

            Tensor gpu_tiled = Tensor::zeros({(std::size_t)s.M, (std::size_t)s.N});
            gemm.run(A.data(), B.data(), s.M, s.N, s.K, gpu_tiled.data());
            float rel_tiled = compare(gpu_tiled);

            Tensor gpu_reg = Tensor::zeros({(std::size_t)s.M, (std::size_t)s.N});
            gemm.run_reg(A.data(), B.data(), s.M, s.N, s.K, gpu_reg.data());
            float rel_reg = compare(gpu_reg);

            bool ok = rel_tiled < 1e-4f && rel_reg < 1e-4f;
            all_ok = all_ok && ok;
            printf("  [%s] %dx%dx%d  tiled rel=%.2e  reg rel=%.2e\n",
                   ok ? "OK" : "FAIL", s.M, s.N, s.K, rel_tiled, rel_reg);
        }

        if (all_ok) { printf("\n=== GPU GEMM 与 CPU 对拍一致 ===\n"); return 0; }
        printf("\n!!! 有尺寸不一致 !!!\n"); return 1;
    } catch (const std::exception& e) {
        printf("异常: %s\n", e.what());
        return 1;
    }
}
