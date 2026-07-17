// ============================================================================
// core/gemm.h —— 优化矩阵乘（阶段 4 步骤 1，全项目性能核心）
// ============================================================================
// C[M,N] = A[M,K] @ B[K,N]，全部行主序、连续内存。
// 朴素版见 core/matmul.h（matmul2d），作为正确性 golden。
//
// 优化手段（见 docs/02-architecture-support.md）：
//   1. SIMD 微内核 4×8：一次算 C 的 4 行 × 8 列，用 4 个 f32x8 累加器。
//      内层 k 循环：B[k, j:j+8] 连续加载成一个向量，A[i,k] 广播成标量，
//      fma 累加。4 个累加器互相独立 → 填满 FMA 流水线，隐藏延迟（ILP）。
//   2. K 分块（Kc）：让 B 的一条列带留在 cache 里被复用。
//   3. 多线程：按 M 方向的行块用 parallel_for 分给多核。
//   4. 尾巴：M 非 4 倍数 / N 非 8 倍数的边界用标量回退，保证任意尺寸正确。
//
// 关于对齐：用 loadu/storeu（非对齐加载）——因为行 stride=N 可能非 8 倍数，
//   每行起点不保证 32 字节对齐。非对齐加载在现代 CPU 上代价很小。
// ============================================================================

#pragma once

#include "core/tensor.h"
#include "core/simd.h"
#include "core/threadpool.h"

#include <stdexcept>
#include <cstring>

namespace ttr {

namespace detail {

// 微内核：计算 C[i0:i0+MR, j0:j0+8] （MR≤4 行，正好 8 列）。
// 累加到 C（+=），K 维遍历 [k0,k1)。
template <int MR>
inline void micro_kernel_4x8(const float* A, const float* B, float* C,
                             std::size_t M, std::size_t N, std::size_t K,
                             std::size_t i0, std::size_t j0,
                             std::size_t k0, std::size_t k1) {
    f32x8 acc[4];
    // 载入 C 当前值（支持跨 K 块累加）
    for (int r = 0; r < MR; ++r) acc[r] = f32x8::loadu(C + (i0 + r) * N + j0);

    for (std::size_t k = k0; k < k1; ++k) {
        f32x8 b = f32x8::loadu(B + k * N + j0);          // B[k, j0:j0+8]
        for (int r = 0; r < MR; ++r) {
            f32x8 a = f32x8::broadcast(A[(i0 + r) * K + k]);  // A[i0+r, k]
            acc[r] = fma(a, b, acc[r]);
        }
    }
    for (int r = 0; r < MR; ++r) acc[r].storeu(C + (i0 + r) * N + j0);
}

// 标量回退：算 C[i0:i1, j0:j1] 的一个小块，K 维 [k0,k1)，累加。
inline void scalar_block(const float* A, const float* B, float* C,
                         std::size_t N, std::size_t K,
                         std::size_t i0, std::size_t i1,
                         std::size_t j0, std::size_t j1,
                         std::size_t k0, std::size_t k1) {
    for (std::size_t i = i0; i < i1; ++i) {
        for (std::size_t k = k0; k < k1; ++k) {
            float a = A[i * K + k];
            const float* brow = B + k * N;
            float* crow = C + i * N;
            for (std::size_t j = j0; j < j1; ++j) crow[j] += a * brow[j];
        }
    }
}

}  // namespace detail

// ----------------------------------------------------------------------------
// gemm: 优化矩阵乘。parallel 控制是否多线程。
// ----------------------------------------------------------------------------
inline Tensor gemm(const Tensor& A_in, const Tensor& B_in, bool parallel = true) {
    if (A_in.ndim() != 2 || B_in.ndim() != 2)
        throw std::runtime_error("gemm: 仅支持二维");
    if (A_in.shape()[1] != B_in.shape()[0])
        throw std::runtime_error("gemm: 内维不匹配");

    Tensor A = contiguous(A_in);
    Tensor B = contiguous(B_in);
    const std::size_t M = A.shape()[0], K = A.shape()[1], N = B.shape()[1];
    Tensor C = Tensor::zeros({M, N});

    const float* pa = A.data();
    const float* pb = B.data();
    float* pc = C.data();

    constexpr std::size_t MR = 4;         // 微内核行数
    constexpr std::size_t NR = 8;         // 微内核列数（= f32x8 宽度）
    constexpr std::size_t Kc = 256;       // K 分块（让 B 列带留 cache）

    const std::size_t M_main = (M / MR) * MR;   // 能被 MR 整除的行数
    const std::size_t N_main = (N / NR) * NR;   // 能被 NR 整除的列数

    // 处理一段行块 [mi_begin, mi_end)（按 MR 步进的块索引）的函数。
    auto process_row_blocks = [&](std::size_t mb_begin, std::size_t mb_end) {
        // K 分块：外层遍历 K 带，内层遍历 M/N 微内核块。
        for (std::size_t kk = 0; kk < K; kk += Kc) {
            std::size_t k1 = std::min(kk + Kc, K);
            for (std::size_t mb = mb_begin; mb < mb_end; ++mb) {
                std::size_t i0 = mb * MR;
                // 主体：8 列一块，走 SIMD 微内核
                for (std::size_t j0 = 0; j0 < N_main; j0 += NR) {
                    detail::micro_kernel_4x8<MR>(pa, pb, pc, M, N, K, i0, j0, kk, k1);
                }
                // N 尾巴列（不足 8）：标量
                if (N_main < N) {
                    detail::scalar_block(pa, pb, pc, N, K, i0, i0 + MR, N_main, N, kk, k1);
                }
            }
        }
    };

    const std::size_t num_row_blocks = M_main / MR;
    // 工作量阈值：只有总计算量足够大才多线程，否则线程调度开销盖过收益。
    // benchmark 实测：128³ 多线程反比单线程慢（0.7×），因为小矩阵开销占比高。
    // 这对本项目尤其重要——MNIST 的层就是小矩阵。阈值取 ~2 的 21 次方 FLOP。
    const std::size_t work = M * N * K;
    // benchmark 实测拐点在 128³(=2^21) 与 256³(=2^24) 之间：128³ 多线程反而慢，
    // 256³ 起多线程有收益。阈值取 2^23(~840万)，让 128³ 走单线程、256³+ 走多线程。
    constexpr std::size_t kParallelGemmThreshold = 1u << 23;
    if (parallel && num_row_blocks > 1 && work >= kParallelGemmThreshold) {
        // 按行块并行。每个行块内部串行跑（含 K 分块）。
        // 注意：不同行块写 C 的不同行，无写冲突。
        global_pool().parallel_for(0, num_row_blocks, [&](std::size_t mb) {
            process_row_blocks(mb, mb + 1);
        });
    } else {
        process_row_blocks(0, num_row_blocks);
    }

    // M 尾巴行（不足 MR）：标量，遍历全 K。
    if (M_main < M) {
        detail::scalar_block(pa, pb, pc, N, K, M_main, M, 0, N, 0, K);
    }

    return C;
}

}  // namespace ttr
