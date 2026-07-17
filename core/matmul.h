// ============================================================================
// core/matmul.h —— 矩阵乘（阶段 2：朴素实现，阶段 4 再做分块 SIMD GEMM）
// ============================================================================
// 深度学习 90% 的计算是矩阵乘。本阶段先写最朴素的三重循环版本，只求【正确】——
// 它是 MLP/Transformer 的核心，也是阶段 4 GEMM 优化的正确性基准（golden）。
//
// 只支持 2D：[M,K] @ [K,N] → [M,N]。要求输入连续（不连续先 contiguous）。
// ============================================================================

#pragma once

#include "core/tensor.h"

#include <stdexcept>

namespace ttr {

// 朴素矩阵乘 out[M,N] = A[M,K] @ B[K,N]
inline Tensor matmul2d(const Tensor& A_in, const Tensor& B_in) {
    if (A_in.ndim() != 2 || B_in.ndim() != 2) {
        throw std::runtime_error("matmul2d: 仅支持二维张量");
    }
    if (A_in.shape()[1] != B_in.shape()[0]) {
        throw std::runtime_error("matmul2d: 内维不匹配 (A 的列 != B 的行)");
    }
    // 保证连续，才能用裸指针按行主序访问
    Tensor A = contiguous(A_in);
    Tensor B = contiguous(B_in);

    const std::size_t M = A.shape()[0];
    const std::size_t K = A.shape()[1];
    const std::size_t N = B.shape()[1];

    Tensor out = Tensor::zeros({M, N});
    const float* pa = A.data();
    const float* pb = B.data();
    float* po = out.data();

    // 朴素三重循环。循环顺序 i-k-j：内层 j 连续访问 B 的一行和 out 的一行，
    // 对 cache 比 i-j-k 略友好（但仍是朴素版，阶段 4 才真正优化）。
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            float a = pa[i * K + k];
            const float* brow = pb + k * N;
            float* orow = po + i * N;
            for (std::size_t j = 0; j < N; ++j) {
                orow[j] += a * brow[j];
            }
        }
    }
    return out;
}

}  // namespace ttr
