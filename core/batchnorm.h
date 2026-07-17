// ============================================================================
// core/batchnorm.h —— BatchNorm1d（阶段 4 步骤 4）
// ============================================================================
// 批归一化：对每个特征通道，在 batch 维度上归一化，稳定训练、加速收敛。
//   输入 x[N, C]，对每一列（通道 c）：
//     μ_c  = mean_n x[n,c]
//     σ²_c = var_n  x[n,c]
//     x̂    = (x - μ) / sqrt(σ² + eps)
//     y    = γ * x̂ + β        （γ、β 是可学习的缩放/平移参数）
//
// 训练 vs 推理（两套行为）：
//   训练：用当前 batch 的 μ/σ² 归一化；同时用滑动平均更新 running_mean/var。
//   推理：用累积的 running_mean/var（不依赖 batch，保证单样本也能推理）。
//
// 反向传播（Ioffe & Szegedy 2015 的化简形式）：
//   因为 μ、σ² 都依赖所有 x[n]，梯度要穿过它们。对每个通道 c：
//     令 N = batch, x̂ = (x-μ)/√(σ²+eps)
//     dβ = Σ_n dy[n]
//     dγ = Σ_n dy[n]·x̂[n]
//     dx̂[n] = dy[n]·γ
//     dx[n] = (1/(N·√(σ²+eps))) · (N·dx̂[n] - Σ dx̂ - x̂[n]·Σ(dx̂·x̂))
//
// 本文件写张量级前向/反向 + 运行统计量管理，接 autograd 在 nn 层做。
// ============================================================================

#pragma once

#include "core/tensor.h"

#include <cmath>
#include <vector>
#include <stdexcept>

namespace ttr {

// BatchNorm1d 的持久状态（运行统计量 + 缓存的反向所需量）。
struct BatchNorm1dState {
    std::size_t C = 0;
    float eps = 1e-5f;
    float momentum = 0.1f;                 // 滑动平均动量（running = (1-m)*running + m*batch）
    std::vector<float> running_mean;       // [C]
    std::vector<float> running_var;        // [C]

    // 反向所需缓存（前向训练时填）
    std::vector<float> cache_xhat;         // [N*C] 归一化后
    std::vector<float> cache_std;          // [C] sqrt(var+eps)
    std::size_t cache_N = 0;

    void init(std::size_t channels, float eps_ = 1e-5f, float momentum_ = 0.1f) {
        C = channels; eps = eps_; momentum = momentum_;
        running_mean.assign(C, 0.0f);
        running_var.assign(C, 1.0f);
    }
};

// 前向。training=true 用 batch 统计量并更新 running；false 用 running。
inline Tensor batchnorm1d_forward(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                                  BatchNorm1dState& st, bool training) {
    if (x.ndim() != 2) throw std::runtime_error("batchnorm1d: 需 [N,C]");
    const std::size_t N = x.shape()[0], C = x.shape()[1];
    if (C != st.C) throw std::runtime_error("batchnorm1d: 通道数与 state 不符");
    Tensor xc = contiguous(x);
    const float* px = xc.data();
    const float* pg = gamma.data();
    const float* pb = beta.data();

    Tensor y({N, C});
    float* py = y.data();

    if (training) {
        st.cache_xhat.assign(N * C, 0.0f);
        st.cache_std.assign(C, 0.0f);
        st.cache_N = N;
        for (std::size_t c = 0; c < C; ++c) {
            // 均值
            float mean = 0.0f;
            for (std::size_t n = 0; n < N; ++n) mean += px[n * C + c];
            mean /= N;
            // 方差
            float var = 0.0f;
            for (std::size_t n = 0; n < N; ++n) { float d = px[n * C + c] - mean; var += d * d; }
            var /= N;
            float std_ = std::sqrt(var + st.eps);
            st.cache_std[c] = std_;
            // 归一化 + 缩放平移
            for (std::size_t n = 0; n < N; ++n) {
                float xhat = (px[n * C + c] - mean) / std_;
                st.cache_xhat[n * C + c] = xhat;
                py[n * C + c] = pg[c] * xhat + pb[c];
            }
            // 更新运行统计量
            st.running_mean[c] = (1 - st.momentum) * st.running_mean[c] + st.momentum * mean;
            st.running_var[c]  = (1 - st.momentum) * st.running_var[c]  + st.momentum * var;
        }
    } else {
        // 推理：用 running 统计量
        for (std::size_t c = 0; c < C; ++c) {
            float std_ = std::sqrt(st.running_var[c] + st.eps);
            for (std::size_t n = 0; n < N; ++n) {
                float xhat = (px[n * C + c] - st.running_mean[c]) / std_;
                py[n * C + c] = pg[c] * xhat + pb[c];
            }
        }
    }
    return y;
}

// 反向（仅训练模式有意义）。输出 dx, dgamma, dbeta。
inline void batchnorm1d_backward(const Tensor& dy, const Tensor& gamma,
                                 const BatchNorm1dState& st,
                                 Tensor& dx, Tensor& dgamma, Tensor& dbeta) {
    const std::size_t N = st.cache_N, C = st.C;
    Tensor dyc = contiguous(dy);
    const float* pdy = dyc.data();
    const float* pg = gamma.data();
    const float* pxhat = st.cache_xhat.data();

    dx = Tensor::zeros({N, C});
    dgamma = Tensor::zeros({C});
    dbeta = Tensor::zeros({C});
    float* pdx = dx.data();
    float* pdg = dgamma.data();
    float* pdb = dbeta.data();

    for (std::size_t c = 0; c < C; ++c) {
        float std_ = st.cache_std[c];
        // dβ = Σ dy;  dγ = Σ dy·x̂
        float sum_dy = 0.0f, sum_dy_xhat = 0.0f;
        for (std::size_t n = 0; n < N; ++n) {
            float dyv = pdy[n * C + c];
            sum_dy += dyv;
            sum_dy_xhat += dyv * pxhat[n * C + c];
        }
        pdb[c] = sum_dy;
        pdg[c] = sum_dy_xhat;
        // dx̂ = dy·γ；dx = (1/(N·std)) (N·dx̂ - Σdx̂ - x̂·Σ(dx̂·x̂))
        // 注意 Σdx̂ = γ·Σdy, Σ(dx̂·x̂) = γ·Σ(dy·x̂)
        float g = pg[c];
        float sum_dxhat = g * sum_dy;
        float sum_dxhat_xhat = g * sum_dy_xhat;
        float inv = 1.0f / (N * std_);
        for (std::size_t n = 0; n < N; ++n) {
            float dxhat = g * pdy[n * C + c];
            float xhat = pxhat[n * C + c];
            pdx[n * C + c] = inv * (N * dxhat - sum_dxhat - xhat * sum_dxhat_xhat);
        }
    }
}

}  // namespace ttr
