// ============================================================================
// core/pooling.h —— 池化 MaxPool / AvgPool（阶段 4 步骤 3）
// ============================================================================
// 池化对特征图做下采样，减小空间尺寸、增强平移不变性。
//   输入 x[N,C,H,W] → 输出 y[N,C,OH,OW]，OH=(H-K)/S+1（无 padding）。
//
// MaxPool：每个窗口取最大值。反向只把梯度传给最大值所在位置（记录 argmax）。
// AvgPool：每个窗口取均值。反向把梯度均分给窗口内所有位置（每个 /(K*K)）。
//
// 本文件写张量级前向/反向，接 autograd 在 nn 层做。
// ============================================================================

#pragma once

#include "core/tensor.h"

#include <limits>
#include <vector>
#include <stdexcept>

namespace ttr {

// MaxPool 前向：返回 y，并通过 argmax 输出每个输出元素对应的输入线性下标（反向用）。
inline Tensor maxpool2d_forward(const Tensor& x, std::size_t K, std::size_t S,
                                std::vector<std::size_t>& argmax) {
    if (x.ndim() != 4) throw std::runtime_error("maxpool: 需 [N,C,H,W]");
    const std::size_t N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    const std::size_t OH = (H - K) / S + 1, OW = (W - K) / S + 1;
    Tensor xc = contiguous(x);
    const float* px = xc.data();
    Tensor y({N, C, OH, OW});
    float* py = y.data();
    argmax.assign(N * C * OH * OW, 0);

    for (std::size_t n = 0; n < N; ++n)
        for (std::size_t c = 0; c < C; ++c)
            for (std::size_t oh = 0; oh < OH; ++oh)
                for (std::size_t ow = 0; ow < OW; ++ow) {
                    float best = -std::numeric_limits<float>::infinity();
                    std::size_t best_idx = 0;
                    for (std::size_t kh = 0; kh < K; ++kh)
                        for (std::size_t kw = 0; kw < K; ++kw) {
                            std::size_t ih = oh * S + kh, iw = ow * S + kw;
                            std::size_t idx = ((n * C + c) * H + ih) * W + iw;
                            if (px[idx] > best) { best = px[idx]; best_idx = idx; }
                        }
                    std::size_t oidx = ((n * C + c) * OH + oh) * OW + ow;
                    py[oidx] = best;
                    argmax[oidx] = best_idx;
                }
    return y;
}

// MaxPool 反向：dy → dx（只把梯度加到 argmax 记录的位置）。
inline Tensor maxpool2d_backward(const Tensor& dy, const std::vector<std::size_t>& argmax,
                                 const Shape& x_shape) {
    Tensor dx = Tensor::zeros(x_shape);
    float* pdx = dx.data();
    Tensor dyc = contiguous(dy);
    const float* pdy = dyc.data();
    for (std::size_t i = 0; i < dyc.numel(); ++i) pdx[argmax[i]] += pdy[i];
    return dx;
}

// AvgPool 前向。
inline Tensor avgpool2d_forward(const Tensor& x, std::size_t K, std::size_t S) {
    const std::size_t N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    const std::size_t OH = (H - K) / S + 1, OW = (W - K) / S + 1;
    Tensor xc = contiguous(x);
    const float* px = xc.data();
    Tensor y({N, C, OH, OW});
    float* py = y.data();
    const float inv = 1.0f / (K * K);
    for (std::size_t n = 0; n < N; ++n)
        for (std::size_t c = 0; c < C; ++c)
            for (std::size_t oh = 0; oh < OH; ++oh)
                for (std::size_t ow = 0; ow < OW; ++ow) {
                    float s = 0;
                    for (std::size_t kh = 0; kh < K; ++kh)
                        for (std::size_t kw = 0; kw < K; ++kw) {
                            std::size_t ih = oh * S + kh, iw = ow * S + kw;
                            s += px[((n * C + c) * H + ih) * W + iw];
                        }
                    py[((n * C + c) * OH + oh) * OW + ow] = s * inv;
                }
    return y;
}

// AvgPool 反向：dy → dx（梯度均分给窗口内每个位置）。
inline Tensor avgpool2d_backward(const Tensor& dy, const Shape& x_shape,
                                 std::size_t K, std::size_t S) {
    const std::size_t N = x_shape[0], C = x_shape[1], H = x_shape[2], W = x_shape[3];
    const std::size_t OH = (H - K) / S + 1, OW = (W - K) / S + 1;
    Tensor dx = Tensor::zeros(x_shape);
    float* pdx = dx.data();
    Tensor dyc = contiguous(dy);
    const float* pdy = dyc.data();
    const float inv = 1.0f / (K * K);
    for (std::size_t n = 0; n < N; ++n)
        for (std::size_t c = 0; c < C; ++c)
            for (std::size_t oh = 0; oh < OH; ++oh)
                for (std::size_t ow = 0; ow < OW; ++ow) {
                    float g = pdy[((n * C + c) * OH + oh) * OW + ow] * inv;
                    for (std::size_t kh = 0; kh < K; ++kh)
                        for (std::size_t kw = 0; kw < K; ++kw) {
                            std::size_t ih = oh * S + kh, iw = ow * S + kw;
                            pdx[((n * C + c) * H + ih) * W + iw] += g;
                        }
                }
    return dx;
}

}  // namespace ttr
