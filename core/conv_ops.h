// ============================================================================
// core/conv_ops.h —— 卷积/池化/BN 的可微算子包装（阶段 4 步骤 5）
// ============================================================================
// 把张量级的 conv/pool/bn 前向反向（conv.h/pooling.h/batchnorm.h）包装成
// Variable 版可微算子，接入 autograd。用法与 autograd_ops.h 一致：
//   前向算 value + 建 Node + 记录 backward_fn（调张量级 backward 分发梯度）。
// ============================================================================

#pragma once

#include "core/autograd.h"
#include "core/conv.h"
#include "core/pooling.h"
#include "core/batchnorm.h"

#include <memory>
#include <vector>

namespace ttr {

// ----------------------------------------------------------------------------
// conv2d: x[N,Cin,H,W], W[Cout,Cin,KH,KW], b[Cout] → y[N,Cout,OH,OW]
// ----------------------------------------------------------------------------
inline Variable conv2d(const Variable& x, const Variable& W, const Variable& b,
                       const ConvParams& p) {
    Tensor y_val = conv2d_forward(x.value(), W.value(), b.value(), p);

    bool build = grad_enabled() && (x.requires_grad() || W.requires_grad() || b.requires_grad());
    if (!build) return Variable(std::move(y_val), false);

    auto out = std::make_shared<Node>(std::move(y_val), true);
    out->parents = {x.node(), W.node(), b.node()};
    NodePtr px = x.node(), pW = W.node(), pb = b.node();
    Tensor x_val = x.value(), W_val = W.value();
    out->backward_fn = [px, pW, pb, x_val, W_val, p](const Tensor& grad_out) {
        Tensor dx, dW, db;
        conv2d_backward(grad_out, x_val, W_val, p, dx, dW, db);
        detail::accumulate_grad(px, dx);
        detail::accumulate_grad(pW, dW);
        detail::accumulate_grad(pb, db);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// maxpool2d: x[N,C,H,W] → y[N,C,OH,OW]
// ----------------------------------------------------------------------------
inline Variable maxpool2d(const Variable& x, std::size_t K, std::size_t S) {
    auto argmax = std::make_shared<std::vector<std::size_t>>();
    Tensor y_val = maxpool2d_forward(x.value(), K, S, *argmax);

    if (!(grad_enabled() && x.requires_grad())) return Variable(std::move(y_val), false);

    auto out = std::make_shared<Node>(std::move(y_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    Shape x_shape = x.value().shape();
    out->backward_fn = [px, argmax, x_shape](const Tensor& grad_out) {
        Tensor dx = maxpool2d_backward(grad_out, *argmax, x_shape);
        detail::accumulate_grad(px, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// flatten: [N, C, H, W] → [N, C*H*W]（reshape，可微：反向 reshape 回去）
// ----------------------------------------------------------------------------
inline Variable flatten(const Variable& x) {
    const Shape& s = x.value().shape();
    std::size_t N = s[0];
    std::size_t rest = 1;
    for (std::size_t i = 1; i < s.size(); ++i) rest *= s[i];
    Tensor y_val = reshape(contiguous(x.value()), {N, rest});

    if (!(grad_enabled() && x.requires_grad())) return Variable(std::move(y_val), false);

    auto out = std::make_shared<Node>(std::move(y_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    Shape orig = x.value().shape();
    out->backward_fn = [px, orig](const Tensor& grad_out) {
        Tensor dx = reshape(contiguous(grad_out), orig);
        detail::accumulate_grad(px, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// batchnorm1d: x[N,C] → y[N,C]。state 由调用方（层）持有并跨步复用。
// ----------------------------------------------------------------------------
inline Variable batchnorm1d(const Variable& x, const Variable& gamma, const Variable& beta,
                            BatchNorm1dState& st, bool training) {
    Tensor y_val = batchnorm1d_forward(x.value(), gamma.value(), beta.value(), st, training);

    bool build = grad_enabled() && training &&
                 (x.requires_grad() || gamma.requires_grad() || beta.requires_grad());
    if (!build) return Variable(std::move(y_val), false);

    auto out = std::make_shared<Node>(std::move(y_val), true);
    out->parents = {x.node(), gamma.node(), beta.node()};
    NodePtr px = x.node(), pg = gamma.node(), pbeta = beta.node();
    Tensor gamma_val = gamma.value();
    // 复制反向所需缓存（st 会在下次前向被覆盖，这里快照）
    auto st_snapshot = std::make_shared<BatchNorm1dState>(st);
    out->backward_fn = [px, pg, pbeta, gamma_val, st_snapshot](const Tensor& grad_out) {
        Tensor dx, dg, db;
        batchnorm1d_backward(grad_out, gamma_val, *st_snapshot, dx, dg, db);
        detail::accumulate_grad(px, dx);
        detail::accumulate_grad(pg, dg);
        detail::accumulate_grad(pbeta, db);
    };
    return Variable(out);
}

}  // namespace ttr
