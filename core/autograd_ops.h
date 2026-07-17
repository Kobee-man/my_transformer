// ============================================================================
// core/autograd_ops.h —— 可微算子（阶段 2 步骤 1 起）
// ============================================================================
// 每个可微算子做两件事：
//   1. 前向：算出 value。
//   2. 若开启梯度且有输入需要梯度：建一个新 Node，记录 parents 和 backward_fn。
//      backward_fn 接收本节点的上游梯度 grad_out，按链式法则把贡献【累加】给父节点。
//
// 本文件先实现打通机制的三个算子：add / mul / sum。
//   - add:  out = a + b        ∂out/∂a = 1,      ∂out/∂b = 1
//           → grad_a += grad_out;  grad_b += grad_out
//   - mul:  out = a * b (逐元素) ∂out/∂a = b,     ∂out/∂b = a
//           → grad_a += grad_out * b;  grad_b += grad_out * a
//   - sum:  out = Σ a          ∂out/∂a[i] = 1
//           → grad_a += broadcast(grad_out) （标量梯度广播回 a 的形状）
//
// 更多算子（matmul/relu/mse...）在步骤 3 追加。
// ============================================================================

#pragma once

#include "core/autograd.h"
#include "core/elementwise.h"
#include "core/reduce.h"
#include "core/matmul.h"
#include "core/broadcast.h"

namespace ttr {

// 判断是否需要为这次运算建图：全局开关开 且 至少一个输入 requires_grad。
inline bool should_build_graph(const Variable& a, const Variable& b) {
    return grad_enabled() && (a.requires_grad() || b.requires_grad());
}
inline bool should_build_graph(const Variable& a) {
    return grad_enabled() && a.requires_grad();
}

// ----------------------------------------------------------------------------
// add: out = a + b（同形状）
// ----------------------------------------------------------------------------
inline Variable add(const Variable& a, const Variable& b) {
    Tensor out_val = add(a.value(), b.value());   // 复用张量层的 add

    if (!should_build_graph(a, b)) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {a.node(), b.node()};
    NodePtr pa = a.node(), pb = b.node();
    out->backward_fn = [pa, pb](const Tensor& grad_out) {
        // ∂out/∂a = 1, ∂out/∂b = 1 → 两个父节点都直接加 grad_out
        detail::accumulate_grad(pa, grad_out);
        detail::accumulate_grad(pb, grad_out);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// mul: out = a * b（逐元素，同形状）
// ----------------------------------------------------------------------------
inline Variable mul(const Variable& a, const Variable& b) {
    Tensor out_val = mul(a.value(), b.value());

    if (!should_build_graph(a, b)) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {a.node(), b.node()};
    NodePtr pa = a.node(), pb = b.node();
    // 反向要用到前向的 a、b 值，捕获它们（拷贝张量是浅拷贝，共享内存，便宜）。
    Tensor a_val = a.value(), b_val = b.value();
    out->backward_fn = [pa, pb, a_val, b_val](const Tensor& grad_out) {
        // ∂out/∂a = b → grad_a += grad_out * b
        detail::accumulate_grad(pa, mul(grad_out, b_val));
        // ∂out/∂b = a → grad_b += grad_out * a
        detail::accumulate_grad(pb, mul(grad_out, a_val));
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// sum_all: out = Σ a → 标量（存成 [1]）
//   ∂out/∂a[i] = 1，所以 grad_a[i] += grad_out（标量），即把标量广播回 a 形状。
// ----------------------------------------------------------------------------
inline Variable sum(const Variable& a) {
    float s = sum_all(a.value());
    Tensor out_val = Tensor::from_data({1}, {s});

    if (!should_build_graph(a)) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {a.node()};
    NodePtr pa = a.node();
    Shape a_shape = a.value().shape();
    out->backward_fn = [pa, a_shape](const Tensor& grad_out) {
        // grad_out 是 [1]，取其标量值，广播成 a 形状的全常数张量加上去。
        float g = grad_out.data()[0];
        Tensor delta = Tensor::full(a_shape, g);
        detail::accumulate_grad(pa, delta);
    };
    return Variable(out);
}

// 运算符重载（Variable 版）
inline Variable operator+(const Variable& a, const Variable& b) { return add(a, b); }
inline Variable operator*(const Variable& a, const Variable& b) { return mul(a, b); }

// ----------------------------------------------------------------------------
// matmul: out[M,N] = A[M,K] @ B[K,N]
//   反向（链式法则，矩阵微分标准结论）：
//     dA = dOut @ Bᵀ      形状 [M,N]@[N,K] = [M,K] ✓
//     dB = Aᵀ @ dOut      形状 [K,M]@[M,N] = [K,N] ✓
// ----------------------------------------------------------------------------
inline Variable matmul(const Variable& a, const Variable& b) {
    Tensor out_val = matmul2d(a.value(), b.value());

    if (!should_build_graph(a, b)) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {a.node(), b.node()};
    NodePtr pa = a.node(), pb = b.node();
    Tensor a_val = a.value(), b_val = b.value();
    out->backward_fn = [pa, pb, a_val, b_val](const Tensor& grad_out) {
        // dA = dOut @ Bᵀ
        Tensor bT = contiguous(transpose(b_val, 0, 1));
        detail::accumulate_grad(pa, matmul2d(grad_out, bT));
        // dB = Aᵀ @ dOut
        Tensor aT = contiguous(transpose(a_val, 0, 1));
        detail::accumulate_grad(pb, matmul2d(aT, grad_out));
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// add_bias: out[M,N] = x[M,N] + b[N]（b 广播到每一行）
//   反向：
//     dx = dOut（形状不变）
//     db[j] = Σ_i dOut[i,j]（对 batch 维求和，因为 b 被复用到每一行）
// ----------------------------------------------------------------------------
inline Variable add_bias(const Variable& x, const Variable& b) {
    // 前向：广播加
    Tensor out_val = add_b(x.value(), b.value());

    if (!should_build_graph(x, b)) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node(), b.node()};
    NodePtr px = x.node(), pb = b.node();
    Shape x_shape = x.value().shape();
    out->backward_fn = [px, pb, x_shape](const Tensor& grad_out) {
        // dx = dOut
        detail::accumulate_grad(px, grad_out);
        // db[j] = Σ_i dOut[i,j] —— 沿 axis=0（batch）求和
        Tensor db = sum(grad_out, 0);   // [M,N] → [N]
        detail::accumulate_grad(pb, db);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// relu: out = max(0, x)
//   反向：dx = dOut * (x > 0 ? 1 : 0)  —— 掩码：正的位置传梯度，非正位置截断。
// ----------------------------------------------------------------------------
inline Variable relu(const Variable& x) {
    Tensor out_val = relu(x.value());   // 复用张量层 relu

    if (!should_build_graph(x)) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    Tensor x_val = x.value();
    out->backward_fn = [px, x_val](const Tensor& grad_out) {
        // 构造掩码梯度：x>0 处保留 grad_out，否则 0
        Tensor dx(x_val.shape());
        const float* pg = grad_out.data();
        const float* pxv = x_val.data();
        float* pd = dx.data();
        const std::size_t n = x_val.numel();
        for (std::size_t i = 0; i < n; ++i) pd[i] = pxv[i] > 0.0f ? pg[i] : 0.0f;
        detail::accumulate_grad(px, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// sub: out = a - b（逐元素，同形状）
//   ∂out/∂a = 1, ∂out/∂b = -1 → grad_a += grad_out; grad_b -= grad_out
// ----------------------------------------------------------------------------
inline Variable sub(const Variable& a, const Variable& b) {
    Tensor out_val = sub(a.value(), b.value());
    if (!should_build_graph(a, b)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {a.node(), b.node()};
    NodePtr pa = a.node(), pb = b.node();
    out->backward_fn = [pa, pb](const Tensor& grad_out) {
        detail::accumulate_grad(pa, grad_out);
        detail::accumulate_grad(pb, neg(grad_out));   // -grad_out
    };
    return Variable(out);
}
inline Variable operator-(const Variable& a, const Variable& b) { return sub(a, b); }

// ----------------------------------------------------------------------------
// tanh: out = tanh(x)
//   反向：dx = dOut * (1 - tanh(x)²) = dOut * (1 - out²)（用前向输出算，省重算）
// ----------------------------------------------------------------------------
inline Variable tanh(const Variable& x) {
    Tensor out_val = tanh_(x.value());
    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    Tensor y = out->value;   // 前向输出 tanh(x)，反向要用
    out->backward_fn = [px, y](const Tensor& grad_out) {
        // dx = grad_out * (1 - y²)
        Tensor dx(y.shape());
        const float* pg = grad_out.data();
        const float* py = y.data();
        float* pd = dx.data();
        const std::size_t n = y.numel();
        for (std::size_t i = 0; i < n; ++i) pd[i] = pg[i] * (1.0f - py[i] * py[i]);
        detail::accumulate_grad(px, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// sigmoid: out = σ(x) = 1/(1+e^-x)
//   反向：dx = dOut * σ(x)·(1-σ(x)) = dOut * out·(1-out)（用前向输出算）
// ----------------------------------------------------------------------------
inline Variable sigmoid(const Variable& x) {
    Tensor out_val = sigmoid_(x.value());
    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    Tensor y = out->value;
    out->backward_fn = [px, y](const Tensor& grad_out) {
        // dx = grad_out * y * (1 - y)
        Tensor dx(y.shape());
        const float* pg = grad_out.data();
        const float* py = y.data();
        float* pd = dx.data();
        const std::size_t n = y.numel();
        for (std::size_t i = 0; i < n; ++i) pd[i] = pg[i] * py[i] * (1.0f - py[i]);
        detail::accumulate_grad(px, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// slice_cols: 从 2D 张量 x[N, C] 切出列区间 [c0, c0+width) → out[N, width]
//   LSTM/GRU 门融合的关键：一次大 GEMM 出 [N, 4H]，再切出各门的 [N, H]。
//   反向：把 grad_out 写回 x 对应列区间，其余列梯度为 0。
// ----------------------------------------------------------------------------
inline Variable slice_cols(const Variable& x, std::size_t c0, std::size_t width) {
    const Tensor& xv = x.value();
    if (xv.ndim() != 2) throw std::runtime_error("slice_cols: 需二维 [N,C]");
    const std::size_t N = xv.shape()[0];
    const std::size_t C = xv.shape()[1];
    if (c0 + width > C) throw std::runtime_error("slice_cols: 列区间越界");

    // 前向：拷出连续的 [N, width]。
    Tensor out_val({N, width});
    {
        const Tensor xc = contiguous(xv);
        const float* px = xc.data();
        float* po = out_val.data();
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < width; ++j)
                po[i * width + j] = px[i * C + (c0 + j)];
    }

    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px_node = x.node();
    out->backward_fn = [px_node, N, C, c0, width](const Tensor& grad_out) {
        // dx[i, c0+j] = grad_out[i,j]，其余列 0。
        Tensor dx = Tensor::zeros({N, C});
        const Tensor gc = contiguous(grad_out);
        const float* pg = gc.data();
        float* pd = dx.data();
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < width; ++j)
                pd[i * C + (c0 + j)] = pg[i * width + j];
        detail::accumulate_grad(px_node, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// slice_rows: 从 2D 张量 x[N,C] 切出行区间 [r0, r0+height) → out[height, C]
//   batched attention 用：从摊平的 [B*T, D] 里切出第 b 条序列的 [T, D]。
//   反向：把 grad_out 写回 x 对应行区间，其余行梯度为 0。
// ----------------------------------------------------------------------------
inline Variable slice_rows(const Variable& x, std::size_t r0, std::size_t height) {
    const Tensor& xv = x.value();
    if (xv.ndim() != 2) throw std::runtime_error("slice_rows: 需二维 [N,C]");
    const std::size_t N = xv.shape()[0];
    const std::size_t C = xv.shape()[1];
    if (r0 + height > N) throw std::runtime_error("slice_rows: 行区间越界");

    const Tensor xc = contiguous(xv);
    Tensor out_val({height, C});
    {
        const float* px = xc.data();
        float* po = out_val.data();
        for (std::size_t i = 0; i < height * C; ++i) po[i] = px[r0 * C + i];
    }

    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px_node = x.node();
    out->backward_fn = [px_node, N, C, r0, height](const Tensor& grad_out) {
        Tensor dx = Tensor::zeros({N, C});
        const Tensor gc = contiguous(grad_out);
        const float* pg = gc.data();
        float* pd = dx.data();
        for (std::size_t i = 0; i < height * C; ++i) pd[r0 * C + i] = pg[i];
        detail::accumulate_grad(px_node, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// concat_rows: 沿行拼接一组 2D 张量 [H_i, C] → [ΣH_i, C]（各输入列数相同）
//   反向：把 grad_out 按行区间切回各输入。（把各 batch 的 attention 输出堆回去）
// ----------------------------------------------------------------------------
inline Variable concat_rows(const std::vector<Variable>& xs) {
    if (xs.empty()) throw std::runtime_error("concat_rows: 空输入");
    const std::size_t C = xs[0].value().shape()[1];
    std::size_t Ntot = 0;
    std::vector<std::size_t> heights;
    for (const Variable& v : xs) {
        if (v.value().ndim() != 2 || v.value().shape()[1] != C)
            throw std::runtime_error("concat_rows: 列数不一致");
        heights.push_back(v.value().shape()[0]);
        Ntot += v.value().shape()[0];
    }

    Tensor out_val({Ntot, C});
    {
        float* po = out_val.data();
        std::size_t row = 0;
        for (const Variable& v : xs) {
            const Tensor vc = contiguous(v.value());
            const float* pv = vc.data();
            std::size_t h = v.value().shape()[0];
            for (std::size_t i = 0; i < h * C; ++i) po[row * C + i] = pv[i];
            row += h;
        }
    }

    bool build = grad_enabled();
    if (build) { bool any = false; for (const Variable& v : xs) any = any || v.requires_grad(); build = any; }
    if (!build) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    std::vector<NodePtr> pars;
    for (const Variable& v : xs) pars.push_back(v.node());
    out->parents = pars;
    out->backward_fn = [pars, heights, C](const Tensor& grad_out) {
        const Tensor gc = contiguous(grad_out);
        const float* pg = gc.data();
        std::size_t row = 0;
        for (std::size_t k = 0; k < pars.size(); ++k) {
            std::size_t h = heights[k];
            Tensor dpart({h, C});
            float* pd = dpart.data();
            for (std::size_t i = 0; i < h * C; ++i) pd[i] = pg[row * C + i];
            detail::accumulate_grad(pars[k], dpart);
            row += h;
        }
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// concat_cols: 沿列拼接一组 2D 张量 [N,C_i] → [N, ΣC_i]
//   反向：把 grad_out 按列区间切回各输入。（RNN cell 里拼 [x, h] 用）
// ----------------------------------------------------------------------------
inline Variable concat_cols(const std::vector<Variable>& xs) {
    if (xs.empty()) throw std::runtime_error("concat_cols: 空输入");
    const std::size_t N = xs[0].value().shape()[0];
    std::size_t Ctot = 0;
    std::vector<std::size_t> widths;
    for (const Variable& v : xs) {
        if (v.value().ndim() != 2 || v.value().shape()[0] != N)
            throw std::runtime_error("concat_cols: 形状不一致");
        widths.push_back(v.value().shape()[1]);
        Ctot += v.value().shape()[1];
    }

    Tensor out_val({N, Ctot});
    {
        float* po = out_val.data();
        std::size_t col = 0;
        for (const Variable& v : xs) {
            const Tensor vc = contiguous(v.value());
            const float* pv = vc.data();
            std::size_t w = v.value().shape()[1];
            for (std::size_t i = 0; i < N; ++i)
                for (std::size_t j = 0; j < w; ++j)
                    po[i * Ctot + (col + j)] = pv[i * w + j];
            col += w;
        }
    }

    bool build = grad_enabled();
    if (build) { bool any = false; for (const Variable& v : xs) any = any || v.requires_grad(); build = any; }
    if (!build) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    std::vector<NodePtr> pars;
    for (const Variable& v : xs) pars.push_back(v.node());
    out->parents = pars;
    out->backward_fn = [pars, widths, N, Ctot](const Tensor& grad_out) {
        const Tensor gc = contiguous(grad_out);
        const float* pg = gc.data();
        std::size_t col = 0;
        for (std::size_t k = 0; k < pars.size(); ++k) {
            std::size_t w = widths[k];
            Tensor dpart({N, w});
            float* pd = dpart.data();
            for (std::size_t i = 0; i < N; ++i)
                for (std::size_t j = 0; j < w; ++j)
                    pd[i * w + j] = pg[i * Ctot + (col + j)];
            detail::accumulate_grad(pars[k], dpart);
            col += w;
        }
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// mse_loss: L = mean( (pred - target)² )  —— target 当常量（不需要梯度）
//   反向：dPred = 2/N * (pred - target)
// ----------------------------------------------------------------------------
inline Variable mse_loss(const Variable& pred, const Tensor& target) {
    const std::size_t n = pred.value().numel();
    // 前向
    Tensor diff = sub(pred.value(), target);   // 张量层 sub（同形状）
    float loss = 0.0f;
    { const float* pd = diff.data(); for (std::size_t i = 0; i < n; ++i) loss += pd[i] * pd[i]; }
    loss /= static_cast<float>(n);
    Tensor out_val = Tensor::from_data({1}, {loss});

    if (!should_build_graph(pred)) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {pred.node()};
    NodePtr pp = pred.node();
    Tensor pred_val = pred.value(), tgt = target;
    out->backward_fn = [pp, pred_val, tgt, n](const Tensor& grad_out) {
        // dPred = 2/N * (pred - target) * grad_out(标量)
        float g = grad_out.data()[0];
        float scale = 2.0f * g / static_cast<float>(n);
        Tensor dp(pred_val.shape());
        const float* ppv = pred_val.data();
        const float* pt = tgt.data();
        float* pd = dp.data();
        for (std::size_t i = 0; i < n; ++i) pd[i] = scale * (ppv[i] - pt[i]);
        detail::accumulate_grad(pp, dp);
    };
    return Variable(out);
}

// ============================================================================
// 阶段 6（Transformer）需要的可微算子：softmax / scale / transpose2d / reshape_to
// ============================================================================

// ----------------------------------------------------------------------------
// scale: out = x * s（标量常数），s 不需要梯度。用于 QKᵀ/√d。
//   反向：dx = dOut * s
// ----------------------------------------------------------------------------
inline Variable scale(const Variable& x, float s) {
    Tensor out_val = mul_scalar(x.value(), s);
    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    out->backward_fn = [px, s](const Tensor& grad_out) {
        detail::accumulate_grad(px, mul_scalar(grad_out, s));
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// softmax_lastdim: 沿最后一维做 softmax，输入任意 [..., C]（按 2D [rows, C] 处理）。
//   数值稳定：每行先减 max 再 exp。
//   反向（标准结论）：给定上游 dY，dX_i = y_i * (dY_i - Σ_j dY_j·y_j)
//     即 dX = y ⊙ (dY − rowsum(dY⊙y))。用前向输出 y 算，无需重算 exp。
// ----------------------------------------------------------------------------
inline Variable softmax_lastdim(const Variable& x) {
    const Tensor& xv = x.value();
    if (xv.ndim() < 1) throw std::runtime_error("softmax: 需至少 1 维");
    const Tensor xc = contiguous(xv);
    const std::size_t C = xc.shape()[xc.ndim() - 1];
    const std::size_t rows = xc.numel() / C;

    Tensor out_val(xc.shape());
    {
        const float* px = xc.data();
        float* po = out_val.data();
        for (std::size_t r = 0; r < rows; ++r) {
            const float* row = px + r * C;
            float* orow = po + r * C;
            float m = row[0];
            for (std::size_t c = 1; c < C; ++c) if (row[c] > m) m = row[c];
            float sum = 0.0f;
            for (std::size_t c = 0; c < C; ++c) { orow[c] = std::exp(row[c] - m); sum += orow[c]; }
            float inv = 1.0f / sum;
            for (std::size_t c = 0; c < C; ++c) orow[c] *= inv;
        }
    }

    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px_node = x.node();
    Tensor y = out->value;   // 前向输出，反向要用
    out->backward_fn = [px_node, y, rows, C](const Tensor& grad_out) {
        const Tensor gc = contiguous(grad_out);
        Tensor dx(y.shape());
        const float* py = y.data();
        const float* pg = gc.data();
        float* pd = dx.data();
        for (std::size_t r = 0; r < rows; ++r) {
            const float* yrow = py + r * C;
            const float* grow = pg + r * C;
            float* drow = pd + r * C;
            // dot = Σ_j dY_j · y_j
            float dot = 0.0f;
            for (std::size_t c = 0; c < C; ++c) dot += grow[c] * yrow[c];
            // dX_i = y_i · (dY_i − dot)
            for (std::size_t c = 0; c < C; ++c) drow[c] = yrow[c] * (grow[c] - dot);
        }
        detail::accumulate_grad(px_node, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// transpose2d: 交换 2D 张量的两个维度（可微）。反向再转置回去。
//   （注意力里 K 需要转成 Kᵀ 参与 QKᵀ；此处物理搬数据成连续以喂给 gemm。）
// ----------------------------------------------------------------------------
inline Variable transpose2d(const Variable& x) {
    const Tensor& xv = x.value();
    if (xv.ndim() != 2) throw std::runtime_error("transpose2d: 需二维");
    Tensor out_val = contiguous(transpose(xv, 0, 1));

    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    out->backward_fn = [px](const Tensor& grad_out) {
        // 转置的反向就是把梯度再转置回来
        detail::accumulate_grad(px, contiguous(transpose(grad_out, 0, 1)));
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// reshape_to: 改变形状（元素数不变，可微）。反向 reshape 回原形状。
// ----------------------------------------------------------------------------
inline Variable reshape_to(const Variable& x, const Shape& new_shape) {
    Shape orig = x.value().shape();
    Tensor out_val = reshape(contiguous(x.value()), new_shape);

    if (!should_build_graph(x)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node()};
    NodePtr px = x.node();
    out->backward_fn = [px, orig](const Tensor& grad_out) {
        detail::accumulate_grad(px, reshape(contiguous(grad_out), orig));
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// add_causal_mask: 给注意力打分矩阵 scores[T,T] 加因果 mask。
//   位置 i 只能看 j<=i：对 j>i 的位置加 -inf（softmax 后≈0）。常量操作，梯度直通。
//   反向：mask 位置前向是常数（-inf 加法），dx = dOut（mask 不改变梯度对 x 的路径，
//   但被 mask 的位置 softmax 输出≈0，其梯度自然≈0）。
// ----------------------------------------------------------------------------
inline Variable add_causal_mask(const Variable& scores) {
    const Tensor& sv = scores.value();
    if (sv.ndim() != 2 || sv.shape()[0] != sv.shape()[1])
        throw std::runtime_error("add_causal_mask: 需方阵 [T,T]");
    const std::size_t T = sv.shape()[0];
    const Tensor sc = contiguous(sv);
    Tensor out_val(sc.shape());
    {
        const float* ps = sc.data();
        float* po = out_val.data();
        const float NEG = -1e9f;   // 用大负数代替 -inf，避免 NaN
        for (std::size_t i = 0; i < T; ++i)
            for (std::size_t j = 0; j < T; ++j)
                po[i * T + j] = (j <= i) ? ps[i * T + j] : NEG;
    }

    if (!should_build_graph(scores)) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {scores.node()};
    NodePtr ps_node = scores.node();
    out->backward_fn = [ps_node, T](const Tensor& grad_out) {
        // 下三角（含对角）梯度直通，上三角被 mask 的位置梯度置 0。
        const Tensor gc = contiguous(grad_out);
        Tensor dx(gc.shape());
        const float* pg = gc.data();
        float* pd = dx.data();
        for (std::size_t i = 0; i < T; ++i)
            for (std::size_t j = 0; j < T; ++j)
                pd[i * T + j] = (j <= i) ? pg[i * T + j] : 0.0f;
        detail::accumulate_grad(ps_node, dx);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// layer_norm: 对最后一维（特征维）做归一化，再仿射变换。
//   输入 x[rows, C]，gamma[C], beta[C]。
//   逐行：μ = mean(x), σ² = var(x), x̂ = (x−μ)/√(σ²+eps), y = γ⊙x̂ + β
//   反向（标准 LayerNorm 梯度）：
//     dγ[c] = Σ_rows dY·x̂ ;  dβ[c] = Σ_rows dY
//     dx = (γ/√(σ²+eps)) · (dY − mean(dY) − x̂·mean(dY·x̂))   （逐行）
// ----------------------------------------------------------------------------
inline Variable layer_norm(const Variable& x, const Variable& gamma, const Variable& beta,
                           float eps = 1e-5f) {
    const Tensor xc = contiguous(x.value());
    const std::size_t C = xc.shape()[xc.ndim() - 1];
    const std::size_t rows = xc.numel() / C;
    const float* pg = contiguous(gamma.value()).data();
    const float* pb = contiguous(beta.value()).data();

    // 前向 + 缓存 x̂ 和 1/√(σ²+eps)（反向要用）
    Tensor out_val(xc.shape());
    auto xhat = std::make_shared<Tensor>(xc.shape());
    auto rstd = std::make_shared<std::vector<float>>(rows);
    {
        const float* px = xc.data();
        float* po = out_val.data();
        float* pxh = xhat->data();
        for (std::size_t r = 0; r < rows; ++r) {
            const float* row = px + r * C;
            float mean = 0.0f;
            for (std::size_t c = 0; c < C; ++c) mean += row[c];
            mean /= (float)C;
            float var = 0.0f;
            for (std::size_t c = 0; c < C; ++c) { float d = row[c] - mean; var += d * d; }
            var /= (float)C;
            float inv = 1.0f / std::sqrt(var + eps);
            (*rstd)[r] = inv;
            for (std::size_t c = 0; c < C; ++c) {
                float xh = (row[c] - mean) * inv;
                pxh[r * C + c] = xh;
                po[r * C + c] = pg[c] * xh + pb[c];
            }
        }
    }

    bool build = grad_enabled() && (x.requires_grad() || gamma.requires_grad() || beta.requires_grad());
    if (!build) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {x.node(), gamma.node(), beta.node()};
    NodePtr px_node = x.node(), pgamma = gamma.node(), pbeta = beta.node();
    Tensor gamma_val = contiguous(gamma.value());
    out->backward_fn = [px_node, pgamma, pbeta, gamma_val, xhat, rstd, rows, C](const Tensor& grad_out) {
        const Tensor gc = contiguous(grad_out);
        const float* pgo = gc.data();
        const float* pxh = xhat->data();
        const float* pgm = gamma_val.data();

        Tensor dx(gc.shape());
        Tensor dgamma = Tensor::zeros({C});
        Tensor dbeta = Tensor::zeros({C});
        float* pdx = dx.data();
        float* pdg = dgamma.data();
        float* pdb = dbeta.data();

        for (std::size_t r = 0; r < rows; ++r) {
            const float* go = pgo + r * C;
            const float* xh = pxh + r * C;
            float inv = (*rstd)[r];
            // dγ, dβ 累加
            for (std::size_t c = 0; c < C; ++c) { pdg[c] += go[c] * xh[c]; pdb[c] += go[c]; }
            // 逐行 dx：先算两个均值项
            float mean_dy = 0.0f, mean_dy_xhat = 0.0f;
            for (std::size_t c = 0; c < C; ++c) {
                float dy = go[c] * pgm[c];      // dY·γ
                mean_dy += dy;
                mean_dy_xhat += dy * xh[c];
            }
            mean_dy /= (float)C;
            mean_dy_xhat /= (float)C;
            for (std::size_t c = 0; c < C; ++c) {
                float dy = go[c] * pgm[c];
                pdx[r * C + c] = inv * (dy - mean_dy - xh[c] * mean_dy_xhat);
            }
        }
        detail::accumulate_grad(px_node, dx);
        detail::accumulate_grad(pgamma, dgamma);
        detail::accumulate_grad(pbeta, dbeta);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// embedding: 按整型下标从权重表查行。weight[V, D], ids[N] → out[N, D]。
//   反向：把每行梯度 scatter-add 回 weight 对应行（同一 id 多次出现要累加）。
// ----------------------------------------------------------------------------
inline Variable embedding(const Variable& weight, const std::vector<int>& ids) {
    const Tensor wc = contiguous(weight.value());
    if (wc.ndim() != 2) throw std::runtime_error("embedding: weight 需二维 [V,D]");
    const std::size_t V = wc.shape()[0];
    const std::size_t D = wc.shape()[1];
    const std::size_t N = ids.size();

    Tensor out_val({N, D});
    {
        const float* pw = wc.data();
        float* po = out_val.data();
        for (std::size_t i = 0; i < N; ++i) {
            int id = ids[i];
            if (id < 0 || (std::size_t)id >= V) throw std::runtime_error("embedding: id 越界");
            const float* wrow = pw + (std::size_t)id * D;
            for (std::size_t d = 0; d < D; ++d) po[i * D + d] = wrow[d];
        }
    }

    if (!(grad_enabled() && weight.requires_grad())) return Variable(std::move(out_val), false);

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {weight.node()};
    NodePtr pw_node = weight.node();
    out->backward_fn = [pw_node, ids, V, D, N](const Tensor& grad_out) {
        const Tensor gc = contiguous(grad_out);
        const float* pg = gc.data();
        Tensor dw = Tensor::zeros({V, D});
        float* pdw = dw.data();
        // scatter-add：第 i 个 token 的梯度加到 weight[ids[i]] 行。
        for (std::size_t i = 0; i < N; ++i) {
            std::size_t id = (std::size_t)ids[i];
            for (std::size_t d = 0; d < D; ++d) pdw[id * D + d] += pg[i * D + d];
        }
        detail::accumulate_grad(pw_node, dw);
    };
    return Variable(out);
}

}  // namespace ttr
