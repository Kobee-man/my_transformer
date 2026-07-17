// ============================================================================
// nn/loss.h —— 损失函数（阶段 3 步骤 2）
// ============================================================================
// CrossEntropy（交叉熵）：多分类的标准损失。输入 logits[N,C]（未归一化分数）
// 和整型标签 target[N]，计算平均交叉熵。
//
// 数值稳定的关键（见 docs/04-glossary.md）：
//   softmax(x)_i = exp(x_i) / Σ exp(x_j)。若某个 x_i 很大，exp 会溢出成 inf。
//   解法：先减去每行最大值 m：exp(x_i - m) / Σ exp(x_j - m)。结果不变但不溢出。
//   log-softmax 同理：log_softmax(x)_i = (x_i - m) - log(Σ exp(x_j - m))。
//
// 梯度的闭式解（非常漂亮）：
//   L = -1/N Σ_n log_softmax(logits_n)[target_n]
//   ∂L/∂logits[n,i] = 1/N * (softmax(logits_n)_i - [i == target_n])
//   即"softmax 概率 - onehot 真值"，再除以 batch。直接用它写 backward，
//   比拆成 softmax→log→gather 逐个求导更稳、更快。
// ============================================================================

#pragma once

#include "core/autograd.h"

#include <vector>
#include <cmath>
#include <stdexcept>

namespace ttr {

// cross_entropy: logits[N,C] + target[N]（整型类别下标）→ 标量平均损失
inline Variable cross_entropy(const Variable& logits, const std::vector<int>& target) {
    const Tensor& x = logits.value();
    if (x.ndim() != 2) throw std::runtime_error("cross_entropy: logits 需为二维 [N,C]");
    const std::size_t N = x.shape()[0];
    const std::size_t C = x.shape()[1];
    if (target.size() != N) throw std::runtime_error("cross_entropy: target 数量与 batch 不符");

    const float* px = x.data();

    // 前向：逐行数值稳定地算 log-softmax，取标签位置，累加损失。
    // 同时把每行的 softmax 概率存下来，backward 直接用（省重算）。
    std::vector<float> probs(N * C);   // softmax 概率
    double loss = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        const float* row = px + n * C;
        // 1. 行最大值
        float m = row[0];
        for (std::size_t c = 1; c < C; ++c) if (row[c] > m) m = row[c];
        // 2. Σ exp(x - m)
        float sum_exp = 0.0f;
        for (std::size_t c = 0; c < C; ++c) sum_exp += std::exp(row[c] - m);
        float log_sum = std::log(sum_exp);
        // 3. softmax 概率 + 累加标签处的 -log_softmax
        for (std::size_t c = 0; c < C; ++c) {
            float log_softmax_c = (row[c] - m) - log_sum;
            probs[n * C + c] = std::exp(log_softmax_c);
        }
        int t = target[n];
        if (t < 0 || static_cast<std::size_t>(t) >= C)
            throw std::runtime_error("cross_entropy: 标签越界");
        float log_softmax_t = (row[t] - m) - log_sum;
        loss += -log_softmax_t;
    }
    loss /= static_cast<double>(N);

    Tensor out_val = Tensor::from_data({1}, {static_cast<float>(loss)});

    if (!(grad_enabled() && logits.requires_grad())) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {logits.node()};
    NodePtr pl = logits.node();
    // 捕获 probs、target、N、C 供 backward 使用
    out->backward_fn = [pl, probs, target, N, C](const Tensor& grad_out) {
        float g = grad_out.data()[0];             // 上游标量梯度
        Tensor dlogits({N, C});
        float* pd = dlogits.data();
        float invN = g / static_cast<float>(N);
        for (std::size_t n = 0; n < N; ++n) {
            int t = target[n];
            for (std::size_t c = 0; c < C; ++c) {
                // (softmax - onehot) / N * g
                float grad = probs[n * C + c] - (static_cast<int>(c) == t ? 1.0f : 0.0f);
                pd[n * C + c] = grad * invN;
            }
        }
        detail::accumulate_grad(pl, dlogits);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// masked_cross_entropy: logits[N,C] + target[N] + mask[N] → 标量损失。
//   mask[i]=1 的位置计入损失并求梯度；mask[i]=0 的位置完全忽略（loss 和 grad 都为 0）。
//   用途（推理/序列任务的关键）：
//     - 只在"答案"位置算 loss（问题/提示位置 mask=0，不逼模型预测输入本身）。
//     - 忽略 padding 位置（变长序列补齐后，pad 位 mask=0）。
//   平均分母 = Σ mask（有效位置数），不是 N。
//
//   梯度（与 cross_entropy 同闭式解，只是按 mask 门控 + 按有效数归一）：
//     ∂L/∂logits[i,:] = mask[i] * (softmax_i − onehot_i) / (Σ mask)
// ----------------------------------------------------------------------------
inline Variable masked_cross_entropy(const Variable& logits,
                                     const std::vector<int>& target,
                                     const std::vector<float>& mask) {
    const Tensor& x = logits.value();
    if (x.ndim() != 2) throw std::runtime_error("masked_cross_entropy: logits 需二维 [N,C]");
    const std::size_t N = x.shape()[0];
    const std::size_t C = x.shape()[1];
    if (target.size() != N || mask.size() != N)
        throw std::runtime_error("masked_cross_entropy: target/mask 数量与 batch 不符");

    const float* px = x.data();

    // 有效位置数（归一分母）
    float valid = 0.0f;
    for (std::size_t n = 0; n < N; ++n) valid += mask[n];
    if (valid <= 0.0f) throw std::runtime_error("masked_cross_entropy: mask 全 0，无有效位置");

    // 前向：逐行数值稳定 log-softmax，只累加 mask=1 行的损失；存 softmax 概率供反向。
    std::vector<float> probs(N * C);
    double loss = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        const float* row = px + n * C;
        float m = row[0];
        for (std::size_t c = 1; c < C; ++c) if (row[c] > m) m = row[c];
        float sum_exp = 0.0f;
        for (std::size_t c = 0; c < C; ++c) sum_exp += std::exp(row[c] - m);
        float log_sum = std::log(sum_exp);
        for (std::size_t c = 0; c < C; ++c)
            probs[n * C + c] = std::exp((row[c] - m) - log_sum);
        if (mask[n] != 0.0f) {
            int t = target[n];
            if (t < 0 || static_cast<std::size_t>(t) >= C)
                throw std::runtime_error("masked_cross_entropy: 标签越界");
            float log_softmax_t = (row[t] - m) - log_sum;
            loss += -static_cast<double>(mask[n]) * log_softmax_t;
        }
    }
    loss /= static_cast<double>(valid);

    Tensor out_val = Tensor::from_data({1}, {static_cast<float>(loss)});

    if (!(grad_enabled() && logits.requires_grad())) {
        return Variable(std::move(out_val), false);
    }

    auto out = std::make_shared<Node>(std::move(out_val), true);
    out->parents = {logits.node()};
    NodePtr pl = logits.node();
    out->backward_fn = [pl, probs, target, mask, N, C, valid](const Tensor& grad_out) {
        float g = grad_out.data()[0];
        Tensor dlogits = Tensor::zeros({N, C});
        float* pd = dlogits.data();
        float invV = g / valid;
        for (std::size_t n = 0; n < N; ++n) {
            if (mask[n] == 0.0f) continue;   // 被屏蔽行梯度保持 0
            int t = target[n];
            float w = mask[n] * invV;
            for (std::size_t c = 0; c < C; ++c) {
                float grad = probs[n * C + c] - (static_cast<int>(c) == t ? 1.0f : 0.0f);
                pd[n * C + c] = grad * w;
            }
        }
        detail::accumulate_grad(pl, dlogits);
    };
    return Variable(out);
}

// ----------------------------------------------------------------------------
// 辅助：argmax 沿最后一维取每行最大值的下标（预测类别），用于算准确率。
// ----------------------------------------------------------------------------
inline std::vector<int> argmax_rows(const Tensor& logits) {
    const std::size_t N = logits.shape()[0];
    const std::size_t C = logits.shape()[1];
    const float* p = logits.data();
    std::vector<int> out(N);
    for (std::size_t n = 0; n < N; ++n) {
        const float* row = p + n * C;
        int best = 0; float bv = row[0];
        for (std::size_t c = 1; c < C; ++c) if (row[c] > bv) { bv = row[c]; best = static_cast<int>(c); }
        out[n] = best;
    }
    return out;
}

}  // namespace ttr
