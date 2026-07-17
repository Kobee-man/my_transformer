// ============================================================================
// nn/rnn_layers.h —— 循环层 RNN / LSTM / GRU cell（阶段 5 步骤 2）
// ============================================================================
// 全部用阶段 2 的可微小算子（matmul/add_bias/tanh/sigmoid/slice_cols/concat_cols）
// 组合搭成，BPTT 由 autograd 沿时间链自动完成——不手推跨时间反向。
//
// 门权重融合（路线图独特优化）：
//   LSTM 的 4 个门、GRU 的 3 个门，权重拼成一个大矩阵，一次 GEMM 算完所有门的
//   预激活，再用 slice_cols 切出各门。复用阶段 4 的优化 GEMM。
//
// 输入拼接约定：把 x[N,in] 与 h[N,H] 沿列 concat 成 [N,in+H]，与融合权重
//   W[in+H, gate*H] 一次相乘。等价于 x@W_ih + h@W_hh，但只一次 GEMM。
//
// 接口：cell 继承 Module 只为参数注册（parameters() 递归收集）。循环层的
//   forward(x) 不适用（cell 是单步、多输入），故 forward 抛异常，改用 step()。
// ============================================================================

#pragma once

#include "nn/module.h"
#include "core/autograd_ops.h"

#include <random>
#include <cmath>
#include <utility>
#include <stdexcept>

namespace ttr {

namespace detail {
// 循环层权重初始化：均匀 U(-k, k)，k = 1/sqrt(hidden)（PyTorch RNN 惯例）。
inline void init_uniform(Tensor& t, float k, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-k, k);
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
}
}  // namespace detail

// ----------------------------------------------------------------------------
// RNNCell: h' = tanh( concat([x, h]) @ W + b )
//   W[in+H, H], b[H]。一次 GEMM 融合了 x@W_ih 与 h@W_hh。
// ----------------------------------------------------------------------------
class RNNCell : public Module {
public:
    RNNCell(std::size_t input_size, std::size_t hidden_size, unsigned seed = 0)
        : in_(input_size), H_(hidden_size) {
        std::mt19937 rng(seed ? seed : 51u);
        float k = 1.0f / std::sqrt(static_cast<float>(H_));
        Tensor Wt({in_ + H_, H_});
        detail::init_uniform(Wt, k, rng);
        W_ = Variable(std::move(Wt), true);
        b_ = Variable(Tensor::zeros({H_}), true);
        register_param(W_);
        register_param(b_);
    }

    // 单步：x[N,in], h[N,H] → h'[N,H]
    Variable step(const Variable& x, const Variable& h) {
        Variable xh = concat_cols({x, h});          // [N, in+H]
        Variable pre = add_bias(matmul(xh, W_), b_); // [N, H]
        return tanh(pre);
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("RNNCell: 用 step(x,h)，不是 forward(x)");
    }

    std::size_t hidden_size() const { return H_; }
    std::size_t input_size() const { return in_; }

private:
    std::size_t in_, H_;
    Variable W_, b_;
};

// ----------------------------------------------------------------------------
// LSTMCell: 4 门融合成单次 GEMM。
//   gates = concat([x, h]) @ W + b   → [N, 4H]，切成 i|f|g|o
//     i = σ(gates[:, 0:H])     输入门
//     f = σ(gates[:, H:2H])    遗忘门
//     g = tanh(gates[:, 2H:3H]) 候选记忆
//     o = σ(gates[:, 3H:4H])   输出门
//   c' = f ⊙ c + i ⊙ g
//   h' = o ⊙ tanh(c')
//   W[in+H, 4H], b[4H]。
// ----------------------------------------------------------------------------
class LSTMCell : public Module {
public:
    LSTMCell(std::size_t input_size, std::size_t hidden_size, unsigned seed = 0)
        : in_(input_size), H_(hidden_size) {
        std::mt19937 rng(seed ? seed : 52u);
        float k = 1.0f / std::sqrt(static_cast<float>(H_));
        Tensor Wt({in_ + H_, 4 * H_});
        detail::init_uniform(Wt, k, rng);
        W_ = Variable(std::move(Wt), true);
        // 遗忘门 bias 初始化为 1（LSTM 经典技巧：初期倾向记住，缓解梯度消失）。
        Tensor bt = Tensor::zeros({4 * H_});
        for (std::size_t j = H_; j < 2 * H_; ++j) bt.data()[j] = 1.0f;
        b_ = Variable(std::move(bt), true);
        register_param(W_);
        register_param(b_);
    }

    // 单步：x[N,in], (h,c)[N,H] → (h',c')
    std::pair<Variable, Variable> step(const Variable& x, const Variable& h, const Variable& c) {
        Variable xh = concat_cols({x, h});               // [N, in+H]
        Variable gates = add_bias(matmul(xh, W_), b_);   // [N, 4H] —— 单次融合 GEMM
        Variable i = sigmoid(slice_cols(gates, 0,        H_));
        Variable f = sigmoid(slice_cols(gates, H_,       H_));
        Variable g = tanh   (slice_cols(gates, 2 * H_,   H_));
        Variable o = sigmoid(slice_cols(gates, 3 * H_,   H_));
        Variable c_new = add(mul(f, c), mul(i, g));      // c' = f⊙c + i⊙g
        Variable h_new = mul(o, tanh(c_new));            // h' = o⊙tanh(c')
        return {h_new, c_new};
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("LSTMCell: 用 step(x,h,c)，不是 forward(x)");
    }

    std::size_t hidden_size() const { return H_; }
    std::size_t input_size() const { return in_; }

private:
    std::size_t in_, H_;
    Variable W_, b_;
};

// ----------------------------------------------------------------------------
// GRUCell（PyTorch 公式）：
//   x 部分融合：gi = x @ Wi + bi  → [N, 3H]（r|z|n）
//   h 部分融合：gh = h @ Wh + bh  → [N, 3H]（r|z|n）
//   r = σ(gi_r + gh_r)          重置门
//   z = σ(gi_z + gh_z)          更新门
//   n = tanh(gi_n + r ⊙ gh_n)   候选（注意 r 只作用在 h 部分）
//   h' = (1 - z) ⊙ n + z ⊙ h
//   Wi[in,3H], bi[3H], Wh[H,3H], bh[3H]。
//   GRU 的 n 门里 r 在 h@Wh 之后才乘，无法与 x 部分合成单次 GEMM，故拆两次融合 GEMM。
// ----------------------------------------------------------------------------
class GRUCell : public Module {
public:
    GRUCell(std::size_t input_size, std::size_t hidden_size, unsigned seed = 0)
        : in_(input_size), H_(hidden_size) {
        std::mt19937 rng(seed ? seed : 53u);
        float k = 1.0f / std::sqrt(static_cast<float>(H_));
        Tensor Wit({in_, 3 * H_}); detail::init_uniform(Wit, k, rng);
        Tensor Wht({H_,  3 * H_}); detail::init_uniform(Wht, k, rng);
        Wi_ = Variable(std::move(Wit), true);
        Wh_ = Variable(std::move(Wht), true);
        bi_ = Variable(Tensor::zeros({3 * H_}), true);
        bh_ = Variable(Tensor::zeros({3 * H_}), true);
        register_param(Wi_); register_param(Wh_);
        register_param(bi_); register_param(bh_);
    }

    // 单步：x[N,in], h[N,H] → h'[N,H]
    Variable step(const Variable& x, const Variable& h) {
        Variable gi = add_bias(matmul(x, Wi_), bi_);  // [N, 3H]
        Variable gh = add_bias(matmul(h, Wh_), bh_);  // [N, 3H]
        Variable r = sigmoid(add(slice_cols(gi, 0,      H_), slice_cols(gh, 0,      H_)));
        Variable z = sigmoid(add(slice_cols(gi, H_,     H_), slice_cols(gh, H_,     H_)));
        Variable n = tanh(add(slice_cols(gi, 2 * H_, H_),
                              mul(r, slice_cols(gh, 2 * H_, H_))));
        // h' = (1-z)⊙n + z⊙h。逐元素 sub 需同形常量（张量层不做广播）。
        Variable one_full(Tensor::full(z.shape(), 1.0f), false);
        Variable one_minus_z = sub(one_full, z);
        return add(mul(one_minus_z, n), mul(z, h));
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("GRUCell: 用 step(x,h)，不是 forward(x)");
    }

    std::size_t hidden_size() const { return H_; }
    std::size_t input_size() const { return in_; }

private:
    std::size_t in_, H_;
    Variable Wi_, Wh_, bi_, bh_;
};

}  // namespace ttr
