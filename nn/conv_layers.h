// ============================================================================
// nn/conv_layers.h —— CNN 的 nn 层（阶段 4 步骤 5）
// ============================================================================
// 把可微算子（core/conv_ops.h）包装成 Module，配合阶段 3 的 Module 体系，
// 能像搭积木一样组装 CNN。
//   Conv2d / MaxPool2d / Flatten / BatchNorm1d。
// ============================================================================

#pragma once

#include "nn/module.h"
#include "core/conv_ops.h"

#include <random>
#include <cmath>

namespace ttr {

// Conv2d 层：持有 W[Cout,Cin,KH,KW] 和 b[Cout]。
class Conv2d : public Module {
public:
    Conv2d(std::size_t in_ch, std::size_t out_ch, std::size_t k,
           std::size_t stride = 1, std::size_t pad = 0, unsigned seed = 0)
        : p_{stride, pad} {
        // He 初始化：fan_in = Cin*K*K
        std::size_t fan_in = in_ch * k * k;
        std::mt19937 rng(seed ? seed : 1234u);
        float sd = std::sqrt(2.0f / static_cast<float>(fan_in));
        std::normal_distribution<float> dist(0.0f, sd);
        Tensor Wt({out_ch, in_ch, k, k});
        float* pw = Wt.data();
        for (std::size_t i = 0; i < Wt.numel(); ++i) pw[i] = dist(rng);
        W_ = Variable(std::move(Wt), true);
        b_ = Variable(Tensor::zeros({out_ch}), true);
        register_param(W_);
        register_param(b_);
    }

    Variable forward(const Variable& x) override { return conv2d(x, W_, b_, p_); }
    Variable& weight() { return W_; }
    Variable& bias() { return b_; }

private:
    ConvParams p_;
    Variable W_, b_;
};

// MaxPool2d 层（无参数）。
class MaxPool2d : public Module {
public:
    MaxPool2d(std::size_t k, std::size_t stride) : k_(k), s_(stride) {}
    Variable forward(const Variable& x) override { return maxpool2d(x, k_, s_); }
private:
    std::size_t k_, s_;
};

// Flatten 层（无参数）。
class Flatten : public Module {
public:
    Variable forward(const Variable& x) override { return flatten(x); }
};

// BatchNorm1d 层：持有 γ、β 参数 + running 统计量 state。
// 训练/推理切换靠 set_training()（默认训练）。
class BatchNorm1d : public Module {
public:
    explicit BatchNorm1d(std::size_t C, float eps = 1e-5f, float momentum = 0.1f) {
        st_.init(C, eps, momentum);
        gamma_ = Variable(Tensor::full({C}, 1.0f), true);
        beta_ = Variable(Tensor::zeros({C}), true);
        register_param(gamma_);
        register_param(beta_);
    }
    Variable forward(const Variable& x) override {
        return batchnorm1d(x, gamma_, beta_, st_, training_);
    }
    void set_training(bool t) { training_ = t; }

private:
    BatchNorm1dState st_;
    Variable gamma_, beta_;
    bool training_ = true;
};

}  // namespace ttr
