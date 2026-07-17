// ============================================================================
// nn/module.h —— Module 基类 + Linear 层（阶段 3 步骤 1）
// ============================================================================
// 把"一层网络"抽象成 Module：持有参数、定义 forward、能被递归收集参数。
// 优化器靠 parameters() 拿到所有待更新参数，统一做梯度下降。
//
// 设计：
//   - Module 是抽象基类，子类实现 forward(Variable)->Variable。
//   - 参数用 register_param 注册（Variable，requires_grad=true）。
//   - 子模块用 register_module 注册，parameters() 递归收集自己 + 子模块的参数。
//   这样搭多层网络时，最外层 model.parameters() 能一次拿到所有层的参数。
// ============================================================================

#pragma once

#include "core/autograd.h"
#include "core/autograd_ops.h"

#include <vector>
#include <memory>
#include <random>
#include <cmath>

namespace ttr {

class Module {
public:
    virtual ~Module() = default;

    // 前向：子类必须实现。
    virtual Variable forward(const Variable& x) = 0;

    // 便捷调用：module(x) 等价 module.forward(x)
    Variable operator()(const Variable& x) { return forward(x); }

    // 递归收集所有参数（自己的 + 子模块的）。
    std::vector<Variable> parameters() {
        std::vector<Variable> params = params_;
        for (Module* m : submodules_) {
            auto sub = m->parameters();
            params.insert(params.end(), sub.begin(), sub.end());
        }
        return params;
    }

    // 所有参数梯度清零（训练循环每步开头调）。
    void zero_grad() {
        for (Variable& p : parameters()) p.zero_grad();
    }

protected:
    void register_param(const Variable& p) { params_.push_back(p); }
    void register_module(Module* m) { submodules_.push_back(m); }

private:
    std::vector<Variable> params_;
    std::vector<Module*> submodules_;
};

// ----------------------------------------------------------------------------
// Linear: 全连接层 y = x @ W + b
//   x[N, in] @ W[in, out] + b[out] → y[N, out]
//   初始化：Kaiming/He 风格（配 ReLU），W ~ N(0, sqrt(2/in))。
// ----------------------------------------------------------------------------
class Linear : public Module {
public:
    Linear(std::size_t in_features, std::size_t out_features, unsigned seed = 0)
        : in_(in_features), out_(out_features) {
        // He 初始化：标准差 sqrt(2/in)，适合 ReLU 网络。
        std::mt19937 rng(seed ? seed : 12345u);
        float std_dev = std::sqrt(2.0f / static_cast<float>(in_));
        std::normal_distribution<float> dist(0.0f, std_dev);

        Tensor Wt({in_, out_});
        float* pw = Wt.data();
        for (std::size_t i = 0; i < Wt.numel(); ++i) pw[i] = dist(rng);

        W_ = Variable(std::move(Wt), true);
        b_ = Variable(Tensor::zeros({out_}), true);

        register_param(W_);
        register_param(b_);
    }

    Variable forward(const Variable& x) override {
        return add_bias(matmul(x, W_), b_);
    }

    Variable& weight() { return W_; }
    Variable& bias() { return b_; }
    std::size_t in_features() const { return in_; }
    std::size_t out_features() const { return out_; }

private:
    std::size_t in_, out_;
    Variable W_, b_;
};

// ----------------------------------------------------------------------------
// ReLU 层（无参数，纯激活）
// ----------------------------------------------------------------------------
class ReLU : public Module {
public:
    Variable forward(const Variable& x) override { return relu(x); }
};

}  // namespace ttr
