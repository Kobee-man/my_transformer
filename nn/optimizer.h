// ============================================================================
// nn/optimizer.h —— 优化器 SGD / Adam（阶段 3 步骤 3）
// ============================================================================
// 把 XOR demo 里手写的 "p -= lr * grad" 封装成可复用的优化器。
//
// Optimizer 持有参数列表，两个核心方法：
//   step()       —— 根据各参数的 grad 更新参数值。
//   zero_grad()  —— 清零所有参数梯度（训练循环每步开头调）。
//
// 实现两种：
//   SGD  —— 最基础，可选 momentum（动量，平滑梯度、加速收敛）。
//   Adam —— 自适应学习率，为每个参数维护一阶矩 m、二阶矩 v。MNIST 主力。
//           AdamW 是 Adam + 解耦权重衰减（这里带 weight_decay 参数支持）。
// ============================================================================

#pragma once

#include "core/autograd.h"

#include <vector>
#include <cmath>

namespace ttr {

// ----------------------------------------------------------------------------
// clip_grad_norm_: 按全局 L2 范数裁剪梯度（RNN/BPTT 防梯度爆炸的标准手段）。
//   把所有参数的梯度看成一个大向量，算其 L2 范数 total_norm。
//   若 total_norm > max_norm，全体梯度乘以 max_norm/total_norm 缩放，
//   使裁剪后范数恰为 max_norm；否则不变。返回裁剪前的 total_norm（供监控）。
// 在 backward() 之后、optimizer.step() 之前调用。
// ----------------------------------------------------------------------------
inline float clip_grad_norm_(std::vector<Variable>& params, float max_norm) {
    double sum_sq = 0.0;
    for (Variable& p : params) {
        if (!p.requires_grad()) continue;
        const float* g = p.grad().data();
        std::size_t n = p.grad().numel();
        for (std::size_t i = 0; i < n; ++i) sum_sq += static_cast<double>(g[i]) * g[i];
    }
    float total_norm = static_cast<float>(std::sqrt(sum_sq));
    if (total_norm > max_norm && total_norm > 0.0f) {
        float scale = max_norm / total_norm;
        for (Variable& p : params) {
            if (!p.requires_grad()) continue;
            float* g = p.grad().data();
            std::size_t n = p.grad().numel();
            for (std::size_t i = 0; i < n; ++i) g[i] *= scale;
        }
    }
    return total_norm;
}

// 优化器基类
class Optimizer {
public:
    explicit Optimizer(std::vector<Variable> params) : params_(std::move(params)) {}
    virtual ~Optimizer() = default;

    virtual void step() = 0;

    void zero_grad() {
        for (Variable& p : params_) p.zero_grad();
    }

protected:
    std::vector<Variable> params_;
};

// ----------------------------------------------------------------------------
// SGD: p -= lr * (grad + momentum 项)
//   momentum: v = μ*v + grad; p -= lr*v。μ=0 时退化为朴素 SGD。
// ----------------------------------------------------------------------------
class SGD : public Optimizer {
public:
    SGD(std::vector<Variable> params, float lr, float momentum = 0.0f)
        : Optimizer(std::move(params)), lr_(lr), momentum_(momentum) {
        if (momentum_ != 0.0f) {
            velocity_.resize(params_.size());
            for (std::size_t i = 0; i < params_.size(); ++i)
                velocity_[i] = Tensor::zeros(params_[i].value().shape());
        }
    }

    void step() override {
        for (std::size_t i = 0; i < params_.size(); ++i) {
            float* pv = params_[i].value().data();
            const float* pg = params_[i].grad().data();
            std::size_t n = params_[i].value().numel();
            if (momentum_ != 0.0f) {
                float* vv = velocity_[i].data();
                for (std::size_t k = 0; k < n; ++k) {
                    vv[k] = momentum_ * vv[k] + pg[k];
                    pv[k] -= lr_ * vv[k];
                }
            } else {
                for (std::size_t k = 0; k < n; ++k) pv[k] -= lr_ * pg[k];
            }
        }
    }

private:
    float lr_, momentum_;
    std::vector<Tensor> velocity_;
};

// ----------------------------------------------------------------------------
// Adam / AdamW
//   m = β1*m + (1-β1)*g            一阶矩（梯度均值）
//   v = β2*v + (1-β2)*g²           二阶矩（梯度平方均值）
//   偏差校正: m̂ = m/(1-β1^t), v̂ = v/(1-β2^t)
//   p -= lr * m̂ / (sqrt(v̂) + eps)
//   weight_decay>0 时用 AdamW 的解耦衰减: p -= lr * wd * p（在梯度更新前）。
// ----------------------------------------------------------------------------
class Adam : public Optimizer {
public:
    Adam(std::vector<Variable> params, float lr = 1e-3f,
         float beta1 = 0.9f, float beta2 = 0.999f,
         float eps = 1e-8f, float weight_decay = 0.0f)
        : Optimizer(std::move(params)), lr_(lr), b1_(beta1), b2_(beta2),
          eps_(eps), wd_(weight_decay) {
        m_.resize(params_.size());
        v_.resize(params_.size());
        for (std::size_t i = 0; i < params_.size(); ++i) {
            m_[i] = Tensor::zeros(params_[i].value().shape());
            v_[i] = Tensor::zeros(params_[i].value().shape());
        }
    }

    void step() override {
        ++t_;
        float bc1 = 1.0f - std::pow(b1_, static_cast<float>(t_));   // 1-β1^t
        float bc2 = 1.0f - std::pow(b2_, static_cast<float>(t_));
        for (std::size_t i = 0; i < params_.size(); ++i) {
            float* pv = params_[i].value().data();
            const float* pg = params_[i].grad().data();
            float* pm = m_[i].data();
            float* pvv = v_[i].data();
            std::size_t n = params_[i].value().numel();
            for (std::size_t k = 0; k < n; ++k) {
                float g = pg[k];
                if (wd_ != 0.0f) pv[k] -= lr_ * wd_ * pv[k];   // AdamW 解耦衰减
                pm[k] = b1_ * pm[k] + (1.0f - b1_) * g;
                pvv[k] = b2_ * pvv[k] + (1.0f - b2_) * g * g;
                float mhat = pm[k] / bc1;
                float vhat = pvv[k] / bc2;
                pv[k] -= lr_ * mhat / (std::sqrt(vhat) + eps_);
            }
        }
    }

private:
    float lr_, b1_, b2_, eps_, wd_;
    long long t_ = 0;
    std::vector<Tensor> m_, v_;
};

}  // namespace ttr
