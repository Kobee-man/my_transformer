// ============================================================================
// core/grad_check.h —— 数值梯度检查（阶段 2 步骤 2，正确性生命线）
// ============================================================================
// 这是整个项目最重要的测试工具。计划里把它列为每个算子的【强制关卡】。
//
// 原理（中心差分）：
//   对参数 x 的第 i 个分量，固定其它不变，算
//       g_num[i] ≈ ( f(x_i + ε) - f(x_i - ε) ) / (2ε)
//   这就是 loss 对 x_i 的数值梯度。把它和 autograd 反向算出的解析梯度 g_ana[i]
//   对比，两者应几乎相等（相对误差很小）。若不等，说明该算子的 backward_fn 写错了。
//
// 为什么用中心差分而非前向差分：
//   中心差分误差是 O(ε²)，前向差分是 O(ε)，中心差分精度高得多。
//
// ε 的选择：
//   太大 → 差分近似误差大；太小 → 浮点相减抵消（catastrophic cancellation）。
//   float 下经验值 ε≈1e-3 ~ 1e-2 较稳（比 double 大，因为 float 精度低）。
//
// 用法：传入一个"叶子参数 Variable"和一个"从它算到标量 loss 的前向函数"，
//   本工具自动扰动每个分量、对比解析与数值梯度，返回最大相对误差。
// ============================================================================

#pragma once

#include "core/autograd.h"

#include <functional>
#include <cmath>
#include <vector>
#include <algorithm>

namespace ttr {

// forward_fn: 给定当前 param 的值（已写进 param.value()），返回标量 loss 的 Variable。
//   注意：forward_fn 内部会用到 param（同一个 Variable），以便建图并 backward。
using LossFn = std::function<Variable()>;

struct GradCheckResult {
    float max_abs_err = 0.0f;    // 解析与数值梯度的最大绝对误差
    float max_rel_err = 0.0f;    // 最大相对误差
    bool passed = false;
    std::size_t num_checked = 0;
};

// ----------------------------------------------------------------------------
// grad_check: 对 param 做数值梯度检查。
//   param       —— 待检查的叶子参数（requires_grad 应为 true）。
//   forward     —— 无参函数，读 param.value() 前向算到标量 loss 并返回。
//   eps         —— 差分步长。
//   tol         —— 相对误差容忍度，超过则判定失败。
//
// 步骤：
//   1. 先跑一次前向 + backward，拿到解析梯度 g_ana（拷贝出来，之后会被覆盖）。
//   2. 对 param 每个分量 i：加 ε 前向得 loss+，减 ε 前向得 loss-，
//      g_num[i] = (loss+ - loss-) / (2ε)。恢复原值。
//   3. 比较 g_ana[i] 与 g_num[i]。
// ----------------------------------------------------------------------------
inline GradCheckResult grad_check(Variable& param, const LossFn& forward,
                                  float eps = 3e-3f, float tol = 2e-2f) {
    GradCheckResult r;

    // 1. 解析梯度
    Variable loss = forward();
    loss.backward();
    // 拷出解析梯度（backward 会在下次前向时被清零/覆盖，必须存下来）
    const std::size_t n = param.value().numel();
    std::vector<float> g_ana(n);
    {
        const float* g = param.grad().data();
        for (std::size_t i = 0; i < n; ++i) g_ana[i] = g[i];
    }

    // 2. 数值梯度：逐分量中心差分。扰动 param 底层数据。
    float* px = param.value().data();
    for (std::size_t i = 0; i < n; ++i) {
        float orig = px[i];

        px[i] = orig + eps;
        float loss_plus;
        { NoGradGuard ng; loss_plus = forward().value().data()[0]; }

        px[i] = orig - eps;
        float loss_minus;
        { NoGradGuard ng; loss_minus = forward().value().data()[0]; }

        px[i] = orig;   // 恢复

        float g_num = (loss_plus - loss_minus) / (2.0f * eps);

        // 3. 比较
        float abs_err = std::fabs(g_num - g_ana[i]);
        float denom = std::max(1.0f, std::max(std::fabs(g_num), std::fabs(g_ana[i])));
        float rel_err = abs_err / denom;
        r.max_abs_err = std::max(r.max_abs_err, abs_err);
        r.max_rel_err = std::max(r.max_rel_err, rel_err);
        ++r.num_checked;
    }

    r.passed = (r.max_rel_err <= tol);
    return r;
}

}  // namespace ttr
