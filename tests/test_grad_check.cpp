// ============================================================================
// test_grad_check.cpp —— 数值梯度检查工具测试（阶段 2 步骤 2）
// ============================================================================
// 双重目的：
//   1. 验证 grad_check 工具本身可靠（用已知梯度的算子）。
//   2. 用它反过来验证 add/mul/sum 的 backward 正确（数值 vs 解析对拍）。
//
// 这是"用工具验证工具"，所以要小心：如果 grad_check 和 autograd 同时错且方向一致，
// 可能都通过。所以额外用一个【手推梯度已知】的简单函数（如 f=sum(x*x)，梯度=2x）
// 做绝对校准——数值梯度应逼近 2x，与 autograd 无关。
// ============================================================================

#include "doctest/doctest.h"
#include "core/autograd.h"
#include "core/autograd_ops.h"
#include "core/grad_check.h"

using ttr::Tensor;
using ttr::Variable;
using ttr::Shape;

TEST_CASE("GradCheck: sum(x) 梯度全 1") {
    Variable x(Tensor::arange({2, 3}), true);
    auto forward = [&]() { return ttr::sum(x); };
    auto r = ttr::grad_check(x, forward);
    MESSAGE("sum: max_rel_err=", r.max_rel_err, " checked=", r.num_checked);
    CHECK(r.passed);
    CHECK(r.num_checked == 6);
}

TEST_CASE("GradCheck: sum(x*x) 梯度 = 2x") {
    // 手推：f = Σ x_i²，∂f/∂x_i = 2 x_i。这是不依赖 autograd 的绝对校准。
    Variable x(Tensor::from_data({4}, {1, 2, 3, 4}), true);
    auto forward = [&]() { return ttr::sum(x * x); };

    // 先看 autograd 解析梯度是否 = 2x
    Variable loss = forward();
    loss.backward();
    float* g = x.grad().data();
    float xexp[] = {2, 4, 6, 8};   // 2*[1,2,3,4]
    for (int i = 0; i < 4; ++i) CHECK(g[i] == doctest::Approx(xexp[i]).epsilon(1e-3));

    // 再用 grad_check 数值对拍
    auto r = ttr::grad_check(x, forward);
    MESSAGE("sum(x*x): max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("GradCheck: sum(a*b) 对 a 的梯度") {
    Variable a(Tensor::from_data({3}, {2, 3, 4}), true);
    Variable b(Tensor::from_data({3}, {10, 20, 30}), false);   // b 当常量
    auto forward = [&]() { return ttr::sum(a * b); };
    auto r = ttr::grad_check(a, forward);
    MESSAGE("sum(a*b) d/da: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("GradCheck: 链式 sum((a+b)*a) 对 a") {
    // f = Σ (a+b)*a = Σ (a² + a*b)；∂f/∂a = 2a + b
    Variable a(Tensor::from_data({3}, {1, 2, 3}), true);
    Variable b(Tensor::from_data({3}, {5, 5, 5}), false);
    auto forward = [&]() { return ttr::sum((a + b) * a); };

    Variable loss = forward();
    loss.backward();
    float* g = a.grad().data();
    // 2a+b = [2+5, 4+5, 6+5] = [7,9,11]
    float exp[] = {7, 9, 11};
    for (int i = 0; i < 3; ++i) CHECK(g[i] == doctest::Approx(exp[i]).epsilon(1e-2));

    auto r = ttr::grad_check(a, forward);
    MESSAGE("chain: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("GradCheck: 对 eps 的敏感性（自检工具有区分能力）") {
    // 关键认知：对二次函数 f=sum(x*x)，中心差分是【精确】的，
    //   ((x+ε)²-(x-ε)²)/2ε = 2x，与 ε 无关——所以再大的 ε 也通过。
    // 要检验工具对 ε 的敏感性，得用【非二次】函数，比如 f=sum(x³)：
    //   中心差分有 O(ε²) 截断误差，ε 太大时数值梯度就不准，工具应判失败。
    Variable x(Tensor::from_data({3}, {1, 2, 3}), true);
    auto forward = [&]() { return ttr::sum(x * x * x); };   // f = Σ x³

    // 合理 eps：应通过（∂f/∂x = 3x²，中心差分足够准）
    auto r_ok = ttr::grad_check(x, forward, /*eps=*/1e-2f, /*tol=*/2e-2f);
    MESSAGE("x^3 normal eps: max_rel_err=", r_ok.max_rel_err);
    CHECK(r_ok.passed);

    // 极大 eps + 极小 tol：截断误差被放大，应判失败（证明工具确有区分能力）
    auto r_bad = ttr::grad_check(x, forward, /*eps=*/2.0f, /*tol=*/1e-4f);
    MESSAGE("x^3 huge eps: max_rel_err=", r_bad.max_rel_err);
    CHECK(r_bad.passed == false);
}
