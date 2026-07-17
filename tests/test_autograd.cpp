// ============================================================================
// test_autograd.cpp —— 自动微分机制测试（阶段 2 步骤 1）
// ============================================================================
// 验证反向传播机制打通：add / mul / sum 三个算子 + backward。
// 都用【手推的解析梯度】做参考（步骤 2 会加通用的数值梯度检查工具）。
//
// 覆盖：
//   1. sum(a) 对 a 的梯度全 1。
//   2. add：z = sum(a+b)，∂z/∂a = ∂z/∂b = 1。
//   3. mul：z = sum(a*b)，∂z/∂a = b, ∂z/∂b = a。
//   4. 链式：z = sum((a+b)*c)。
//   5. requires_grad=false 的变量不建图/不留梯度。
//   6. NoGradGuard 关闭建图。
// ============================================================================

#include "doctest/doctest.h"
#include "core/autograd.h"
#include "core/autograd_ops.h"

using ttr::Tensor;
using ttr::Variable;
using ttr::Shape;

TEST_CASE("Autograd: sum 的梯度全 1") {
    Variable a(Tensor::arange({2, 3}), /*requires_grad=*/true);   // 值 0..5
    Variable z = ttr::sum(a);
    CHECK(z.value().data()[0] == doctest::Approx(15.0f));         // 0+..+5=15
    z.backward();
    // ∂(Σa)/∂a[i] = 1
    for (std::size_t i = 0; i < 6; ++i)
        CHECK(a.grad().data()[i] == doctest::Approx(1.0f));
}

TEST_CASE("Autograd: add 的梯度") {
    Variable a(Tensor::full({4}, 2.0f), true);
    Variable b(Tensor::full({4}, 3.0f), true);
    Variable z = ttr::sum(a + b);            // Σ(a+b)
    CHECK(z.value().data()[0] == doctest::Approx(20.0f));   // (2+3)*4
    z.backward();
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(a.grad().data()[i] == doctest::Approx(1.0f));  // ∂z/∂a = 1
        CHECK(b.grad().data()[i] == doctest::Approx(1.0f));  // ∂z/∂b = 1
    }
}

TEST_CASE("Autograd: mul 的梯度 ∂/∂a=b, ∂/∂b=a") {
    Variable a(Tensor::from_data({3}, {2, 3, 4}), true);
    Variable b(Tensor::from_data({3}, {10, 20, 30}), true);
    Variable z = ttr::sum(a * b);            // Σ(a*b) = 20+60+120 = 200
    CHECK(z.value().data()[0] == doctest::Approx(200.0f));
    z.backward();
    // ∂z/∂a = b, ∂z/∂b = a
    float bexp[] = {10, 20, 30}, aexp[] = {2, 3, 4};
    for (int i = 0; i < 3; ++i) {
        CHECK(a.grad().data()[i] == doctest::Approx(bexp[i]));
        CHECK(b.grad().data()[i] == doctest::Approx(aexp[i]));
    }
}

TEST_CASE("Autograd: 链式 z = sum((a+b)*c)") {
    Variable a(Tensor::from_data({2}, {1, 2}), true);
    Variable b(Tensor::from_data({2}, {3, 4}), true);
    Variable c(Tensor::from_data({2}, {5, 6}), true);
    // s = a+b = [4,6]；z = sum(s*c) = 4*5 + 6*6 = 20+36 = 56
    Variable z = ttr::sum((a + b) * c);
    CHECK(z.value().data()[0] == doctest::Approx(56.0f));
    z.backward();
    // ∂z/∂a = ∂z/∂b = c = [5,6]；∂z/∂c = (a+b) = [4,6]
    CHECK(a.grad().data()[0] == doctest::Approx(5.0f));
    CHECK(a.grad().data()[1] == doctest::Approx(6.0f));
    CHECK(b.grad().data()[0] == doctest::Approx(5.0f));
    CHECK(b.grad().data()[1] == doctest::Approx(6.0f));
    CHECK(c.grad().data()[0] == doctest::Approx(4.0f));
    CHECK(c.grad().data()[1] == doctest::Approx(6.0f));
}

TEST_CASE("Autograd: requires_grad=false 不建图") {
    Variable a(Tensor::full({4}, 2.0f), false);   // 不需要梯度
    Variable b(Tensor::full({4}, 3.0f), false);
    Variable z = ttr::sum(a + b);
    // z 本身也不该 requires_grad
    CHECK(z.requires_grad() == false);
}

TEST_CASE("Autograd: 一个需梯度即建图，另一个不留梯度") {
    Variable a(Tensor::full({3}, 2.0f), true);    // 需要梯度
    Variable b(Tensor::full({3}, 5.0f), false);   // 不需要
    Variable z = ttr::sum(a * b);
    CHECK(z.requires_grad() == true);
    z.backward();
    // a 有梯度 = b = 5
    for (int i = 0; i < 3; ++i) CHECK(a.grad().data()[i] == doctest::Approx(5.0f));
    // b 不需要梯度：其 grad 未初始化（grad_inited=false），不检查值
    CHECK(b.node()->grad_inited == false);
}

TEST_CASE("Autograd: NoGradGuard 关闭建图") {
    Variable a(Tensor::full({4}, 2.0f), true);
    Variable b(Tensor::full({4}, 3.0f), true);
    Variable z;
    {
        ttr::NoGradGuard ng;
        z = ttr::sum(a + b);
        CHECK(z.requires_grad() == false);   // guard 内不建图
    }
    // 前向值仍正确
    CHECK(z.value().data()[0] == doctest::Approx(20.0f));
}
