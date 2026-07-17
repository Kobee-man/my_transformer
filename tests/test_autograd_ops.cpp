// ============================================================================
// test_autograd_ops.cpp —— matmul/add_bias/relu/mse 的梯度检查（阶段 2 步骤 3）
// ============================================================================
// 每个算子都过 grad_check（强制关卡），部分含手推的前向/梯度绝对校准。
// ============================================================================

#include "doctest/doctest.h"
#include "core/autograd.h"
#include "core/autograd_ops.h"
#include "core/grad_check.h"

using ttr::Tensor;
using ttr::Variable;
using ttr::Shape;

TEST_CASE("Ops: matmul 前向正确") {
    // [1,2;3,4] @ [5,6;7,8] = [19,22;43,50]
    Variable a(Tensor::from_data({2, 2}, {1, 2, 3, 4}), true);
    Variable b(Tensor::from_data({2, 2}, {5, 6, 7, 8}), true);
    Variable c = ttr::matmul(a, b);
    CHECK(c.value().at({0, 0}) == doctest::Approx(19));
    CHECK(c.value().at({0, 1}) == doctest::Approx(22));
    CHECK(c.value().at({1, 0}) == doctest::Approx(43));
    CHECK(c.value().at({1, 1}) == doctest::Approx(50));
}

TEST_CASE("Ops: matmul 梯度检查（对 A 和对 B）") {
    Variable a(Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable b(Tensor::from_data({3, 2}, {1, 0, 0, 1, 1, 1}), true);

    // 对 A 检查（B 视为固定）
    {
        auto forward = [&]() { return ttr::sum(ttr::matmul(a, b)); };
        auto r = ttr::grad_check(a, forward);
        MESSAGE("matmul d/dA: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
    // 对 B 检查
    {
        auto forward = [&]() { return ttr::sum(ttr::matmul(a, b)); };
        auto r = ttr::grad_check(b, forward);
        MESSAGE("matmul d/dB: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
}

TEST_CASE("Ops: add_bias 前向 + 梯度检查") {
    Variable x(Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable b(Tensor::from_data({3}, {10, 20, 30}), true);

    // 前向：每行加 bias
    Variable y = ttr::add_bias(x, b);
    CHECK(y.value().at({0, 0}) == doctest::Approx(11));
    CHECK(y.value().at({1, 2}) == doctest::Approx(36));

    // 对 x 检查
    {
        auto fwd = [&]() { return ttr::sum(ttr::add_bias(x, b)); };
        auto r = ttr::grad_check(x, fwd);
        MESSAGE("add_bias d/dx: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
    // 对 b 检查（db[j] = Σ_i dOut[i,j]，这里 = batch 大小 2）
    {
        auto fwd = [&]() { return ttr::sum(ttr::add_bias(x, b)); };
        auto r = ttr::grad_check(b, fwd);
        MESSAGE("add_bias d/db: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
}

TEST_CASE("Ops: relu 前向 + 梯度检查") {
    // 用不含 0 附近的值（relu 在 0 处不可导，数值检查会不稳）
    Variable x(Tensor::from_data({6}, {-3, 2, -1, 5, -4, 3}), true);
    Variable y = ttr::relu(x);
    float e[] = {0, 2, 0, 5, 0, 3};
    for (int i = 0; i < 6; ++i) CHECK(y.value().data()[i] == doctest::Approx(e[i]));

    auto fwd = [&]() { return ttr::sum(ttr::relu(x)); };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("relu: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("Ops: mse_loss 前向 + 梯度检查") {
    Variable pred(Tensor::from_data({4}, {1, 2, 3, 4}), true);
    Tensor target = Tensor::from_data({4}, {1.5f, 2.5f, 2.0f, 5.0f});
    // L = mean((pred-target)²) = mean(0.25+0.25+1+1)/... = (0.25+0.25+1+1)/4 = 0.625
    Variable loss = ttr::mse_loss(pred, target);
    CHECK(loss.value().data()[0] == doctest::Approx(0.625f));

    auto fwd = [&]() { return ttr::mse_loss(pred, target); };
    auto r = ttr::grad_check(pred, fwd);
    MESSAGE("mse: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("Ops: 组合 relu(matmul + bias) 端到端梯度检查（迷你层）") {
    // 模拟一个全连接层：y = relu(x @ W + b)，loss = sum(y)
    Variable x(Tensor::from_data({2, 3}, {0.5f, -1, 2, 1, 0.3f, -0.7f}), false);
    Variable W(Tensor::from_data({3, 2}, {0.1f, -0.2f, 0.3f, 0.4f, -0.5f, 0.6f}), true);
    Variable b(Tensor::from_data({2}, {0.05f, -0.05f}), true);

    auto fwd = [&]() {
        Variable h = ttr::add_bias(ttr::matmul(x, W), b);
        return ttr::sum(ttr::relu(h));
    };
    // 对 W 检查
    {
        auto r = ttr::grad_check(W, fwd);
        MESSAGE("layer d/dW: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
    // 对 b 检查
    {
        auto r = ttr::grad_check(b, fwd);
        MESSAGE("layer d/db: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
}
