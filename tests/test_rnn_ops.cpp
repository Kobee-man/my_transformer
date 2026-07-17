// ============================================================================
// test_rnn_ops.cpp —— RNN 依赖的新算子梯度检查（阶段 5 步骤 1）
// ============================================================================
// tanh / sigmoid / sub / slice_cols / concat_cols：各自过 grad_check，
// 含手推前向绝对校准。这些是 RNN/LSTM/GRU cell 的积木。
// ============================================================================

#include "doctest/doctest.h"
#include "core/autograd.h"
#include "core/autograd_ops.h"
#include "core/grad_check.h"

#include <cmath>

using ttr::Tensor;
using ttr::Variable;

TEST_CASE("RNNOps: tanh 前向 + 梯度检查") {
    Variable x(Tensor::from_data({5}, {-2.0f, -0.5f, 0.3f, 1.0f, 2.5f}), true);
    Variable y = ttr::tanh(x);
    const float* px = x.value().data();
    for (int i = 0; i < 5; ++i)
        CHECK(y.value().data()[i] == doctest::Approx(std::tanh(px[i])));

    auto fwd = [&]() { return ttr::sum(ttr::tanh(x)); };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("tanh: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("RNNOps: sigmoid 前向 + 梯度检查") {
    Variable x(Tensor::from_data({6}, {-3.0f, -1.0f, -0.2f, 0.5f, 1.5f, 4.0f}), true);
    Variable y = ttr::sigmoid(x);
    const float* px = x.value().data();
    for (int i = 0; i < 6; ++i)
        CHECK(y.value().data()[i] == doctest::Approx(1.0f / (1.0f + std::exp(-px[i]))));

    auto fwd = [&]() { return ttr::sum(ttr::sigmoid(x)); };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("sigmoid: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("RNNOps: sub 前向 + 梯度检查") {
    Variable a(Tensor::from_data({2, 2}, {5, 6, 7, 8}), true);
    Variable b(Tensor::from_data({2, 2}, {1, 2, 3, 4}), true);
    Variable c = ttr::sub(a, b);
    float e[] = {4, 4, 4, 4};
    for (int i = 0; i < 4; ++i) CHECK(c.value().data()[i] == doctest::Approx(e[i]));

    // 对 a、b 分别检查（用非对称权重避免退化）
    auto fwd = [&]() {
        // loss = sum((a-b) * tanh(a-b))，非平凡确保梯度非常数
        Variable d = ttr::sub(a, b);
        return ttr::sum(ttr::mul(d, ttr::tanh(d)));
    };
    { auto r = ttr::grad_check(a, fwd); MESSAGE("sub d/da: ", r.max_rel_err); CHECK(r.passed); }
    { auto r = ttr::grad_check(b, fwd); MESSAGE("sub d/db: ", r.max_rel_err); CHECK(r.passed); }
}

TEST_CASE("RNNOps: slice_cols 前向 + 梯度检查") {
    // x[2,4]，切列 [1,3) → [2,2]
    Variable x(Tensor::from_data({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}), true);
    Variable s = ttr::slice_cols(x, 1, 2);
    CHECK(s.shape()[0] == 2);
    CHECK(s.shape()[1] == 2);
    float e[] = {2, 3, 6, 7};
    for (int i = 0; i < 4; ++i) CHECK(s.value().data()[i] == doctest::Approx(e[i]));

    // 梯度：只有被切的列该有梯度。用 loss=sum(slice²) 让梯度非常数。
    auto fwd = [&]() {
        Variable sc = ttr::slice_cols(x, 1, 2);
        return ttr::sum(ttr::mul(sc, sc));
    };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("slice_cols d/dx: ", r.max_rel_err);
    CHECK(r.passed);
    // 未切的列（0、3）梯度应为 0
    x.zero_grad();
    fwd().backward();
    CHECK(x.grad().at({0, 0}) == doctest::Approx(0.0f));
    CHECK(x.grad().at({0, 3}) == doctest::Approx(0.0f));
    CHECK(x.grad().at({1, 0}) == doctest::Approx(0.0f));
}

TEST_CASE("RNNOps: concat_cols 前向 + 梯度检查") {
    // 拼 [2,2] 和 [2,3] → [2,5]
    Variable a(Tensor::from_data({2, 2}, {1, 2, 3, 4}), true);
    Variable b(Tensor::from_data({2, 3}, {5, 6, 7, 8, 9, 10}), true);
    Variable c = ttr::concat_cols({a, b});
    CHECK(c.shape()[0] == 2);
    CHECK(c.shape()[1] == 5);
    float e[] = {1, 2, 5, 6, 7, 3, 4, 8, 9, 10};
    for (int i = 0; i < 10; ++i) CHECK(c.value().data()[i] == doctest::Approx(e[i]));

    auto fwd = [&]() {
        Variable cc = ttr::concat_cols({a, b});
        return ttr::sum(ttr::mul(cc, cc));
    };
    { auto r = ttr::grad_check(a, fwd); MESSAGE("concat d/da: ", r.max_rel_err); CHECK(r.passed); }
    { auto r = ttr::grad_check(b, fwd); MESSAGE("concat d/db: ", r.max_rel_err); CHECK(r.passed); }
}

TEST_CASE("RNNOps: slice + concat 往返一致（切开再拼回 == 原张量）") {
    Variable x(Tensor::from_data({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}), true);
    Variable left = ttr::slice_cols(x, 0, 2);
    Variable right = ttr::slice_cols(x, 2, 2);
    Variable back = ttr::concat_cols({left, right});
    for (int i = 0; i < 8; ++i)
        CHECK(back.value().data()[i] == doctest::Approx(x.value().data()[i]));
}
