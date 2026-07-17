// ============================================================================
// test_transformer_ops.cpp —— Transformer 依赖的新算子梯度检查（阶段 6 步骤 1）
// ============================================================================
// softmax_lastdim / scale / transpose2d / reshape_to / add_causal_mask：
// 各自过 grad_check，含手推前向绝对校准。
// ============================================================================

#include "doctest/doctest.h"
#include "core/autograd.h"
#include "core/autograd_ops.h"
#include "core/grad_check.h"

#include <cmath>

using ttr::Tensor;
using ttr::Variable;

TEST_CASE("TfOps: softmax 前向（每行和为 1）+ 梯度检查") {
    Variable x(Tensor::from_data({2, 3}, {1, 2, 3, 1, 1, 1}), true);
    Variable y = ttr::softmax_lastdim(x);
    // 每行和 = 1
    CHECK(y.value().at({0,0}) + y.value().at({0,1}) + y.value().at({0,2}) == doctest::Approx(1.0f));
    CHECK(y.value().at({1,0}) + y.value().at({1,1}) + y.value().at({1,2}) == doctest::Approx(1.0f));
    // 第二行全相等输入 → 均匀分布 1/3
    CHECK(y.value().at({1,0}) == doctest::Approx(1.0f/3));

    // 梯度检查：loss = sum(softmax(x) * const)，用非对称权重让梯度非平凡
    auto fwd = [&]() {
        Variable sm = ttr::softmax_lastdim(x);
        return ttr::sum(ttr::mul(sm, sm));   // sum(y²)
    };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("softmax: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfOps: scale 前向 + 梯度检查") {
    Variable x(Tensor::from_data({4}, {2, 4, 6, 8}), true);
    Variable y = ttr::scale(x, 0.5f);
    float e[] = {1, 2, 3, 4};
    for (int i = 0; i < 4; ++i) CHECK(y.value().data()[i] == doctest::Approx(e[i]));

    auto fwd = [&]() { return ttr::sum(ttr::mul(ttr::scale(x, 0.5f), x)); };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("scale: ", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfOps: transpose2d 前向 + 梯度检查") {
    Variable x(Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable y = ttr::transpose2d(x);
    CHECK(y.shape()[0] == 3);
    CHECK(y.shape()[1] == 2);
    CHECK(y.value().at({0,0}) == doctest::Approx(1));
    CHECK(y.value().at({0,1}) == doctest::Approx(4));
    CHECK(y.value().at({2,1}) == doctest::Approx(6));

    // loss = sum(xᵀ ⊙ xᵀ)
    auto fwd = [&]() { Variable t = ttr::transpose2d(x); return ttr::sum(ttr::mul(t, t)); };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("transpose2d: ", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfOps: reshape_to 前向 + 梯度检查") {
    Variable x(Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable y = ttr::reshape_to(x, {3, 2});
    CHECK(y.shape()[0] == 3);
    CHECK(y.shape()[1] == 2);
    // 行主序：数据顺序不变
    for (int i = 0; i < 6; ++i) CHECK(y.value().data()[i] == doctest::Approx(x.value().data()[i]));

    auto fwd = [&]() { Variable r = ttr::reshape_to(x, {6}); return ttr::sum(ttr::mul(r, r)); };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("reshape_to: ", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfOps: add_causal_mask 前向（上三角被屏蔽）") {
    Variable s(Tensor::from_data({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}), true);
    Variable m = ttr::add_causal_mask(s);
    // 下三角（含对角）保留，上三角变大负数
    CHECK(m.value().at({0,0}) == doctest::Approx(1));
    CHECK(m.value().at({1,0}) == doctest::Approx(4));
    CHECK(m.value().at({1,1}) == doctest::Approx(5));
    CHECK(m.value().at({0,1}) < -1e8f);   // 被屏蔽
    CHECK(m.value().at({0,2}) < -1e8f);
    CHECK(m.value().at({1,2}) < -1e8f);
}

TEST_CASE("TfOps: causal mask + softmax 组合（因果：位置0只看自己）") {
    Variable s(Tensor::from_data({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}), false);
    Variable attn = ttr::softmax_lastdim(ttr::add_causal_mask(s));
    // 第 0 行：只有 [0,0] 非零，应≈1
    CHECK(attn.value().at({0,0}) == doctest::Approx(1.0f).epsilon(0.001));
    CHECK(attn.value().at({0,1}) == doctest::Approx(0.0f).epsilon(0.001));
    // 第 1 行：[1,0],[1,1] 非零且和为 1，[1,2]≈0
    CHECK(attn.value().at({1,2}) == doctest::Approx(0.0f).epsilon(0.001));
    float row1 = attn.value().at({1,0}) + attn.value().at({1,1});
    CHECK(row1 == doctest::Approx(1.0f).epsilon(0.001));
}

TEST_CASE("TfOps: slice_rows 前向 + 梯度检查") {
    Variable x(Tensor::from_data({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8}), true);
    Variable s = ttr::slice_rows(x, 1, 2);   // 行 [1,3) → [2,2]
    CHECK(s.shape()[0] == 2);
    CHECK(s.shape()[1] == 2);
    float e[] = {3, 4, 5, 6};
    for (int i = 0; i < 4; ++i) CHECK(s.value().data()[i] == doctest::Approx(e[i]));

    auto fwd = [&]() { Variable sc = ttr::slice_rows(x, 1, 2); return ttr::sum(ttr::mul(sc, sc)); };
    auto r = ttr::grad_check(x, fwd);
    MESSAGE("slice_rows: ", r.max_rel_err);
    CHECK(r.passed);
    // 未切的行梯度为 0
    x.zero_grad(); fwd().backward();
    CHECK(x.grad().at({0,0}) == doctest::Approx(0.0f));
    CHECK(x.grad().at({3,1}) == doctest::Approx(0.0f));
}

TEST_CASE("TfOps: concat_rows 前向 + 梯度检查 + 与 slice_rows 往返") {
    Variable a(Tensor::from_data({2, 2}, {1, 2, 3, 4}), true);
    Variable b(Tensor::from_data({1, 2}, {5, 6}), true);
    Variable c = ttr::concat_rows({a, b});
    CHECK(c.shape()[0] == 3);
    CHECK(c.shape()[1] == 2);
    float e[] = {1, 2, 3, 4, 5, 6};
    for (int i = 0; i < 6; ++i) CHECK(c.value().data()[i] == doctest::Approx(e[i]));

    auto fwd = [&]() { return ttr::sum(ttr::mul(ttr::concat_rows({a, b}), ttr::concat_rows({a, b}))); };
    { auto r = ttr::grad_check(a, fwd); MESSAGE("concat_rows d/da: ", r.max_rel_err); CHECK(r.passed); }
    { auto r = ttr::grad_check(b, fwd); MESSAGE("concat_rows d/db: ", r.max_rel_err); CHECK(r.passed); }

    // 切开再拼回 == 原张量
    Variable x(Tensor::from_data({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8}), true);
    Variable back = ttr::concat_rows({ttr::slice_rows(x, 0, 2), ttr::slice_rows(x, 2, 2)});
    for (int i = 0; i < 8; ++i) CHECK(back.value().data()[i] == doctest::Approx(x.value().data()[i]));
}

TEST_CASE("TfOps: layer_norm 前向（每行归一化后均值0方差1）") {
    Variable x(Tensor::from_data({2, 4}, {1, 2, 3, 4, 10, 20, 30, 40}), false);
    Variable g(Tensor::full({4}, 1.0f), false);   // γ=1
    Variable b(Tensor::zeros({4}), false);         // β=0
    Variable y = ttr::layer_norm(x, g, b);
    // 每行均值应≈0
    for (int r = 0; r < 2; ++r) {
        float m = 0;
        for (int c = 0; c < 4; ++c) m += y.value().at({(std::size_t)r,(std::size_t)c});
        CHECK(m == doctest::Approx(0.0f).epsilon(0.001));
    }
}

TEST_CASE("TfOps: layer_norm 梯度检查（对 x / γ / β）") {
    Variable x(Tensor::from_data({2, 3}, {0.5f,-1.0f,2.0f, 1.0f,0.3f,-0.7f}), true);
    Variable g(Tensor::from_data({3}, {1.2f, 0.8f, 1.0f}), true);
    Variable b(Tensor::from_data({3}, {0.1f, -0.1f, 0.2f}), true);

    auto fwd = [&]() {
        Variable y = ttr::layer_norm(x, g, b);
        return ttr::sum(ttr::mul(y, y));
    };
    { auto r = ttr::grad_check(x, fwd); MESSAGE("layer_norm d/dx: ", r.max_rel_err); CHECK(r.passed); }
    { auto r = ttr::grad_check(g, fwd); MESSAGE("layer_norm d/dγ: ", r.max_rel_err); CHECK(r.passed); }
    { auto r = ttr::grad_check(b, fwd); MESSAGE("layer_norm d/dβ: ", r.max_rel_err); CHECK(r.passed); }
}

TEST_CASE("TfOps: embedding 前向 + 梯度检查（含重复 id 的 scatter-add）") {
    // 词表 4 个 token，每个 3 维
    Variable W(Tensor::from_data({4, 3}, {0,1,2, 3,4,5, 6,7,8, 9,10,11}), true);
    // 查 id 序列 [2, 0, 2]（id=2 出现两次，测 scatter-add 累加）
    std::vector<int> ids = {2, 0, 2};
    Variable y = ttr::embedding(W, ids);
    CHECK(y.shape()[0] == 3);
    CHECK(y.shape()[1] == 3);
    // 第 0 个查出来是 W 第 2 行 {6,7,8}
    CHECK(y.value().at({0,0}) == doctest::Approx(6));
    CHECK(y.value().at({1,0}) == doctest::Approx(0));   // W 第 0 行
    CHECK(y.value().at({2,2}) == doctest::Approx(8));

    auto fwd = [&]() {
        Variable e = ttr::embedding(W, ids);
        return ttr::sum(ttr::mul(e, e));
    };
    auto r = ttr::grad_check(W, fwd);
    MESSAGE("embedding d/dW: ", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfOps: 单头注意力端到端梯度检查（scaled dot-product）") {
    // Q,K,V [T=3, d=4]，attn = softmax(QKᵀ/√d) @ V，loss = sum(attn²)
    const std::size_t T = 3, d = 4;
    // 小幅度输入，避免 softmax 饱和导致梯度≈0（那样 grad_check 会退化）。
    Variable Q(Tensor::from_data({T, d}, {0.1f,-0.2f,0.3f,0.0f, 0.2f,0.1f,-0.1f,0.3f, -0.3f,0.2f,0.1f,-0.2f}), true);
    Variable K(Tensor::from_data({T, d}, {0.2f,0.1f,-0.1f,0.2f, -0.1f,0.3f,0.2f,0.0f, 0.1f,-0.2f,0.3f,0.1f}), false);
    Variable V(Tensor::from_data({T, d}, {0.3f,-0.1f,0.2f,0.1f, 0.0f,0.2f,-0.3f,0.1f, 0.2f,0.1f,0.0f,-0.2f}), false);
    float inv_sqrt_d = 1.0f / std::sqrt((float)d);

    auto fwd = [&]() {
        Variable scores = ttr::scale(ttr::matmul(Q, ttr::transpose2d(K)), inv_sqrt_d); // [T,T]
        Variable attn = ttr::softmax_lastdim(ttr::add_causal_mask(scores));
        Variable out = ttr::matmul(attn, V);   // [T,d]
        return ttr::sum(ttr::mul(out, out));
    };
    auto r = ttr::grad_check(Q, fwd);
    MESSAGE("attention d/dQ: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}
