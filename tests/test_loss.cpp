// ============================================================================
// test_loss.cpp —— CrossEntropy 损失测试（阶段 3 步骤 2）
// ============================================================================
// 验证：
//   1. 前向值与手算一致。
//   2. 数值稳定：极大 logits（会让朴素 exp 溢出）仍得正常有限值。
//   3. 梯度检查通过（闭式解 softmax - onehot）。
//   4. 完美预测 loss 接近 0，错误预测 loss 大。
//   5. argmax_rows 正确。
// ============================================================================

#include "doctest/doctest.h"
#include "core/autograd.h"
#include "core/grad_check.h"
#include "nn/loss.h"

#include <cmath>

using ttr::Tensor;
using ttr::Variable;

TEST_CASE("Loss: cross_entropy 前向手算") {
    // 2 类，logits=[[1,1]]，两类均等 → softmax=[0.5,0.5]，标签 0
    // loss = -log(0.5) = 0.6931
    Variable logits(Tensor::from_data({1, 2}, {1, 1}), true);
    Variable loss = ttr::cross_entropy(logits, {0});
    CHECK(loss.value().data()[0] == doctest::Approx(std::log(2.0f)).epsilon(1e-4));
}

TEST_CASE("Loss: 数值稳定（极大 logits 不溢出）") {
    // 朴素 exp(1000) = inf，稳定版先减最大值应正常。
    Variable logits(Tensor::from_data({1, 3}, {1000, 1000, 1000}), true);
    Variable loss = ttr::cross_entropy(logits, {0});
    // 三类均等 → -log(1/3) = log(3)
    float v = loss.value().data()[0];
    CHECK(std::isfinite(v));
    CHECK(v == doctest::Approx(std::log(3.0f)).epsilon(1e-4));
}

TEST_CASE("Loss: 完美预测 loss 接近 0") {
    // 标签 0 的 logit 远大于其它 → 概率≈1 → loss≈0
    Variable logits(Tensor::from_data({1, 3}, {100, 0, 0}), true);
    Variable loss = ttr::cross_entropy(logits, {0});
    CHECK(loss.value().data()[0] == doctest::Approx(0.0f).epsilon(1e-3));
}

TEST_CASE("Loss: 错误预测 loss 大") {
    // 标签 2，但模型强烈认为是 0 → loss 大
    Variable logits(Tensor::from_data({1, 3}, {100, 0, 0}), true);
    Variable loss = ttr::cross_entropy(logits, {2});
    CHECK(loss.value().data()[0] > 50.0f);
}

TEST_CASE("Loss: 梯度检查（闭式解 softmax - onehot）") {
    Variable logits(Tensor::from_data({2, 3}, {0.5f, -1, 2, 1, 0.3f, -0.7f}), true);
    std::vector<int> target = {2, 0};
    auto fwd = [&]() { return ttr::cross_entropy(logits, target); };
    auto r = ttr::grad_check(logits, fwd);
    MESSAGE("cross_entropy: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("Loss: batch 平均") {
    // 两个样本，损失应是各自的平均
    Variable logits(Tensor::from_data({2, 2}, {1, 1, 1, 1}), true);
    Variable loss = ttr::cross_entropy(logits, {0, 1});
    // 每个样本 -log(0.5)=log2，平均还是 log2
    CHECK(loss.value().data()[0] == doctest::Approx(std::log(2.0f)).epsilon(1e-4));
}

TEST_CASE("Loss: masked_cross_entropy 等价于只在有效位算的 CE") {
    // 3 个位置，只有第 1 个 mask=1 → loss 应等于单独对第 1 个位置算 CE。
    Variable logits(Tensor::from_data({3, 2}, {1, 1, 2, 0, 0, 3}), true);
    std::vector<int> target = {0, 0, 1};
    std::vector<float> mask = {0.0f, 1.0f, 0.0f};   // 只算第 1 个
    Variable loss = ttr::masked_cross_entropy(logits, target, mask);
    // 第 1 个位置 logits=[2,0]，标签 0 → -log(softmax([2,0])[0])
    float e2 = std::exp(2.0f), e0 = std::exp(0.0f);
    float expected = -std::log(e2 / (e2 + e0));
    CHECK(loss.value().data()[0] == doctest::Approx(expected).epsilon(1e-4));
}

TEST_CASE("Loss: masked_cross_entropy 全 1 mask 等价普通 CE") {
    Variable a(Tensor::from_data({2, 3}, {0.5f, -1, 2, 1, 0.3f, -0.7f}), true);
    Variable b(Tensor::from_data({2, 3}, {0.5f, -1, 2, 1, 0.3f, -0.7f}), true);
    std::vector<int> target = {2, 0};
    Variable ce = ttr::cross_entropy(a, target);
    Variable mce = ttr::masked_cross_entropy(b, target, {1.0f, 1.0f});
    CHECK(mce.value().data()[0] == doctest::Approx(ce.value().data()[0]).epsilon(1e-5));
}

TEST_CASE("Loss: masked_cross_entropy 梯度检查（被屏蔽位梯度为 0）") {
    Variable logits(Tensor::from_data({3, 3},
        {0.5f,-1,2, 1,0.3f,-0.7f, -0.2f,0.8f,0.1f}), true);
    std::vector<int> target = {2, 0, 1};
    std::vector<float> mask = {1.0f, 0.0f, 1.0f};   // 中间位屏蔽

    auto fwd = [&]() { return ttr::masked_cross_entropy(logits, target, mask); };
    auto r = ttr::grad_check(logits, fwd);
    MESSAGE("masked_ce: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);

    // 被屏蔽行（第 1 行）梯度应全 0
    logits.zero_grad();
    fwd().backward();
    for (int c = 0; c < 3; ++c)
        CHECK(logits.grad().at({1, (std::size_t)c}) == doctest::Approx(0.0f));
}

TEST_CASE("Loss: argmax_rows") {
    Tensor t = Tensor::from_data({2, 3}, {1, 5, 2, 8, 3, 4});
    auto am = ttr::argmax_rows(t);
    REQUIRE(am.size() == 2);
    CHECK(am[0] == 1);   // 行0最大是 5，下标 1
    CHECK(am[1] == 0);   // 行1最大是 8，下标 0
}
