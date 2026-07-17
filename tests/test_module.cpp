// ============================================================================
// test_module.cpp —— Module / Linear 测试（阶段 3 步骤 1）
// ============================================================================
// 验证：
//   1. Linear 前向 y = x@W + b 形状与值正确。
//   2. parameters() 收集到 W 和 b。
//   3. 多层 Sequential 风格：参数递归收集。
//   4. Linear 参数梯度可训练（过 grad_check）。
//   5. zero_grad 清零。
// ============================================================================

#include "doctest/doctest.h"
#include "nn/module.h"
#include "core/grad_check.h"

using ttr::Tensor;
using ttr::Variable;
using ttr::Shape;
using ttr::Linear;
using ttr::ReLU;

TEST_CASE("Module: Linear 前向形状正确") {
    Linear fc(3, 2, /*seed=*/1);
    Variable x(Tensor::arange({4, 3}), false);   // batch=4, in=3
    Variable y = fc(x);
    CHECK(y.shape() == Shape{4, 2});
}

TEST_CASE("Module: Linear parameters() 收集 W 和 b") {
    Linear fc(5, 3);
    auto params = fc.parameters();
    REQUIRE(params.size() == 2);
    // W [5,3], b [3]
    CHECK(params[0].shape() == Shape{5, 3});
    CHECK(params[1].shape() == Shape{3});
    for (auto& p : params) CHECK(p.requires_grad());
}

TEST_CASE("Module: Linear 前向值手算校准") {
    // 手工设定 W、b，验证 y = x@W + b
    Linear fc(2, 2, 1);
    // 覆盖随机初始化为已知值
    fc.weight().value() = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    fc.bias().value()   = Tensor::from_data({2}, {10, 20});
    Variable x(Tensor::from_data({1, 2}, {1, 1}), false);
    Variable y = fc(x);
    // [1,1]@[[1,2],[3,4]] = [4,6]; +[10,20] = [14,26]
    CHECK(y.value().at({0, 0}) == doctest::Approx(14));
    CHECK(y.value().at({0, 1}) == doctest::Approx(26));
}

TEST_CASE("Module: Linear 参数梯度检查") {
    Linear fc(3, 2, 7);
    Variable x(Tensor::from_data({2, 3}, {0.5f, -1, 2, 1, 0.3f, -0.7f}), false);

    auto fwd = [&]() { return ttr::sum(fc(x)); };
    // 对 W
    {
        auto r = ttr::grad_check(fc.weight(), fwd);
        MESSAGE("Linear d/dW: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
    // 对 b
    {
        auto r = ttr::grad_check(fc.bias(), fwd);
        MESSAGE("Linear d/db: max_rel_err=", r.max_rel_err);
        CHECK(r.passed);
    }
}

TEST_CASE("Module: 两层 MLP 参数递归收集") {
    // 一个自定义 Module：fc1 -> relu -> fc2
    struct MLP : ttr::Module {
        Linear fc1{4, 8, 1};
        ReLU act;
        Linear fc2{8, 2, 2};
        MLP() { register_module(&fc1); register_module(&act); register_module(&fc2); }
        Variable forward(const Variable& x) override { return fc2(act(fc1(x))); }
    };
    MLP model;
    auto params = model.parameters();
    // fc1: W[4,8]+b[8], fc2: W[8,2]+b[2] = 4 个参数（ReLU 无参数）
    REQUIRE(params.size() == 4);
    CHECK(params[0].shape() == Shape{4, 8});
    CHECK(params[1].shape() == Shape{8});
    CHECK(params[2].shape() == Shape{8, 2});
    CHECK(params[3].shape() == Shape{2});
}

TEST_CASE("Module: 两层 MLP 端到端梯度检查") {
    struct MLP : ttr::Module {
        Linear fc1{3, 5, 1};
        ReLU act;
        Linear fc2{5, 2, 2};
        MLP() { register_module(&fc1); register_module(&act); register_module(&fc2); }
        Variable forward(const Variable& x) override { return fc2(act(fc1(x))); }
    };
    MLP model;
    Variable x(Tensor::from_data({2, 3}, {0.5f, -1, 2, 1, 0.3f, -0.7f}), false);
    auto fwd = [&]() { return ttr::sum(model(x)); };
    auto r = ttr::grad_check(model.fc1.weight(), fwd);
    MESSAGE("MLP d/dW1: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("Module: zero_grad 清零") {
    Linear fc(3, 2, 1);
    Variable x(Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}), false);
    Variable loss = ttr::sum(fc(x));
    loss.backward();
    // 梯度非零
    CHECK(fc.weight().grad().data()[0] != doctest::Approx(0.0f));
    fc.zero_grad();
    // 清零后
    for (std::size_t i = 0; i < fc.weight().value().numel(); ++i)
        CHECK(fc.weight().grad().data()[i] == doctest::Approx(0.0f));
}
