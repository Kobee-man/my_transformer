// ============================================================================
// test_optimizer.cpp —— 优化器测试（阶段 3 步骤 3）
// ============================================================================
// 验证：
//   1. SGD 一步更新正确：p -= lr*grad。
//   2. SGD momentum 累积。
//   3. Adam 一步更新方向正确（往降低 loss 方向走）。
//   4. 优化器能真正降低一个简单二次函数的 loss（收敛性）。
//   5. zero_grad 生效。
// ============================================================================

#include "doctest/doctest.h"
#include "core/autograd.h"
#include "core/autograd_ops.h"
#include "nn/optimizer.h"

using ttr::Tensor;
using ttr::Variable;

TEST_CASE("Optimizer: SGD 一步更新 p -= lr*grad") {
    Variable p(Tensor::from_data({3}, {1, 2, 3}), true);
    // 手动设梯度：先 backward 一个 sum(p) → grad 全 1
    Variable loss = ttr::sum(p);
    loss.backward();

    ttr::SGD opt({p}, /*lr=*/0.1f);
    opt.step();
    // p -= 0.1 * 1 → [0.9, 1.9, 2.9]
    CHECK(p.value().data()[0] == doctest::Approx(0.9f));
    CHECK(p.value().data()[1] == doctest::Approx(1.9f));
    CHECK(p.value().data()[2] == doctest::Approx(2.9f));
}

TEST_CASE("Optimizer: SGD momentum 累积") {
    Variable p(Tensor::from_data({1}, {10}), true);
    ttr::SGD opt({p}, /*lr=*/0.1f, /*momentum=*/0.9f);

    // 连续两步，梯度都为 1
    for (int s = 0; s < 2; ++s) {
        Variable loss = ttr::sum(p);
        loss.backward();
        opt.step();
    }
    // step1: v=1, p-=0.1*1 → 9.9
    // step2: v=0.9*1+1=1.9, p-=0.1*1.9 → 9.9-0.19=9.71
    CHECK(p.value().data()[0] == doctest::Approx(9.71f).epsilon(1e-4));
}

TEST_CASE("Optimizer: Adam 降低 loss（收敛 f=sum((p-3)^2)）") {
    // 目标：把 p 优化到 3（loss 最小）。初值 0。
    Variable p(Tensor::from_data({4}, {0, 0, 0, 0}), true);
    Tensor target = Tensor::full({4}, 3.0f);
    ttr::Adam opt({p}, /*lr=*/0.1f);

    float first_loss = 0.0f, last_loss = 0.0f;
    for (int step = 0; step < 200; ++step) {
        // loss = sum((p - 3)^2)，用 mse*N 也行；这里手工构造
        Variable diff = p + Variable(Tensor::full({4}, -3.0f), false);  // p-3
        Variable loss = ttr::sum(diff * diff);
        opt.zero_grad();
        loss.backward();
        opt.step();
        if (step == 0) first_loss = loss.value().data()[0];
        last_loss = loss.value().data()[0];
    }
    MESSAGE("Adam: first_loss=", first_loss, " last_loss=", last_loss);
    CHECK(last_loss < first_loss);           // loss 下降
    CHECK(last_loss < 0.01f);                // 基本收敛到 0
    for (int i = 0; i < 4; ++i)
        CHECK(p.value().data()[i] == doctest::Approx(3.0f).epsilon(1e-2));  // p→3
}

TEST_CASE("Optimizer: SGD 收敛同一二次函数") {
    Variable p(Tensor::from_data({4}, {0, 0, 0, 0}), true);
    ttr::SGD opt({p}, /*lr=*/0.1f);
    float last_loss = 0.0f;
    for (int step = 0; step < 200; ++step) {
        Variable diff = p + Variable(Tensor::full({4}, -3.0f), false);
        Variable loss = ttr::sum(diff * diff);
        opt.zero_grad();
        loss.backward();
        opt.step();
        last_loss = loss.value().data()[0];
    }
    CHECK(last_loss < 0.01f);
}

TEST_CASE("Optimizer: zero_grad 生效") {
    Variable p(Tensor::from_data({3}, {1, 2, 3}), true);
    Variable loss = ttr::sum(p);
    loss.backward();
    ttr::SGD opt({p}, 0.1f);
    opt.zero_grad();
    for (int i = 0; i < 3; ++i) CHECK(p.grad().data()[i] == doctest::Approx(0.0f));
}

TEST_CASE("Optimizer: clip_grad_norm_ 裁剪与缩放") {
    // 梯度 [3,4] 全局范数 = 5。max_norm=1 → 缩放 1/5 → [0.6,0.8]，新范数=1。
    Variable p(Tensor::zeros({2}), true);
    p.grad().data()[0] = 3.0f;
    p.grad().data()[1] = 4.0f;
    std::vector<Variable> params = {p};
    float norm = ttr::clip_grad_norm_(params, 1.0f);
    CHECK(norm == doctest::Approx(5.0f));                    // 返回裁剪前范数
    CHECK(p.grad().data()[0] == doctest::Approx(0.6f));
    CHECK(p.grad().data()[1] == doctest::Approx(0.8f));

    // 范数已小于 max_norm 时不改动。
    Variable q(Tensor::zeros({2}), true);
    q.grad().data()[0] = 0.3f;
    q.grad().data()[1] = 0.4f;   // 范数 0.5 < 1
    std::vector<Variable> qs = {q};
    ttr::clip_grad_norm_(qs, 1.0f);
    CHECK(q.grad().data()[0] == doctest::Approx(0.3f));
    CHECK(q.grad().data()[1] == doctest::Approx(0.4f));
}
