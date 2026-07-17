// ============================================================================
// test_batchnorm.cpp —— BatchNorm1d 测试（阶段 4 步骤 4）
// ============================================================================
// 验证：
//   1. 训练前向：输出每列均值≈0、方差≈1（γ=1,β=0 时）。
//   2. running 统计量被更新。
//   3. 推理用 running 统计量（与训练行为不同）。
//   4. 反向 dx/dγ/dβ 用有限差分验证。
// ============================================================================

#include "doctest/doctest.h"
#include "core/batchnorm.h"

#include <random>
#include <cmath>

using ttr::Tensor;
using ttr::Shape;
using ttr::BatchNorm1dState;

static Tensor rand2d(std::size_t N, std::size_t C, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(3.0f, 2.0f);   // 非零均值、非单位方差
    Tensor t({N, C});
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
    return t;
}

TEST_CASE("BN: 训练前向输出归一化（均值≈0 方差≈1）") {
    Tensor x = rand2d(64, 4, 1);
    Tensor gamma = Tensor::full({4}, 1.0f);
    Tensor beta = Tensor::zeros({4});
    BatchNorm1dState st; st.init(4);
    Tensor y = ttr::batchnorm1d_forward(x, gamma, beta, st, /*training=*/true);

    // 每列均值≈0，方差≈1
    for (std::size_t c = 0; c < 4; ++c) {
        float mean = 0; for (std::size_t n = 0; n < 64; ++n) mean += y.at({n, c}); mean /= 64;
        float var = 0; for (std::size_t n = 0; n < 64; ++n) { float d = y.at({n, c}) - mean; var += d * d; } var /= 64;
        CHECK(mean == doctest::Approx(0.0f).epsilon(1e-4).scale(1.0));
        CHECK(std::fabs(mean) < 1e-4f);
        CHECK(var == doctest::Approx(1.0f).epsilon(1e-2));
    }
}

TEST_CASE("BN: gamma/beta 缩放平移") {
    Tensor x = rand2d(32, 3, 2);
    Tensor gamma = Tensor::from_data({3}, {2, 3, 4});
    Tensor beta = Tensor::from_data({3}, {10, 20, 30});
    BatchNorm1dState st; st.init(3);
    Tensor y = ttr::batchnorm1d_forward(x, gamma, beta, st, true);
    // 每列均值应≈β（因为归一化后均值0，乘γ还是0，加β）
    for (std::size_t c = 0; c < 3; ++c) {
        float mean = 0; for (std::size_t n = 0; n < 32; ++n) mean += y.at({n, c}); mean /= 32;
        CHECK(mean == doctest::Approx(beta.data()[c]).epsilon(1e-3));
    }
}

TEST_CASE("BN: running 统计量被更新") {
    Tensor x = rand2d(64, 4, 3);
    Tensor gamma = Tensor::full({4}, 1.0f);
    Tensor beta = Tensor::zeros({4});
    BatchNorm1dState st; st.init(4);
    // 初始 running_mean=0, running_var=1
    CHECK(st.running_mean[0] == doctest::Approx(0.0f));
    CHECK(st.running_var[0] == doctest::Approx(1.0f));
    ttr::batchnorm1d_forward(x, gamma, beta, st, true);
    // 一步后应偏离初值（数据均值≈3，方差≈4）
    CHECK(st.running_mean[0] != doctest::Approx(0.0f));
    CHECK(st.running_mean[0] > 0.0f);   // momentum*batch_mean > 0
}

TEST_CASE("BN: 推理模式用 running 统计量") {
    Tensor gamma = Tensor::full({2}, 1.0f);
    Tensor beta = Tensor::zeros({2});
    BatchNorm1dState st; st.init(2);
    // 手动设 running 统计量
    st.running_mean = {5.0f, 10.0f};
    st.running_var = {4.0f, 9.0f};   // std = 2, 3
    // 推理：单样本也能跑
    Tensor x = Tensor::from_data({1, 2}, {7, 16});
    Tensor y = ttr::batchnorm1d_forward(x, gamma, beta, st, /*training=*/false);
    // y = (x - running_mean)/sqrt(running_var+eps)
    // (7-5)/2 = 1.0; (16-10)/3 = 2.0
    CHECK(y.at({0, 0}) == doctest::Approx(1.0f).epsilon(1e-3));
    CHECK(y.at({0, 1}) == doctest::Approx(2.0f).epsilon(1e-3));
}

TEST_CASE("BN: 反向 dgamma/dbeta/dx 有限差分验证") {
    Tensor x = rand2d(16, 3, 5);
    Tensor gamma = Tensor::from_data({3}, {1.2f, 0.8f, 1.5f});
    Tensor beta = Tensor::from_data({3}, {0.1f, -0.2f, 0.3f});
    BatchNorm1dState st; st.init(3);

    Tensor y = ttr::batchnorm1d_forward(x, gamma, beta, st, true);
    Tensor dy = Tensor::full(y.shape(), 1.0f);   // loss=sum(y)
    Tensor dx, dg, db;
    ttr::batchnorm1d_backward(dy, gamma, st, dx, dg, db);

    // 有限差分 loss = sum(BN(x))。注意：扰动后要重新前向（training 会重算统计量）。
    auto loss = [&](const Tensor& xx, const Tensor& gg, const Tensor& bb) {
        BatchNorm1dState s2; s2.init(3);
        Tensor yy = ttr::batchnorm1d_forward(xx, gg, bb, s2, true);
        float sum = 0; const float* p = yy.data();
        for (std::size_t i = 0; i < yy.numel(); ++i) sum += p[i];
        return sum;
    };
    float eps = 1e-2f;

    // dgamma
    for (std::size_t c = 0; c < 3; ++c) {
        float orig = gamma.data()[c];
        gamma.data()[c] = orig + eps; float lp = loss(x, gamma, beta);
        gamma.data()[c] = orig - eps; float lm = loss(x, gamma, beta);
        gamma.data()[c] = orig;
        float gnum = (lp - lm) / (2 * eps);
        CHECK(dg.data()[c] == doctest::Approx(gnum).epsilon(2e-2));
    }
    // dbeta（应等于 N，因为 loss=sum(γx̂+β)，∂/∂β = N）
    for (std::size_t c = 0; c < 3; ++c) CHECK(db.data()[c] == doctest::Approx(16.0f).epsilon(1e-3));

    // dx（抽查几个分量）
    std::mt19937 rng(11);
    std::uniform_int_distribution<std::size_t> pick(0, x.numel() - 1);
    for (int t = 0; t < 10; ++t) {
        std::size_t idx = pick(rng);
        float orig = x.data()[idx];
        x.data()[idx] = orig + eps; float lp = loss(x, gamma, beta);
        x.data()[idx] = orig - eps; float lm = loss(x, gamma, beta);
        x.data()[idx] = orig;
        float gnum = (lp - lm) / (2 * eps);
        CHECK(dx.data()[idx] == doctest::Approx(gnum).epsilon(3e-2).scale(1.0));
    }
}
