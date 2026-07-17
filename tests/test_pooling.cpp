// ============================================================================
// test_pooling.cpp —— MaxPool / AvgPool 测试（阶段 4 步骤 3）
// ============================================================================
// 验证前向手算 + 反向有限差分。
// ============================================================================

#include "doctest/doctest.h"
#include "core/pooling.h"

#include <random>
#include <vector>

using ttr::Tensor;
using ttr::Shape;

static Tensor rand4d(std::size_t a, std::size_t b, std::size_t c, std::size_t d, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tensor t({a, b, c, d});
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
    return t;
}

TEST_CASE("MaxPool: 前向手算 2x2 stride2") {
    // 4x4 → 2x2，每 2x2 窗口取最大
    Tensor x = Tensor::from_data({1, 1, 4, 4}, {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16});
    std::vector<std::size_t> argmax;
    Tensor y = ttr::maxpool2d_forward(x, 2, 2, argmax);
    CHECK(y.shape() == Shape{1, 1, 2, 2});
    // 窗口最大: [[6,8],[14,16]]
    CHECK(y.at({0, 0, 0, 0}) == doctest::Approx(6));
    CHECK(y.at({0, 0, 0, 1}) == doctest::Approx(8));
    CHECK(y.at({0, 0, 1, 0}) == doctest::Approx(14));
    CHECK(y.at({0, 0, 1, 1}) == doctest::Approx(16));
}

TEST_CASE("MaxPool: 反向梯度只传给最大位置") {
    Tensor x = Tensor::from_data({1, 1, 2, 2}, {1, 5, 3, 2});
    std::vector<std::size_t> argmax;
    Tensor y = ttr::maxpool2d_forward(x, 2, 2, argmax);   // 输出 1 个: max=5
    Tensor dy = Tensor::full(y.shape(), 1.0f);
    Tensor dx = ttr::maxpool2d_backward(dy, argmax, x.shape());
    // 只有值 5 的位置 (0,0,0,1) 得梯度 1，其余 0
    CHECK(dx.at({0, 0, 0, 0}) == doctest::Approx(0));
    CHECK(dx.at({0, 0, 0, 1}) == doctest::Approx(1));
    CHECK(dx.at({0, 0, 1, 0}) == doctest::Approx(0));
    CHECK(dx.at({0, 0, 1, 1}) == doctest::Approx(0));
}

TEST_CASE("AvgPool: 前向手算") {
    Tensor x = Tensor::from_data({1, 1, 2, 2}, {1, 2, 3, 4});
    Tensor y = ttr::avgpool2d_forward(x, 2, 2);
    // 均值 = (1+2+3+4)/4 = 2.5
    CHECK(y.at({0, 0, 0, 0}) == doctest::Approx(2.5f));
}

TEST_CASE("AvgPool: 反向梯度均分") {
    Tensor x = Tensor::from_data({1, 1, 2, 2}, {1, 2, 3, 4});
    Tensor y = ttr::avgpool2d_forward(x, 2, 2);
    Tensor dy = Tensor::full(y.shape(), 1.0f);
    Tensor dx = ttr::avgpool2d_backward(dy, x.shape(), 2, 2);
    // 每个位置得 1/4 = 0.25
    for (std::size_t i = 0; i < 4; ++i) CHECK(dx.data()[i] == doctest::Approx(0.25f));
}

TEST_CASE("MaxPool: 反向有限差分验证") {
    Tensor x = rand4d(2, 3, 6, 6, 1);
    std::vector<std::size_t> argmax;
    Tensor y = ttr::maxpool2d_forward(x, 2, 2, argmax);
    Tensor dy = Tensor::full(y.shape(), 1.0f);
    Tensor dx = ttr::maxpool2d_backward(dy, argmax, x.shape());

    // loss=sum(maxpool(x))。扰动 x 分量对拍。
    auto loss = [&](const Tensor& xx) {
        std::vector<std::size_t> am;
        Tensor yy = ttr::maxpool2d_forward(xx, 2, 2, am);
        float s = 0; const float* p = yy.data();
        for (std::size_t i = 0; i < yy.numel(); ++i) s += p[i];
        return s;
    };
    float eps = 1e-3f;
    std::mt19937 rng(5);
    std::uniform_int_distribution<std::size_t> pick(0, x.numel() - 1);
    float* px = x.data();
    for (int t = 0; t < 15; ++t) {
        std::size_t idx = pick(rng);
        float orig = px[idx];
        px[idx] = orig + eps; float lp = loss(x);
        px[idx] = orig - eps; float lm = loss(x);
        px[idx] = orig;
        float gnum = (lp - lm) / (2 * eps);
        CHECK(dx.data()[idx] == doctest::Approx(gnum).epsilon(1e-2));
    }
}
