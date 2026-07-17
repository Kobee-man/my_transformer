// ============================================================================
// test_conv.cpp —— Conv2d (im2col+GEMM) 测试（阶段 4 步骤 2）
// ============================================================================
// 验证：
//   1. im2col 展开正确（小例子手算）。
//   2. conv2d 前向手算校准（已知核，验证输出）。
//   3. conv2d 反向 dx/dW/db 用有限差分验证（数值梯度）。
//   4. padding / stride 正确。
// ============================================================================

#include "doctest/doctest.h"
#include "core/conv.h"

#include <random>
#include <cmath>

using ttr::Tensor;
using ttr::Shape;
using ttr::ConvParams;

static Tensor rand4d(std::size_t a, std::size_t b, std::size_t c, std::size_t d, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tensor t({a, b, c, d});
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
    return t;
}

// 前向标量 loss = sum(conv2d(x,W,b))
static float conv_loss(const Tensor& x, const Tensor& W, const Tensor& b, const ConvParams& p) {
    Tensor y = ttr::conv2d_forward(x, W, b, p);
    const float* py = y.data();
    float s = 0;
    for (std::size_t i = 0; i < y.numel(); ++i) s += py[i];
    return s;
}

TEST_CASE("Conv: 前向手算（1x1x3x3 输入, 1x1x2x2 核, stride1 pad0）") {
    // 输入 [[1,2,3],[4,5,6],[7,8,9]]
    Tensor x = Tensor::from_data({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    // 核全 1 → 每个输出是 2x2 窗口之和
    Tensor W = Tensor::from_data({1, 1, 2, 2}, {1, 1, 1, 1});
    Tensor b = Tensor::zeros({1});
    ConvParams p{1, 0};
    Tensor y = ttr::conv2d_forward(x, W, b, p);
    // 输出 2x2: [[1+2+4+5, 2+3+5+6],[4+5+7+8,5+6+8+9]] = [[12,16],[24,28]]
    CHECK(y.shape() == Shape{1, 1, 2, 2});
    CHECK(y.at({0, 0, 0, 0}) == doctest::Approx(12));
    CHECK(y.at({0, 0, 0, 1}) == doctest::Approx(16));
    CHECK(y.at({0, 0, 1, 0}) == doctest::Approx(24));
    CHECK(y.at({0, 0, 1, 1}) == doctest::Approx(28));
}

TEST_CASE("Conv: bias 加到每个输出通道") {
    Tensor x = Tensor::from_data({1, 1, 2, 2}, {1, 1, 1, 1});
    Tensor W = Tensor::from_data({2, 1, 2, 2}, {1, 1, 1, 1,  2, 2, 2, 2});  // 2 输出通道
    Tensor b = Tensor::from_data({2}, {10, 20});
    Tensor y = ttr::conv2d_forward(x, W, b, {1, 0});
    // 通道0: 1+1+1+1+10=14; 通道1: 2+2+2+2+20=28
    CHECK(y.at({0, 0, 0, 0}) == doctest::Approx(14));
    CHECK(y.at({0, 1, 0, 0}) == doctest::Approx(28));
}

TEST_CASE("Conv: padding 输出尺寸") {
    Tensor x = rand4d(1, 1, 5, 5, 1);
    Tensor W = rand4d(1, 1, 3, 3, 2);
    Tensor b = Tensor::zeros({1});
    // pad=1, stride=1, k=3 → OH=(5+2-3)/1+1=5，尺寸不变
    Tensor y = ttr::conv2d_forward(x, W, b, {1, 1});
    CHECK(y.shape() == Shape{1, 1, 5, 5});
}

TEST_CASE("Conv: stride=2 输出尺寸") {
    Tensor x = rand4d(1, 1, 6, 6, 1);
    Tensor W = rand4d(1, 1, 2, 2, 2);
    Tensor b = Tensor::zeros({1});
    // OH=(6-2)/2+1=3
    Tensor y = ttr::conv2d_forward(x, W, b, {2, 0});
    CHECK(y.shape() == Shape{1, 1, 3, 3});
}

TEST_CASE("Conv: 反向 dW 有限差分验证") {
    Tensor x = rand4d(2, 3, 5, 5, 1);
    Tensor W = rand4d(4, 3, 3, 3, 2);
    Tensor b = Tensor::zeros({4});
    ConvParams p{1, 1};

    // 解析梯度：loss=sum(y) → dy 全 1
    Tensor y = ttr::conv2d_forward(x, W, b, p);
    Tensor dy = Tensor::full(y.shape(), 1.0f);
    Tensor dx, dW, db;
    ttr::conv2d_backward(dy, x, W, p, dx, dW, db);

    // 数值梯度：扰动 W 的若干分量
    float eps = 1e-2f;
    std::mt19937 rng(99);
    std::uniform_int_distribution<std::size_t> pick(0, W.numel() - 1);
    float* pW = W.data();
    for (int t = 0; t < 15; ++t) {
        std::size_t idx = pick(rng);
        float orig = pW[idx];
        pW[idx] = orig + eps; float lp = conv_loss(x, W, b, p);
        pW[idx] = orig - eps; float lm = conv_loss(x, W, b, p);
        pW[idx] = orig;
        float gnum = (lp - lm) / (2 * eps);
        CHECK(dW.data()[idx] == doctest::Approx(gnum).epsilon(2e-2));
    }
}

TEST_CASE("Conv: 反向 dx 有限差分验证") {
    Tensor x = rand4d(2, 3, 5, 5, 3);
    Tensor W = rand4d(4, 3, 3, 3, 4);
    Tensor b = Tensor::zeros({4});
    ConvParams p{1, 1};

    Tensor y = ttr::conv2d_forward(x, W, b, p);
    Tensor dy = Tensor::full(y.shape(), 1.0f);
    Tensor dx, dW, db;
    ttr::conv2d_backward(dy, x, W, p, dx, dW, db);

    float eps = 1e-2f;
    std::mt19937 rng(7);
    std::uniform_int_distribution<std::size_t> pick(0, x.numel() - 1);
    float* px = x.data();
    for (int t = 0; t < 15; ++t) {
        std::size_t idx = pick(rng);
        float orig = px[idx];
        px[idx] = orig + eps; float lp = conv_loss(x, W, b, p);
        px[idx] = orig - eps; float lm = conv_loss(x, W, b, p);
        px[idx] = orig;
        float gnum = (lp - lm) / (2 * eps);
        CHECK(dx.data()[idx] == doctest::Approx(gnum).epsilon(2e-2));
    }
}

TEST_CASE("Conv: 反向 db = 每通道输出元素数") {
    Tensor x = rand4d(2, 3, 5, 5, 5);
    Tensor W = rand4d(4, 3, 3, 3, 6);
    Tensor b = Tensor::zeros({4});
    ConvParams p{1, 1};
    Tensor y = ttr::conv2d_forward(x, W, b, p);
    Tensor dy = Tensor::full(y.shape(), 1.0f);
    Tensor dx, dW, db;
    ttr::conv2d_backward(dy, x, W, p, dx, dW, db);
    // dy 全 1 → db[c] = N*OH*OW。N=2, OH=OW=5 → 50
    for (std::size_t c = 0; c < 4; ++c) CHECK(db.data()[c] == doctest::Approx(50.0f));
}
