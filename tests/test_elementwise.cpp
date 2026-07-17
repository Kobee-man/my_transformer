// ============================================================================
// test_elementwise.cpp —— 逐元素运算测试（阶段 1 步骤 3）
// ============================================================================
// 核心验证策略（铁律"先做对再做快"）：
//   用【不连续张量】走慢路径 vs【连续张量】走 SIMD 快路径，两条路径对拍。
//   再用手算参考值验证绝对正确性。
//
// 覆盖：
//   1. add/sub/mul/div 逐元素正确（连续、SIMD 路径）。
//   2. 尾巴处理（元素数不是 8 的倍数）。
//   3. 大张量并行路径正确（超过并行阈值）。
//   4. 不连续张量（transpose 后）走慢路径正确。
//   5. 快慢路径结果一致（对拍）。
//   6. 标量运算、relu、exp/log。
//   7. 形状不一致抛异常。
// ============================================================================

#include "doctest/doctest.h"
#include "core/tensor.h"
#include "core/elementwise.h"

#include <cmath>
#include <vector>

using ttr::Tensor;
using ttr::Shape;

TEST_CASE("Elementwise: add 基本正确（连续）") {
    Tensor a = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor b = Tensor::from_data({2, 3}, {10, 20, 30, 40, 50, 60});
    Tensor c = ttr::add(a, b);
    float* p = c.data();
    float expect[] = {11, 22, 33, 44, 55, 66};
    for (int i = 0; i < 6; ++i) CHECK(p[i] == doctest::Approx(expect[i]));
}

TEST_CASE("Elementwise: sub/mul/div 正确") {
    Tensor a = Tensor::from_data({4}, {10, 20, 30, 40});
    Tensor b = Tensor::from_data({4}, {2, 4, 5, 8});
    {
        float* p = ttr::sub(a, b).data();
        float e[] = {8, 16, 25, 32};
        for (int i = 0; i < 4; ++i) CHECK(p[i] == doctest::Approx(e[i]));
    }
    {
        float* p = ttr::mul(a, b).data();
        float e[] = {20, 80, 150, 320};
        for (int i = 0; i < 4; ++i) CHECK(p[i] == doctest::Approx(e[i]));
    }
    {
        float* p = ttr::div(a, b).data();
        float e[] = {5, 5, 6, 5};
        for (int i = 0; i < 4; ++i) CHECK(p[i] == doctest::Approx(e[i]));
    }
}

TEST_CASE("Elementwise: 运算符重载") {
    Tensor a = Tensor::full({10}, 3.0f);
    Tensor b = Tensor::full({10}, 4.0f);
    Tensor c = a + b;
    for (std::size_t i = 0; i < 10; ++i) CHECK(c.data()[i] == doctest::Approx(7.0f));
}

TEST_CASE("Elementwise: 尾巴处理（非 8 倍数）") {
    // 13 个元素：8 走 SIMD + 5 走标量尾巴
    std::vector<float> va(13), vb(13);
    for (int i = 0; i < 13; ++i) { va[i] = i + 1; vb[i] = (i + 1) * 2; }
    Tensor a = Tensor::from_data({13}, va);
    Tensor b = Tensor::from_data({13}, vb);
    Tensor c = ttr::add(a, b);
    for (int i = 0; i < 13; ++i) CHECK(c.data()[i] == doctest::Approx(va[i] + vb[i]));
}

TEST_CASE("Elementwise: 大张量并行路径正确") {
    // 超过并行阈值 32768，走 parallel_for 分支
    constexpr std::size_t N = 100000;
    std::vector<float> va(N), vb(N);
    for (std::size_t i = 0; i < N; ++i) { va[i] = (i % 100) * 0.5f; vb[i] = (i % 7) * 1.5f; }
    Tensor a = Tensor::from_data({N}, va);
    Tensor b = Tensor::from_data({N}, vb);
    Tensor c = ttr::mul(a, b);
    for (std::size_t i = 0; i < N; ++i) CHECK(c.data()[i] == doctest::Approx(va[i] * vb[i]));
}

TEST_CASE("Elementwise: 不连续张量走慢路径 + 与快路径对拍") {
    // a、b 连续，构造它们的转置（不连续），分别相加，结果逻辑应一致。
    Tensor a = Tensor::arange({3, 4});        // 连续
    Tensor b = Tensor::arange({3, 4});        // 连续
    Tensor at = ttr::transpose(a, 0, 1);      // 不连续 [4,3]
    Tensor bt = ttr::transpose(b, 0, 1);      // 不连续 [4,3]

    Tensor slow = ttr::add(at, bt);           // 慢路径（不连续）
    // 参考：at[i][j]+bt[i][j] = 2 * at[i][j]
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(slow.at({i, j}) == doctest::Approx(2 * at.at({i, j})));
}

TEST_CASE("Elementwise: 快慢路径对拍（同逻辑数据）") {
    Tensor a = Tensor::arange({3, 4});
    Tensor b = Tensor::full({3, 4}, 5.0f);

    // 快路径：连续 a + 连续 b
    Tensor fast = ttr::add(a, b);
    // 慢路径：把 a 转置再转回来会连续，改用 contiguous 前的不连续版本对比
    Tensor at = ttr::transpose(a, 0, 1);
    Tensor bt = ttr::transpose(b, 0, 1);
    Tensor slow = ttr::add(at, bt);           // 结果是 [4,3] 布局

    // fast[i][j] 应等于 slow[j][i]
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 4; ++j)
            CHECK(fast.at({i, j}) == doctest::Approx(slow.at({j, i})));
}

TEST_CASE("Elementwise: 标量运算") {
    Tensor a = Tensor::arange({10});          // 0..9
    Tensor b = ttr::add_scalar(a, 100.0f);
    for (std::size_t i = 0; i < 10; ++i) CHECK(b.data()[i] == doctest::Approx(i + 100.0f));
    Tensor c = ttr::mul_scalar(a, 3.0f);
    for (std::size_t i = 0; i < 10; ++i) CHECK(c.data()[i] == doctest::Approx(i * 3.0f));
}

TEST_CASE("Elementwise: relu") {
    Tensor a = Tensor::from_data({8}, {-3, -1, 0, 2, -5, 4, -0.5f, 7});
    Tensor r = ttr::relu(a);
    float e[] = {0, 0, 0, 2, 0, 4, 0, 7};
    for (int i = 0; i < 8; ++i) CHECK(r.data()[i] == doctest::Approx(e[i]));
}

TEST_CASE("Elementwise: exp / log 与标准库一致") {
    Tensor a = Tensor::from_data({4}, {0.0f, 1.0f, 2.0f, 3.0f});
    Tensor e = ttr::exp_(a);
    for (int i = 0; i < 4; ++i) CHECK(e.data()[i] == doctest::Approx(std::exp((float)i)));
    Tensor b = Tensor::from_data({3}, {1.0f, 2.718281828f, 10.0f});
    Tensor l = ttr::log_(b);
    CHECK(l.data()[0] == doctest::Approx(0.0f));
    CHECK(l.data()[1] == doctest::Approx(1.0f).epsilon(1e-5));
}

TEST_CASE("Elementwise: 形状不一致抛异常") {
    Tensor a = Tensor::arange({2, 3});
    Tensor b = Tensor::arange({3, 2});
    CHECK_THROWS(ttr::add(a, b));
}
