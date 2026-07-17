// ============================================================================
// test_reduce.cpp —— 规约运算测试（阶段 1 步骤 5）
// ============================================================================
// 验证 sum/max/mean 的全局与沿轴规约：
//   1. 全局 sum/max/mean（连续，走 SIMD）与手算一致。
//   2. 全局规约在不连续张量上正确（走慢路径）。
//   3. 沿轴 sum：[2,3] 沿 axis=0 → [3]，沿 axis=1 → [2]。
//   4. keepdim 语义。
//   5. 沿轴 max / mean。
//   6. 三维沿轴规约。
//   7. axis 越界抛异常。
// ============================================================================

#include "doctest/doctest.h"
#include "core/tensor.h"
#include "core/reduce.h"

#include <vector>

using ttr::Tensor;
using ttr::Shape;

TEST_CASE("Reduce: 全局 sum（连续，SIMD 路径）") {
    // 0+1+...+99 = 4950
    Tensor t = Tensor::arange({100});
    CHECK(ttr::sum_all(t) == doctest::Approx(4950.0f));
}

TEST_CASE("Reduce: 全局 sum 尾巴处理（非 8 倍数）") {
    Tensor t = Tensor::arange({13});          // 0+..+12 = 78
    CHECK(ttr::sum_all(t) == doctest::Approx(78.0f));
}

TEST_CASE("Reduce: 全局 max") {
    Tensor t = Tensor::from_data({6}, {-3, 7, 2, 100, -50, 99});
    CHECK(ttr::max_all(t) == doctest::Approx(100.0f));
}

TEST_CASE("Reduce: 全局 mean") {
    Tensor t = Tensor::from_data({4}, {2, 4, 6, 8});
    CHECK(ttr::mean_all(t) == doctest::Approx(5.0f));
}

TEST_CASE("Reduce: 全局 sum 在不连续张量上正确") {
    Tensor t = Tensor::arange({3, 4});        // 和 = 0+..+11 = 66
    Tensor tt = ttr::transpose(t, 0, 1);      // 不连续，元素相同，和不变
    CHECK(ttr::sum_all(tt) == doctest::Approx(66.0f));
}

TEST_CASE("Reduce: 沿 axis=0 求和 [2,3] → [3]") {
    // [[1,2,3],[4,5,6]]，沿 axis=0（跨行）求和 → [5,7,9]
    Tensor t = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor s = ttr::sum(t, 0);
    CHECK(s.shape() == Shape{3});
    CHECK(s.at({0}) == doctest::Approx(5));
    CHECK(s.at({1}) == doctest::Approx(7));
    CHECK(s.at({2}) == doctest::Approx(9));
}

TEST_CASE("Reduce: 沿 axis=1 求和 [2,3] → [2]") {
    // 沿 axis=1（跨列）求和 → [6, 15]
    Tensor t = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor s = ttr::sum(t, 1);
    CHECK(s.shape() == Shape{2});
    CHECK(s.at({0}) == doctest::Approx(6));    // 1+2+3
    CHECK(s.at({1}) == doctest::Approx(15));   // 4+5+6
}

TEST_CASE("Reduce: keepdim 保留被规约轴为 1") {
    Tensor t = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor s = ttr::sum(t, 1, /*keepdim=*/true);
    CHECK(s.shape() == Shape{2, 1});           // 保留为 [2,1]
    CHECK(s.at({0, 0}) == doctest::Approx(6));
    CHECK(s.at({1, 0}) == doctest::Approx(15));
}

TEST_CASE("Reduce: 沿轴 max") {
    Tensor t = Tensor::from_data({2, 3}, {1, 9, 3, 7, 2, 8});
    Tensor m0 = ttr::max(t, 0);                // [max(1,7),max(9,2),max(3,8)] = [7,9,8]
    CHECK(m0.at({0}) == doctest::Approx(7));
    CHECK(m0.at({1}) == doctest::Approx(9));
    CHECK(m0.at({2}) == doctest::Approx(8));
    Tensor m1 = ttr::max(t, 1);                // [max行0=9, max行1=8]
    CHECK(m1.at({0}) == doctest::Approx(9));
    CHECK(m1.at({1}) == doctest::Approx(8));
}

TEST_CASE("Reduce: 沿轴 mean") {
    Tensor t = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor m = ttr::mean(t, 1);                // [(1+2+3)/3, (4+5+6)/3] = [2, 5]
    CHECK(m.at({0}) == doctest::Approx(2.0f));
    CHECK(m.at({1}) == doctest::Approx(5.0f));
}

TEST_CASE("Reduce: 三维沿 axis=1 求和 [2,3,4] → [2,4]") {
    Tensor t = Tensor::arange({2, 3, 4});
    Tensor s = ttr::sum(t, 1);
    CHECK(s.shape() == Shape{2, 4});
    // 手算验证一个位置：s[0][k] = t[0][0][k]+t[0][1][k]+t[0][2][k]
    for (std::size_t k = 0; k < 4; ++k) {
        float expect = t.at({0, 0, k}) + t.at({0, 1, k}) + t.at({0, 2, k});
        CHECK(s.at({0, k}) == doctest::Approx(expect));
    }
}

TEST_CASE("Reduce: axis 越界抛异常") {
    Tensor t = Tensor::arange({2, 3});
    CHECK_THROWS(ttr::sum(t, 2));
}

TEST_CASE("Reduce: 大张量全局 sum（验证 SIMD 累加器 + double 精度基准）") {
    constexpr std::size_t N = 100000;
    std::vector<float> v(N);
    double ref = 0.0;
    for (std::size_t i = 0; i < N; ++i) { v[i] = (i % 13) * 0.25f; ref += v[i]; }
    Tensor t = Tensor::from_data({N}, v);
    CHECK(ttr::sum_all(t) == doctest::Approx(static_cast<float>(ref)).epsilon(1e-4));
}
