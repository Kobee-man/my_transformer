// ============================================================================
// test_broadcast.cpp —— 广播语义测试（阶段 1 步骤 4）
// ============================================================================
// 验证 NumPy 风格广播：
//   1. broadcast_shape 计算正确（含补 1、拉伸、不兼容报错）。
//   2. 标量式广播：[3,4] + [1] / 单元素。
//   3. 向量广播到矩阵：[3,4] + [4]（按行加）。
//   4. 列向量广播：[3,4] + [3,1]（按列加）。
//   5. 双向广播：[3,1] + [1,4] → [3,4]。
//   6. 广播 stride=0 复用（不真复制数据）。
//   7. 不兼容形状抛异常。
// ============================================================================

#include "doctest/doctest.h"
#include "core/tensor.h"
#include "core/broadcast.h"

using ttr::Tensor;
using ttr::Shape;

TEST_CASE("Broadcast: broadcast_shape 规则") {
    CHECK(ttr::broadcast_shape({3, 4}, {4}) == Shape{3, 4});
    CHECK(ttr::broadcast_shape({3, 4}, {3, 1}) == Shape{3, 4});
    CHECK(ttr::broadcast_shape({3, 1}, {1, 4}) == Shape{3, 4});
    CHECK(ttr::broadcast_shape({5}, {1}) == Shape{5});
    CHECK(ttr::broadcast_shape({2, 3, 4}, {4}) == Shape{2, 3, 4});
    CHECK(ttr::broadcast_shape({1}, {2, 3}) == Shape{2, 3});
}

TEST_CASE("Broadcast: 不兼容形状抛异常") {
    CHECK_THROWS(ttr::broadcast_shape({3, 4}, {3}));      // 尾部 4 vs 3
    CHECK_THROWS(ttr::broadcast_shape({2, 3}, {4, 3}));   // 2 vs 4
}

TEST_CASE("Broadcast: 向量广播到矩阵 [3,4] + [4]（按行加）") {
    Tensor m = Tensor::arange({3, 4});          // [[0,1,2,3],[4,5,6,7],[8,9,10,11]]
    Tensor v = Tensor::from_data({4}, {10, 20, 30, 40});
    Tensor r = ttr::add_b(m, v);
    // 每行都加上 [10,20,30,40]
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 4; ++j)
            CHECK(r.at({i, j}) == doctest::Approx(m.at({i, j}) + v.at({j})));
}

TEST_CASE("Broadcast: 列向量广播 [3,4] + [3,1]（按列加）") {
    Tensor m = Tensor::arange({3, 4});
    Tensor col = Tensor::from_data({3, 1}, {100, 200, 300});
    Tensor r = ttr::add_b(m, col);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 4; ++j)
            CHECK(r.at({i, j}) == doctest::Approx(m.at({i, j}) + col.at({i, 0})));
}

TEST_CASE("Broadcast: 双向广播 [3,1] + [1,4] → [3,4]") {
    Tensor a = Tensor::from_data({3, 1}, {1, 2, 3});
    Tensor b = Tensor::from_data({1, 4}, {10, 20, 30, 40});
    Tensor r = ttr::add_b(a, b);
    CHECK(r.shape() == Shape{3, 4});
    // r[i][j] = a[i][0] + b[0][j]
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 4; ++j)
            CHECK(r.at({i, j}) == doctest::Approx(a.at({i, 0}) + b.at({0, j})));
}

TEST_CASE("Broadcast: 标量式 [2,3] * [1]") {
    Tensor m = Tensor::arange({2, 3});          // 0..5
    Tensor s = Tensor::from_data({1}, {10});
    Tensor r = ttr::mul_b(m, s);
    for (std::size_t i = 0; i < 6; ++i) CHECK(r.data()[i] == doctest::Approx(i * 10.0f));
}

TEST_CASE("Broadcast: sub / div 带广播") {
    Tensor m = Tensor::from_data({2, 2}, {10, 20, 30, 40});
    Tensor v = Tensor::from_data({2}, {5, 10});
    {
        Tensor r = ttr::sub_b(m, v);            // 每行减 [5,10]
        CHECK(r.at({0, 0}) == doctest::Approx(5));    // 10-5
        CHECK(r.at({0, 1}) == doctest::Approx(10));   // 20-10
        CHECK(r.at({1, 0}) == doctest::Approx(25));   // 30-5
        CHECK(r.at({1, 1}) == doctest::Approx(30));   // 40-10
    }
    {
        Tensor r = ttr::div_b(m, v);
        CHECK(r.at({0, 0}) == doctest::Approx(2));    // 10/5
        CHECK(r.at({1, 1}) == doctest::Approx(4));    // 40/10
    }
}

TEST_CASE("Broadcast: 三维广播 [2,3,4] + [4]") {
    Tensor t = Tensor::arange({2, 3, 4});
    Tensor v = Tensor::from_data({4}, {1000, 2000, 3000, 4000});
    Tensor r = ttr::add_b(t, v);
    CHECK(r.shape() == Shape{2, 3, 4});
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 4; ++k)
                CHECK(r.at({i, j, k}) == doctest::Approx(t.at({i, j, k}) + v.at({k})));
}

TEST_CASE("Broadcast: stride=0 复用不改动原张量") {
    Tensor m = Tensor::arange({3, 4});
    Tensor v = Tensor::from_data({4}, {1, 1, 1, 1});
    Tensor r = ttr::add_b(m, v);
    // v 只有 4 个元素，广播时被复用 3 次，但 v 本身不该被改动
    CHECK(v.numel() == 4);
    for (int i = 0; i < 4; ++i) CHECK(v.data()[i] == doctest::Approx(1.0f));
}
