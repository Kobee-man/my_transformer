// ============================================================================
// test_tensor_shape.cpp —— 形状操作测试（阶段 1 步骤 2）
// ============================================================================
// 验证 reshape / transpose / contiguous 的核心语义：
//   1. transpose 零拷贝：只换 shape/stride，共享内存，逻辑值正确。
//   2. transpose 后通常不连续。
//   3. contiguous 把不连续张量正确搬成连续，逻辑值不变。
//   4. reshape 连续时零拷贝、不连续时先 contiguous。
//   5. 各种越界/不匹配抛异常。
// ============================================================================

#include "doctest/doctest.h"
#include "core/tensor.h"

using ttr::Tensor;
using ttr::Shape;

TEST_CASE("Shape: transpose 交换 shape/stride，零拷贝") {
    Tensor t = Tensor::arange({2, 3});   // 值 0..5，行主序，stride [3,1]
    Tensor tt = ttr::transpose(t, 0, 1); // 形状变 [3,2]，stride 变 [1,3]

    CHECK(tt.shape()[0] == 3);
    CHECK(tt.shape()[1] == 2);
    CHECK(tt.strides()[0] == 1);
    CHECK(tt.strides()[1] == 3);

    // 零拷贝：底层内存起点相同
    CHECK(tt.base() == t.base());

    // 逻辑值正确：t[i][j] == tt[j][i]
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(tt.at({j, i}) == doctest::Approx(t.at({i, j})));
}

TEST_CASE("Shape: transpose 后不连续") {
    Tensor t = Tensor::arange({2, 3});
    CHECK(t.is_contiguous() == true);
    Tensor tt = ttr::transpose(t, 0, 1);
    CHECK(tt.is_contiguous() == false);   // 转置破坏了行主序
}

TEST_CASE("Shape: contiguous 正确搬运不连续张量") {
    Tensor t = Tensor::arange({2, 3});    // [[0,1,2],[3,4,5]]
    Tensor tt = ttr::transpose(t, 0, 1);  // 逻辑 [[0,3],[1,4],[2,5]]，不连续
    Tensor c = ttr::contiguous(tt);       // 应搬成连续

    CHECK(c.is_contiguous() == true);
    CHECK(c.base() != tt.base());         // 新内存

    // 逻辑值必须不变
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            CHECK(c.at({i, j}) == doctest::Approx(tt.at({i, j})));

    // 连续后底层内存应是逻辑行主序：0,3,1,4,2,5
    float* p = c.data();
    float expected[] = {0, 3, 1, 4, 2, 5};
    for (int i = 0; i < 6; ++i) CHECK(p[i] == doctest::Approx(expected[i]));
}

TEST_CASE("Shape: contiguous 对已连续张量零拷贝") {
    Tensor t = Tensor::arange({2, 3});
    Tensor c = ttr::contiguous(t);
    CHECK(c.base() == t.base());          // 已连续 → 浅拷贝共享内存
}

TEST_CASE("Shape: reshape 连续时零拷贝") {
    Tensor t = Tensor::arange({2, 6});
    Tensor r = ttr::reshape(t, {3, 4});
    CHECK(r.numel() == 12);
    CHECK(r.shape()[0] == 3);
    CHECK(r.shape()[1] == 4);
    CHECK(r.base() == t.base());          // 零拷贝

    // 值按行主序不变：位置 i 的值仍是 i
    float* p = r.data();
    for (std::size_t i = 0; i < 12; ++i) CHECK(p[i] == doctest::Approx(i));
}

TEST_CASE("Shape: reshape 不连续时先 contiguous") {
    Tensor t = Tensor::arange({2, 3});
    Tensor tt = ttr::transpose(t, 0, 1);  // 不连续，逻辑值 0,3,1,4,2,5
    Tensor r = ttr::reshape(tt, {6});     // 展平

    CHECK(r.numel() == 6);
    CHECK(r.is_contiguous() == true);
    // 展平后应是逻辑行主序：0,3,1,4,2,5
    float* p = r.data();
    float expected[] = {0, 3, 1, 4, 2, 5};
    for (int i = 0; i < 6; ++i) CHECK(p[i] == doctest::Approx(expected[i]));
}

TEST_CASE("Shape: reshape 元素总数不符抛异常") {
    Tensor t = Tensor::arange({2, 3});    // 6 个元素
    CHECK_THROWS(ttr::reshape(t, {2, 4}));   // 8 != 6
}

TEST_CASE("Shape: transpose 维度越界抛异常") {
    Tensor t = Tensor::arange({2, 3});
    CHECK_THROWS(ttr::transpose(t, 0, 2));   // 只有 0,1
}

TEST_CASE("Shape: 三维 transpose") {
    Tensor t = Tensor::arange({2, 3, 4});
    Tensor tt = ttr::transpose(t, 0, 2);     // [4,3,2]
    CHECK(tt.shape()[0] == 4);
    CHECK(tt.shape()[1] == 3);
    CHECK(tt.shape()[2] == 2);
    // 逻辑值：tt[k][j][i] == t[i][j][k]
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 4; ++k)
                CHECK(tt.at({k, j, i}) == doctest::Approx(t.at({i, j, k})));
}

TEST_CASE("Shape: reshape 后修改影响原张量（共享内存验证）") {
    Tensor t = Tensor::arange({2, 3});
    Tensor r = ttr::reshape(t, {6});
    r.data()[0] = 100.0f;
    CHECK(t.at({0, 0}) == doctest::Approx(100.0f));   // 共享，原张量也变
}
