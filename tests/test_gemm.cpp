// ============================================================================
// test_gemm.cpp —— 优化 GEMM 正确性测试（阶段 4 步骤 1）
// ============================================================================
// 用朴素 matmul2d 做 golden，对拍优化版 gemm。重点覆盖：
//   1. 各种尺寸（含微内核尾巴：M 非 4 倍数、N 非 8 倍数、K 非分块倍数）。
//   2. 单线程 vs 多线程结果一致。
//   3. 小矩阵手算校准。
//   4. 大矩阵与 golden 一致。
// ============================================================================

#include "doctest/doctest.h"
#include "core/tensor.h"
#include "core/matmul.h"
#include "core/gemm.h"

#include <random>

using ttr::Tensor;
using ttr::Shape;

static Tensor rand_tensor(std::size_t r, std::size_t c, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    Tensor t({r, c});
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) p[i] = d(rng);
    return t;
}

static void check_equal(const Tensor& a, const Tensor& b, float eps = 1e-3f) {
    REQUIRE(a.shape() == b.shape());
    const float* pa = a.data();
    const float* pb = b.data();
    for (std::size_t i = 0; i < a.numel(); ++i)
        CHECK(pa[i] == doctest::Approx(pb[i]).epsilon(eps));
}

TEST_CASE("GEMM: 小矩阵手算") {
    Tensor A = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    Tensor B = Tensor::from_data({2, 2}, {5, 6, 7, 8});
    Tensor C = ttr::gemm(A, B, false);
    // [19,22;43,50]
    CHECK(C.at({0, 0}) == doctest::Approx(19));
    CHECK(C.at({0, 1}) == doctest::Approx(22));
    CHECK(C.at({1, 0}) == doctest::Approx(43));
    CHECK(C.at({1, 1}) == doctest::Approx(50));
}

TEST_CASE("GEMM: 对拍 golden（对齐尺寸 8x16 @ 16x8）") {
    Tensor A = rand_tensor(8, 16, 1);
    Tensor B = rand_tensor(16, 8, 2);
    check_equal(ttr::gemm(A, B, false), ttr::matmul2d(A, B));
}

TEST_CASE("GEMM: 对拍 golden（M 尾巴：7 行非 4 倍数）") {
    Tensor A = rand_tensor(7, 10, 3);
    Tensor B = rand_tensor(10, 8, 4);
    check_equal(ttr::gemm(A, B, false), ttr::matmul2d(A, B));
}

TEST_CASE("GEMM: 对拍 golden（N 尾巴：13 列非 8 倍数）") {
    Tensor A = rand_tensor(8, 10, 5);
    Tensor B = rand_tensor(10, 13, 6);
    check_equal(ttr::gemm(A, B, false), ttr::matmul2d(A, B));
}

TEST_CASE("GEMM: 对拍 golden（M和N都有尾巴：11x9 @ 9x21）") {
    Tensor A = rand_tensor(11, 9, 7);
    Tensor B = rand_tensor(9, 21, 8);
    check_equal(ttr::gemm(A, B, false), ttr::matmul2d(A, B));
}

TEST_CASE("GEMM: 对拍 golden（K 大于分块 Kc=256）") {
    Tensor A = rand_tensor(8, 300, 9);   // K=300 > 256，触发 K 分块
    Tensor B = rand_tensor(300, 8, 10);
    check_equal(ttr::gemm(A, B, false), ttr::matmul2d(A, B));
}

TEST_CASE("GEMM: 单线程 vs 多线程结果一致") {
    Tensor A = rand_tensor(64, 128, 11);
    Tensor B = rand_tensor(128, 96, 12);
    check_equal(ttr::gemm(A, B, false), ttr::gemm(A, B, true));
}

TEST_CASE("GEMM: 大矩阵对拍 golden（128x256 @ 256x64）") {
    Tensor A = rand_tensor(128, 256, 13);
    Tensor B = rand_tensor(256, 64, 14);
    check_equal(ttr::gemm(A, B, true), ttr::matmul2d(A, B), 2e-3f);
}
