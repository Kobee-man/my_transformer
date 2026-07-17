// ============================================================================
// test_flash_attention.cpp —— Flash-Attention 对拍朴素版（阶段 6 压轴）
// ============================================================================
// Flash（分块+在线 softmax，无 [T,T] 矩阵）必须与朴素显式版数学等价。
// 用随机 Q/K/V、多种序列长度和块大小对拍。
// ============================================================================

#include "doctest/doctest.h"
#include "core/flash_attention.h"
#include "core/tensor.h"

#include <random>

using ttr::Tensor;

static Tensor rand_mat(std::size_t T, std::size_t d, unsigned seed) {
    Tensor t({T, d});
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < t.numel(); ++i) t.data()[i] = dist(rng);
    return t;
}

static float max_abs_diff(const Tensor& a, const Tensor& b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < a.numel(); ++i)
        m = std::max(m, std::fabs(a.data()[i] - b.data()[i]));
    return m;
}

TEST_CASE("Flash: 对拍朴素版（因果，多种 T/d/块大小）") {
    struct Cfg { std::size_t T, d, blk; };
    Cfg cfgs[] = {
        {8, 4, 4}, {16, 8, 4}, {16, 8, 16}, {33, 4, 8}, {64, 16, 16}, {10, 6, 3}
    };
    for (auto c : cfgs) {
        Tensor Q = rand_mat(c.T, c.d, 1);
        Tensor K = rand_mat(c.T, c.d, 2);
        Tensor V = rand_mat(c.T, c.d, 3);
        Tensor golden = ttr::attention_naive_forward(Q, K, V, true);
        Tensor flash  = ttr::flash_attention_forward(Q, K, V, true, c.blk);
        float diff = max_abs_diff(golden, flash);
        MESSAGE("T=", c.T, " d=", c.d, " blk=", c.blk, " max_abs_diff=", diff);
        CHECK(diff < 1e-4f);
    }
}

TEST_CASE("Flash: 非因果模式也对拍") {
    Tensor Q = rand_mat(20, 8, 7);
    Tensor K = rand_mat(20, 8, 8);
    Tensor V = rand_mat(20, 8, 9);
    Tensor golden = ttr::attention_naive_forward(Q, K, V, false);
    Tensor flash  = ttr::flash_attention_forward(Q, K, V, false, 8);
    CHECK(max_abs_diff(golden, flash) < 1e-4f);
}

TEST_CASE("Flash: 块大小 >= 序列长度时退化为单块（仍正确）") {
    Tensor Q = rand_mat(12, 4, 11);
    Tensor K = rand_mat(12, 4, 12);
    Tensor V = rand_mat(12, 4, 13);
    Tensor golden = ttr::attention_naive_forward(Q, K, V, true);
    Tensor flash  = ttr::flash_attention_forward(Q, K, V, true, 999);
    CHECK(max_abs_diff(golden, flash) < 1e-4f);
}

TEST_CASE("Flash: 因果性——位置0只依赖自身") {
    // 构造 V 每行不同，位置 0 的输出应精确等于 V 第 0 行（只能看自己）。
    Tensor Q = rand_mat(5, 4, 21);
    Tensor K = rand_mat(5, 4, 22);
    Tensor V = rand_mat(5, 4, 23);
    Tensor flash = ttr::flash_attention_forward(Q, K, V, true, 4);
    for (std::size_t k = 0; k < 4; ++k)
        CHECK(flash.data()[k] == doctest::Approx(V.data()[k]).epsilon(0.0001));
}
