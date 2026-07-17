// ============================================================================
// test_simd.cpp —— SIMD 抽象层 (f32x8) 测试
// ============================================================================
// 验证 core/simd.h。重点验证：
//   1. load/store 往返一致（对齐 + 非对齐）。
//   2. 四则运算、fma、max/min 的逐元素语义正确。
//   3. reduce_sum / reduce_max 的横向归约正确（这两个 intrinsics 实现最易出错）。
//   4. 报告当前走的是 AVX2 路径还是标量 fallback。
// ============================================================================

#include "doctest/doctest.h"
#include "core/simd.h"
#include "core/allocator.h"

#include <cstdio>

using ttr::f32x8;

TEST_CASE("SIMD: 报告当前编译路径") {
#if TTR_USE_AVX2
    MESSAGE("f32x8 走 AVX2 路径 (真 SIMD)");
#else
    MESSAGE("f32x8 走标量 fallback 路径");
#endif
    CHECK(ttr::kSimdWidth == 8);
}

TEST_CASE("SIMD: 对齐 load/store 往返") {
    // 用对齐分配器分配 8 个 float，确保满足 _mm256_load_ps 的对齐要求
    float* in  = static_cast<float*>(ttr::aligned_alloc(8 * sizeof(float)));
    float* out = static_cast<float*>(ttr::aligned_alloc(8 * sizeof(float)));
    for (int i = 0; i < 8; ++i) in[i] = static_cast<float>(i) + 0.5f;

    f32x8 v = f32x8::load(in);
    v.store(out);

    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(in[i]));
    ttr::aligned_free(in);
    ttr::aligned_free(out);
}

TEST_CASE("SIMD: 非对齐 loadu/storeu 往返") {
    // 故意用一个偏移 1 的地址制造非对齐
    alignas(64) float buf[16];
    float* p = buf + 1;                          // 非对齐地址
    for (int i = 0; i < 8; ++i) p[i] = static_cast<float>(i * i);
    float out[8];
    f32x8 v = f32x8::loadu(p);
    v.storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(p[i]));
}

TEST_CASE("SIMD: broadcast") {
    float out[8];
    f32x8::broadcast(3.25f).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(3.25f));
}

TEST_CASE("SIMD: 四则运算逐元素正确") {
    alignas(64) float a[8], b[8], out[8];
    for (int i = 0; i < 8; ++i) { a[i] = static_cast<float>(i + 1); b[i] = static_cast<float>(2 * i + 3); }
    f32x8 va = f32x8::loadu(a), vb = f32x8::loadu(b);

    (va + vb).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(a[i] + b[i]));
    (va - vb).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(a[i] - b[i]));
    (va * vb).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(a[i] * b[i]));
    (va / vb).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(a[i] / b[i]));
}

TEST_CASE("SIMD: fma = a*b + c") {
    alignas(64) float a[8], b[8], c[8], out[8];
    for (int i = 0; i < 8; ++i) { a[i] = i + 1.0f; b[i] = i * 0.5f + 1.0f; c[i] = 10.0f - i; }
    ttr::fma(f32x8::loadu(a), f32x8::loadu(b), f32x8::loadu(c)).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(a[i] * b[i] + c[i]));
}

TEST_CASE("SIMD: max / min 逐元素") {
    alignas(64) float a[8], b[8], out[8];
    for (int i = 0; i < 8; ++i) { a[i] = static_cast<float>(i - 4); b[i] = static_cast<float>(2 - i); }
    ttr::max(f32x8::loadu(a), f32x8::loadu(b)).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(a[i] > b[i] ? a[i] : b[i]));
    ttr::min(f32x8::loadu(a), f32x8::loadu(b)).storeu(out);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == doctest::Approx(a[i] < b[i] ? a[i] : b[i]));
}

TEST_CASE("SIMD: reduce_sum 横向求和") {
    alignas(64) float a[8];
    float expected = 0.0f;
    for (int i = 0; i < 8; ++i) { a[i] = static_cast<float>(i + 1); expected += a[i]; }  // 1+2+...+8 = 36
    CHECK(ttr::reduce_sum(f32x8::loadu(a)) == doctest::Approx(expected));
    CHECK(ttr::reduce_sum(f32x8::loadu(a)) == doctest::Approx(36.0f));
}

TEST_CASE("SIMD: reduce_max 横向求最大") {
    alignas(64) float a[8] = {-3.0f, 7.5f, 2.0f, 7.5f, -100.0f, 6.9f, 0.0f, 4.0f};
    CHECK(ttr::reduce_max(f32x8::loadu(a)) == doctest::Approx(7.5f));
}

TEST_CASE("SIMD: 向量累加器 + reduce_sum（点积模式，模拟 GEMM 内核）") {
    // 这是 GEMM/reduce 的真实用法：用 f32x8 累加器累加，最后归约一次。
    constexpr int N = 8 * 100;                    // 800 个元素
    float* x = static_cast<float*>(ttr::aligned_alloc(N * sizeof(float)));
    float* y = static_cast<float*>(ttr::aligned_alloc(N * sizeof(float)));
    double ref = 0.0;
    for (int i = 0; i < N; ++i) { x[i] = (i % 7) * 0.5f; y[i] = (i % 5) * 0.25f; ref += (double)x[i] * y[i]; }

    f32x8 acc = f32x8::zero();
    for (int i = 0; i < N; i += 8) {
        acc = ttr::fma(f32x8::load(x + i), f32x8::load(y + i), acc);
    }
    float dot = ttr::reduce_sum(acc);
    CHECK(dot == doctest::Approx(static_cast<float>(ref)).epsilon(1e-4));

    ttr::aligned_free(x);
    ttr::aligned_free(y);
}
