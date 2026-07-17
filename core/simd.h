// ============================================================================
// core/simd.h —— SIMD 抽象层 (f32x8)
// ============================================================================
// 阶段 0 步骤 3。这是"一次投入、全程复用"的关键件：后面每个算子的向量化都调它。
//
// 设计目标（见 docs/02-architecture-support.md 第 1 节）：
//   把 AVX2 的 256 位寄存器（= 8 个 float32）封装成一个好用的类型 f32x8，
//   提供 load/store/add/sub/mul/fma/reduce_sum/broadcast 等操作。
//
// 目标 CPU: Intel i7-14650HX，有 AVX2 + FMA，【没有 AVX-512】。
//   所以宽度固定为 8（256 位 / 32 位），不做 AVX-512 的 16 宽。
//
// 标量 fallback（关键设计）：
//   用宏 TTR_USE_AVX2 区分。定义了就走 AVX2 intrinsics；没定义就用普通 float
//   循环模拟同样的语义。这样：
//     - 代码在任何机器上都能编译运行（哪怕没有 AVX2）。
//     - 上层算子只依赖 f32x8 的接口，不直接碰 intrinsics，可读性好。
//   本项目在支持 AVX2 的机器上编译（-mavx2），默认走 AVX2 路径。
// ============================================================================

#pragma once

#include <cstddef>

// ----------------------------------------------------------------------------
// 检测是否启用 AVX2 路径
//   编译器带 -mavx2 时会定义 __AVX2__；带 -mfma 时定义 __FMA__。
//   两者都有才用真 SIMD 路径，否则退回标量 fallback。
// ----------------------------------------------------------------------------
#if defined(__AVX2__) && defined(__FMA__)
#define TTR_USE_AVX2 1
#include <immintrin.h>
#else
#define TTR_USE_AVX2 0
#endif

namespace ttr {

// f32x8 处理的 float 个数（向量宽度）。上层用它来算循环的步长和尾巴。
constexpr std::size_t kSimdWidth = 8;

// ============================================================================
// f32x8: 8 个 float32 的向量
// ============================================================================
#if TTR_USE_AVX2
// ---------------------------- AVX2 真实现 -----------------------------------
struct f32x8 {
    __m256 v;

    f32x8() : v(_mm256_setzero_ps()) {}
    f32x8(__m256 x) : v(x) {}
    // 用一个标量填满 8 个 lane（广播）
    explicit f32x8(float s) : v(_mm256_set1_ps(s)) {}

    // 从对齐内存加载 8 个 float（地址须 32 字节对齐，用我们的分配器保证）
    static f32x8 load(const float* p) { return f32x8(_mm256_load_ps(p)); }
    // 从非对齐内存加载（处理尾巴或未对齐数据时用，略慢）
    static f32x8 loadu(const float* p) { return f32x8(_mm256_loadu_ps(p)); }
    // 广播：8 个 lane 都填成 s
    static f32x8 broadcast(float s) { return f32x8(_mm256_set1_ps(s)); }
    static f32x8 zero() { return f32x8(_mm256_setzero_ps()); }

    // 存回对齐内存
    void store(float* p) const { _mm256_store_ps(p, v); }
    // 存回非对齐内存
    void storeu(float* p) const { _mm256_storeu_ps(p, v); }
};

// 逐元素运算
inline f32x8 operator+(f32x8 a, f32x8 b) { return f32x8(_mm256_add_ps(a.v, b.v)); }
inline f32x8 operator-(f32x8 a, f32x8 b) { return f32x8(_mm256_sub_ps(a.v, b.v)); }
inline f32x8 operator*(f32x8 a, f32x8 b) { return f32x8(_mm256_mul_ps(a.v, b.v)); }
inline f32x8 operator/(f32x8 a, f32x8 b) { return f32x8(_mm256_div_ps(a.v, b.v)); }

// 乘加融合：返回 a*b + c，一条 FMA 指令（GEMM 的核心）
inline f32x8 fma(f32x8 a, f32x8 b, f32x8 c) {
    return f32x8(_mm256_fmadd_ps(a.v, b.v, c.v));
}

// 逐元素取最大（ReLU、max-pool、softmax 求最大值会用到）
inline f32x8 max(f32x8 a, f32x8 b) { return f32x8(_mm256_max_ps(a.v, b.v)); }
inline f32x8 min(f32x8 a, f32x8 b) { return f32x8(_mm256_min_ps(a.v, b.v)); }

// 水平归约求和：把 8 个 lane 相加成一个标量。
//   SIMD 里"横向"操作较慢，所以内层循环用向量累加器累加，只在最后调一次它。
inline float reduce_sum(f32x8 a) {
    // 128 位高低两半相加 → 4 个
    __m128 lo = _mm256_castps256_ps128(a.v);
    __m128 hi = _mm256_extractf128_ps(a.v, 1);
    __m128 sum4 = _mm_add_ps(lo, hi);
    // 4 个再两两相加 → 2 个 → 1 个
    __m128 sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
    __m128 sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 0x1));
    return _mm_cvtss_f32(sum1);
}

// 水平归约求最大（softmax 数值稳定要先求整行最大值）
inline float reduce_max(f32x8 a) {
    __m128 lo = _mm256_castps256_ps128(a.v);
    __m128 hi = _mm256_extractf128_ps(a.v, 1);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x1));
    return _mm_cvtss_f32(m1);
}

#else
// ---------------------------- 标量 fallback ---------------------------------
// 没有 AVX2 时，用一个含 8 个 float 的结构体模拟同样的语义。
// 编译器在 -O3 下往往还能自动向量化这些循环，性能不至于太差。
struct f32x8 {
    float v[8];

    f32x8() { for (int i = 0; i < 8; ++i) v[i] = 0.0f; }
    explicit f32x8(float s) { for (int i = 0; i < 8; ++i) v[i] = s; }

    static f32x8 load(const float* p) {
        f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = p[i]; return r;
    }
    static f32x8 loadu(const float* p) { return load(p); }
    static f32x8 broadcast(float s) { return f32x8(s); }
    static f32x8 zero() { return f32x8(); }

    void store(float* p) const { for (int i = 0; i < 8; ++i) p[i] = v[i]; }
    void storeu(float* p) const { store(p); }
};

inline f32x8 operator+(f32x8 a, f32x8 b) {
    f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] + b.v[i]; return r;
}
inline f32x8 operator-(f32x8 a, f32x8 b) {
    f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] - b.v[i]; return r;
}
inline f32x8 operator*(f32x8 a, f32x8 b) {
    f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] * b.v[i]; return r;
}
inline f32x8 operator/(f32x8 a, f32x8 b) {
    f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] / b.v[i]; return r;
}

inline f32x8 fma(f32x8 a, f32x8 b, f32x8 c) {
    f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] * b.v[i] + c.v[i]; return r;
}

inline f32x8 max(f32x8 a, f32x8 b) {
    f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r;
}
inline f32x8 min(f32x8 a, f32x8 b) {
    f32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return r;
}

inline float reduce_sum(f32x8 a) {
    float s = 0.0f; for (int i = 0; i < 8; ++i) s += a.v[i]; return s;
}
inline float reduce_max(f32x8 a) {
    float m = a.v[0]; for (int i = 1; i < 8; ++i) if (a.v[i] > m) m = a.v[i]; return m;
}

#endif  // TTR_USE_AVX2

}  // namespace ttr
