// ============================================================================
// core/elementwise.h —— 张量逐元素运算（阶段 1 步骤 3）
// ============================================================================
// 这一步开始真正复用地基：simd.h（向量化）+ threadpool.h（并行）。
//
// 遵循铁律"先做对，再做快"（见 docs/00-project-overview.md）：
//   - 通用慢路径：走 stride 的多维遍历，任何布局都对，作为正确性基准。
//   - SIMD 快路径：仅当所有输入都连续时启用，用 f32x8 一次处理 8 个，尾巴标量补。
//   - 大张量并行：元素数超过阈值时用 parallel_for 分块。
//
// 两类运算：
//   - 一元 (unary):  out[i] = f(a[i])            如 exp/log/relu/neg
//   - 二元 (binary): out[i] = f(a[i], b[i])       如 add/sub/mul/div  (同形状)
//   broadcast（形状不同）留到步骤 4，本文件只处理同形状的二元运算。
//
// 说明：一元运算里 exp/log 等没有现成的 8 宽 SIMD intrinsic（要用向量数学库），
//   本项目为保持零依赖，这类超越函数用标量逐元素算；add/mul 这类纯算术才走 SIMD。
// ============================================================================

#pragma once

#include "core/tensor.h"
#include "core/simd.h"
#include "core/threadpool.h"

#include <cmath>
#include <functional>

namespace ttr {

// 元素数超过这个阈值才启用多线程（太小时线程调度开销盖过收益）。
constexpr std::size_t kParallelThreshold = 1u << 15;   // 32768

// ============================================================================
// 二元运算（同形状）
// ============================================================================

// ---- SIMD 快路径的算术核（仅连续内存可用） --------------------------------
// 对连续的 a,b,out 三块内存，用 f32x8 做 op，尾巴标量补。
namespace detail {

// 用一个枚举选运算，避免 std::function 进 SIMD 内层循环（那会拖慢）。
enum class BinOp { Add, Sub, Mul, Div };

inline void binary_contiguous_simd(const float* a, const float* b, float* out,
                                   std::size_t n, BinOp op) {
    std::size_t i = 0;
    const std::size_t simd_end = n - (n % kSimdWidth);   // 能被 8 整除的部分
    for (; i < simd_end; i += kSimdWidth) {
        f32x8 va = f32x8::load(a + i);
        f32x8 vb = f32x8::load(b + i);
        f32x8 vr;
        switch (op) {
            case BinOp::Add: vr = va + vb; break;
            case BinOp::Sub: vr = va - vb; break;
            case BinOp::Mul: vr = va * vb; break;
            case BinOp::Div: vr = va / vb; break;
        }
        vr.store(out + i);
    }
    // 尾巴（不足 8 个）标量处理
    for (; i < n; ++i) {
        switch (op) {
            case BinOp::Add: out[i] = a[i] + b[i]; break;
            case BinOp::Sub: out[i] = a[i] - b[i]; break;
            case BinOp::Mul: out[i] = a[i] * b[i]; break;
            case BinOp::Div: out[i] = a[i] / b[i]; break;
        }
    }
}

inline Tensor binary_same_shape(const Tensor& a, const Tensor& b, BinOp op) {
    if (a.shape() != b.shape()) {
        throw std::runtime_error("二元运算: 形状不一致（broadcast 见步骤 4）");
    }
    Tensor out(a.shape());
    const std::size_t n = a.numel();

    // 快路径：a、b 都连续 → 直接对底层内存做 SIMD。
    if (a.is_contiguous() && b.is_contiguous()) {
        const float* pa = a.data();
        const float* pb = b.data();
        float* po = out.data();
        if (n >= kParallelThreshold) {
            // 按 8 的倍数切块并行，避免跨块的尾巴问题：每块起点对齐到 8。
            const std::size_t nblk = n / kSimdWidth;    // 完整向量块数
            global_pool().parallel_for(0, nblk, [&](std::size_t blk) {
                std::size_t s = blk * kSimdWidth;
                f32x8 va = f32x8::load(pa + s);
                f32x8 vb = f32x8::load(pb + s);
                f32x8 vr;
                switch (op) {
                    case BinOp::Add: vr = va + vb; break;
                    case BinOp::Sub: vr = va - vb; break;
                    case BinOp::Mul: vr = va * vb; break;
                    case BinOp::Div: vr = va / vb; break;
                }
                vr.store(po + s);
            });
            // 尾巴串行
            for (std::size_t i = nblk * kSimdWidth; i < n; ++i) {
                switch (op) {
                    case BinOp::Add: po[i] = pa[i] + pb[i]; break;
                    case BinOp::Sub: po[i] = pa[i] - pb[i]; break;
                    case BinOp::Mul: po[i] = pa[i] * pb[i]; break;
                    case BinOp::Div: po[i] = pa[i] / pb[i]; break;
                }
            }
        } else {
            binary_contiguous_simd(pa, pb, po, n, op);
        }
        return out;
    }

    // 慢路径（正确性基准）：任一不连续，走 stride 多维遍历。
    a.for_each_index([&](const Shape& idx) {
        float x = a.at(idx), y = b.at(idx), r = 0.0f;
        switch (op) {
            case BinOp::Add: r = x + y; break;
            case BinOp::Sub: r = x - y; break;
            case BinOp::Mul: r = x * y; break;
            case BinOp::Div: r = x / y; break;
        }
        out.at(idx) = r;
    });
    return out;
}

}  // namespace detail

// 对外接口
inline Tensor add(const Tensor& a, const Tensor& b) { return detail::binary_same_shape(a, b, detail::BinOp::Add); }
inline Tensor sub(const Tensor& a, const Tensor& b) { return detail::binary_same_shape(a, b, detail::BinOp::Sub); }
inline Tensor mul(const Tensor& a, const Tensor& b) { return detail::binary_same_shape(a, b, detail::BinOp::Mul); }
inline Tensor div(const Tensor& a, const Tensor& b) { return detail::binary_same_shape(a, b, detail::BinOp::Div); }

// 运算符重载（方便写表达式）
inline Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }
inline Tensor operator-(const Tensor& a, const Tensor& b) { return sub(a, b); }
inline Tensor operator*(const Tensor& a, const Tensor& b) { return mul(a, b); }
inline Tensor operator/(const Tensor& a, const Tensor& b) { return div(a, b); }

// ============================================================================
// 标量运算（张量 op 标量）
// ============================================================================
inline Tensor add_scalar(const Tensor& a, float s) {
    Tensor out(a.shape());
    if (a.is_contiguous()) {
        const float* pa = a.data(); float* po = out.data();
        const std::size_t n = a.numel();
        std::size_t i = 0, simd_end = n - (n % kSimdWidth);
        f32x8 vs = f32x8::broadcast(s);
        for (; i < simd_end; i += kSimdWidth) (f32x8::load(pa + i) + vs).store(po + i);
        for (; i < n; ++i) po[i] = pa[i] + s;
    } else {
        a.for_each_index([&](const Shape& idx) { out.at(idx) = a.at(idx) + s; });
    }
    return out;
}
inline Tensor mul_scalar(const Tensor& a, float s) {
    Tensor out(a.shape());
    if (a.is_contiguous()) {
        const float* pa = a.data(); float* po = out.data();
        const std::size_t n = a.numel();
        std::size_t i = 0, simd_end = n - (n % kSimdWidth);
        f32x8 vs = f32x8::broadcast(s);
        for (; i < simd_end; i += kSimdWidth) (f32x8::load(pa + i) * vs).store(po + i);
        for (; i < n; ++i) po[i] = pa[i] * s;
    } else {
        a.for_each_index([&](const Shape& idx) { out.at(idx) = a.at(idx) * s; });
    }
    return out;
}

// ============================================================================
// 一元运算（超越函数用标量；relu 这种纯比较可 SIMD）
// ============================================================================
inline Tensor relu(const Tensor& a) {
    Tensor out(a.shape());
    if (a.is_contiguous()) {
        const float* pa = a.data(); float* po = out.data();
        const std::size_t n = a.numel();
        std::size_t i = 0, simd_end = n - (n % kSimdWidth);
        f32x8 zero = f32x8::zero();
        for (; i < simd_end; i += kSimdWidth) max(f32x8::load(pa + i), zero).store(po + i);
        for (; i < n; ++i) po[i] = pa[i] > 0.0f ? pa[i] : 0.0f;
    } else {
        a.for_each_index([&](const Shape& idx) { float x = a.at(idx); out.at(idx) = x > 0 ? x : 0; });
    }
    return out;
}

// 超越函数：零依赖，用标准库标量版逐元素算。
inline Tensor apply_unary(const Tensor& a, float (*fn)(float)) {
    Tensor out(a.shape());
    if (a.is_contiguous()) {
        const float* pa = a.data(); float* po = out.data();
        const std::size_t n = a.numel();
        for (std::size_t i = 0; i < n; ++i) po[i] = fn(pa[i]);
    } else {
        a.for_each_index([&](const Shape& idx) { out.at(idx) = fn(a.at(idx)); });
    }
    return out;
}
inline Tensor exp_(const Tensor& a) { return apply_unary(a, [](float x){ return std::exp(x); }); }
inline Tensor log_(const Tensor& a) { return apply_unary(a, [](float x){ return std::log(x); }); }
inline Tensor neg (const Tensor& a) { return apply_unary(a, [](float x){ return -x; }); }
// tanh / sigmoid：RNN/LSTM/GRU 的门激活。超越函数用标量逐元素（零依赖）。
inline Tensor tanh_(const Tensor& a) { return apply_unary(a, [](float x){ return std::tanh(x); }); }
inline Tensor sigmoid_(const Tensor& a) {
    // 数值稳定：x>=0 用 1/(1+e^-x)，x<0 用 e^x/(1+e^x)，避免 e^-x 在 x 很负时溢出。
    return apply_unary(a, [](float x){
        if (x >= 0.0f) { float z = std::exp(-x); return 1.0f / (1.0f + z); }
        float z = std::exp(x); return z / (1.0f + z);
    });
}

}  // namespace ttr
