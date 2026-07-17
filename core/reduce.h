// ============================================================================
// core/reduce.h —— 规约运算 sum / max / mean（阶段 1 步骤 5，收尾）
// ============================================================================
// 规约 = 把张量沿某些维度"塌缩"成更少的元素。两种：
//   1. 全局规约：整个张量 → 一个标量。 sum()/max()/mean()
//   2. 沿轴规约：沿指定轴塌缩，保留其余维。 sum(t, axis)/max(t, axis)/mean(t, axis)
//
// 用途预告：
//   - softmax：沿轴求 max（数值稳定）、沿轴求 sum（归一化）。
//   - loss：全局 mean。
//   - BatchNorm：沿 batch 轴求均值/方差。
//
// 实现（先做对，再做快）：
//   - 全局 sum/max：连续张量走 SIMD 累加器（复用 simd.h 的 reduce_sum/reduce_max），
//     尾巴标量补；不连续张量走 stride 遍历。
//   - 沿轴：用多维遍历累加到输出对应位置，保证任意布局/任意轴都对。
//
// keepdim：是否保留被规约的轴为大小 1（softmax 常需要 keepdim 以便广播回去）。
// ============================================================================

#pragma once

#include "core/tensor.h"
#include "core/simd.h"

#include <limits>
#include <stdexcept>

namespace ttr {

// ============================================================================
// 全局规约 → 标量
// ============================================================================

inline float sum_all(const Tensor& t) {
    const std::size_t n = t.numel();
    if (n == 0) return 0.0f;

    if (t.is_contiguous()) {
        const float* p = t.data();
        // SIMD 累加器：8 路并行累加，最后横向归约一次。
        f32x8 acc = f32x8::zero();
        std::size_t i = 0, simd_end = n - (n % kSimdWidth);
        for (; i < simd_end; i += kSimdWidth) acc = acc + f32x8::load(p + i);
        float s = reduce_sum(acc);
        for (; i < n; ++i) s += p[i];    // 尾巴
        return s;
    }
    // 不连续：走 stride 遍历
    double s = 0.0;   // 用 double 累加降低误差
    t.for_each_index([&](const Shape& idx) { s += t.at(idx); });
    return static_cast<float>(s);
}

inline float max_all(const Tensor& t) {
    const std::size_t n = t.numel();
    if (n == 0) throw std::runtime_error("max_all: 空张量无最大值");

    if (t.is_contiguous()) {
        const float* p = t.data();
        std::size_t i = 0, simd_end = n - (n % kSimdWidth);
        float m = -std::numeric_limits<float>::infinity();
        if (simd_end >= kSimdWidth) {
            f32x8 acc = f32x8::broadcast(p[0]);
            for (; i < simd_end; i += kSimdWidth) acc = max(acc, f32x8::load(p + i));
            m = reduce_max(acc);
        }
        for (; i < n; ++i) if (p[i] > m) m = p[i];
        return m;
    }
    float m = -std::numeric_limits<float>::infinity();
    t.for_each_index([&](const Shape& idx) { float v = t.at(idx); if (v > m) m = v; });
    return m;
}

inline float mean_all(const Tensor& t) {
    const std::size_t n = t.numel();
    if (n == 0) return 0.0f;
    return sum_all(t) / static_cast<float>(n);
}

// ============================================================================
// 沿轴规约
// ============================================================================
namespace detail {

enum class RedOp { Sum, Max };

// 计算沿 axis 规约后的输出形状。keepdim 决定被规约轴是保留为 1 还是删除。
inline Shape reduced_shape(const Shape& in, std::size_t axis, bool keepdim) {
    Shape out;
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (i == axis) { if (keepdim) out.push_back(1); }
        else out.push_back(in[i]);
    }
    if (out.empty()) out.push_back(1);   // 全被规约掉且不 keepdim → 标量存成 [1]
    return out;
}

inline Tensor reduce_axis(const Tensor& t, std::size_t axis, bool keepdim, RedOp op) {
    if (axis >= t.ndim()) throw std::runtime_error("reduce: axis 越界");

    const Shape& ishape = t.shape();
    Shape oshape = reduced_shape(ishape, axis, keepdim);
    Tensor out(oshape);

    // 初始化输出：sum→0，max→-inf
    out.fill(op == RedOp::Sum ? 0.0f : -std::numeric_limits<float>::infinity());

    // 遍历输入每个多维下标，把它累加/取max到"去掉 axis 分量"的输出位置。
    // 输出的多维下标 = 输入下标去掉 axis 维（keepdim 时该维固定为 0）。
    Shape oidx(oshape.size(), 0);
    t.for_each_index([&](const Shape& iidx) {
        // 构造输出下标
        std::size_t k = 0;
        for (std::size_t i = 0; i < iidx.size(); ++i) {
            if (i == axis) { if (keepdim) oidx[k++] = 0; }
            else oidx[k++] = iidx[i];
        }
        if (oshape.size() == 1 && oidx.empty()) oidx = {0};   // 保险

        float v = t.at(iidx);
        float& dst = out.at(oidx);
        if (op == RedOp::Sum) dst += v;
        else if (v > dst) dst = v;
    });
    return out;
}

}  // namespace detail

inline Tensor sum(const Tensor& t, std::size_t axis, bool keepdim = false) {
    return detail::reduce_axis(t, axis, keepdim, detail::RedOp::Sum);
}
inline Tensor max(const Tensor& t, std::size_t axis, bool keepdim = false) {
    return detail::reduce_axis(t, axis, keepdim, detail::RedOp::Max);
}
inline Tensor mean(const Tensor& t, std::size_t axis, bool keepdim = false) {
    Tensor s = sum(t, axis, keepdim);
    float denom = static_cast<float>(t.shape()[axis]);
    // 就地除以该轴长度
    float* p = s.data();
    const std::size_t n = s.numel();
    for (std::size_t i = 0; i < n; ++i) p[i] /= denom;
    return s;
}

}  // namespace ttr
