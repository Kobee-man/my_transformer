// ============================================================================
// core/broadcast.h —— 广播语义的二元运算（阶段 1 步骤 4）
// ============================================================================
// 让形状不同的张量能做逐元素运算，对齐 NumPy 语义。
//
// 广播规则（从尾部维度对齐）：
//   1. 把两个形状右对齐，短的在前面补 1。
//   2. 逐维比较：相等 OK；其中一个是 1 也 OK（1 的那维被"拉伸"复用）；否则报错。
//   3. 输出形状每维 = max(两者该维)。
//   例：[3,4] 与 [4] → [4] 补成 [1,4] → 输出 [3,4]。
//
// 优雅的实现技巧——【广播 stride = 0】：
//   把大小为 1、需要被拉伸的维的 stride 设为 0。索引这一维时 idx*0=0，
//   永远指向同一个元素，天然实现"复用"，无需真的把数据复制成大张量。
//   这正是 NumPy 的做法，省内存也省拷贝。
//
// 本步先做正确性（走 stride 遍历的通用实现），不追 SIMD——广播的访存模式
// 不规则，SIMD 收益有限，等具体算子需要时再针对性优化。
// ============================================================================

#pragma once

#include "core/tensor.h"

#include <vector>
#include <stdexcept>
#include <algorithm>

namespace ttr {

// ----------------------------------------------------------------------------
// broadcast_shape: 计算两个形状广播后的输出形状。不兼容则抛异常。
// ----------------------------------------------------------------------------
inline Shape broadcast_shape(const Shape& a, const Shape& b) {
    const std::size_t na = a.size(), nb = b.size();
    const std::size_t n = std::max(na, nb);
    Shape out(n);
    for (std::size_t i = 0; i < n; ++i) {
        // 从尾部对齐：a/b 的第 (从后往前第 i) 维，越界的当作 1。
        std::size_t da = (i < na) ? a[na - 1 - i] : 1;
        std::size_t db = (i < nb) ? b[nb - 1 - i] : 1;
        std::size_t d;
        if (da == db)      d = da;
        else if (da == 1)  d = db;
        else if (db == 1)  d = da;
        else throw std::runtime_error("broadcast: 形状不兼容");
        out[n - 1 - i] = d;
    }
    return out;
}

// ----------------------------------------------------------------------------
// broadcast_strides: 给定原张量和目标广播形状，算出"广播 stride"。
//   被拉伸的维（原大小为 1，目标 > 1）stride 置 0；其余保持原 stride。
//   原张量维数少时，前面补维（stride 0，因为那些维原本不存在，等价大小 1）。
// ----------------------------------------------------------------------------
inline Shape broadcast_strides(const Tensor& t, const Shape& target) {
    const Shape& tshape = t.shape();
    const Shape& tstride = t.strides();
    const std::size_t nt = tshape.size();
    const std::size_t n = target.size();
    Shape bstride(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        // 目标的倒数第 i 维，对应原张量倒数第 i 维（若存在）。
        if (i < nt) {
            std::size_t dsize = tshape[nt - 1 - i];
            std::size_t tdim  = target[n - 1 - i];
            if (dsize == tdim) {
                bstride[n - 1 - i] = tstride[nt - 1 - i];   // 尺寸相同，正常 stride
            } else {
                // dsize 必为 1（否则 broadcast_shape 已报错），拉伸 → stride 0
                bstride[n - 1 - i] = 0;
            }
        } else {
            bstride[n - 1 - i] = 0;    // 原张量没有这一维 → 拉伸 → stride 0
        }
    }
    return bstride;
}

namespace detail { enum class BinOp; }   // 复用 elementwise.h 的枚举需前置；这里独立定义

// 广播二元运算的运算类型
enum class BcastOp { Add, Sub, Mul, Div };

// ----------------------------------------------------------------------------
// broadcast_binary: 支持广播的二元运算。
//   用广播 stride 遍历输出的每个多维下标，分别从 a、b 取值（stride 0 的维自动复用）。
// ----------------------------------------------------------------------------
inline Tensor broadcast_binary(const Tensor& a, const Tensor& b, BcastOp op) {
    Shape out_shape = broadcast_shape(a.shape(), b.shape());
    Tensor out(out_shape);

    Shape sa = broadcast_strides(a, out_shape);
    Shape sb = broadcast_strides(b, out_shape);
    const float* pa = a.data();     // 注意：这里用 data()（含各自 offset）
    const float* pb = b.data();

    const std::size_t n = out_shape.size();
    Shape idx(n, 0);
    const std::size_t total = out.numel();
    float* po = out.data();

    for (std::size_t count = 0; count < total; ++count) {
        // 用广播 stride 算 a、b 的线性偏移（相对各自 data() 起点）。
        std::size_t oa = 0, ob = 0;
        for (std::size_t d = 0; d < n; ++d) { oa += idx[d] * sa[d]; ob += idx[d] * sb[d]; }
        float x = pa[oa], y = pb[ob], r = 0.0f;
        switch (op) {
            case BcastOp::Add: r = x + y; break;
            case BcastOp::Sub: r = x - y; break;
            case BcastOp::Mul: r = x * y; break;
            case BcastOp::Div: r = x / y; break;
        }
        po[count] = r;      // out 连续，按顺序写

        // 进位递增多维下标（行主序）
        for (std::size_t d = n; d-- > 0; ) {
            if (++idx[d] < out_shape[d]) break;
            idx[d] = 0;
        }
    }
    return out;
}

// 对外接口（带广播的版本，命名加 _b 区分 elementwise.h 的同形状版本）
inline Tensor add_b(const Tensor& a, const Tensor& b) { return broadcast_binary(a, b, BcastOp::Add); }
inline Tensor sub_b(const Tensor& a, const Tensor& b) { return broadcast_binary(a, b, BcastOp::Sub); }
inline Tensor mul_b(const Tensor& a, const Tensor& b) { return broadcast_binary(a, b, BcastOp::Mul); }
inline Tensor div_b(const Tensor& a, const Tensor& b) { return broadcast_binary(a, b, BcastOp::Div); }

}  // namespace ttr
