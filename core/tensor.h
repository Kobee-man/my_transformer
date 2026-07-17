// ============================================================================
// core/tensor.h —— N 维张量（阶段 1 核心数据结构）
// ============================================================================
// 整个框架的中心数据结构。CNN/RNN/Transformer 的一切数据都是 Tensor。
//
// 设计决策（见 docs/00-project-overview.md、docs/stages/stage-1-tensor.md）：
//   1. 数据类型：先只做 float32。避免过早模板化拖慢进度，后续需要再泛化。
//   2. 内存共享：data 用 shared_ptr<float>，多个 Tensor 可共享同一块内存，
//      这是实现零拷贝 view / reshape / transpose 的基础。
//   3. 行主序 (row-major / C order) + 显式 stride：
//      - shape[i]  = 第 i 维的大小
//      - stride[i] = 沿第 i 维走一步，在底层一维内存里跳多少个 float
//      transpose 只交换 shape/stride，不搬数据，O(1)。
//   4. 内存来源：统一走 ttr::aligned_alloc（64 字节对齐，喂给 SIMD）。
//
// 关于 offset：
//   view/切片可能不从内存开头开始，所以记一个 offset_（相对 data 起点的元素偏移）。
//   真实访问地址 = data_.get() + offset_ + 线性索引。
// ============================================================================

#pragma once

#include "core/allocator.h"

#include <cstddef>
#include <cstdint>
#include <vector>
#include <memory>
#include <numeric>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <sstream>

namespace ttr {

using Shape = std::vector<std::size_t>;   // 形状/步长都用它表示

class Tensor {
public:
    // ------------------------------------------------------------------------
    // 构造
    // ------------------------------------------------------------------------
    Tensor() = default;   // 空张量

    // 按形状分配一块新的对齐内存（默认不初始化，内容是垃圾值）。
    explicit Tensor(const Shape& shape) { allocate(shape); }

    // 便利构造：Tensor({2,3})
    Tensor(std::initializer_list<std::size_t> dims) { allocate(Shape(dims)); }

    // ------------------------------------------------------------------------
    // 基本属性
    // ------------------------------------------------------------------------
    const Shape& shape() const { return shape_; }
    const Shape& strides() const { return strides_; }
    std::size_t ndim() const { return shape_.size(); }
    std::size_t offset() const { return offset_; }

    // 元素总数 = 各维大小之积（空张量为 0）
    std::size_t numel() const {
        if (shape_.empty()) return 0;
        std::size_t n = 1;
        for (std::size_t d : shape_) n *= d;
        return n;
    }

    std::size_t dim(std::size_t i) const { return shape_.at(i); }

    // 是否行主序连续（stride 恰好是各维大小的后缀积）。
    // transpose/某些切片后会变不连续。SIMD 快路径要求连续。
    bool is_contiguous() const {
        if (shape_.empty()) return true;
        std::size_t expected = 1;
        for (std::size_t i = shape_.size(); i-- > 0; ) {
            if (shape_[i] == 1) continue;         // 大小为 1 的维 stride 任意，跳过
            if (strides_[i] != expected) return false;
            expected *= shape_[i];
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // 数据访问
    // ------------------------------------------------------------------------
    // 裸指针（指向本张量数据的起点，即已加上 offset_）。
    float* data() { return data_.get() + offset_; }
    const float* data() const { return data_.get() + offset_; }

    // 共享的底层内存起点（不含 offset）。view 之间共享的就是这个。
    float* base() { return data_.get(); }
    const float* base() const { return data_.get(); }

    // 多维下标 → 线性内存位置（考虑 stride 和 offset）。
    std::size_t flat_index(const Shape& idx) const {
        if (idx.size() != shape_.size()) {
            throw std::runtime_error("flat_index: 下标维数与张量维数不符");
        }
        std::size_t pos = offset_;
        for (std::size_t i = 0; i < idx.size(); ++i) {
            if (idx[i] >= shape_[i]) throw std::runtime_error("flat_index: 下标越界");
            pos += idx[i] * strides_[i];
        }
        return pos;
    }

    // 多维读写（用 stride，任意布局都对；不是性能路径，仅测试/调试用）。
    float& at(const Shape& idx) { return data_.get()[flat_index(idx)]; }
    float  at(const Shape& idx) const { return data_.get()[flat_index(idx)]; }

    // ------------------------------------------------------------------------
    // 填充工具
    // ------------------------------------------------------------------------
    void fill(float value) {
        // 注意：可能不连续，用多维遍历最稳妥。numel 小时无所谓性能。
        const std::size_t n = numel();
        if (is_contiguous()) {
            float* p = data();
            for (std::size_t i = 0; i < n; ++i) p[i] = value;
        } else {
            for_each_index([&](const Shape& idx) { at(idx) = value; });
        }
    }
    void zero() { fill(0.0f); }

    // ------------------------------------------------------------------------
    // 工厂函数
    // ------------------------------------------------------------------------
    static Tensor zeros(const Shape& shape) { Tensor t(shape); t.zero(); return t; }
    static Tensor full(const Shape& shape, float v) { Tensor t(shape); t.fill(v); return t; }

    // 从连续数据构造（拷贝进来，行主序）
    static Tensor from_data(const Shape& shape, const std::vector<float>& vals) {
        Tensor t(shape);
        if (vals.size() != t.numel()) throw std::runtime_error("from_data: 数据量与形状不符");
        float* p = t.data();
        for (std::size_t i = 0; i < vals.size(); ++i) p[i] = vals[i];
        return t;
    }

    // arange: 0,1,2,... 填充（调试常用）
    static Tensor arange(const Shape& shape) {
        Tensor t(shape);
        float* p = t.data();
        const std::size_t n = t.numel();
        for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<float>(i);
        return t;
    }

    // ------------------------------------------------------------------------
    // 调试打印形状
    // ------------------------------------------------------------------------
    std::string shape_str() const {
        std::ostringstream os;
        os << "[";
        for (std::size_t i = 0; i < shape_.size(); ++i) {
            os << shape_[i];
            if (i + 1 < shape_.size()) os << ",";
        }
        os << "]";
        return os.str();
    }

    // ------------------------------------------------------------------------
    // 遍历所有多维下标（供不连续场景的通用实现使用）。
    //   fn 签名: void fn(const Shape& idx)
    // ------------------------------------------------------------------------
    template <typename Fn>
    void for_each_index(Fn&& fn) const {
        if (shape_.empty()) return;
        Shape idx(shape_.size(), 0);
        const std::size_t n = numel();
        for (std::size_t count = 0; count < n; ++count) {
            fn(idx);
            // 进位式递增多维下标（最后一维走得最快，符合行主序直觉）
            for (std::size_t d = shape_.size(); d-- > 0; ) {
                if (++idx[d] < shape_[d]) break;
                idx[d] = 0;
            }
        }
    }

    // 让形状操作函数能访问私有成员（reshape/transpose 等，步骤 2 加）
    friend Tensor reshape(const Tensor&, const Shape&);
    friend Tensor transpose(const Tensor&, std::size_t, std::size_t);
    friend Tensor contiguous(const Tensor&);

private:
    // 按 shape 分配对齐内存并算好行主序 stride。
    void allocate(const Shape& shape) {
        shape_ = shape;
        strides_ = row_major_strides(shape);
        offset_ = 0;
        std::size_t n = 1;
        for (std::size_t d : shape) n *= d;
        if (n == 0) { data_.reset(); return; }
        // 用对齐分配器；shared_ptr 带自定义 deleter 调 aligned_free。
        float* raw = static_cast<float*>(aligned_alloc(n * sizeof(float)));
        data_ = std::shared_ptr<float>(raw, [](float* p) { aligned_free(p); });
    }

    // 行主序 stride：stride[i] = 后面所有维大小的乘积。
    static Shape row_major_strides(const Shape& shape) {
        Shape s(shape.size(), 1);
        for (std::size_t i = shape.size(); i-- > 1; ) {
            s[i - 1] = s[i] * shape[i];
        }
        return s;
    }

    // 内部工具：直接用给定的 shape/strides/offset + 共享同一块 data 构造一个 view。
    // 形状操作函数用它来生成零拷贝视图。
    static Tensor make_view(const std::shared_ptr<float>& data,
                            const Shape& shape, const Shape& strides,
                            std::size_t offset) {
        Tensor t;
        t.data_ = data;
        t.shape_ = shape;
        t.strides_ = strides;
        t.offset_ = offset;
        return t;
    }

    Shape shape_;
    Shape strides_;
    std::size_t offset_ = 0;
    std::shared_ptr<float> data_;   // 共享内存，支持零拷贝 view
};

// ============================================================================
// 形状操作（自由函数，都是 Tensor 的 friend，见类内声明）
// ============================================================================

// ----------------------------------------------------------------------------
// contiguous: 返回一个行主序连续的等价张量。
//   - 若已连续，直接返回浅拷贝（零拷贝）。
//   - 若不连续（如 transpose 后），分配新内存，按逻辑顺序搬一次数据。
//   SIMD 快路径要求连续，所以计算前常调它。
// ----------------------------------------------------------------------------
inline Tensor contiguous(const Tensor& t) {
    if (t.is_contiguous()) return t;   // 浅拷贝，共享内存
    Tensor out(t.shape());             // 新分配连续内存
    float* dst = out.data();
    std::size_t k = 0;
    // 按行主序逻辑顺序遍历源张量（走 stride），依次写入连续目标。
    t.for_each_index([&](const Shape& idx) {
        dst[k++] = t.at(idx);
    });
    return out;
}

// ----------------------------------------------------------------------------
// reshape: 改变形状，元素总数不变。
//   - 连续张量：零拷贝，只换 shape/stride（共享内存）。
//   - 不连续张量：先 contiguous（搬一次数据），再 reshape。
// ----------------------------------------------------------------------------
inline Tensor reshape(const Tensor& t, const Shape& new_shape) {
    // 校验元素总数一致
    std::size_t new_numel = 1;
    for (std::size_t d : new_shape) new_numel *= d;
    if (new_numel != t.numel()) {
        throw std::runtime_error("reshape: 新形状元素总数与原张量不符");
    }
    if (!t.is_contiguous()) {
        Tensor c = contiguous(t);
        return reshape(c, new_shape);   // 现在 c 连续，走下面的零拷贝分支
    }
    // 连续：行主序新 stride，共享同一块内存。
    Shape new_strides = Tensor::row_major_strides(new_shape);
    return Tensor::make_view(t.data_, new_shape, new_strides, t.offset_);
}

// ----------------------------------------------------------------------------
// transpose: 交换两个维度。【只交换 shape/stride，不搬数据】，O(1) 零拷贝。
//   这是 stride 设计的精髓：转置后逻辑上是新形状，物理内存原封不动。
//   代价是结果通常不连续，喂给 SIMD 前需 contiguous()。
// ----------------------------------------------------------------------------
inline Tensor transpose(const Tensor& t, std::size_t dim0, std::size_t dim1) {
    if (dim0 >= t.ndim() || dim1 >= t.ndim()) {
        throw std::runtime_error("transpose: 维度下标越界");
    }
    Shape new_shape = t.shape_;
    Shape new_strides = t.strides_;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    return Tensor::make_view(t.data_, new_shape, new_strides, t.offset_);
}

}  // namespace ttr
