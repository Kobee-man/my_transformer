// ============================================================================
// core/autograd.h —— 自动微分引擎（阶段 2，项目的心脏）
// ============================================================================
// 反向模式自动微分（reverse-mode AD）：前向计算时动态记录计算图，
// 反向时从标量 loss 出发沿图回传梯度。神经网络"输入多、输出少"，反向模式一次
// 反向就能拿到所有参数的梯度，正是它的主场。
//
// 三个核心概念：
//   Node       计算图的一个节点：持有前向值 value、梯度 grad、父节点、反向闭包。
//   Variable   Node 的轻量包装（shared_ptr），用户和算子操作的对象。
//   backward   从标量出发，拓扑排序 + 反序遍历，逐节点把梯度【累加】给父节点。
//
// 关键设计（避免循环引用）：
//   backward_fn 签名是 void(const Tensor& grad_out)——接收本节点累加好的上游梯度，
//   把贡献【加到】各父节点的 grad 上。它不捕获 this，只捕获需要的父节点和前向值，
//   所以不会造成 Node 与自己的闭包互相持有的 shared_ptr 环。
//
// 梯度累加（最容易错的点）：
//   一个变量被多次使用时，多条反向路径的梯度必须【相加】而非覆盖。
//   所以每个节点的 grad 在 backward 开始前清零，backward_fn 一律用 += 累加。
// ============================================================================

#pragma once

#include "core/tensor.h"

#include <memory>
#include <vector>
#include <functional>
#include <unordered_set>

namespace ttr {

// ----------------------------------------------------------------------------
// 全局开关：是否记录计算图。推理时用 NoGradGuard 关掉，省内存、免建图。
// ----------------------------------------------------------------------------
inline bool& grad_enabled() {
    static bool enabled = true;
    return enabled;
}

struct NoGradGuard {
    bool prev;
    NoGradGuard() : prev(grad_enabled()) { grad_enabled() = false; }
    ~NoGradGuard() { grad_enabled() = prev; }
};

// ----------------------------------------------------------------------------
// 计算图节点
// ----------------------------------------------------------------------------
struct Node {
    Tensor value;                                   // 前向值
    Tensor grad;                                    // 梯度（与 value 同形状，累加）
    bool requires_grad = false;                     // 是否需要梯度
    bool grad_inited = false;                       // grad 是否已分配/清零
    std::vector<std::shared_ptr<Node>> parents;     // 父节点（本节点由它们算出）
    std::function<void(const Tensor&)> backward_fn; // 反向闭包：把梯度加给 parents

    explicit Node(Tensor v, bool req)
        : value(std::move(v)), requires_grad(req) {}

    // 确保 grad 已分配并清零（与 value 同形状）。backward 开头统一清零用。
    void ensure_grad_zeroed() {
        if (!grad_inited || grad.shape() != value.shape()) {
            grad = Tensor::zeros(value.shape());
            grad_inited = true;
        } else {
            grad.zero();
        }
    }

    // 确保 grad 已分配，但【不清零】已有内容。累加梯度时用——
    // 反向路径的多次累加绝不能互相清零（梯度累加是最容易错的点）。
    void ensure_grad_allocated() {
        if (!grad_inited || grad.shape() != value.shape()) {
            grad = Tensor::zeros(value.shape());
            grad_inited = true;
        }
    }
};

using NodePtr = std::shared_ptr<Node>;

// ----------------------------------------------------------------------------
// Variable：Node 的轻量包装
// ----------------------------------------------------------------------------
class Variable {
public:
    Variable() = default;
    explicit Variable(NodePtr node) : node_(std::move(node)) {}

    // 从张量建叶子变量（参数/输入）。requires_grad=true 的是待优化参数。
    Variable(Tensor value, bool requires_grad = false) {
        node_ = std::make_shared<Node>(std::move(value), requires_grad);
    }

    bool defined() const { return static_cast<bool>(node_); }
    NodePtr node() const { return node_; }

    Tensor& value() { return node_->value; }
    const Tensor& value() const { return node_->value; }

    Tensor& grad() {
        if (!node_->grad_inited) node_->ensure_grad_zeroed();
        return node_->grad;
    }
    const Shape& shape() const { return node_->value.shape(); }
    bool requires_grad() const { return node_->requires_grad; }

    // ------------------------------------------------------------------------
    // backward: 从本变量（必须是标量或将被填 1 的种子）出发反向传播。
    //   1. 收集图中所有节点，拓扑排序。
    //   2. 所有节点 grad 清零；把本节点 grad 设为 seed（默认全 1）。
    //   3. 反序遍历，逐节点调用 backward_fn 把梯度加给父节点。
    // ------------------------------------------------------------------------
    void backward();

    void zero_grad() {
        if (node_) node_->ensure_grad_zeroed();
    }

private:
    NodePtr node_;
};

// ----------------------------------------------------------------------------
// 收集从 root 可达的所有节点，做拓扑排序（父节点排在子节点之前）。
//   反向遍历时用逆序：先处理子（下游），再处理父（上游）。
// ----------------------------------------------------------------------------
namespace detail {

inline void topo_visit(const NodePtr& n,
                       std::unordered_set<Node*>& visited,
                       std::vector<NodePtr>& order) {
    if (!n || visited.count(n.get())) return;
    visited.insert(n.get());
    for (const NodePtr& p : n->parents) topo_visit(p, visited, order);
    order.push_back(n);   // 后序：父在前、子在后
}

}  // namespace detail

inline void Variable::backward() {
    if (!node_) return;

    // 1. 拓扑排序（后序：父在前，子在后）
    std::vector<NodePtr> order;
    std::unordered_set<Node*> visited;
    detail::topo_visit(node_, visited, order);

    // 2. 只给需要梯度的节点清零 grad（不需要梯度的不分配缓冲，省内存）。
    for (const NodePtr& n : order) {
        if (n->requires_grad) n->ensure_grad_zeroed();
    }

    // 3. 种子：本节点 grad 全 1（标量 loss 对自身的导数是 1）
    node_->grad.fill(1.0f);

    // 4. 反序遍历（子在前）：逐节点把梯度加给父节点
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const NodePtr& n = *it;
        if (n->backward_fn) n->backward_fn(n->grad);
    }
}

// ----------------------------------------------------------------------------
// 内部工具：给父节点的 grad 累加一份贡献（+=），必要时先分配清零。
// ----------------------------------------------------------------------------
namespace detail {

inline void accumulate_grad(const NodePtr& parent, const Tensor& delta) {
    if (!parent || !parent->requires_grad) return;
    // 只分配、【不清零】——多条反向路径要累加到同一 grad 上，清零会丢掉之前的贡献。
    // 统一清零已在 backward() 开头做过。
    parent->ensure_grad_allocated();
    // grad += delta（同形状，连续时直接加）
    float* g = parent->grad.data();
    const std::size_t n = parent->grad.numel();
    if (parent->grad.is_contiguous() && delta.is_contiguous() &&
        parent->grad.shape() == delta.shape()) {
        const float* d = delta.data();
        for (std::size_t i = 0; i < n; ++i) g[i] += d[i];
    } else {
        parent->grad.for_each_index([&](const Shape& idx) {
            parent->grad.at(idx) += delta.at(idx);
        });
    }
}

}  // namespace detail

}  // namespace ttr
