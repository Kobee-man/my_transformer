// ============================================================================
// test_rnn_cells.cpp —— RNN/LSTM/GRU cell + BPTT 梯度检查（阶段 5 步骤 2~3）
// ============================================================================
// 核心验证：把 cell 沿多个时间步展开，loss 对【权重】的梯度用数值梯度检查验证。
// 这直接考验 BPTT——梯度必须沿整条时间链正确回传。
//
// 做法：造一个短序列 [T] 个输入，循环调 cell.step 累积隐藏态，最后 loss=sum(h_T)
// （或所有步 h 之和），对某个权重做 grad_check。若跨时间反向有错，这里必挂。
// ============================================================================

#include "doctest/doctest.h"
#include "nn/rnn_layers.h"
#include "core/grad_check.h"

#include <vector>

using ttr::Tensor;
using ttr::Variable;

// 取一个 cell 的权重参数做 grad_check 的通用套路：forward 内展开 T 步。
TEST_CASE("RNNCell: BPTT 跨 3 步对权重梯度检查") {
    const std::size_t N = 2, in = 3, H = 4, T = 3;
    ttr::RNNCell cell(in, H, 7);

    // 固定输入序列（不需要梯度）
    std::vector<Variable> xs;
    for (std::size_t t = 0; t < T; ++t)
        xs.emplace_back(Tensor::arange({N, in}), false);

    // 拿到权重参数（parameters()[0] 是 W）
    Variable W = cell.parameters()[0];

    auto fwd = [&]() {
        Variable h(Tensor::zeros({N, H}), false);   // h0 = 0
        Variable acc(Tensor::zeros({1}), false);
        for (std::size_t t = 0; t < T; ++t) {
            h = cell.step(xs[t], h);
            acc = ttr::add(acc, ttr::sum(h));   // 累积所有步的 sum(h)
        }
        return acc;
    };
    auto r = ttr::grad_check(W, fwd);
    MESSAGE("RNNCell BPTT d/dW: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("LSTMCell: BPTT 跨 3 步对权重梯度检查") {
    const std::size_t N = 2, in = 3, H = 4, T = 3;
    ttr::LSTMCell cell(in, H, 8);

    std::vector<Variable> xs;
    for (std::size_t t = 0; t < T; ++t)
        xs.emplace_back(Tensor::arange({N, in}), false);

    Variable W = cell.parameters()[0];   // 融合权重 [in+H, 4H]

    auto fwd = [&]() {
        Variable h(Tensor::zeros({N, H}), false);
        Variable c(Tensor::zeros({N, H}), false);
        Variable acc(Tensor::zeros({1}), false);
        for (std::size_t t = 0; t < T; ++t) {
            auto hc = cell.step(xs[t], h, c);
            h = hc.first; c = hc.second;
            acc = ttr::add(acc, ttr::sum(h));
        }
        return acc;
    };
    auto r = ttr::grad_check(W, fwd);
    MESSAGE("LSTMCell BPTT d/dW: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("LSTMCell: BPTT 对 bias 梯度检查") {
    const std::size_t N = 2, in = 3, H = 3, T = 4;
    ttr::LSTMCell cell(in, H, 11);
    std::vector<Variable> xs;
    for (std::size_t t = 0; t < T; ++t)
        xs.emplace_back(Tensor::arange({N, in}), false);

    Variable b = cell.parameters()[1];   // b[4H]
    auto fwd = [&]() {
        Variable h(Tensor::zeros({N, H}), false);
        Variable c(Tensor::zeros({N, H}), false);
        Variable acc(Tensor::zeros({1}), false);
        for (std::size_t t = 0; t < T; ++t) {
            auto hc = cell.step(xs[t], h, c);
            h = hc.first; c = hc.second;
            acc = ttr::add(acc, ttr::sum(h));
        }
        return acc;
    };
    auto r = ttr::grad_check(b, fwd);
    MESSAGE("LSTMCell BPTT d/db: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("GRUCell: BPTT 跨 3 步对权重梯度检查") {
    const std::size_t N = 2, in = 3, H = 4, T = 3;
    ttr::GRUCell cell(in, H, 9);

    std::vector<Variable> xs;
    for (std::size_t t = 0; t < T; ++t)
        xs.emplace_back(Tensor::arange({N, in}), false);

    // 参数顺序 Wi, Wh, bi, bh —— 检查 Wh（含 r⊙gh_n 非线性耦合，最易错）
    Variable Wh = cell.parameters()[1];

    auto fwd = [&]() {
        Variable h(Tensor::zeros({N, H}), false);
        Variable acc(Tensor::zeros({1}), false);
        for (std::size_t t = 0; t < T; ++t) {
            h = cell.step(xs[t], h);
            acc = ttr::add(acc, ttr::sum(h));
        }
        return acc;
    };
    auto r = ttr::grad_check(Wh, fwd);
    MESSAGE("GRUCell BPTT d/dWh: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("Cells: 前向形状正确") {
    const std::size_t N = 5, in = 7, H = 6;
    Variable x(Tensor::arange({N, in}), false);
    Variable h(Tensor::zeros({N, H}), false);
    Variable c(Tensor::zeros({N, H}), false);

    ttr::RNNCell rnn(in, H);
    Variable h1 = rnn.step(x, h);
    CHECK(h1.shape()[0] == N);
    CHECK(h1.shape()[1] == H);

    ttr::LSTMCell lstm(in, H);
    auto hc = lstm.step(x, h, c);
    CHECK(hc.first.shape()[1] == H);
    CHECK(hc.second.shape()[1] == H);

    ttr::GRUCell gru(in, H);
    Variable hg = gru.step(x, h);
    CHECK(hg.shape()[1] == H);
}
