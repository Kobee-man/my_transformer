// ============================================================================
// test_transformer_layers.cpp —— MHA / FFN / TransformerBlock（阶段 6 步骤 2~4）
// ============================================================================
// 验证组装出来的层：前向形状正确 + 端到端梯度检查（考验多算子组合的反向）。
// ============================================================================

#include "doctest/doctest.h"
#include "nn/transformer_layers.h"
#include "core/grad_check.h"

using ttr::Tensor;
using ttr::Variable;

TEST_CASE("TfLayers: sinusoidal 位置编码形状与范围") {
    Variable pe = ttr::sinusoidal_pe(5, 8);
    CHECK(pe.shape()[0] == 5);
    CHECK(pe.shape()[1] == 8);
    // 所有值在 [-1,1]（sin/cos）
    const float* p = pe.value().data();
    for (std::size_t i = 0; i < pe.value().numel(); ++i) {
        CHECK(p[i] >= -1.0001f);
        CHECK(p[i] <= 1.0001f);
    }
    // pos=0：sin(0)=0, cos(0)=1 交替
    CHECK(pe.value().at({0,0}) == doctest::Approx(0.0f));
    CHECK(pe.value().at({0,1}) == doctest::Approx(1.0f));
}

TEST_CASE("TfLayers: MHA 前向形状 [T,D]") {
    const std::size_t T = 4, D = 8, Hh = 2;
    ttr::MultiHeadAttention mha(D, Hh, 1);
    Variable x(Tensor::arange({T, D}), false);
    Variable y = mha.step(x);
    CHECK(y.shape()[0] == T);
    CHECK(y.shape()[1] == D);
}

TEST_CASE("TfLayers: MHA 端到端梯度检查（对 Wq 权重）") {
    const std::size_t T = 3, D = 4, Hh = 2;
    ttr::MultiHeadAttention mha(D, Hh, 2);
    // 小幅度输入避免 softmax 饱和
    Variable x(Tensor::from_data({T, D},
        {0.1f,-0.2f,0.3f,0.0f, 0.2f,0.1f,-0.1f,0.3f, -0.3f,0.2f,0.1f,-0.2f}), false);

    // parameters()[0] 是 Wq 的权重
    Variable Wq = mha.parameters()[0];
    auto fwd = [&]() {
        Variable y = mha.step(x);
        return ttr::sum(ttr::mul(y, y));
    };
    auto r = ttr::grad_check(Wq, fwd);
    MESSAGE("MHA d/dWq: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfLayers: 批量 MHA == 逐序列单独跑（等价性）") {
    const std::size_t B = 2, T = 3, D = 4, Hh = 2;
    ttr::MultiHeadAttention mha(D, Hh, 5);
    // 两条序列摊平成 [B*T, D]
    Variable x(Tensor::arange({B * T, D}), false);

    // 批量路径
    Variable y_batched = mha.step_batched(x, B, T);   // [B*T, D]

    // 逐序列单独跑，结果应逐元素一致
    for (std::size_t b = 0; b < B; ++b) {
        // 取第 b 条序列 [T,D]
        Tensor xb({T, D});
        for (std::size_t i = 0; i < T * D; ++i)
            xb.data()[i] = x.value().data()[b * T * D + i];
        Variable y_single = mha.step(Variable(xb, false));   // [T,D]
        for (std::size_t i = 0; i < T * D; ++i) {
            float bat = y_batched.value().data()[b * T * D + i];
            float sng = y_single.value().data()[i];
            CHECK(bat == doctest::Approx(sng).epsilon(1e-5));
        }
    }
}

TEST_CASE("TfLayers: 批量 MHA 端到端梯度检查（对 Wq）") {
    const std::size_t B = 2, T = 3, D = 4, Hh = 2;
    ttr::MultiHeadAttention mha(D, Hh, 6);
    Variable x(Tensor::from_data({B * T, D}, {
        0.1f,-0.2f,0.3f,0.0f, 0.2f,0.1f,-0.1f,0.3f, -0.3f,0.2f,0.1f,-0.2f,
        0.0f,0.3f,-0.2f,0.1f, -0.1f,0.2f,0.2f,-0.3f, 0.3f,-0.1f,0.0f,0.2f}), false);
    Variable Wq = mha.parameters()[0];
    auto fwd = [&]() {
        Variable y = mha.step_batched(x, B, T);
        return ttr::sum(ttr::mul(y, y));
    };
    auto r = ttr::grad_check(Wq, fwd);
    MESSAGE("batched MHA d/dWq: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfLayers: 批量 TransformerBlock 端到端梯度检查") {
    const std::size_t B = 2, T = 3, D = 4, Hh = 2, dff = 8;
    ttr::TransformerBlock block(D, Hh, dff, 7);
    Variable x(Tensor::from_data({B * T, D}, {
        0.1f,-0.2f,0.3f,0.0f, 0.2f,0.1f,-0.1f,0.3f, -0.3f,0.2f,0.1f,-0.2f,
        0.0f,0.3f,-0.2f,0.1f, -0.1f,0.2f,0.2f,-0.3f, 0.3f,-0.1f,0.0f,0.2f}), false);
    Variable y = block.step_batched(x, B, T);
    CHECK(y.shape()[0] == B * T);
    CHECK(y.shape()[1] == D);

    Variable p0 = block.parameters()[0];
    auto fwd = [&]() { return ttr::sum(ttr::mul(block.step_batched(x, B, T), block.step_batched(x, B, T))); };
    auto r = ttr::grad_check(p0, fwd);
    MESSAGE("batched Block d/dparam0: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfLayers: FeedForward 前向 + 梯度检查") {
    const std::size_t T = 3, D = 4, dff = 8;
    ttr::FeedForward ff(D, dff, 3);
    Variable x(Tensor::from_data({T, D},
        {0.5f,-1.0f,2.0f,0.3f, 1.0f,0.3f,-0.7f,0.2f, -0.3f,0.6f,0.1f,-0.4f}), false);
    Variable y = ff(x);
    CHECK(y.shape()[0] == T);
    CHECK(y.shape()[1] == D);

    Variable W1 = ff.parameters()[0];
    auto fwd = [&]() { return ttr::sum(ttr::mul(ff(x), ff(x))); };
    auto r = ttr::grad_check(W1, fwd);
    MESSAGE("FFN d/dW1: ", r.max_rel_err);
    CHECK(r.passed);
}

TEST_CASE("TfLayers: TransformerBlock 前向形状 + 端到端梯度检查") {
    const std::size_t T = 3, D = 4, Hh = 2, dff = 8;
    ttr::TransformerBlock block(D, Hh, dff, 4);
    Variable x(Tensor::from_data({T, D},
        {0.1f,-0.2f,0.3f,0.0f, 0.2f,0.1f,-0.1f,0.3f, -0.3f,0.2f,0.1f,-0.2f}), false);

    Variable y = block.step(x);
    CHECK(y.shape()[0] == T);
    CHECK(y.shape()[1] == D);

    // 对 block 的第一个参数（LN1 的 γ）做梯度检查：梯度须穿过整个 block。
    Variable p0 = block.parameters()[0];
    auto fwd = [&]() {
        Variable out = block.step(x);
        return ttr::sum(ttr::mul(out, out));
    };
    auto r = ttr::grad_check(p0, fwd);
    MESSAGE("Block d/dparam0: max_rel_err=", r.max_rel_err);
    CHECK(r.passed);
}
