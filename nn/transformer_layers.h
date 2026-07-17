// ============================================================================
// nn/transformer_layers.h —— Transformer 组件（阶段 6 步骤 2~4）
// ============================================================================
// 全部用可微算子组合，反向靠 autograd 自动。约定：单序列 [T, D]（batch=1，
// 与 char 级里程碑一致；批量可后续扩展）。D = n_heads * d_head。
//
// 组件：
//   sinusoidal_pe   —— 正弦位置编码（无参数）。做成可替换：换 RoPE/可学习只改这里。
//   MultiHeadAttention —— QKV 投影 → 每头 scaled dot-product + causal mask + softmax
//                         → 加权和 → concat → 输出投影。多头用循环 2D gemm（复用
//                         性能核心）；封装成可换 batched matmul 的形式。
//   FeedForward     —— Linear → ReLU → Linear（FFN）。
//   TransformerBlock —— 残差 + LayerNorm 包裹 MHA 与 FFN（Pre-LN 结构）。
//
// 扩展点（见 memory: stage6-transformer-decisions）：
//   [EXT-PE]    位置编码抽象，未来插 RoPE / 可学习。
//   [EXT-FLASH] attention 前向留 Flash（分块+在线 softmax）对拍位；当前是朴素 golden。
//   [EXT-BATCH] 多头循环 gemm，未来换真正的 4D batched matmul。
//   [EXT-KV]    自回归生成的 KV cache。
// ============================================================================

#pragma once

#include "nn/module.h"
#include "core/autograd_ops.h"

#include <vector>
#include <cmath>
#include <random>
#include <stdexcept>

namespace ttr {

// ----------------------------------------------------------------------------
// [EXT-PE] sinusoidal 位置编码：返回 [T, D] 的加性编码（常量，不需要梯度）。
//   PE[pos, 2i]   = sin(pos / 10000^(2i/D))
//   PE[pos, 2i+1] = cos(pos / 10000^(2i/D))
//   换 RoPE / 可学习位置编码时，替换这个函数即可，上层不用动。
// ----------------------------------------------------------------------------
inline Variable sinusoidal_pe(std::size_t T, std::size_t D) {
    Tensor pe({T, D});
    float* p = pe.data();
    for (std::size_t pos = 0; pos < T; ++pos) {
        for (std::size_t i = 0; i < D; ++i) {
            float exponent = (float)(2 * (i / 2)) / (float)D;
            float denom = std::pow(10000.0f, exponent);
            float angle = (float)pos / denom;
            p[pos * D + i] = (i % 2 == 0) ? std::sin(angle) : std::cos(angle);
        }
    }
    return Variable(std::move(pe), false);
}

// ----------------------------------------------------------------------------
// MultiHeadAttention：因果自注意力。x[T,D] → out[T,D]。
// ----------------------------------------------------------------------------
class MultiHeadAttention : public Module {
public:
    MultiHeadAttention(std::size_t d_model, std::size_t n_heads, unsigned seed = 0)
        : D_(d_model), H_(n_heads), dh_(d_model / n_heads),
          Wq_(d_model, d_model, seed ? seed : 601),
          Wk_(d_model, d_model, seed ? seed + 1 : 602),
          Wv_(d_model, d_model, seed ? seed + 2 : 603),
          Wo_(d_model, d_model, seed ? seed + 3 : 604) {
        if (d_model % n_heads != 0)
            throw std::runtime_error("MHA: d_model 必须被 n_heads 整除");
        register_module(&Wq_); register_module(&Wk_);
        register_module(&Wv_); register_module(&Wo_);
        inv_sqrt_dh_ = 1.0f / std::sqrt((float)dh_);
    }

    // x[T, D] → [T, D]，因果自注意力。
    Variable step(const Variable& x) {
        Variable Q = Wq_(x);   // [T, D]
        Variable K = Wk_(x);
        Variable V = Wv_(x);

        // [EXT-BATCH] 逐头循环：每头切列 → scaled dot-product → mask → softmax → 加权和。
        std::vector<Variable> head_outs;
        for (std::size_t h = 0; h < H_; ++h) {
            std::size_t c0 = h * dh_;
            Variable Qh = slice_cols(Q, c0, dh_);   // [T, dh]
            Variable Kh = slice_cols(K, c0, dh_);
            Variable Vh = slice_cols(V, c0, dh_);
            // [EXT-FLASH] 朴素：显式 [T,T] 打分矩阵。Flash 版在此替换为分块+在线 softmax。
            Variable scores = scale(matmul(Qh, transpose2d(Kh)), inv_sqrt_dh_);  // [T,T]
            Variable attn = softmax_lastdim(add_causal_mask(scores));            // [T,T]
            Variable out_h = matmul(attn, Vh);                                   // [T, dh]
            head_outs.push_back(out_h);
        }
        Variable concat = concat_cols(head_outs);   // [T, D]
        return Wo_(concat);                          // 输出投影 [T, D]
    }

    // 批量版：x 是摊平的 [B*T, D]，B 条序列各长 T。
    //   投影/输出对整批一次大 GEMM（复用性能核心）；attention 按 batch 循环切 [T,D]。
    //   返回摊平的 [B*T, D]。这是 reshape-摊平方案的落点：只有 attention 需按序列切。
    Variable step_batched(const Variable& x, std::size_t B, std::size_t T) {
        Variable Q = Wq_(x);   // [B*T, D] —— 整批一次投影
        Variable K = Wk_(x);
        Variable V = Wv_(x);

        std::vector<Variable> seq_outs;   // 每条序列的注意力输出 [T, D]
        for (std::size_t b = 0; b < B; ++b) {
            std::size_t r0 = b * T;
            Variable Qb = slice_rows(Q, r0, T);   // [T, D]
            Variable Kb = slice_rows(K, r0, T);
            Variable Vb = slice_rows(V, r0, T);
            // 单条序列内做多头因果注意力
            std::vector<Variable> head_outs;
            for (std::size_t h = 0; h < H_; ++h) {
                std::size_t c0 = h * dh_;
                Variable Qh = slice_cols(Qb, c0, dh_);
                Variable Kh = slice_cols(Kb, c0, dh_);
                Variable Vh = slice_cols(Vb, c0, dh_);
                Variable scores = scale(matmul(Qh, transpose2d(Kh)), inv_sqrt_dh_);
                Variable attn = softmax_lastdim(add_causal_mask(scores));
                head_outs.push_back(matmul(attn, Vh));
            }
            seq_outs.push_back(concat_cols(head_outs));   // [T, D]
        }
        Variable merged = concat_rows(seq_outs);   // [B*T, D]
        return Wo_(merged);                         // 整批一次输出投影
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("MultiHeadAttention: 用 step(x) 或 step_batched(x,B,T)");
    }

private:
    std::size_t D_, H_, dh_;
    float inv_sqrt_dh_;
    Linear Wq_, Wk_, Wv_, Wo_;
};

// ----------------------------------------------------------------------------
// FeedForward：Linear(D→4D) → ReLU → Linear(4D→D)。
// ----------------------------------------------------------------------------
class FeedForward : public Module {
public:
    FeedForward(std::size_t d_model, std::size_t d_ff, unsigned seed = 0)
        : fc1_(d_model, d_ff, seed ? seed : 611),
          fc2_(d_ff, d_model, seed ? seed + 1 : 612) {
        register_module(&fc1_); register_module(&fc2_);
    }
    Variable forward(const Variable& x) override {
        return fc2_(relu(fc1_(x)));
    }
private:
    Linear fc1_, fc2_;
};

// ----------------------------------------------------------------------------
// LayerNorm 层：持有 γ、β。对最后一维归一化。
// ----------------------------------------------------------------------------
class LayerNorm : public Module {
public:
    explicit LayerNorm(std::size_t D, float eps = 1e-5f) : eps_(eps) {
        gamma_ = Variable(Tensor::full({D}, 1.0f), true);
        beta_ = Variable(Tensor::zeros({D}), true);
        register_param(gamma_);
        register_param(beta_);
    }
    Variable forward(const Variable& x) override {
        return layer_norm(x, gamma_, beta_, eps_);
    }
private:
    float eps_;
    Variable gamma_, beta_;
};

// ----------------------------------------------------------------------------
// TransformerBlock（Pre-LN）：
//   x = x + MHA(LN1(x))
//   x = x + FFN(LN2(x))
//   Pre-LN（归一化在子层之前）比 Post-LN 训练更稳，是现代 GPT 的常见选择。
// ----------------------------------------------------------------------------
class TransformerBlock : public Module {
public:
    TransformerBlock(std::size_t d_model, std::size_t n_heads, std::size_t d_ff, unsigned seed = 0)
        : ln1_(d_model), ln2_(d_model),
          mha_(d_model, n_heads, seed ? seed : 621),
          ff_(d_model, d_ff, seed ? seed + 10 : 631) {
        register_module(&ln1_); register_module(&ln2_);
        register_module(&mha_); register_module(&ff_);
    }

    Variable step(const Variable& x) {
        Variable a = add(x, mha_.step(ln1_(x)));   // 残差 + MHA
        Variable b = add(a, ff_(ln2_(a)));          // 残差 + FFN
        return b;
    }

    // 批量版：x 摊平为 [B*T, D]。LN/FFN 天然按行处理整批，只有 MHA 走批量路径。
    Variable step_batched(const Variable& x, std::size_t B, std::size_t T) {
        Variable a = add(x, mha_.step_batched(ln1_(x), B, T));   // 残差 + 批量 MHA
        Variable b = add(a, ff_(ln2_(a)));                        // 残差 + FFN（按行）
        return b;
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("TransformerBlock: 用 step(x) 或 step_batched(x,B,T)");
    }

private:
    LayerNorm ln1_, ln2_;
    MultiHeadAttention mha_;
    FeedForward ff_;
};

}  // namespace ttr
