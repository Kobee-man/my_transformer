// ============================================================================
// nn/seq_data.h —— 序列/推理任务的数据工具（batch 基础设施）
// ============================================================================
// 为推理类任务（算术、序列规律、语法判断…）提供一套通用数据管线：
//   SeqSample   —— 一个样本：token id 序列 + 每个位置的 loss mask。
//   SeqBatch    —— 一个 batch：padding 到批内最大长度，带 pad mask 和 loss mask。
//   SeqDataset  —— 样本集合 + 词表。
//   SeqLoader   —— 按 batch 迭代，padding + 组装 mask。
//
// 核心概念（推理任务的关键）：
//   * 自回归语言建模：位置 t 的输入是 token[t]，目标是 token[t+1]（预测下一个）。
//   * loss mask：只在"答案"位置算 loss。喂 "12+35=47"，问题段（"12+35="）的下一字符
//     预测不该被惩罚（模型没义务背出题目），只在 "=" 之后的答案段算 loss。
//   * padding：变长样本补齐到批内最大长度；pad 位既不算 loss 也不该被注意到。
//
// 与现有工具的关系：nn/data.h 服务 MNIST（固定维度分类），这里服务变长序列。
// ============================================================================

#pragma once

#include "core/tensor.h"

#include <vector>
#include <string>
#include <cstddef>
#include <algorithm>
#include <random>
#include <numeric>
#include <stdexcept>

namespace ttr {

// ----------------------------------------------------------------------------
// 一个序列样本：token id + 每位置的 loss 权重（1=在此位算 loss，0=忽略）。
//   约定 loss_mask 与 tokens 等长；mask[t] 表示"预测 tokens[t] 的下一个 token
//   （tokens[t+1]）时是否计入 loss"。最后一位无下一个，通常 mask=0。
// ----------------------------------------------------------------------------
struct SeqSample {
    std::vector<int> tokens;      // 字符/词 id 序列
    std::vector<float> loss_mask; // 与 tokens 等长

    std::size_t len() const { return tokens.size(); }
};

// ----------------------------------------------------------------------------
// 一个 batch：B 条序列 padding 到统一长度 T。
//   inputs[b][t]   = 第 b 条第 t 位的输入 token（pad 位填 pad_id）
//   targets[b][t]  = 预测目标（inputs 左移一位；即 tokens[t+1]）
//   loss_mask[b][t]= 该位是否计入 loss（pad 位、问题段为 0）
//   pad_mask[b][t] = 该位是否为真实 token（1）还是 padding（0）——供 attention 屏蔽用
//   B, T 便于摊平/切分。
// ----------------------------------------------------------------------------
struct SeqBatch {
    std::size_t B = 0, T = 0;
    std::vector<int> inputs;      // 摊平 [B*T]
    std::vector<int> targets;     // 摊平 [B*T]
    std::vector<float> loss_mask; // 摊平 [B*T]
    std::vector<float> pad_mask;  // 摊平 [B*T]

    // 取第 b 条序列的输入 id（长度 T）——喂给模型 embedding。
    std::vector<int> input_row(std::size_t b) const {
        return std::vector<int>(inputs.begin() + b * T, inputs.begin() + (b + 1) * T);
    }
};

// ----------------------------------------------------------------------------
// 序列数据集：样本 + 词表（字符 <-> id）。
// ----------------------------------------------------------------------------
struct SeqDataset {
    std::vector<SeqSample> samples;
    std::vector<char> id2ch;
    int pad_id = 0;

    std::size_t size() const { return samples.size(); }
    int vocab_size() const { return (int)id2ch.size(); }
};

// ----------------------------------------------------------------------------
// SeqLoader：按 batch 迭代，padding 到批内最大长度 + 组装 target/loss_mask/pad_mask。
//   targets 是 inputs 左移一位：target[t] = tokens[t+1]。序列末位无下一个 → loss_mask=0。
// ----------------------------------------------------------------------------
class SeqLoader {
public:
    SeqLoader(const SeqDataset& ds, std::size_t batch_size, bool shuffle = true, unsigned seed = 0)
        : ds_(ds), batch_size_(batch_size), shuffle_(shuffle), rng_(seed ? seed : 3030u) {
        indices_.resize(ds_.size());
        std::iota(indices_.begin(), indices_.end(), 0);
    }

    std::size_t num_batches() const {
        return (ds_.size() + batch_size_ - 1) / batch_size_;
    }

    void reset() {
        if (shuffle_) std::shuffle(indices_.begin(), indices_.end(), rng_);
        cursor_ = 0;
    }

    bool has_next() const { return cursor_ < ds_.size(); }

    SeqBatch next() {
        std::size_t B = std::min(batch_size_, ds_.size() - cursor_);
        // 批内最大长度（padding 目标）
        std::size_t T = 0;
        for (std::size_t i = 0; i < B; ++i)
            T = std::max(T, ds_.samples[indices_[cursor_ + i]].len());

        SeqBatch batch;
        batch.B = B; batch.T = T;
        batch.inputs.assign(B * T, ds_.pad_id);
        batch.targets.assign(B * T, ds_.pad_id);
        batch.loss_mask.assign(B * T, 0.0f);
        batch.pad_mask.assign(B * T, 0.0f);

        for (std::size_t i = 0; i < B; ++i) {
            const SeqSample& s = ds_.samples[indices_[cursor_ + i]];
            std::size_t L = s.len();
            for (std::size_t t = 0; t < L; ++t) {
                batch.inputs[i * T + t] = s.tokens[t];
                batch.pad_mask[i * T + t] = 1.0f;
                // 自回归：位置 t 预测 tokens[t+1]。末位无下一个。
                if (t + 1 < L) {
                    batch.targets[i * T + t] = s.tokens[t + 1];
                    // 该位是否计入 loss：由样本自带的 loss_mask 决定（且要有下一 token）。
                    batch.loss_mask[i * T + t] = s.loss_mask[t];
                }
            }
        }
        cursor_ += B;
        return batch;
    }

private:
    const SeqDataset& ds_;
    std::size_t batch_size_;
    bool shuffle_;
    std::mt19937 rng_;
    std::vector<std::size_t> indices_;
    std::size_t cursor_ = 0;
};

// ----------------------------------------------------------------------------
// 词表构建工具：从字符集合建 id 映射。pad 字符固定为 id 0。
//   传入所有会出现的字符（含答案分隔符等）。返回 id2ch，并回填 ch2id 到 out_map。
// ----------------------------------------------------------------------------
inline void build_char_vocab(const std::string& charset, char pad_char,
                             std::vector<char>& id2ch, std::vector<int>& ch2id_256) {
    id2ch.clear();
    ch2id_256.assign(256, -1);
    // pad 优先占 id 0
    id2ch.push_back(pad_char);
    ch2id_256[(unsigned char)pad_char] = 0;
    for (unsigned char c : charset) {
        if (ch2id_256[c] < 0) { ch2id_256[c] = (int)id2ch.size(); id2ch.push_back((char)c); }
    }
}

// ----------------------------------------------------------------------------
// 从 "问题+答案" 字符串造样本：prompt_len 之前是问题（loss_mask=0），
//   之后是答案（loss_mask=1）。tokens 由 ch2id 编码。
//   例：make_qa_sample("12+35=47", 6, ...) → "12+35=" 是问题，"47" 是答案。
//   （prompt_len 指字符数；答案段每个位置预测下一字符时计入 loss。）
// ----------------------------------------------------------------------------
inline SeqSample make_qa_sample(const std::string& text, std::size_t prompt_len,
                                const std::vector<int>& ch2id_256) {
    SeqSample s;
    s.tokens.reserve(text.size());
    s.loss_mask.assign(text.size(), 0.0f);
    for (std::size_t i = 0; i < text.size(); ++i) {
        int id = ch2id_256[(unsigned char)text[i]];
        if (id < 0) throw std::runtime_error("make_qa_sample: 字符不在词表");
        s.tokens.push_back(id);
        // 位置 i 预测第 i+1 个字符。当 i+1 落在答案段（i+1 >= prompt_len）时算 loss。
        if (i + 1 < text.size() && (i + 1) >= prompt_len) s.loss_mask[i] = 1.0f;
    }
    return s;
}

}  // namespace ttr
