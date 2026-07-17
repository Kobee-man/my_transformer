// ============================================================================
// examples/tiny_gpt.cpp —— 小型 GPT 字符级语言模型（阶段 6 里程碑，终极产物）
// ============================================================================
// 用手写框架的全部 Transformer 组件搭一个 decoder-only GPT：
//   ids[T] → Embedding[T,D] + 位置编码 → N × TransformerBlock → LayerNorm
//          → 输出投影[T,V] → 每个位置预测下一个字符
//
// 因果自注意力保证位置 i 只看 j<=i。训练用交叉熵（每个位置对下一字符），
// Adam + 梯度裁剪。生成时自回归：喂前缀，取最后位置 logits 采样，追加，重复。
//
// 数据：优先读 data/input.txt（可放 tiny-shakespeare），没有则用内置小语料。
// ============================================================================

#include "nn/transformer_layers.h"
#include "nn/module.h"
#include "nn/loss.h"
#include "nn/optimizer.h"
#include "core/timer.h"

#include <cstdio>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <random>
#include <cmath>
#include <algorithm>

using namespace ttr;

// 内置语料（无 data/input.txt 时用）。
static const char* kBuiltinCorpus =
    "the quick brown fox jumps over the lazy dog. "
    "the lazy dog sleeps while the quick brown fox runs. "
    "a quick fox is brown and the dog is lazy. "
    "the fox jumps and the dog sleeps and the fox runs again. ";

// ---- 词表：字符 <-> 整型 id --------------------------------------------------
struct Vocab {
    std::vector<char> id2ch;
    std::unordered_map<char, int> ch2id;
    void build(const std::string& text) {
        std::vector<int> seen(256, 0);
        for (unsigned char c : text) seen[c] = 1;
        for (int c = 0; c < 256; ++c)
            if (seen[c]) { ch2id[(char)c] = (int)id2ch.size(); id2ch.push_back((char)c); }
    }
    int size() const { return (int)id2ch.size(); }
};

// ---- tiny-GPT 模型 ----------------------------------------------------------
struct TinyGPT : Module {
    Variable tok_emb;                          // token embedding 表 [V, D]
    std::vector<TransformerBlock*> blocks;
    LayerNorm ln_f;                            // 最终 LayerNorm
    Linear head;                               // 输出投影 [D, V]
    std::size_t D, V, n_layer;

    TinyGPT(int vocab, std::size_t d_model, std::size_t n_heads,
            std::size_t d_ff, std::size_t n_layers)
        : ln_f(d_model), head(d_model, (std::size_t)vocab, 701),
          D(d_model), V((std::size_t)vocab), n_layer(n_layers) {
        // token embedding：小随机初始化
        Tensor et({V, D});
        std::mt19937 rng(700);
        std::normal_distribution<float> dist(0.0f, 0.02f);
        for (std::size_t i = 0; i < et.numel(); ++i) et.data()[i] = dist(rng);
        tok_emb = Variable(std::move(et), true);
        register_param(tok_emb);

        for (std::size_t l = 0; l < n_layers; ++l)
            blocks.push_back(new TransformerBlock(d_model, n_heads, d_ff, (unsigned)(710 + l * 100)));
        for (auto* b : blocks) register_module(b);
        register_module(&ln_f);
        register_module(&head);
    }
    ~TinyGPT() { for (auto* b : blocks) delete b; }

    // 前向：ids[T] → logits[T, V]
    Variable step(const std::vector<int>& ids) {
        std::size_t T = ids.size();
        Variable x = embedding(tok_emb, ids);          // [T, D]
        x = add(x, sinusoidal_pe(T, D));               // 加位置编码
        for (auto* b : blocks) x = b->step(x);         // N × block
        x = ln_f(x);                                   // 最终 LN
        return head(x);                                // [T, V] logits
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("TinyGPT: 用 step(ids)");
    }
};

// 从 logits（[V]）按温度采样一个 id。
static int sample_from(const float* logits, int V, float temp, std::mt19937& rng) {
    float m = logits[0];
    for (int i = 1; i < V; ++i) m = std::max(m, logits[i]);
    std::vector<float> prob(V);
    float s = 0.0f;
    for (int i = 0; i < V; ++i) { prob[i] = std::exp((logits[i] - m) / temp); s += prob[i]; }
    for (int i = 0; i < V; ++i) prob[i] /= s;
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng), acc = 0.0f;
    for (int i = 0; i < V; ++i) { acc += prob[i]; if (r <= acc) return i; }
    return V - 1;
}

// 自回归生成：从种子字符开始，每次取最后位置采样，窗口截断到 max_ctx。
static std::string generate(TinyGPT& model, const Vocab& vocab, char seed,
                            int length, std::size_t max_ctx, float temp, std::mt19937& rng) {
    NoGradGuard ng;
    int V = vocab.size();
    std::vector<int> ctx = {vocab.ch2id.at(seed)};
    std::string out;
    out.push_back(seed);
    for (int i = 0; i < length; ++i) {
        // 截断上下文窗口
        std::vector<int> window(ctx.end() - std::min(ctx.size(), max_ctx), ctx.end());
        Variable logits = model.step(window);          // [T, V]
        std::size_t T = window.size();
        const float* last = logits.value().data() + (T - 1) * V;   // 最后位置
        int nxt = sample_from(last, V, temp, rng);
        ctx.push_back(nxt);
        out.push_back(vocab.id2ch[nxt]);
    }
    return out;
}

int main(int argc, char** argv) {
    // 1. 读语料
    std::string text;
    std::string path = "data/input.txt";
    if (argc > 1) path = argv[1];
    {
        std::ifstream f(path, std::ios::binary);
        if (f) {
            text.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            printf("corpus: %s (%zu chars)\n", path.c_str(), text.size());
        } else {
            text = kBuiltinCorpus;
            std::string base = text;
            for (int i = 0; i < 20; ++i) text += base;
            printf("no %s found, using built-in corpus (%zu chars)\n", path.c_str(), text.size());
        }
    }

    Vocab vocab;
    vocab.build(text);
    const int V = vocab.size();
    printf("vocab size V=%d\n", V);

    std::vector<int> data;
    data.reserve(text.size());
    for (char ch : text) data.push_back(vocab.ch2id.at(ch));

    // 2. 模型超参
    const std::size_t D = 64;        // d_model
    const std::size_t Hh = 4;        // 注意力头数
    const std::size_t dff = 256;     // FFN 隐层
    const std::size_t n_layer = 2;   // block 层数
    const std::size_t T = 32;        // 上下文长度
    const float clip = 1.0f;
    TinyGPT model(V, D, Hh, dff, n_layer);
    Adam opt(model.parameters(), 3e-3f);
    auto params = model.parameters();

    printf("\nTraining tiny-GPT (D=%zu, heads=%zu, layers=%zu, ctx=%zu, Adam lr=3e-3, clip=%.1f)\n",
           D, Hh, n_layer, T, clip);
    printf("causal self-attention, sinusoidal PE\n");
    printf("=====================================================\n");

    std::mt19937 rng(2026);
    const int epochs = (argc > 2) ? std::atoi(argv[2]) : 6;

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        ScopedTimer timer("epoch " + std::to_string(epoch));
        double running = 0.0;
        int steps = 0;
        // 逐段扫过语料：输入 data[i..i+T)，目标 data[i+1..i+T+1)
        for (std::size_t start = 0; start + T + 1 < data.size(); start += T) {
            std::vector<int> in(data.begin() + start, data.begin() + start + T);
            std::vector<int> tgt(data.begin() + start + 1, data.begin() + start + T + 1);

            Variable logits = model.step(in);                 // [T, V]
            Variable loss = cross_entropy(logits, tgt);        // 每位置预测下一字符

            opt.zero_grad();
            loss.backward();
            clip_grad_norm_(params, clip);
            opt.step();

            running += loss.value().data()[0];
            ++steps;
        }
        float avg = (float)(running / steps);
        printf("epoch %d  avg_loss/char=%.4f  (perplexity~%.2f)\n",
               epoch, avg, std::exp(avg));

        std::string sample = generate(model, vocab, vocab.id2ch[0], 120, T, 0.8f, rng);
        printf("  sample: \"%s\"\n", sample.c_str());
    }

    printf("=====================================================\n");
    printf("final sample (temperature 0.5, more conservative):\n");
    std::string final_sample = generate(model, vocab, vocab.id2ch[0], 200, T, 0.5f, rng);
    printf("\"%s\"\n", final_sample.c_str());

    return 0;
}
