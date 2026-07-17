// ============================================================================
// examples/char_rnn.cpp —— 字符级语言模型（阶段 5 里程碑）
// ============================================================================
// 用手写框架的 LSTMCell 搭一个 char-RNN：读一段语料，学"给定前文，下一个字符
// 是什么"，训练后自回归生成文本。
//
// 结构：
//   输入 one-hot[N, V] → LSTMCell(V→H) → Linear(H→V) → logits[N, V]
//   沿序列展开 T 步，每步预测下一字符，CrossEntropy 累加，BPTT + 梯度裁剪。
//
// 数据：优先读 data/input.txt（可放 tiny-shakespeare）；没有则用内置小语料，
//   保证开箱即跑。内置语料是重复的结构化文本，char-RNN 能学出其模式。
// ============================================================================

#include "nn/rnn_layers.h"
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

// 内置语料（无 data/input.txt 时用）：结构化重复文本，便于观察 RNN 学到模式。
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

// one-hot 编码一个 batch 的字符 id → Tensor[N, V]
static Variable one_hot(const std::vector<int>& ids, int V) {
    std::size_t N = ids.size();
    Tensor t = Tensor::zeros({N, (std::size_t)V});
    float* p = t.data();
    for (std::size_t i = 0; i < N; ++i) p[i * V + ids[i]] = 1.0f;
    return Variable(t, false);
}

// ---- char-RNN 模型：LSTMCell + 输出投影 -------------------------------------
struct CharRNN : Module {
    LSTMCell lstm;
    Linear proj;
    std::size_t H;

    CharRNN(int V, std::size_t hidden)
        : lstm((std::size_t)V, hidden, 101), proj(hidden, (std::size_t)V, 102), H(hidden) {
        register_module(&lstm);
        register_module(&proj);
    }

    // 单步：x_onehot[N,V], (h,c) → (logits[N,V], h', c')
    struct StepOut { Variable logits, h, c; };
    StepOut step(const Variable& x, const Variable& h, const Variable& c) {
        auto hc = lstm.step(x, h, c);
        Variable logits = proj(hc.first);
        return {logits, hc.first, hc.second};
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("CharRNN: 用 step(x,h,c)");
    }
};

// 从 logits（单样本 [1,V]）按温度采样一个字符 id。
static int sample_from(const Tensor& logits, float temp, std::mt19937& rng) {
    int V = (int)logits.shape()[1];
    const float* p = logits.data();
    // softmax(logits/temp)
    float m = p[0];
    for (int i = 1; i < V; ++i) m = std::max(m, p[i]);
    std::vector<float> prob(V);
    float s = 0.0f;
    for (int i = 0; i < V; ++i) { prob[i] = std::exp((p[i] - m) / temp); s += prob[i]; }
    for (int i = 0; i < V; ++i) prob[i] /= s;
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng), acc = 0.0f;
    for (int i = 0; i < V; ++i) { acc += prob[i]; if (r <= acc) return i; }
    return V - 1;
}

// 生成一段文本：从种子字符开始自回归。
static std::string generate(CharRNN& model, const Vocab& vocab, char seed,
                            int length, float temp, std::mt19937& rng) {
    NoGradGuard ng;
    int V = vocab.size();
    Variable h(Tensor::zeros({1, model.H}), false);
    Variable c(Tensor::zeros({1, model.H}), false);
    std::string out;
    int cur = vocab.ch2id.at(seed);
    out.push_back(seed);
    for (int i = 0; i < length; ++i) {
        Variable x = one_hot({cur}, V);
        auto so = model.step(x, h, c);
        h = so.h; c = so.c;
        cur = sample_from(so.logits.value(), temp, rng);
        out.push_back(vocab.id2ch[cur]);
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
            // 内置语料重复几遍，给足训练信号
            std::string base = text;
            for (int i = 0; i < 40; ++i) text += base;
            printf("no %s found, using built-in corpus (%zu chars)\n", path.c_str(), text.size());
        }
    }

    Vocab vocab;
    vocab.build(text);
    const int V = vocab.size();
    printf("vocab size V=%d\n", V);

    // 2. 编码整段语料为 id 序列
    std::vector<int> data;
    data.reserve(text.size());
    for (char ch : text) data.push_back(vocab.ch2id.at(ch));

    // 3. 模型 + 优化器
    const std::size_t H = 128;
    const std::size_t T = 25;        // 截断 BPTT 长度
    const float clip = 5.0f;
    CharRNN model(V, H);
    Adam opt(model.parameters(), 3e-3f);
    auto params = model.parameters();

    printf("\nTraining char-RNN (LSTM H=%zu, truncated-BPTT T=%zu, Adam lr=3e-3, clip=%.1f)\n",
           H, T, clip);
    printf("=====================================================\n");

    std::mt19937 rng(2026);
    const int epochs = (argc > 2) ? std::atoi(argv[2]) : 8;

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        ScopedTimer timer("epoch " + std::to_string(epoch));
        // 隐藏态跨 chunk 传递（detach：不需要梯度的新叶子，切断跨 chunk 的图）。
        Variable h(Tensor::zeros({1, H}), false);
        Variable c(Tensor::zeros({1, H}), false);
        double running = 0.0;
        int chunks = 0;
        // 逐 chunk 扫过语料：输入 data[i..i+T)，目标 data[i+1..i+T+1)
        for (std::size_t start = 0; start + T + 1 < data.size(); start += T) {
            // detach 隐藏态：用当前值建新的常量叶子（BPTT 只在 chunk 内展开）
            h = Variable(contiguous(h.value()), false);
            c = Variable(contiguous(c.value()), false);

            Variable loss(Tensor::zeros({1}), false);
            for (std::size_t t = 0; t < T; ++t) {
                Variable x = one_hot({data[start + t]}, V);
                auto so = model.step(x, h, c);
                h = so.h; c = so.c;
                Variable step_loss = cross_entropy(so.logits, {data[start + t + 1]});
                loss = add(loss, step_loss);
            }

            opt.zero_grad();
            loss.backward();
            clip_grad_norm_(params, clip);
            opt.step();

            running += loss.value().data()[0] / T;   // 每字符平均损失
            ++chunks;
        }
        float avg = (float)(running / chunks);
        printf("epoch %d  avg_loss/char=%.4f  (perplexity~%.2f)\n",
               epoch, avg, std::exp(avg));

        // 每 epoch 生成一段看效果
        std::string sample = generate(model, vocab, vocab.id2ch[0], 120, 0.8f, rng);
        printf("  sample: \"%s\"\n", sample.c_str());
    }

    printf("=====================================================\n");
    printf("final sample (temperature 0.5, more conservative):\n");
    std::string final_sample = generate(model, vocab, vocab.id2ch[0], 200, 0.5f, rng);
    printf("\"%s\"\n", final_sample.c_str());

    return 0;
}
