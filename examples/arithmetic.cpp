// ============================================================================
// examples/arithmetic.cpp —— 算术推理：GPT 学两位数加法（推理任务里程碑）
// ============================================================================
// "小模型能不能学到算法（进位），而不只是背答案？"最经典的验证。
//
// 任务：固定宽度格式，答案数字【反转】（个位在前）："AB+CD=GFE"（总长 9）。
//   例：7+58=65 → "07+58=560"（答案 065 反转成 560）。问题段 6 字符，答案段 3 字符。
//   只在答案位算 loss（用 masked_cross_entropy）。
//   反转是关键技巧：让自回归生成顺序对齐进位传播方向（个位→高位），详见 make_expr。
//
// 泛化验证（关键）：把全部 100×100=10000 对 (a,b) 随机划分成 train/test，
//   test 里的算式模型训练时【从没见过】。若它学到的是加法算法而非死记，
//   在 test 上也该高准确率。这是"推理 vs 记忆"的判据。
//
// 用到的基础设施（docs/09）：seq_data 的词表/QA 样本/batched loader、
//   masked_cross_entropy、Transformer 的 step_batched、梯度裁剪。
// ============================================================================

#include "nn/transformer_layers.h"
#include "nn/module.h"
#include "nn/loss.h"
#include "nn/optimizer.h"
#include "nn/seq_data.h"
#include "core/timer.h"

#include <cstdio>
#include <string>
#include <vector>
#include <random>
#include <algorithm>

using namespace ttr;

// 固定格式常量
static const std::size_t SEQ_LEN = 9;     // "AB+CD=EFG"
static const std::size_t PROMPT_LEN = 6;  // "AB+CD="
static const std::size_t ANS_LEN = 3;     // "EFG"

// 造一条算式字符串 "AB+CD=GFE"，答案数字【反转】（个位在前）。
//   为什么反转：人算加法从个位往左进位，模型自回归也从左往右生成。若答案按常规
//   高位在前（"182"），模型得先吐百位——但它这时还不知道低位进不进位，进位方向和
//   生成方向相反，很难学。反转成个位在前（"281"）后，生成顺序 = 进位传播顺序，
//   每一位只依赖已生成的低位，Transformer 能轻松学会。这是 GPT 学算术的经典技巧。
static std::string make_expr(int a, int b) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d+%02d=%03d", a, b, a + b);
    std::string s(buf);
    // 反转答案段（最后 ANS_LEN 个字符）
    std::reverse(s.begin() + PROMPT_LEN, s.end());
    return s;
}

// 把反转的答案字符串（个位在前）转回整数，用于对拍。
static int parse_reversed_answer(const std::string& rev) {
    std::string normal(rev.rbegin(), rev.rend());   // 反转回高位在前
    return std::stoi(normal);
}

// ---- tiny-GPT 模型（带批量前向）--------------------------------------------
struct GPT : Module {
    Variable tok_emb;                       // [V, D]
    std::vector<TransformerBlock*> blocks;
    LayerNorm ln_f;
    Linear head;
    std::size_t D, V;

    GPT(int vocab, std::size_t d_model, std::size_t n_heads,
        std::size_t d_ff, std::size_t n_layers)
        : ln_f(d_model), head(d_model, (std::size_t)vocab, 801),
          D(d_model), V((std::size_t)vocab) {
        Tensor et({V, D});
        std::mt19937 rng(800);
        std::normal_distribution<float> dist(0.0f, 0.02f);
        for (std::size_t i = 0; i < et.numel(); ++i) et.data()[i] = dist(rng);
        tok_emb = Variable(std::move(et), true);
        register_param(tok_emb);
        for (std::size_t l = 0; l < n_layers; ++l)
            blocks.push_back(new TransformerBlock(d_model, n_heads, d_ff, (unsigned)(810 + l * 100)));
        for (auto* b : blocks) register_module(b);
        register_module(&ln_f);
        register_module(&head);
    }
    ~GPT() { for (auto* b : blocks) delete b; }

    // 位置编码平铺到整批：[B*T, D]，第 (b*T+t) 行 = PE[t]。
    Variable tiled_pe(std::size_t B, std::size_t T) {
        Variable pe = sinusoidal_pe(T, D);   // [T, D]
        Tensor out({B * T, D});
        const float* pp = pe.value().data();
        float* po = out.data();
        for (std::size_t b = 0; b < B; ++b)
            for (std::size_t i = 0; i < T * D; ++i) po[b * T * D + i] = pp[i];
        return Variable(std::move(out), false);
    }

    // 批量前向：ids_flat[B*T] → logits[B*T, V]
    Variable step_batched(const std::vector<int>& ids_flat, std::size_t B, std::size_t T) {
        Variable x = embedding(tok_emb, ids_flat);   // [B*T, D]
        x = add(x, tiled_pe(B, T));                  // + 位置编码
        for (auto* b : blocks) x = b->step_batched(x, B, T);
        x = ln_f(x);
        return head(x);                              // [B*T, V]
    }

    Variable forward(const Variable&) override {
        throw std::runtime_error("GPT: 用 step_batched(ids,B,T)");
    }
};

// 贪心生成答案：喂 prompt（"AB+CD="），逐位取 argmax 补出 ANS_LEN 个答案字符。
static std::string predict_answer(GPT& model, const std::vector<int>& ch2id,
                                  const std::vector<char>& id2ch,
                                  const std::string& prompt) {
    NoGradGuard ng;
    std::vector<int> ctx;
    for (char c : prompt) ctx.push_back(ch2id[(unsigned char)c]);
    std::string ans;
    for (std::size_t k = 0; k < ANS_LEN; ++k) {
        std::size_t T = ctx.size();
        Variable logits = model.step_batched(ctx, 1, T);   // [T, V]
        const float* last = logits.value().data() + (T - 1) * model.V;
        int best = 0; float bv = last[0];
        for (std::size_t v = 1; v < model.V; ++v) if (last[v] > bv) { bv = last[v]; best = (int)v; }
        ans.push_back(id2ch[best]);
        ctx.push_back(best);
    }
    return ans;
}

int main(int argc, char** argv) {
    const int epochs = (argc > 1) ? std::atoi(argv[1]) : 30;

    // 1. 词表：数字 + 运算符
    std::vector<char> id2ch; std::vector<int> ch2id;
    build_char_vocab("0123456789+=", ' ', id2ch, ch2id);
    const int V = (int)id2ch.size();

    // 2. 生成全部 10000 对，随机划分 train/test（test 训练时从没见过）
    std::vector<std::pair<int,int>> all;
    for (int a = 0; a < 100; ++a) for (int b = 0; b < 100; ++b) all.push_back({a, b});
    std::mt19937 rng(2026);
    std::shuffle(all.begin(), all.end(), rng);
    std::size_t n_test = 1500;
    std::size_t n_train = all.size() - n_test;

    SeqDataset train_ds;
    train_ds.id2ch = id2ch; train_ds.pad_id = 0;
    for (std::size_t i = 0; i < n_train; ++i) {
        std::string e = make_expr(all[i].first, all[i].second);
        train_ds.samples.push_back(make_qa_sample(e, PROMPT_LEN, ch2id));
    }
    std::vector<std::pair<int,int>> test(all.begin() + n_train, all.end());

    printf("Arithmetic reasoning: learn 2-digit addition (format AB+CD=EFG)\n");
    printf("train pairs=%zu, test pairs=%zu (test never seen during training)\n",
           n_train, test.size());

    // 3. 模型 + 优化器
    GPT model(V, /*D*/64, /*heads*/4, /*d_ff*/128, /*layers*/2);
    Adam opt(model.parameters(), 3e-3f);
    auto params = model.parameters();
    const float clip = 1.0f;

    printf("model: D=64 heads=4 layers=2 d_ff=128, Adam lr=3e-3 clip=%.1f, batch=64\n", clip);
    printf("=====================================================\n");

    SeqLoader loader(train_ds, 64, true, 7);

    // 训练集的前若干对（用于报训练准确率）
    std::vector<std::pair<int,int>> train_pairs(all.begin(), all.begin() + n_train);

    // 评估：在给定 pair 集合上算精确匹配准确率（答案 3 位全对才算对）。
    auto evaluate = [&](const std::vector<std::pair<int,int>>& pairs, std::size_t limit) {
        std::size_t correct = 0, total = std::min(limit, pairs.size());
        for (std::size_t i = 0; i < total; ++i) {
            int a = pairs[i].first, b = pairs[i].second;
            std::string e = make_expr(a, b);
            std::string prompt = e.substr(0, PROMPT_LEN);
            std::string truth = e.substr(PROMPT_LEN);
            if (predict_answer(model, ch2id, id2ch, prompt) == truth) ++correct;
        }
        return 100.0f * correct / total;
    };

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        ScopedTimer timer("epoch " + std::to_string(epoch));
        loader.reset();
        double running = 0.0; int steps = 0;
        while (loader.has_next()) {
            SeqBatch b = loader.next();
            Variable logits = model.step_batched(b.inputs, b.B, b.T);   // [B*T, V]
            Variable loss = masked_cross_entropy(logits, b.targets, b.loss_mask);
            opt.zero_grad();
            loss.backward();
            clip_grad_norm_(params, clip);
            opt.step();
            running += loss.value().data()[0];
            ++steps;
        }
        float train_acc = evaluate(train_pairs, 500);
        float test_acc = evaluate(test, 500);
        printf("epoch %2d  loss=%.4f  train_acc=%.1f%%  test_acc(unseen)=%.1f%%\n",
               epoch, running / steps, train_acc, test_acc);
    }

    printf("=====================================================\n");
    float final_test = evaluate(test, test.size());
    printf("final test accuracy on %zu UNSEEN additions: %.2f%%\n", test.size(), final_test);

    // 展示几个没见过的例子（pred 是反转的，转回来对拍）
    printf("\nsome unseen examples (answer shown reversed, units-first):\n");
    for (int i = 0; i < 8; ++i) {
        int a = test[i].first, b = test[i].second;
        std::string prompt = make_expr(a, b).substr(0, PROMPT_LEN);
        std::string pred = predict_answer(model, ch2id, id2ch, prompt);
        int pred_val = -1;
        try { pred_val = parse_reversed_answer(pred); } catch (...) {}
        printf("  %s%s  (=%d, truth %d) %s\n", prompt.c_str(), pred.c_str(),
               pred_val, a + b, (pred_val == a + b) ? "OK" : "WRONG");
    }

    if (final_test >= 90.0f)
        printf("\n*** test accuracy >= 90%% on unseen additions — learned to carry! ***\n");
    else
        printf("\n(test %.1f%%, try more epochs)\n", final_test);
    return 0;
}
