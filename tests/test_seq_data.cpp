// ============================================================================
// test_seq_data.cpp —— 序列数据工具测试（batch 基础设施）
// ============================================================================
// 验证 padding、target 左移、loss mask、pad mask、QA 样本构造。
// ============================================================================

#include "doctest/doctest.h"
#include "nn/seq_data.h"

#include <string>

using namespace ttr;

TEST_CASE("SeqData: build_char_vocab pad 占 id 0") {
    std::vector<char> id2ch;
    std::vector<int> ch2id;
    build_char_vocab("abc", ' ', id2ch, ch2id);
    CHECK(id2ch[0] == ' ');               // pad
    CHECK(ch2id[(int)' '] == 0);
    CHECK(id2ch.size() == 4);             // pad + a,b,c
    CHECK(ch2id[(int)'a'] == 1);
}

TEST_CASE("SeqData: make_qa_sample 问题段 loss_mask=0，答案段=1") {
    std::vector<char> id2ch; std::vector<int> ch2id;
    build_char_vocab("0123456789+=", ' ', id2ch, ch2id);
    // "12+35=47"，prompt_len=6（"12+35=" 是问题）
    SeqSample s = make_qa_sample("12+35=47", 6, ch2id);
    CHECK(s.len() == 8);
    // 位置 i 预测第 i+1 字符；i+1>=6 才算 loss。
    // i=5 预测第6字符'4'(答案)→1; i=6 预测'7'→1; 其余 0；末位 i=7 无下一字符→0
    CHECK(s.loss_mask[0] == doctest::Approx(0.0f));
    CHECK(s.loss_mask[4] == doctest::Approx(0.0f));   // i=4 预测'=' (第5字符,仍问题)
    CHECK(s.loss_mask[5] == doctest::Approx(1.0f));   // i=5 预测'4' (答案)
    CHECK(s.loss_mask[6] == doctest::Approx(1.0f));   // i=6 预测'7' (答案)
    CHECK(s.loss_mask[7] == doctest::Approx(0.0f));   // 末位
}

TEST_CASE("SeqData: SeqLoader padding + target 左移 + mask") {
    std::vector<char> id2ch; std::vector<int> ch2id;
    build_char_vocab("ab", ' ', id2ch, ch2id);

    SeqDataset ds;
    ds.id2ch = id2ch;
    ds.pad_id = 0;
    // 两个不等长样本：len 3 和 len 2 → padding 到 T=3
    SeqSample s1; s1.tokens = {1, 2, 1}; s1.loss_mask = {1, 1, 0};  // "aba"
    SeqSample s2; s2.tokens = {2, 1};    s2.loss_mask = {1, 0};     // "ba"
    ds.samples = {s1, s2};

    SeqLoader loader(ds, 2, false);   // 不 shuffle，顺序确定
    loader.reset();
    REQUIRE(loader.has_next());
    SeqBatch b = loader.next();

    CHECK(b.B == 2);
    CHECK(b.T == 3);   // 批内最大长度

    // 样本0 "aba"(1,2,1)：input=[1,2,1]，target 左移=[2,1,pad]，loss_mask 末位0
    CHECK(b.inputs[0] == 1); CHECK(b.inputs[1] == 2); CHECK(b.inputs[2] == 1);
    CHECK(b.targets[0] == 2); CHECK(b.targets[1] == 1);
    CHECK(b.loss_mask[0] == doctest::Approx(1.0f));
    CHECK(b.loss_mask[1] == doctest::Approx(1.0f));
    CHECK(b.loss_mask[2] == doctest::Approx(0.0f));   // 末位无下一 token
    CHECK(b.pad_mask[0] == doctest::Approx(1.0f));
    CHECK(b.pad_mask[2] == doctest::Approx(1.0f));    // 样本0 长度3，全真实

    // 样本1 "ba"(2,1) padding 到 3：input=[2,1,pad(0)]
    CHECK(b.inputs[3] == 2); CHECK(b.inputs[4] == 1); CHECK(b.inputs[5] == 0);
    CHECK(b.targets[3] == 1);                          // 位置0预测'a'
    CHECK(b.loss_mask[3] == doctest::Approx(1.0f));
    CHECK(b.loss_mask[4] == doctest::Approx(0.0f));   // 样本自带 mask 末位0
    CHECK(b.loss_mask[5] == doctest::Approx(0.0f));   // pad 位
    CHECK(b.pad_mask[3] == doctest::Approx(1.0f));
    CHECK(b.pad_mask[4] == doctest::Approx(1.0f));
    CHECK(b.pad_mask[5] == doctest::Approx(0.0f));    // pad 位
}

TEST_CASE("SeqData: input_row 取第 b 条序列") {
    SeqDataset ds; ds.pad_id = 0;
    SeqSample s1; s1.tokens = {1, 2, 3}; s1.loss_mask = {1, 1, 0};
    SeqSample s2; s2.tokens = {4, 5, 6}; s2.loss_mask = {1, 1, 0};
    ds.samples = {s1, s2};
    ds.id2ch = {' ', 'a','b','c','d','e','f'};

    SeqLoader loader(ds, 2, false);
    loader.reset();
    SeqBatch b = loader.next();
    auto row0 = b.input_row(0);
    auto row1 = b.input_row(1);
    CHECK(row0.size() == 3);
    CHECK(row0[0] == 1); CHECK(row0[2] == 3);
    CHECK(row1[0] == 4); CHECK(row1[2] == 6);
}

TEST_CASE("SeqData: num_batches 向上取整") {
    SeqDataset ds; ds.pad_id = 0;
    ds.samples.resize(5);   // 5 个样本
    for (auto& s : ds.samples) { s.tokens = {1}; s.loss_mask = {0}; }
    SeqLoader loader(ds, 2, false);
    CHECK(loader.num_batches() == 3);   // ceil(5/2)=3
}
