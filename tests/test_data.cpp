// ============================================================================
// test_data.cpp —— DataLoader + 序列化测试（阶段 3 步骤 4）
// ============================================================================
// 验证：
//   1. DataLoader 分批：batch 数、每批大小、最后一批余数。
//   2. 所有样本恰好被遍历一次（不漏不重）。
//   3. shuffle 打乱顺序但样本集合不变。
//   4. save_params/load_params 往返一致。
// MNIST IDX 解析在步骤 5 用真实数据文件验证。
// ============================================================================

#include "doctest/doctest.h"
#include "nn/data.h"
#include "nn/module.h"

#include <set>

using ttr::Tensor;
using ttr::Variable;
using ttr::Dataset;
using ttr::DataLoader;
using ttr::Batch;

static Dataset make_dataset(std::size_t N, std::size_t D) {
    Dataset ds;
    ds.X = Tensor::arange({N, D});   // 每个样本第 0 维值 = 行号*D，便于追踪
    ds.labels.resize(N);
    for (std::size_t i = 0; i < N; ++i) ds.labels[i] = static_cast<int>(i % 10);
    return ds;
}

TEST_CASE("Data: DataLoader 分批数量") {
    Dataset ds = make_dataset(100, 4);
    DataLoader dl(ds, /*batch_size=*/32, /*shuffle=*/false);
    CHECK(dl.num_batches() == 4);   // 100/32 → 4 批（32+32+32+4）
}

TEST_CASE("Data: 所有样本恰好遍历一次") {
    Dataset ds = make_dataset(100, 3);
    DataLoader dl(ds, 32, /*shuffle=*/false);
    dl.reset();
    std::size_t total = 0;
    std::set<int> seen_labels_count;
    int batch_count = 0;
    while (dl.has_next()) {
        Batch b = dl.next();
        total += b.labels.size();
        ++batch_count;
    }
    CHECK(total == 100);          // 所有样本
    CHECK(batch_count == 4);
}

TEST_CASE("Data: 最后一批余数正确") {
    Dataset ds = make_dataset(100, 2);
    DataLoader dl(ds, 32, false);
    dl.reset();
    std::vector<std::size_t> sizes;
    while (dl.has_next()) sizes.push_back(dl.next().labels.size());
    REQUIRE(sizes.size() == 4);
    CHECK(sizes[0] == 32);
    CHECK(sizes[3] == 4);         // 100 - 32*3 = 4
}

TEST_CASE("Data: batch 内容与原数据一致（不 shuffle）") {
    Dataset ds = make_dataset(10, 3);
    DataLoader dl(ds, 4, /*shuffle=*/false);
    dl.reset();
    Batch b = dl.next();          // 前 4 个样本
    // 样本 0: [0,1,2], 样本 1: [3,4,5] ...（arange）
    CHECK(b.X.at({0, 0}) == doctest::Approx(0));
    CHECK(b.X.at({1, 0}) == doctest::Approx(3));
    CHECK(b.labels[0] == 0);
    CHECK(b.labels[1] == 1);
}

TEST_CASE("Data: shuffle 后样本集合不变") {
    Dataset ds = make_dataset(50, 2);
    DataLoader dl(ds, 10, /*shuffle=*/true, /*seed=*/123);
    dl.reset();
    std::set<int> collected;   // 用每个样本的第 0 维值（唯一）追踪
    while (dl.has_next()) {
        Batch b = dl.next();
        for (std::size_t i = 0; i < b.labels.size(); ++i)
            collected.insert(static_cast<int>(b.X.at({i, 0})));
    }
    // 应收集到全部 50 个不同的首值（0,2,4,...,98）
    CHECK(collected.size() == 50);
}

TEST_CASE("Data: save_params / load_params 往返一致") {
    // 建两个参数，存盘，改动，再读回，应恢复原值。
    Variable a(Tensor::from_data({2, 2}, {1, 2, 3, 4}), true);
    Variable b(Tensor::from_data({3}, {5, 6, 7}), true);
    std::vector<Variable> params = {a, b};

    std::string path = "test_ckpt.bin";
    ttr::save_params(path, params);

    // 改动参数
    a.value().data()[0] = 999.0f;
    b.value().data()[1] = 888.0f;

    // 读回
    ttr::load_params(path, params);
    CHECK(a.value().data()[0] == doctest::Approx(1.0f));   // 恢复
    CHECK(b.value().data()[1] == doctest::Approx(6.0f));

    std::remove(path.c_str());   // 清理临时文件
}
