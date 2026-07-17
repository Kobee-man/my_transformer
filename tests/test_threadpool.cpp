// ============================================================================
// test_threadpool.cpp —— 线程池 + parallel_for 测试
// ============================================================================
// 并发代码最容易出隐蔽 bug（漏处理元素、数据竞争、死锁），所以测试要狠：
//   1. 每个索引恰好被处理一次（不漏不重）。
//   2. 并行计算结果与串行一致。
//   3. 边界：空区间、单元素、比线程数还少的任务。
//   4. 反复多次调用不死锁。
//   5. 无数据竞争（各线程写各自不重叠的区域）。
//
// 重要用法约定（踩坑记录）：
//   框架应【共享一个全局线程池】global_pool()，而不是到处 new ThreadPool。
//   反复创建/销毁 24 线程的池子会在 MinGW 上耗尽线程句柄，抛
//   std::system_error("Not enough space")。所以测试统一复用 global_pool()，
//   只在"指定线程数构造"用例里单独建一个小池验证构造参数。
// ============================================================================

#include "doctest/doctest.h"
#include "core/threadpool.h"

#include <vector>
#include <atomic>
#include <numeric>

TEST_CASE("ThreadPool: 报告线程数") {
    ttr::ThreadPool& pool = ttr::global_pool();
    MESSAGE("全局线程池线程数 = ", pool.size());
    CHECK(pool.size() >= 1);
}

TEST_CASE("ThreadPool: parallel_for 每个索引恰好处理一次") {
    ttr::ThreadPool& pool = ttr::global_pool();
    constexpr std::size_t N = 10000;
    std::vector<int> hits(N, 0);

    // 每个线程写自己的 hits[i]，区域不重叠，无需加锁。
    pool.parallel_for(0, N, [&](std::size_t i) {
        hits[i] += 1;
    });

    for (std::size_t i = 0; i < N; ++i) {
        CHECK(hits[i] == 1);        // 恰好一次
    }
}

TEST_CASE("ThreadPool: 并行结果与串行一致（逐元素平方）") {
    ttr::ThreadPool& pool = ttr::global_pool();
    constexpr std::size_t N = 5000;
    std::vector<double> in(N), out_par(N), out_seq(N);
    for (std::size_t i = 0; i < N; ++i) in[i] = i * 0.5 - 100.0;

    // 串行参考
    for (std::size_t i = 0; i < N; ++i) out_seq[i] = in[i] * in[i];
    // 并行
    pool.parallel_for(0, N, [&](std::size_t i) { out_par[i] = in[i] * in[i]; });

    for (std::size_t i = 0; i < N; ++i) CHECK(out_par[i] == doctest::Approx(out_seq[i]));
}

TEST_CASE("ThreadPool: 边界情况") {
    ttr::ThreadPool& pool = ttr::global_pool();

    // 空区间：什么都不做，不崩溃
    pool.parallel_for(5, 5, [&](std::size_t) { CHECK(false); /* 不该被调用 */ });

    // 单元素
    std::atomic<int> count{0};
    pool.parallel_for(0, 1, [&](std::size_t) { count.fetch_add(1); });
    CHECK(count.load() == 1);

    // 任务数远少于线程数
    std::atomic<int> c2{0};
    pool.parallel_for(0, 3, [&](std::size_t) { c2.fetch_add(1); });
    CHECK(c2.load() == 3);
}

TEST_CASE("ThreadPool: 反复多次调用不死锁") {
    ttr::ThreadPool& pool = ttr::global_pool();
    for (int round = 0; round < 50; ++round) {
        std::atomic<long long> sum{0};
        pool.parallel_for(0, 1000, [&](std::size_t i) {
            sum.fetch_add(static_cast<long long>(i));
        });
        // 0+1+...+999 = 499500
        CHECK(sum.load() == 499500);
    }
}

TEST_CASE("ThreadPool: 并行求和（原子累加）与公式一致") {
    ttr::ThreadPool& pool = ttr::global_pool();
    constexpr std::size_t N = 100000;
    std::atomic<long long> sum{0};
    pool.parallel_for(0, N, [&](std::size_t i) {
        sum.fetch_add(static_cast<long long>(i));
    });
    long long expected = static_cast<long long>(N) * (N - 1) / 2;   // n(n-1)/2
    CHECK(sum.load() == expected);
}

TEST_CASE("ThreadPool: grain 参数（大粒度分块）") {
    ttr::ThreadPool& pool = ttr::global_pool();
    constexpr std::size_t N = 1000;
    std::vector<int> hits(N, 0);
    pool.parallel_for(0, N, [&](std::size_t i) { hits[i] += 1; }, /*grain=*/64);
    for (std::size_t i = 0; i < N; ++i) CHECK(hits[i] == 1);
}

TEST_CASE("ThreadPool: 指定线程数构造") {
    // 这是唯一单独建池的用例，用来验证构造参数。用完即析构，只此一个额外池。
    ttr::ThreadPool pool(4);
    CHECK(pool.size() == 4);
    std::vector<int> hits(200, 0);
    pool.parallel_for(0, 200, [&](std::size_t i) { hits[i] += 1; });
    for (int h : hits) CHECK(h == 1);
}
