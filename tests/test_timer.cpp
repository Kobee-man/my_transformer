// ============================================================================
// test_timer.cpp —— 计时与 benchmark 工具测试
// ============================================================================
// 验证 core/timer.h。计时器测的是"时间"，本身有噪声，所以只做宽松的合理性
// 检查（sanity），不追求精确数值：
//   1. now_ns 单调递增。
//   2. ScopedTimer 能构造析构不崩溃。
//   3. benchmark 返回合理结构：min <= median <= 或接近，iters 正确，耗时 > 0。
// ============================================================================

#include "doctest/doctest.h"
#include "core/timer.h"

#include <thread>
#include <chrono>

TEST_CASE("Timer: now_ns 单调递增") {
    long long t0 = ttr::now_ns();
    // 做点事消耗时间
    volatile double x = 0.0;
    for (int i = 0; i < 100000; ++i) x += i * 0.5;
    long long t1 = ttr::now_ns();
    CHECK(t1 >= t0);          // steady_clock 保证单调
}

TEST_CASE("Timer: ScopedTimer 不崩溃") {
    {
        ttr::ScopedTimer t("测试作用域");
        volatile int s = 0;
        for (int i = 0; i < 1000; ++i) s += i;
    }  // 这里析构，打印耗时
    CHECK(true);
}

TEST_CASE("Timer: benchmark 返回合理结果") {
    int call_count = 0;
    auto work = [&]() {
        ++call_count;
        volatile double x = 0.0;
        for (int i = 0; i < 10000; ++i) x += i * 0.25;
    };

    ttr::BenchResult r = ttr::benchmark(work, /*iters=*/10, /*warmup=*/2);

    CHECK(r.iters == 10);
    CHECK(call_count == 12);              // 10 次计时 + 2 次预热
    CHECK(r.min_ms >= 0.0);
    CHECK(r.median_ms >= r.min_ms);       // 中位数 >= 最小值
    CHECK(r.mean_ms >= r.min_ms);         // 平均 >= 最小值
}
