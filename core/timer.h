// ============================================================================
// core/timer.h —— 计时与 benchmark 工具
// ============================================================================
// 阶段 0 步骤 4。服务"数据说话"这条铁律（见 docs/00-project-overview.md）：
//   每个优化点都要有 before/after 的实测数字，这个文件提供测量工具。
//
// 提供三样东西：
//   1. now_ns()      —— 高精度当前时间（纳秒）。
//   2. ScopedTimer   —— RAII 计时器，作用域结束自动打印耗时。
//   3. benchmark()   —— 跑一个函数 N 次，返回最小/中位/平均耗时（毫秒）。
//
// 为什么 benchmark 取最小值而不是平均值：
//   最小值最接近"没有被系统调度/缓存抖动干扰"的真实计算耗时，噪声最小。
//   平均值会被偶发的系统卡顿拉高。工业界 benchmark 常同时看最小值和中位数。
//
// 注意：benchmark 必须在 Release (-O3) 下测，Debug 数字无意义（见 03 文档）。
// ============================================================================

#pragma once

#include <chrono>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <string>
#include <functional>

namespace ttr {

// 高精度当前时间，单位纳秒。用 steady_clock（单调，不受系统时间调整影响）。
inline long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// ----------------------------------------------------------------------------
// ScopedTimer: RAII 计时器
//   在作用域开头构造，作用域结束析构时自动打印 "[计时] <名字>: X.XXX ms"。
//   用法：
//     { ttr::ScopedTimer t("矩阵乘"); do_matmul(); }   // 出作用域即打印
// ----------------------------------------------------------------------------
class ScopedTimer {
public:
    explicit ScopedTimer(std::string name)
        : name_(std::move(name)), start_(now_ns()) {}

    ~ScopedTimer() {
        long long elapsed = now_ns() - start_;
        std::printf("[timer] %-24s : %10.3f ms\n",
                    name_.c_str(), elapsed / 1.0e6);
    }

    // 禁止拷贝（计时器不该被复制）
    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    std::string name_;
    long long start_;
};

// ----------------------------------------------------------------------------
// benchmark 结果
// ----------------------------------------------------------------------------
struct BenchResult {
    double min_ms;      // 最小耗时（最干净的测量）
    double median_ms;   // 中位数
    double mean_ms;     // 平均
    int    iters;       // 实际运行次数

    // 打印成一行
    void print(const std::string& label) const {
        std::printf("[bench] %-28s  min=%9.4f ms  median=%9.4f ms  mean=%9.4f ms  (x%d)\n",
                    label.c_str(), min_ms, median_ms, mean_ms, iters);
    }
};

// ----------------------------------------------------------------------------
// benchmark: 跑 fn 共 iters 次（先跑 warmup 次预热，不计入统计）。
//   warmup 的意义：让 CPU 频率升上来、cache 预热，避免第一次的冷启动污染数据。
// ----------------------------------------------------------------------------
inline BenchResult benchmark(const std::function<void()>& fn,
                             int iters = 20, int warmup = 3) {
    // 预热
    for (int i = 0; i < warmup; ++i) fn();

    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        long long t0 = now_ns();
        fn();
        long long t1 = now_ns();
        times.push_back((t1 - t0) / 1.0e6);   // 转毫秒
    }

    std::sort(times.begin(), times.end());
    BenchResult r;
    r.iters = iters;
    r.min_ms = times.front();
    r.median_ms = times[times.size() / 2];
    double sum = 0.0;
    for (double t : times) sum += t;
    r.mean_ms = sum / times.size();
    return r;
}

}  // namespace ttr
