// ============================================================================
// core/threadpool.h —— 固定线程数的线程池 + parallel_for
// ============================================================================
// 阶段 0 步骤 5，阶段 0 收尾。服务多线程并行（见 docs/02-architecture-support.md
// 第 5 节）：把 batch / 输出通道 / 矩阵行等可并行的维度切块分给多核。
//
// 设计：
//   - 池子创建时启动 N 个工作线程（N 默认 = 硬件并发数）。
//   - 工作线程循环：从任务队列取任务执行，队列空则在条件变量上睡眠。
//   - parallel_for(begin, end, fn)：把 [begin,end) 切成若干块，扔进队列，
//     主线程阻塞等全部块完成后返回（一个同步屏障）。
//
// 关于线程数（见文档）：计算密集任务里超线程收益有限，理想是设成【物理核数】。
//   但标准库只能拿到逻辑核数 (hardware_concurrency)。这里默认用逻辑核数，
//   允许构造时手动指定（本机 16 物理核 / 24 逻辑核，可传 16 试）。
//
// 并发要点：
//   - 任务队列用 mutex + condition_variable 保护。
//   - parallel_for 用一个原子计数 + 条件变量实现"等所有块完成"。
//   - 析构时置停止标志、唤醒所有线程、join，优雅关闭。
// ============================================================================

#pragma once

#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>
#include <cstddef>

namespace ttr {

class ThreadPool {
public:
    // num_threads = 0 表示自动取硬件并发数。
    explicit ThreadPool(unsigned num_threads = 0) {
        if (num_threads == 0) {
            num_threads = std::thread::hardware_concurrency();
            if (num_threads == 0) num_threads = 4;   // 取不到时的保底值
        }
        num_threads_ = num_threads;
        for (unsigned i = 0; i < num_threads_; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ~ThreadPool() {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    unsigned size() const { return num_threads_; }

    // ------------------------------------------------------------------------
    // parallel_for: 并行执行 fn(i)，i 遍历 [begin, end)。
    //   把区间切成大约 (线程数 * 4) 块（略多于线程数，利于负载均衡），
    //   每块内部串行跑 fn，块之间并行。主线程阻塞直到全部完成。
    //
    //   fn 的签名: void fn(std::size_t i)
    //   grain: 每块最少元素数，防止切得过碎导致调度开销盖过收益。
    // ------------------------------------------------------------------------
    void parallel_for(std::size_t begin, std::size_t end,
                      const std::function<void(std::size_t)>& fn,
                      std::size_t grain = 1) {
        if (begin >= end) return;
        const std::size_t total = end - begin;

        // 小任务或单线程池：直接主线程串行跑，避免调度开销。
        if (num_threads_ <= 1 || total <= grain) {
            for (std::size_t i = begin; i < end; ++i) fn(i);
            return;
        }

        // 目标块数：线程数的 4 倍，兼顾负载均衡；但每块不小于 grain。
        std::size_t num_blocks = num_threads_ * 4;
        std::size_t block = (total + num_blocks - 1) / num_blocks;   // 向上取整
        if (block < grain) block = grain;

        // 先算出所有块的 [s,e) 边界。
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        for (std::size_t s = begin; s < end; s += block) {
            std::size_t e = s + block;
            if (e > end) e = end;
            ranges.emplace_back(s, e);
        }

        // 完成同步：只用一个原子计数，不用局部 condition_variable。
        //   为什么不用 cv（踩坑记录）：在栈上每次调用都新建 cv/mutex，
        //   会遇到两个问题：
        //     (1) 经典的生命周期竞态——主线程 wait 因虚假唤醒提前返回、
        //         销毁栈上的 cv/mutex，而 worker 还在 notify，导致操作已销毁
        //         对象（UB，在 MinGW 上表现为 "Not enough space"）。
        //     (2) MinGW winpthreads 反复创建/销毁 cv 会累积耗尽句柄。
        //   改用原子计数 + 自旋等待：worker 在 fetch_sub 之后【不再触碰】
        //   remaining，所以主线程一旦观察到归零，就能安全返回并销毁它。
        std::atomic<std::size_t> remaining{ranges.size()};

        // 主线程也参与干活：把除最后一块外的块投进队列，最后一块自己执行。
        // 这样少投一个任务、主线程不白等，减少自旋时间。
        for (std::size_t b = 0; b + 1 < ranges.size(); ++b) {
            std::size_t s = ranges[b].first, e = ranges[b].second;
            enqueue([s, e, &fn, &remaining] {
                for (std::size_t i = s; i < e; ++i) fn(i);
                remaining.fetch_sub(1, std::memory_order_release);
            });
        }
        // 主线程执行最后一块。
        {
            std::size_t s = ranges.back().first, e = ranges.back().second;
            for (std::size_t i = s; i < e; ++i) fn(i);
            remaining.fetch_sub(1, std::memory_order_release);
        }

        // 自旋等待其余块完成。块通常很短，自旋 + yield 足够，且无 cv 生命周期问题。
        while (remaining.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
    }

    // 投递一个任意任务到队列（一般用 parallel_for，这个是底层接口）。
    void enqueue(std::function<void()> task) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            tasks_.push(std::move(task));
        }
        cv_.notify_one();
    }

private:
    void worker_loop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;   // 停止且无剩余任务 → 退出
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            task();   // 在锁外执行，避免长时间持锁
        }
    }

    unsigned num_threads_ = 0;
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stop_ = false;
};

// ----------------------------------------------------------------------------
// 全局默认线程池：整个框架共享一个，避免反复创建销毁线程。
//   用函数内 static 保证首次调用时才构造（Meyers singleton，线程安全）。
// ----------------------------------------------------------------------------
inline ThreadPool& global_pool() {
    static ThreadPool pool;   // 默认取硬件并发数
    return pool;
}

}  // namespace ttr
