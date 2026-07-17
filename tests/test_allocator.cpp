// ============================================================================
// test_allocator.cpp —— 对齐分配器测试
// ============================================================================
// 验证 core/allocator.h：
//   1. 分配的内存确实按 64 字节对齐（这是 SIMD 正确性的前提）。
//   2. 分配的内存可读可写（不是野指针）。
//   3. 边界情况：0 字节、nullptr 释放。
//   4. 自定义对齐值也生效。
// ============================================================================

#include "doctest/doctest.h"
#include "core/allocator.h"

#include <cstdint>
#include <vector>

TEST_CASE("分配器：默认 64 字节对齐") {
    // 连续分配多次，每次都必须对齐——防止"碰巧对齐"的假象。
    std::vector<void*> ptrs;
    for (int i = 0; i < 100; ++i) {
        void* p = ttr::aligned_alloc(37 + i);   // 故意用非对齐的奇怪大小
        CHECK(p != nullptr);
        CHECK(ttr::is_aligned(p, 64));           // 核心断言：64 字节对齐
        ptrs.push_back(p);
    }
    for (void* p : ptrs) {
        ttr::aligned_free(p);
    }
}

TEST_CASE("分配器：内存可读可写") {
    constexpr std::size_t n = 256;
    float* data = static_cast<float*>(ttr::aligned_alloc(n * sizeof(float)));
    REQUIRE(data != nullptr);

    // 写入
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = static_cast<float>(i) * 1.5f;
    }
    // 读回验证
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(data[i] == doctest::Approx(static_cast<float>(i) * 1.5f));
    }
    ttr::aligned_free(data);
}

TEST_CASE("分配器：边界情况") {
    // 0 字节 → 返回 nullptr，不算错误
    CHECK(ttr::aligned_alloc(0) == nullptr);

    // 释放 nullptr 是安全的空操作
    ttr::aligned_free(nullptr);   // 不应崩溃
    CHECK(true);
}

TEST_CASE("分配器：自定义对齐值") {
    // 试几个 2 的幂对齐值
    for (std::size_t align : {16u, 32u, 128u, 256u}) {
        void* p = ttr::aligned_alloc(1000, align);
        CHECK(p != nullptr);
        CHECK(ttr::is_aligned(p, align));
        ttr::aligned_free(p);
    }
}

TEST_CASE("分配器：is_aligned 工具正确性") {
    // 构造已知对齐/非对齐的地址来验证 is_aligned 本身
    alignas(64) char buf[128];
    CHECK(ttr::is_aligned(buf, 64) == true);
    CHECK(ttr::is_aligned(buf + 1, 64) == false);   // 偏移 1 字节必不对齐
    CHECK(ttr::is_aligned(buf, 1) == true);         // 任何地址都按 1 对齐
}
