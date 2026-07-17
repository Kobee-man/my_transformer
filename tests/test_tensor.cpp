// ============================================================================
// test_tensor.cpp —— Tensor 核心测试（阶段 1 步骤 1）
// ============================================================================
// 验证 core/tensor.h 的核心：
//   1. 构造、shape/stride/numel/ndim 正确。
//   2. 行主序 stride 计算正确。
//   3. 内存对齐（复用分配器）。
//   4. 多维读写 at() 正确（走 stride）。
//   5. 工厂：zeros/full/from_data/arange。
//   6. is_contiguous 判断。
//   7. for_each_index 遍历顺序（行主序）。
// ============================================================================

#include "doctest/doctest.h"
#include "core/tensor.h"
#include "core/allocator.h"

using ttr::Tensor;
using ttr::Shape;

TEST_CASE("Tensor: 构造与基本属性") {
    Tensor t({2, 3, 4});
    CHECK(t.ndim() == 3);
    CHECK(t.numel() == 24);
    CHECK(t.dim(0) == 2);
    CHECK(t.dim(1) == 3);
    CHECK(t.dim(2) == 4);
    CHECK(t.shape_str() == "[2,3,4]");
}

TEST_CASE("Tensor: 行主序 stride 正确") {
    Tensor t({2, 3, 4});
    // 行主序 stride: [3*4, 4, 1] = [12, 4, 1]
    CHECK(t.strides()[0] == 12);
    CHECK(t.strides()[1] == 4);
    CHECK(t.strides()[2] == 1);
}

TEST_CASE("Tensor: 数据内存 64 字节对齐") {
    Tensor t({100, 100});
    CHECK(ttr::is_aligned(t.data(), 64));
}

TEST_CASE("Tensor: 多维读写 at()") {
    Tensor t({2, 3});
    // 写入 t[i][j] = i*10 + j
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            t.at({i, j}) = static_cast<float>(i * 10 + j);
    // 读回验证
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(t.at({i, j}) == doctest::Approx(i * 10 + j));
}

TEST_CASE("Tensor: at() 越界抛异常") {
    Tensor t({2, 3});
    CHECK_THROWS(t.at({2, 0}));       // 第 0 维只有 0,1
    CHECK_THROWS(t.at({0, 3}));       // 第 1 维只有 0,1,2
    CHECK_THROWS(t.at({0}));          // 维数不符
}

TEST_CASE("Tensor: 工厂 zeros / full") {
    Tensor z = Tensor::zeros({3, 3});
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(z.at({i, j}) == doctest::Approx(0.0f));

    Tensor f = Tensor::full({2, 2}, 7.5f);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            CHECK(f.at({i, j}) == doctest::Approx(7.5f));
}

TEST_CASE("Tensor: 工厂 from_data") {
    Tensor t = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    // 行主序：t[0]={1,2,3}, t[1]={4,5,6}
    CHECK(t.at({0, 0}) == doctest::Approx(1));
    CHECK(t.at({0, 2}) == doctest::Approx(3));
    CHECK(t.at({1, 0}) == doctest::Approx(4));
    CHECK(t.at({1, 2}) == doctest::Approx(6));
    // 数据量不符应抛异常
    CHECK_THROWS(Tensor::from_data({2, 2}, {1, 2, 3}));
}

TEST_CASE("Tensor: 工厂 arange") {
    Tensor t = Tensor::arange({2, 3});
    float* p = t.data();
    for (std::size_t i = 0; i < 6; ++i) CHECK(p[i] == doctest::Approx(i));
}

TEST_CASE("Tensor: 新建张量是连续的") {
    Tensor t({4, 5, 6});
    CHECK(t.is_contiguous() == true);
}

TEST_CASE("Tensor: for_each_index 行主序遍历顺序") {
    Tensor t({2, 3});
    std::vector<std::pair<std::size_t, std::size_t>> visited;
    t.for_each_index([&](const Shape& idx) {
        visited.emplace_back(idx[0], idx[1]);
    });
    // 期望顺序（行主序，最后一维最快）：(0,0)(0,1)(0,2)(1,0)(1,1)(1,2)
    REQUIRE(visited.size() == 6);
    CHECK(visited[0] == std::make_pair<std::size_t, std::size_t>(0, 0));
    CHECK(visited[1] == std::make_pair<std::size_t, std::size_t>(0, 1));
    CHECK(visited[2] == std::make_pair<std::size_t, std::size_t>(0, 2));
    CHECK(visited[3] == std::make_pair<std::size_t, std::size_t>(1, 0));
    CHECK(visited[5] == std::make_pair<std::size_t, std::size_t>(1, 2));
}

TEST_CASE("Tensor: 共享内存语义（拷贝张量共享 data）") {
    Tensor a = Tensor::arange({2, 2});
    Tensor b = a;                     // 浅拷贝：共享 shared_ptr
    b.data()[0] = 99.0f;              // 改 b
    CHECK(a.data()[0] == doctest::Approx(99.0f));   // a 也变了（共享）
}
