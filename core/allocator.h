// ============================================================================
// core/allocator.h —— 对齐内存分配器
// ============================================================================
// 阶段 0 步骤 2。这是整个框架所有张量内存的来源。
//
// 为什么需要它（见 docs/02-architecture-support.md 第 4 节）：
//   1. AVX2 的对齐加载 _mm256_load_ps 要求地址是 32 字节的倍数。
//   2. 一个 cache line 是 64 字节，按 64 对齐能减少跨 cache line 读取。
//   我们统一按 64 字节对齐，一次满足这两个需求。
//
// 平台差异（关键）：
//   - Linux/Mac 有 std::aligned_alloc / posix_memalign。
//   - Windows/MinGW 上 std::aligned_alloc 不可靠，要用 _aligned_malloc /
//     _aligned_free（注意：这对函数必须配对使用，不能用普通 free 释放）。
//   本文件用宏区分平台，对外只暴露 aligned_alloc / aligned_free 两个函数。
// ============================================================================

#pragma once

#include <cstddef>      // std::size_t
#include <cstdint>      // std::uintptr_t (用于 is_aligned)
#include <cstdlib>      // malloc/free (fallback)
#include <new>          // std::bad_alloc

#ifdef _WIN32
#include <malloc.h>     // _aligned_malloc / _aligned_free
#endif

namespace ttr {          // transformerrr 的命名空间，统一用 ttr

// 默认对齐字节数。64 = max(AVX2 需要的 32, cache line 的 64)。
// 若将来上 AVX-512（本机不支持，见文档），也只需 64，无需改。
constexpr std::size_t kDefaultAlign = 64;

// ----------------------------------------------------------------------------
// aligned_alloc: 分配 nbytes 字节，起始地址按 alignment 对齐。
//   失败抛 std::bad_alloc（和 new 的行为一致，便于上层统一处理）。
//   alignment 必须是 2 的幂。
// ----------------------------------------------------------------------------
inline void* aligned_alloc(std::size_t nbytes, std::size_t alignment = kDefaultAlign) {
    if (nbytes == 0) {
        return nullptr;     // 约定：分配 0 字节返回空指针，不算错误
    }

    void* ptr = nullptr;
#ifdef _WIN32
    // Windows: 参数顺序是 (size, alignment)，和 POSIX 相反，注意别写反。
    ptr = _aligned_malloc(nbytes, alignment);
#else
    // POSIX: posix_memalign(&ptr, alignment, size)，alignment 必须是
    // sizeof(void*) 的倍数且是 2 的幂。成功返回 0。
    if (posix_memalign(&ptr, alignment, nbytes) != 0) {
        ptr = nullptr;
    }
#endif

    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

// ----------------------------------------------------------------------------
// aligned_free: 释放 aligned_alloc 返回的指针。
//   必须和 aligned_alloc 配对！Windows 上普通 free 释放 _aligned_malloc
//   的内存是未定义行为。
//   释放 nullptr 是安全的空操作（和 free/delete 一致）。
// ----------------------------------------------------------------------------
inline void aligned_free(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

// ----------------------------------------------------------------------------
// 一个小工具：判断指针是否按 alignment 对齐（调试/断言用）。
// ----------------------------------------------------------------------------
inline bool is_aligned(const void* ptr, std::size_t alignment = kDefaultAlign) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) % alignment) == 0;
}

}  // namespace ttr
