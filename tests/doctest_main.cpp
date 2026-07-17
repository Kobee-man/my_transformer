// ============================================================================
// doctest 的 main 入口 —— 单独编译一次
// ============================================================================
// doctest.h 有 32 万行，如果每个测试文件都定义 DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN，
// 那份实现会被重复编译很多次，很慢。
//
// 标准做法：只在这一个文件里定义 IMPLEMENT_WITH_MAIN（生成 main + doctest 实现），
// 其它测试文件只 #include "doctest/doctest.h"（只拿声明，用 TEST_CASE 宏）。
// 最后把它们链接到一起。
// ============================================================================

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
