// ============================================================================
// gpu/gemm_cl.h —— GPU GEMM（OpenCL，分块 tiled kernel）
// ============================================================================
// C[M,N] = A[M,K] @ B[K,N]，行主序，float。复用 gpu/cl_runtime.h 的动态加载封装。
//
// kernel 用经典的 tiled（分块）GEMM：每个 work-group 算 C 的一个 TS×TS 块，
// 把 A、B 的对应块搬进 __local（共享内存）复用，减少全局内存访问——GPU 上和 CPU
// 的 cache 分块是同一个思想，只是这里的"cache"是显式管理的 local memory。
//
// 用法：GpuGemm g(dev); g.run(A, B, M, N, K, out)。首次调用编译 kernel（缓存复用）。
// 与 CPU core/matmul2d 对拍验证正确性，和 CPU 优化 GEMM 比 GFLOP/s。
// ============================================================================

#pragma once

#include "gpu/cl_runtime.h"

#include <vector>
#include <string>
#include <memory>

namespace ttr { namespace cl {

// TS = tile size；work-group 是 TS×TS 个线程，各算 C 的一个元素，协作搬 A/B 块。
static const int GEMM_TS = 16;

inline const char* gemm_kernel_src() {
    return R"CLC(
#define TS 16
__kernel void gemm_tiled(const int M, const int N, const int K,
                         __global const float* A,
                         __global const float* B,
                         __global float* C) {
    // 本线程负责 C[row, col]
    const int lrow = get_local_id(0);   // 0..TS-1
    const int lcol = get_local_id(1);
    const int row  = get_group_id(0) * TS + lrow;
    const int col  = get_group_id(1) * TS + lcol;

    __local float Asub[TS][TS];
    __local float Bsub[TS][TS];

    float acc = 0.0f;
    const int ntiles = (K + TS - 1) / TS;
    for (int t = 0; t < ntiles; ++t) {
        // 协作加载 A、B 的一个 tile 到 local（越界填 0）
        int a_col = t * TS + lcol;
        int b_row = t * TS + lrow;
        Asub[lrow][lcol] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bsub[lrow][lcol] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 用 local 里的 tile 累加
        for (int k = 0; k < TS; ++k) acc += Asub[lrow][k] * Bsub[k][lcol];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
)CLC";
}

// 向上取整到 TS 的倍数（global work size 必须是 local 的整数倍）。
inline size_t round_up(size_t x, size_t m) { return ((x + m - 1) / m) * m; }

class GpuGemm {
public:
    explicit GpuGemm(Device& dev)
        : dev_(dev), prog_(dev, gemm_kernel_src(), "") {}

    // C[M,N] = A[M,K] @ B[K,N]。host 指针，内部管传输（含上传+计算+下载全流程）。
    void run(const float* A, const float* B, int M, int N, int K, float* C) {
        size_t bytesA = (size_t)M * K * sizeof(float);
        size_t bytesB = (size_t)K * N * sizeof(float);
        size_t bytesC = (size_t)M * N * sizeof(float);

        Buffer bufA(dev_, bytesA, TTR_CL_MEM_READ_ONLY);
        Buffer bufB(dev_, bytesB, TTR_CL_MEM_READ_ONLY);
        Buffer bufC(dev_, bytesC, TTR_CL_MEM_WRITE_ONLY);
        bufA.write(A, bytesA);
        bufB.write(B, bytesB);
        dispatch(bufA, bufB, bufC, M, N, K);
        dev_.finish();
        bufC.read(C, bytesC);
    }

    // 只派发 kernel（buffer 已在显存里），用于分离"纯计算"和"传输"的 benchmark。
    void dispatch(const Buffer& bufA, const Buffer& bufB, Buffer& bufC, int M, int N, int K) {
        Kernel k(prog_, "gemm_tiled");
        k.arg(0, M); k.arg(1, N); k.arg(2, K);
        k.arg(3, bufA); k.arg(4, bufB); k.arg(5, bufC);
        size_t gx = round_up((size_t)M, GEMM_TS);
        size_t gy = round_up((size_t)N, GEMM_TS);
        k.run2d(dev_, gx, gy, GEMM_TS, GEMM_TS);
    }

    Device& device() { return dev_; }

private:
    Device& dev_;
    Program prog_;
};

}}  // namespace ttr::cl
