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

// 寄存器分块 kernel 的参数：block 覆盖 BM×BN，K 方向每次 BK；每线程算 TM×TN 微块。
//   work-group 线程数 = (BM/TM)*(BN/TN) = 8*8 = 64。
static const int GEMM_BM = 64, GEMM_BN = 64, GEMM_BK = 8, GEMM_TM = 8, GEMM_TN = 8;

inline const char* gemm_kernel_src() {
    return R"CLC(
#define TS 16
// ---- 朴素 tiled：每线程算 C 的一个元素（golden，访存受限）----
__kernel void gemm_tiled(const int M, const int N, const int K,
                         __global const float* A,
                         __global const float* B,
                         __global float* C) {
    const int lrow = get_local_id(0);
    const int lcol = get_local_id(1);
    const int row  = get_group_id(0) * TS + lrow;
    const int col  = get_group_id(1) * TS + lcol;

    __local float Asub[TS][TS];
    __local float Bsub[TS][TS];

    float acc = 0.0f;
    const int ntiles = (K + TS - 1) / TS;
    for (int t = 0; t < ntiles; ++t) {
        int a_col = t * TS + lcol;
        int b_row = t * TS + lrow;
        Asub[lrow][lcol] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bsub[lrow][lcol] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TS; ++k) acc += Asub[lrow][k] * Bsub[k][lcol];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

// ---- 寄存器分块：每线程算 TM×TN 个输出，A/B 值缓存到寄存器复用 ----
// block 覆盖 BM×BN，K 方向按 BK 分块搬进 local；每线程持有 TM×TN 累加器（寄存器）。
// 计算访存比从朴素版的 ~1 提到 ~TM*TN/(TM+TN)=4，是提速关键。
#define BM 64
#define BN 64
#define BK 8
#define TM 8
#define TN 8
__kernel void gemm_reg(const int M, const int N, const int K,
                       __global const float* A,
                       __global const float* B,
                       __global float* C) {
    const int tCol = get_local_id(0);     // 0..(BN/TN-1)=0..7
    const int tRow = get_local_id(1);     // 0..(BM/TM-1)=0..7
    const int bCol = get_group_id(0);     // block 列
    const int bRow = get_group_id(1);     // block 行
    const int tid  = tRow * (BN / TN) + tCol;   // 0..63
    const int NTHREADS = (BM / TM) * (BN / TN); // 64

    __local float As[BK * BM];   // [k][m]
    __local float Bs[BK * BN];   // [k][n]

    float acc[TM][TN];
    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    const int ntiles = (K + BK - 1) / BK;
    for (int t = 0; t < ntiles; ++t) {
        // 协作加载 A tile → As[BK][BM]（越界填 0）。BK*BM=512，64 线程各载 8 个。
        for (int i = 0; i < (BK * BM) / NTHREADS; ++i) {
            int idx = tid + i * NTHREADS;
            int k = idx / BM, m = idx % BM;
            int gm = bRow * BM + m, gk = t * BK + k;
            As[k * BM + m] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
        }
        // 协作加载 B tile → Bs[BK][BN]
        for (int i = 0; i < (BK * BN) / NTHREADS; ++i) {
            int idx = tid + i * NTHREADS;
            int k = idx / BN, n = idx % BN;
            int gk = t * BK + k, gn = bCol * BN + n;
            Bs[k * BN + n] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 计算：每个 kk 把 A、B 的一列/一行载入寄存器，做外积累加。
        for (int kk = 0; kk < BK; ++kk) {
            float regM[TM], regN[TN];
            for (int i = 0; i < TM; ++i) regM[i] = As[kk * BM + tRow * TM + i];
            for (int j = 0; j < TN; ++j) regN[j] = Bs[kk * BN + tCol * TN + j];
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += regM[i] * regN[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 写回（越界跳过）
    for (int i = 0; i < TM; ++i) {
        int gm = bRow * BM + tRow * TM + i;
        if (gm >= M) continue;
        for (int j = 0; j < TN; ++j) {
            int gn = bCol * BN + tCol * TN + j;
            if (gn < N) C[gm * N + gn] = acc[i][j];
        }
    }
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

    // 只派发朴素 tiled kernel（buffer 已在显存），用于分离"纯计算"和"传输"的 benchmark。
    void dispatch(const Buffer& bufA, const Buffer& bufB, Buffer& bufC, int M, int N, int K) {
        Kernel k(prog_, "gemm_tiled");
        k.arg(0, M); k.arg(1, N); k.arg(2, K);
        k.arg(3, bufA); k.arg(4, bufB); k.arg(5, bufC);
        size_t gx = round_up((size_t)M, GEMM_TS);
        size_t gy = round_up((size_t)N, GEMM_TS);
        k.run2d(dev_, gx, gy, GEMM_TS, GEMM_TS);
    }

    // 寄存器分块 kernel。global = (线程布局)，local = (BN/TN, BM/TM) = (8,8)。
    //   注意：本 kernel 的 local_id(0)=列方向、local_id(1)=行方向，故 global x 对应 N。
    void dispatch_reg(const Buffer& bufA, const Buffer& bufB, Buffer& bufC, int M, int N, int K) {
        Kernel k(prog_, "gemm_reg");
        k.arg(0, M); k.arg(1, N); k.arg(2, K);
        k.arg(3, bufA); k.arg(4, bufB); k.arg(5, bufC);
        size_t lx = GEMM_BN / GEMM_TN;   // 8（列方向线程数）
        size_t ly = GEMM_BM / GEMM_TM;   // 8（行方向线程数）
        size_t nblk_col = round_up((size_t)N, GEMM_BN) / GEMM_BN;
        size_t nblk_row = round_up((size_t)M, GEMM_BM) / GEMM_BM;
        k.run2d(dev_, nblk_col * lx, nblk_row * ly, lx, ly);
    }

    // 端到端寄存器分块版（含传输），供正确性对拍用。
    void run_reg(const float* A, const float* B, int M, int N, int K, float* C) {
        size_t bytesA = (size_t)M * K * sizeof(float);
        size_t bytesB = (size_t)K * N * sizeof(float);
        size_t bytesC = (size_t)M * N * sizeof(float);
        Buffer bufA(dev_, bytesA, TTR_CL_MEM_READ_ONLY);
        Buffer bufB(dev_, bytesB, TTR_CL_MEM_READ_ONLY);
        Buffer bufC(dev_, bytesC, TTR_CL_MEM_WRITE_ONLY);
        bufA.write(A, bytesA);
        bufB.write(B, bytesB);
        dispatch_reg(bufA, bufB, bufC, M, N, K);
        dev_.finish();
        bufC.read(C, bytesC);
    }

    Device& device() { return dev_; }

private:
    Device& dev_;
    Program prog_;
};

}}  // namespace ttr::cl
