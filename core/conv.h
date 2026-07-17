// ============================================================================
// core/conv.h —— 2D 卷积 via im2col + GEMM（阶段 4 步骤 2）
// ============================================================================
// 卷积转矩阵乘的标准做法（见 docs/02 与 roadmap 阶段 4）：
//   im2col 把每个卷积感受野展开成一列，卷积就变成一次 GEMM，直接复用
//   core/gemm.h 的高性能实现。代价是展开矩阵占额外内存（对小模型可接受）。
//
// 约定（NCHW 布局）：
//   输入  x:      [N, Cin, H, W]
//   卷积核 W:     [Cout, Cin, KH, KW]
//   偏置  b:      [Cout]
//   输出  y:      [N, Cout, OH, OW]，OH=(H+2P-KH)/S+1, OW=(W+2P-KW)/S+1
//
// im2col 后：
//   col: [Cin*KH*KW, N*OH*OW]   每列是一个输出位置对应的感受野展开
//   Wm : [Cout, Cin*KH*KW]      卷积核 reshape
//   y  = Wm @ col → [Cout, N*OH*OW] → reshape/permute 回 [N,Cout,OH,OW]
//
// 本文件先做张量级前向/反向（不带 autograd），autograd 包装在 conv 的算子里
// （下一步接进 nn 层）。这里只求正确 + 复用 GEMM。
// ============================================================================

#pragma once

#include "core/tensor.h"
#include "core/gemm.h"

#include <stdexcept>
#include <algorithm>

namespace ttr {

struct ConvParams {
    std::size_t stride = 1;
    std::size_t pad = 0;
};

inline std::size_t conv_out_dim(std::size_t in, std::size_t k, std::size_t stride, std::size_t pad) {
    return (in + 2 * pad - k) / stride + 1;
}

// ----------------------------------------------------------------------------
// im2col: x[N,Cin,H,W] → col[Cin*KH*KW, N*OH*OW]
//   列顺序按 (n, oh, ow) 展开，行顺序按 (cin, kh, kw) 展开。
// ----------------------------------------------------------------------------
inline Tensor im2col(const Tensor& x, std::size_t KH, std::size_t KW,
                     const ConvParams& p, std::size_t& OH_out, std::size_t& OW_out) {
    if (x.ndim() != 4) throw std::runtime_error("im2col: 输入需为 [N,Cin,H,W]");
    const std::size_t N = x.shape()[0], Cin = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    const std::size_t OH = conv_out_dim(H, KH, p.stride, p.pad);
    const std::size_t OW = conv_out_dim(W, KW, p.stride, p.pad);
    OH_out = OH; OW_out = OW;

    const std::size_t rows = Cin * KH * KW;
    const std::size_t cols = N * OH * OW;
    Tensor col = Tensor::zeros({rows, cols});
    Tensor xc = contiguous(x);
    const float* px = xc.data();
    float* pcol = col.data();

    // 对每个 (cin,kh,kw) 行、每个 (n,oh,ow) 列填值。
    for (std::size_t cin = 0; cin < Cin; ++cin) {
        for (std::size_t kh = 0; kh < KH; ++kh) {
            for (std::size_t kw = 0; kw < KW; ++kw) {
                std::size_t row = (cin * KH + kh) * KW + kw;
                float* prow = pcol + row * cols;
                for (std::size_t n = 0; n < N; ++n) {
                    for (std::size_t oh = 0; oh < OH; ++oh) {
                        // 输入行坐标（考虑 stride 和 pad）
                        long ih = (long)(oh * p.stride + kh) - (long)p.pad;
                        for (std::size_t ow = 0; ow < OW; ++ow) {
                            long iw = (long)(ow * p.stride + kw) - (long)p.pad;
                            std::size_t colidx = (n * OH + oh) * OW + ow;
                            if (ih >= 0 && ih < (long)H && iw >= 0 && iw < (long)W) {
                                prow[colidx] = px[((n * Cin + cin) * H + ih) * W + iw];
                            }  // 越界（padding 区域）保持 0
                        }
                    }
                }
            }
        }
    }
    return col;
}

// ----------------------------------------------------------------------------
// col2im: im2col 的逆（累加），用于反向传播 dx。
//   col[Cin*KH*KW, N*OH*OW] → dx[N,Cin,H,W]（重叠位置累加）
// ----------------------------------------------------------------------------
inline Tensor col2im(const Tensor& col, std::size_t N, std::size_t Cin,
                     std::size_t H, std::size_t W, std::size_t KH, std::size_t KW,
                     const ConvParams& p) {
    const std::size_t OH = conv_out_dim(H, KH, p.stride, p.pad);
    const std::size_t OW = conv_out_dim(W, KW, p.stride, p.pad);
    const std::size_t cols = N * OH * OW;
    Tensor dx = Tensor::zeros({N, Cin, H, W});
    float* pdx = dx.data();
    const float* pcol = col.data();

    for (std::size_t cin = 0; cin < Cin; ++cin) {
        for (std::size_t kh = 0; kh < KH; ++kh) {
            for (std::size_t kw = 0; kw < KW; ++kw) {
                std::size_t row = (cin * KH + kh) * KW + kw;
                const float* prow = pcol + row * cols;
                for (std::size_t n = 0; n < N; ++n) {
                    for (std::size_t oh = 0; oh < OH; ++oh) {
                        long ih = (long)(oh * p.stride + kh) - (long)p.pad;
                        for (std::size_t ow = 0; ow < OW; ++ow) {
                            long iw = (long)(ow * p.stride + kw) - (long)p.pad;
                            std::size_t colidx = (n * OH + oh) * OW + ow;
                            if (ih >= 0 && ih < (long)H && iw >= 0 && iw < (long)W) {
                                pdx[((n * Cin + cin) * H + ih) * W + iw] += prow[colidx];
                            }
                        }
                    }
                }
            }
        }
    }
    return dx;
}

// ----------------------------------------------------------------------------
// conv2d 前向: x[N,Cin,H,W], W[Cout,Cin,KH,KW], b[Cout] → y[N,Cout,OH,OW]
// ----------------------------------------------------------------------------
inline Tensor conv2d_forward(const Tensor& x, const Tensor& Wt, const Tensor& b,
                             const ConvParams& p) {
    const std::size_t N = x.shape()[0];
    const std::size_t Cout = Wt.shape()[0], Cin = Wt.shape()[1];
    const std::size_t KH = Wt.shape()[2], KW = Wt.shape()[3];

    std::size_t OH, OW;
    Tensor col = im2col(x, KH, KW, p, OH, OW);          // [Cin*KH*KW, N*OH*OW]
    Tensor Wm = reshape(contiguous(Wt), {Cout, Cin * KH * KW});   // [Cout, Cin*KH*KW]
    Tensor ym = gemm(Wm, col);                          // [Cout, N*OH*OW]

    // ym[Cout, N*OH*OW] → y[N,Cout,OH,OW]，同时加 bias
    Tensor y = Tensor::zeros({N, Cout, OH, OW});
    float* py = y.data();
    const float* pym = ym.data();
    const float* pb = b.data();
    const std::size_t OHW = OH * OW;
    for (std::size_t n = 0; n < N; ++n)
        for (std::size_t c = 0; c < Cout; ++c)
            for (std::size_t s = 0; s < OHW; ++s)
                py[(n * Cout + c) * OHW + s] = pym[c * (N * OHW) + (n * OHW + s)] + pb[c];
    return y;
}

// ----------------------------------------------------------------------------
// conv2d 反向：给定 dy[N,Cout,OH,OW]，算 dx / dW / db。
//   前向: ym[Cout, NOHW] = Wm[Cout, CKK] @ col[CKK, NOHW]，y = ym(重排) + b
//   反向:
//     dym[Cout, NOHW]  ← 由 dy 重排（去掉 bias 只影响 db）
//     dWm = dym @ colᵀ          → reshape 回 dW[Cout,Cin,KH,KW]
//     dcol = Wmᵀ @ dym          → col2im 回 dx[N,Cin,H,W]
//     db[c] = Σ_{n,oh,ow} dy[n,c,oh,ow]
// 需要前向时的 x（用于重算 col）和 W。这里重算 col（省得缓存），小模型可接受。
// ----------------------------------------------------------------------------
inline void conv2d_backward(const Tensor& dy, const Tensor& x, const Tensor& Wt,
                            const ConvParams& p,
                            Tensor& dx, Tensor& dW, Tensor& db) {
    const std::size_t N = x.shape()[0], Cin = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    const std::size_t Cout = Wt.shape()[0];
    const std::size_t KH = Wt.shape()[2], KW = Wt.shape()[3];
    const std::size_t CKK = Cin * KH * KW;

    std::size_t OH, OW;
    Tensor col = im2col(x, KH, KW, p, OH, OW);       // [CKK, N*OH*OW]
    const std::size_t OHW = OH * OW;
    const std::size_t NOHW = N * OHW;
    Tensor Wm = reshape(contiguous(Wt), {Cout, CKK});

    Tensor dyc = contiguous(dy);
    const float* pdy = dyc.data();

    // 1) 把 dy[N,Cout,OH,OW] 重排成 dym[Cout, N*OH*OW]，同时累加 db。
    Tensor dym = Tensor::zeros({Cout, NOHW});
    float* pdym = dym.data();
    db = Tensor::zeros({Cout});
    float* pdb = db.data();
    for (std::size_t n = 0; n < N; ++n)
        for (std::size_t c = 0; c < Cout; ++c)
            for (std::size_t s = 0; s < OHW; ++s) {
                float g = pdy[(n * Cout + c) * OHW + s];
                pdym[c * NOHW + (n * OHW + s)] = g;
                pdb[c] += g;
            }

    // 2) dWm = dym @ colᵀ → [Cout, CKK]，reshape 回 dW[Cout,Cin,KH,KW]
    Tensor colT = contiguous(transpose(col, 0, 1));  // [NOHW, CKK]
    Tensor dWm = gemm(dym, colT);                    // [Cout, CKK]
    dW = reshape(dWm, {Cout, Cin, KH, KW});

    // 3) dcol = Wmᵀ @ dym → [CKK, NOHW]，col2im 回 dx
    Tensor WmT = contiguous(transpose(Wm, 0, 1));    // [CKK, Cout]
    Tensor dcol = gemm(WmT, dym);                    // [CKK, NOHW]
    dx = col2im(dcol, N, Cin, H, W, KH, KW, p);
}

}  // namespace ttr
