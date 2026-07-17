// ============================================================================
// core/flash_attention.h —— Flash-Attention 前向（阶段 6 压轴优化）
// ============================================================================
// 朴素注意力先算完整的 [T,T] 打分矩阵 S = QKᵀ/√d，softmax(S) 再乘 V。
// 显存是 O(T²)——序列一长就爆。
//
// Flash-Attention 的核心思想：**分块 + 在线 softmax**，绝不显式生成完整 [T,T]。
//   对每个 query 块，遍历所有 key 块，边扫边用"在线 softmax"维护：
//     m —— 到目前为止见过的最大打分（数值稳定用）
//     l —— 到目前为止的指数和（softmax 分母）
//     o —— 到目前为止的加权输出累加器
//   见到新块时，若出现更大的 max，就把已累加的 l、o 按旧max→新max 重新缩放，
//   再并入新块的贡献。扫完所有 key 块，o/l 就是最终注意力输出。
//   显存只需 O(块大小) 的打分暂存 + O(T·d) 的输出，**不再有 O(T²) 矩阵**。
//
// 定位：这是**前向（推理）优化**，与朴素版数学等价——用朴素版做 golden 对拍。
//   反向仍走阶段 6 的可微算子组合（naive 图），训练不受影响。
//   （工业级 Flash 还有对应的反向 kernel，本项目聚焦前向的显存/cache 收益。）
//
// 单头、因果（causal）版本：Q,K,V 均 [T, d]，输出 [T, d]。
// ============================================================================

#pragma once

#include "core/tensor.h"

#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>

namespace ttr {

// ----------------------------------------------------------------------------
// 朴素注意力前向（golden）：显式 [T,T] 矩阵。causal=true 时上三角屏蔽。
//   out = softmax(QKᵀ·scale + mask) @ V
// ----------------------------------------------------------------------------
inline Tensor attention_naive_forward(const Tensor& Q, const Tensor& K, const Tensor& V,
                                       bool causal = true) {
    Tensor Qc = contiguous(Q), Kc = contiguous(K), Vc = contiguous(V);
    const std::size_t T = Qc.shape()[0];
    const std::size_t d = Qc.shape()[1];
    const float scale = 1.0f / std::sqrt((float)d);
    const float* pq = Qc.data();
    const float* pk = Kc.data();
    const float* pv = Vc.data();

    Tensor out = Tensor::zeros({T, d});
    float* po = out.data();

    std::vector<float> scores(T);   // 单行打分（这里为对拍清晰仍逐行；显式版内存峰值 O(T)）
    for (std::size_t i = 0; i < T; ++i) {
        std::size_t jmax = causal ? i : (T - 1);
        // 1. 打分 + 行 max
        float m = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j <= jmax; ++j) {
            float s = 0.0f;
            for (std::size_t k = 0; k < d; ++k) s += pq[i * d + k] * pk[j * d + k];
            s *= scale;
            scores[j] = s;
            if (s > m) m = s;
        }
        // 2. 指数和
        float l = 0.0f;
        for (std::size_t j = 0; j <= jmax; ++j) { scores[j] = std::exp(scores[j] - m); l += scores[j]; }
        // 3. 加权 V
        float inv = 1.0f / l;
        for (std::size_t j = 0; j <= jmax; ++j) {
            float w = scores[j] * inv;
            for (std::size_t k = 0; k < d; ++k) po[i * d + k] += w * pv[j * d + k];
        }
    }
    return out;
}

// ----------------------------------------------------------------------------
// Flash-Attention 前向：分块 + 在线 softmax，不生成完整 [T,T]。
//   block_size 是 key 分块大小（tile）。每个 query 行遍历 key 块，在线累加。
//   与 attention_naive_forward 数学等价（对拍验证）。
// ----------------------------------------------------------------------------
inline Tensor flash_attention_forward(const Tensor& Q, const Tensor& K, const Tensor& V,
                                       bool causal = true, std::size_t block_size = 16) {
    Tensor Qc = contiguous(Q), Kc = contiguous(K), Vc = contiguous(V);
    const std::size_t T = Qc.shape()[0];
    const std::size_t d = Qc.shape()[1];
    const float scale = 1.0f / std::sqrt((float)d);
    const float* pq = Qc.data();
    const float* pk = Kc.data();
    const float* pv = Vc.data();

    Tensor out = Tensor::zeros({T, d});
    float* po = out.data();

    std::vector<float> acc(d);          // 当前 query 的输出累加器 o
    std::vector<float> sblk(block_size); // 一个 key 块的打分（内存峰值 O(block_size)）

    for (std::size_t i = 0; i < T; ++i) {
        // 因果：query i 只看 key 0..i
        std::size_t jmax = causal ? i : (T - 1);
        // 在线 softmax 状态
        float m = -std::numeric_limits<float>::infinity();  // running max
        float l = 0.0f;                                     // running exp-sum
        std::fill(acc.begin(), acc.end(), 0.0f);

        for (std::size_t j0 = 0; j0 <= jmax; j0 += block_size) {
            std::size_t j1 = std::min(j0 + block_size, jmax + 1);
            // 1. 本块打分 + 块内 max
            float m_blk = -std::numeric_limits<float>::infinity();
            for (std::size_t j = j0; j < j1; ++j) {
                float s = 0.0f;
                for (std::size_t k = 0; k < d; ++k) s += pq[i * d + k] * pk[j * d + k];
                s *= scale;
                sblk[j - j0] = s;
                if (s > m_blk) m_blk = s;
            }
            // 2. 新的全局 max
            float m_new = std::max(m, m_blk);
            // 3. 旧累加量按 (m_old → m_new) 缩放
            float scale_old = std::exp(m - m_new);   // m=-inf 时 exp(-inf)=0，首块自然清零
            float l_new = l * scale_old;
            for (std::size_t k = 0; k < d; ++k) acc[k] *= scale_old;
            // 4. 并入本块贡献
            for (std::size_t j = j0; j < j1; ++j) {
                float p = std::exp(sblk[j - j0] - m_new);
                l_new += p;
                for (std::size_t k = 0; k < d; ++k) acc[k] += p * pv[j * d + k];
            }
            m = m_new;
            l = l_new;
        }
        // 归一化写出
        float inv = 1.0f / l;
        for (std::size_t k = 0; k < d; ++k) po[i * d + k] = acc[k] * inv;
    }
    return out;
}

}  // namespace ttr
