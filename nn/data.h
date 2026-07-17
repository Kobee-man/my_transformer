// ============================================================================
// nn/data.h —— DataLoader + MNIST 读取 + 参数序列化（阶段 3 步骤 4）
// ============================================================================
// 三件事，都是 MNIST 训练的配套设施：
//   1. Dataset  —— 持有全部样本 (X[N,D], labels[N])。
//   2. DataLoader —— 按 batch_size 切 mini-batch，支持 shuffle。
//   3. MNIST IDX 格式解析器（read_idx_images / read_idx_labels）。
//   4. 参数 checkpoint 的二进制存/读（save_params / load_params）。
//
// MNIST IDX 格式（大端序）：
//   images: [magic=0x00000803][count][rows][cols][pixels...]（每像素 1 字节 0~255）
//   labels: [magic=0x00000801][count][labels...]（每标签 1 字节）
//   我们把像素归一化到 [0,1]，展平成 [N, 784]。
// ============================================================================

#pragma once

#include "core/tensor.h"
#include "core/autograd.h"

#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <cstdint>
#include <numeric>
#include <random>
#include <algorithm>

namespace ttr {

// ----------------------------------------------------------------------------
// Dataset：全部样本常驻内存（MNIST 只有几十 MB，够用）。
// ----------------------------------------------------------------------------
struct Dataset {
    Tensor X;                 // [N, D] 特征
    std::vector<int> labels;  // [N] 整型标签
    std::size_t size() const { return labels.size(); }
    std::size_t feature_dim() const { return X.shape()[1]; }
};

// ----------------------------------------------------------------------------
// 一个 mini-batch
// ----------------------------------------------------------------------------
struct Batch {
    Tensor X;                 // [B, D]
    std::vector<int> labels;  // [B]
};

// ----------------------------------------------------------------------------
// DataLoader：迭代产出 mini-batch。每个 epoch 前可 shuffle。
// ----------------------------------------------------------------------------
class DataLoader {
public:
    DataLoader(const Dataset& ds, std::size_t batch_size, bool shuffle = true, unsigned seed = 0)
        : ds_(ds), batch_size_(batch_size), shuffle_(shuffle), rng_(seed ? seed : 2024u) {
        indices_.resize(ds_.size());
        std::iota(indices_.begin(), indices_.end(), 0);
    }

    std::size_t num_batches() const {
        return (ds_.size() + batch_size_ - 1) / batch_size_;   // 向上取整
    }

    // 每个 epoch 开头调：重排顺序、重置游标。
    void reset() {
        if (shuffle_) std::shuffle(indices_.begin(), indices_.end(), rng_);
        cursor_ = 0;
    }

    bool has_next() const { return cursor_ < ds_.size(); }

    // 取下一个 batch。
    Batch next() {
        std::size_t B = std::min(batch_size_, ds_.size() - cursor_);
        const std::size_t D = ds_.feature_dim();
        Batch b;
        b.X = Tensor({B, D});
        b.labels.resize(B);
        float* pb = b.X.data();
        const float* px = ds_.X.data();
        for (std::size_t i = 0; i < B; ++i) {
            std::size_t idx = indices_[cursor_ + i];
            const float* src = px + idx * D;
            float* dst = pb + i * D;
            for (std::size_t d = 0; d < D; ++d) dst[d] = src[d];
            b.labels[i] = ds_.labels[idx];
        }
        cursor_ += B;
        return b;
    }

private:
    const Dataset& ds_;
    std::size_t batch_size_;
    bool shuffle_;
    std::mt19937 rng_;
    std::vector<std::size_t> indices_;
    std::size_t cursor_ = 0;
};

// ----------------------------------------------------------------------------
// 大端序读 4 字节整数（IDX 格式是大端）。
// ----------------------------------------------------------------------------
inline std::uint32_t read_be_u32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) |
           (std::uint32_t(b[2]) << 8) | std::uint32_t(b[3]);
}

// 读 IDX 图像文件 → [N, rows*cols]，像素归一化到 [0,1]。
inline Tensor read_idx_images(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法打开图像文件: " + path);
    std::uint32_t magic = read_be_u32(f);
    if (magic != 0x00000803) throw std::runtime_error("IDX 图像 magic 不符");
    std::uint32_t n = read_be_u32(f), rows = read_be_u32(f), cols = read_be_u32(f);
    std::size_t D = std::size_t(rows) * cols;
    Tensor X({n, D});
    float* p = X.data();
    std::vector<unsigned char> buf(D);
    for (std::uint32_t i = 0; i < n; ++i) {
        f.read(reinterpret_cast<char*>(buf.data()), D);
        for (std::size_t d = 0; d < D; ++d) p[i * D + d] = buf[d] / 255.0f;
    }
    return X;
}

// 读 IDX 标签文件 → vector<int>。
inline std::vector<int> read_idx_labels(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法打开标签文件: " + path);
    std::uint32_t magic = read_be_u32(f);
    if (magic != 0x00000801) throw std::runtime_error("IDX 标签 magic 不符");
    std::uint32_t n = read_be_u32(f);
    std::vector<int> labels(n);
    std::vector<unsigned char> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), n);
    for (std::uint32_t i = 0; i < n; ++i) labels[i] = buf[i];
    return labels;
}

// ----------------------------------------------------------------------------
// 参数 checkpoint 序列化（自定义二进制格式）。
//   格式: [param_count] 然后每个参数: [ndim][dims...][floats...]
// ----------------------------------------------------------------------------
inline void save_params(const std::string& path, const std::vector<Variable>& params) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法写入 checkpoint: " + path);
    std::uint32_t pc = static_cast<std::uint32_t>(params.size());
    f.write(reinterpret_cast<const char*>(&pc), sizeof(pc));
    for (const Variable& p : params) {
        const Tensor& t = p.value();
        std::uint32_t nd = static_cast<std::uint32_t>(t.ndim());
        f.write(reinterpret_cast<const char*>(&nd), sizeof(nd));
        for (std::size_t d = 0; d < t.ndim(); ++d) {
            std::uint32_t dim = static_cast<std::uint32_t>(t.shape()[d]);
            f.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        }
        f.write(reinterpret_cast<const char*>(t.data()), t.numel() * sizeof(float));
    }
}

inline void load_params(const std::string& path, std::vector<Variable>& params) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法读取 checkpoint: " + path);
    std::uint32_t pc = 0;
    f.read(reinterpret_cast<char*>(&pc), sizeof(pc));
    if (pc != params.size()) throw std::runtime_error("checkpoint 参数数量不符");
    for (Variable& p : params) {
        std::uint32_t nd = 0;
        f.read(reinterpret_cast<char*>(&nd), sizeof(nd));
        Shape shape(nd);
        for (std::uint32_t d = 0; d < nd; ++d) {
            std::uint32_t dim = 0;
            f.read(reinterpret_cast<char*>(&dim), sizeof(dim));
            shape[d] = dim;
        }
        Tensor& t = p.value();
        if (t.shape() != shape) throw std::runtime_error("checkpoint 形状不符");
        f.read(reinterpret_cast<char*>(t.data()), t.numel() * sizeof(float));
    }
}

}  // namespace ttr
