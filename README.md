# transformerrr — 从零手写深度学习框架

> 用最底层的 C++ 手写一个微型深度学习框架，不依赖任何现成框架（PyTorch / TensorFlow / Eigen），
> 自己实现张量、自动微分、算子和优化器，然后在这套地基上依次搭出 **MLP → CNN → RNN/LSTM → Transformer**，
> 最后让一个从零训练的小 GPT **学会两位数加法**。

这个项目的目的**不是造一个能和工业框架竞争的东西**，而是把深度学习从最底层彻底吃透一遍：
每一个矩阵乘怎么算的、梯度怎么一步步传回来的、卷积在内存里到底长什么样、注意力为什么慢、
以及——**在纯 CPU 上，怎么把这些算子写快**。

零第三方依赖（测试用的 doctest 是单头文件，已内置）。全部 C++17，仅需 AVX2 + FMA。

---

## 亮点结果（全部本机实测，可复现）

| 任务 | 模型 | 结果 |
|---|---|---|
| MNIST 手写数字 | MLP（自研） | 测试 **97.75%** |
| MNIST 手写数字 | LeNet CNN（im2col + 优化 GEMM） | 测试 **98.86%** |
| 字符级语言建模 | char-RNN (LSTM) | perplexity **~1.0**，生成通顺文本 |
| 字符级语言建模 | tiny-GPT (Transformer) | perplexity **~1.1**，自回归生成文本 |
| **两位数加法推理** | tiny-GPT | 在 **1500 个没见过的加法上 100% 准确**（学到进位算法，非记忆） |

- **手写 GEMM 峰值 ~474 GFLOP/s**（1024³，相对朴素三重循环 ~12×，分块 + AVX2 微内核 + 多线程）。
- **Flash-Attention**（分块 + 在线 softmax）：对拍朴素版一致，打分显存 O(T²)→O(block)。
- **全套 194 个测试用例 / 13 万+ 断言全绿**，每个可微算子都过数值梯度检查。

---

## 这个项目在解决什么问题

大多数人学深度学习是"自顶向下"的：调 `torch.nn.Conv2d`，调 `model.backward()`，
效果不好就换个超参。框架帮你藏起了所有细节。这很高效，但你永远不知道地基长什么样。

这个项目反过来，**自底向上**：

```
先问「一个数是怎么在内存里排布的」，
再问「两个矩阵怎么相乘才不慢」，
再问「梯度这个东西到底是什么、怎么自动算出来」，
最后才轮到「CNN / RNN / Transformer」，
以及「小模型能不能真的学到算法」。
```

当你亲手写完一个能训练的 Transformer、中间没有任何黑盒，并看着它在没见过的算式上
100% 算对加法，你对深度学习的理解会和调包党拉开一个维度。

---

## 目录结构

```
transformerrr/
├── core/                   # 第 0~2 层 + 全部算子（头文件库）
│   ├── allocator.h simd.h threadpool.h timer.h        # 基建：对齐分配 / AVX2 / 线程池 / 计时
│   ├── tensor.h elementwise.h broadcast.h reduce.h    # 张量：stride view / 广播 / 规约
│   ├── autograd.h autograd_ops.h grad_check.h matmul.h # 自动微分引擎 + 可微算子 + 梯度检查
│   ├── gemm.h conv.h conv_ops.h pooling.h batchnorm.h  # CNN：优化 GEMM / 卷积 / 池化 / BN
│   └── flash_attention.h                               # Flash-Attention 前向
├── nn/                     # 第 4~6 层：Module 抽象、层、损失、优化器、数据
│   ├── module.h conv_layers.h rnn_layers.h transformer_layers.h
│   └── loss.h optimizer.h data.h seq_data.h
├── examples/               # 端到端可运行示例（每个是一个完整训练程序）
│   ├── xor_mlp.cpp mnist_mlp.cpp mnist_cnn.cpp
│   └── char_rnn.cpp tiny_gpt.cpp arithmetic.cpp
├── tests/                  # 单元测试 + 数值梯度检查（正确性的生命线）
├── benchmarks/             # 性能测试：GEMM 加速比、Flash vs 朴素注意力
├── third_party/doctest/    # 测试框架（单头文件，唯一"依赖"）
└── CMakeLists.txt
```

**分层原则**：下层不依赖上层。每一层都能独立编译、独立测试。

> 注：MNIST 数据集（`data/`）和编译产物（`build/`）不入库。char-RNN / tiny-GPT
> 自带内置小语料，开箱即跑；MNIST 示例需自行下载数据（见下）。

---

## 编译 & 运行

**前置**：支持 AVX2 + FMA 的 CPU，C++17 编译器（g++ / clang），CMake ≥ 3.15。
（开发环境：g++ 15.1.0 MinGW + CMake 4.4，Windows；Linux/macOS 同样适用。）

```bash
# 配置 + 编译（Release，开 -O3 -mavx2 -mfma）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 跑全套单元测试
cd build && ctest --output-on-failure     # 应 100% passed
cd ..

# 跑各里程碑示例（在项目根目录运行）
./build/examples/xor_mlp.exe              # 自动微分：XOR 4/4
./build/examples/char_rnn.exe             # LSTM 生成文本（内置语料，~15s）
./build/examples/tiny_gpt.exe "" 30       # Transformer 生成文本（~9s）
./build/examples/arithmetic.exe 60        # GPT 学加法，未见样本 100%（~4min）

# 性能 benchmark
./build/benchmarks/bench_gemm.exe             # GEMM 加速比
./build/benchmarks/bench_flash_attention.exe  # Flash vs 朴素注意力
```

**MNIST 示例**（`mnist_mlp` / `mnist_cnn`）需要数据：从
`https://storage.googleapis.com/cvdf-datasets/mnist/` 下载 4 个 `.gz`，解压后放进 `data/`：
```
data/train-images-idx3-ubyte  data/train-labels-idx1-ubyte
data/t10k-images-idx3-ubyte   data/t10k-labels-idx1-ubyte
```

> 示例的运行时输出为英文（避免 Windows 控制台中文乱码）；代码注释为中文。

---

## 一个值得一看的结果：GPT 学加法

`examples/arithmetic.cpp` 训练一个小 GPT 学两位数加法（`AB+CD=EFG`），
在训练时从没见过的 1500 个算式上测试。**关键技巧：把答案数字反转（个位在前）**——
让自回归的生成顺序对齐进位传播方向。

| 答案顺序 | 未见样本准确率 |
|---|---|
| 高位在前（常规） | 37%（错误全是差 1 的进位错误） |
| **个位在前（反转）** | **100%** |

因为测试集训练时从没出现、且 test 准确率全程等于 train 准确率，这说明模型学到的是加法
**算法**（进位）而非记忆。仅改数字顺序就 37%→100%，也印证了瓶颈是生成顺序与算法顺序的
对齐，而非模型容量。

---

## 贯穿全程的三条原则

1. **先做对，再做快。** 每个算子先写朴素参考实现 + 数值梯度检查，再写优化版，用参考实现对拍。
2. **每个阶段都能跑起来。** 阶段末尾必须有一个真实训练出来的小模型，杜绝"只写不验证"。
3. **数据说话。** 每个优化点都要有 before/after 的 benchmark 数字，不靠感觉。

---

## 实现进度

- [x] 基建：对齐分配器 / AVX2 SIMD 抽象 / 线程池 / 测试框架
- [x] 张量库：stride 零拷贝 view / 广播 / 规约
- [x] 自动微分引擎（动态图 + 反向模式 AD + 数值梯度检查）
- [x] nn 模块 + 训练系统（MNIST MLP 97.75%）
- [x] CNN：im2col + 分块 SIMD GEMM（LeNet MNIST 98.86%）
- [x] RNN / LSTM / GRU（char-RNN 生成文本）
- [x] Transformer：MHA / LayerNorm / Embedding / Flash-Attention（tiny-GPT 生成文本）
- [x] batch 训练 + 序列/推理数据管线 → GPT 学会两位数加法（未见 100%）
