# GPU 分支（OpenCL）

> 实验性分支 `gpu-opencl`：用 OpenCL 点亮 GPU，和 CPU 版对比。
> **独立于主干**——主干 `main` 保持零依赖、纯 CPU、"看清底层"的初衷不变；
> 这个分支探索 GPU 加速，成不成都不影响主干。

## 为什么是 OpenCL + 动态加载

- 机器有一块 RTX 4060（8GB），但没装 CUDA Toolkit，且 MinGW g++ 编不了 CUDA。
- 系统自带 `OpenCL.dll`（随 NVIDIA 驱动来），OpenCL 是跨厂商标准。
- **关键做法：运行时 `LoadLibrary("OpenCL.dll")` + `GetProcAddress` 动态拿函数指针**，
  自己声明用到的 OpenCL 类型/函数签名——**不需要 cl.h、不需要 OpenCL.lib、零安装**。
  延续了主干"零依赖、自己声明"的一贯风格。

## 文件

```
gpu/
  probe_opencl.cpp   可行性探针：枚举平台/设备（第一步验证）
  cl_runtime.h       OpenCL 封装：动态加载 + Device/Buffer/Program/Kernel 的 RAII
  gemm_cl.h          GPU GEMM：tiled kernel（local memory 分块）+ host 封装
  test_gemm_cl.cpp   对拍 CPU matmul2d，验证正确性
  bench_gemm_cl.cpp  GPU vs CPU GEMM 性能对比
```

## 编译 & 运行

不进 CMake（主干构建保持纯净），直接用 g++：

```bash
# 探针
g++ -O2 -std=c++17 gpu/probe_opencl.cpp -o gpu/probe_opencl.exe && ./gpu/probe_opencl.exe

# 正确性对拍
g++ -O2 -std=c++17 -I. gpu/test_gemm_cl.cpp -o gpu/test_gemm_cl.exe && ./gpu/test_gemm_cl.exe

# 性能对比（Release）
g++ -O3 -mavx2 -mfma -std=c++17 -I. gpu/bench_gemm_cl.cpp -o gpu/bench_gemm_cl.exe && ./gpu/bench_gemm_cl.exe
```

## 结果

**探针**：成功枚举到 `NVIDIA GeForce RTX 4060 Laptop GPU`（8GB, 24 CU, 1890 MHz）。

**正确性**：GPU GEMM 与 CPU `matmul2d` 对拍，多种尺寸（含非 16 倍数边界）max_rel ~1e-6，一致。

**性能**（本机实测，GFLOP/s）：

| 尺寸 | CPU(AVX2+MT) | GPU 纯计算 | GPU 端到端(含传输) | 纯计算加速比 |
|---|---|---|---|---|
| 128³ | 82.6 | 147.2 | 11.9 | 1.8× |
| 256³ | 128.4 | 277.5 | 63.4 | 2.2× |
| 512³ | 414.9 | 316.3 | 137.5 | 0.8× |
| 1024³ | 448.1 | 428.1 | 189.7 | 1.0× |
| 2048³ | 342.0 | 418.4 | 346.0 | 1.2× |

## 诚实的结论（两个真实教训）

**1. 端到端常常比 CPU 慢——PCIe 传输是隐形杀手。**
GPU 每次调用都要把 A、B 传上显存、结果传回，这段 PCIe 传输在中小矩阵上盖过了算力优势。
端到端列（含传输）普遍低于 CPU。真实系统里 GPU 划算的前提是**数据留在显存里连续算多步**
（整个网络前向反向都在 GPU 上），而不是单个算子来回搬——这正是为什么框架要有"设备"概念、
把张量常驻 GPU。

**2. 这个 tiled kernel 远没榨干 4060。**
4060 理论算力约 15 TFLOP/s，这里纯计算只到 ~430 GFLOP/s——因为 kernel 太朴素：
每个线程只算 C 的一个元素、无寄存器分块、无向量化载入，是访存瓶颈。
和 CPU 侧一样，GPU 也要"先做对再做快"：tiled 版是 golden，真正的高性能要靠
**寄存器分块（每线程算 microtile）+ float4 向量化 + 更大 work-group**。这是下一步优化点。

**一句话**：GPU 分支证明了「零安装点亮 4060、写对 GPU kernel」完全可行，也用数据说清了
「GPU 不是无脑加速」——传输开销和 kernel 质量同样决定成败。这本身就是最好的学习。

## 下一步（可选）

- 寄存器分块 + float4 的高性能 GEMM kernel（冲更高 GFLOP/s）。
- "设备张量"抽象：张量常驻显存，多算子链式执行，摊薄传输。
- 把 GPU GEMM 接进 attention / 投影，跑一个全 GPU 的前向。
