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
  gemm_cl.h          GPU GEMM：tiled（golden）+ 寄存器分块（高性能）两版 kernel + host 封装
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

**性能：两版 GPU kernel vs CPU**（本机实测，纯计算 GFLOP/s，数据常驻显存）：

| 尺寸 | CPU(AVX2+MT) | GPU 朴素 tiled | GPU 寄存器分块 | reg/CPU |
|---|---|---|---|---|
| 128³ | 83.2 | 148.2 | 127.9 | 1.5× |
| 256³ | 289.3 | 277.8 | 641.6 | 2.2× |
| 512³ | 422.7 | 318.2 | 1838.6 | 4.3× |
| 1024³ | 429.8 | 278.0 | 2220.3 | 5.2× |
| 2048³ | 342.4 | 410.3 | **3290.8** | **9.6×** |

**优化：寄存器分块把 GPU 从 ~430 → 3291 GFLOP/s（2048³，7.7× 提升）。**
朴素 tiled 每线程只算 1 个输出、访存受限；寄存器分块让每线程算 8×8 microtile，
把 A/B 值缓存到寄存器做外积累加，计算访存比从 ~1 提到 ~4。矩阵越大摊得越好
（2048³ 到 9.6× CPU）。3.3 TFLOP/s ≈ 4060 理论峰值(~15T)的 22%——手写 kernel 不借
厂商库能到这个水平已经不错。

## 诚实的结论（三个真实教训）

**1. 端到端受 PCIe 传输拖累。**
GPU 每次调用要把 A、B 传上显存、结果传回。中小矩阵时这段传输盖过算力优势
（早期实测端到端常低于 CPU）。GPU 划算的前提是**数据留在显存连续算多步**（整个网络
前向反向都在 GPU 上），而非单算子来回搬——这正是"设备张量"抽象存在的理由。

**2. kernel 质量决定一切：朴素 → 寄存器分块 = 7.7×。**
同一块 4060，只改 kernel 写法（每线程 1 输出 → 8×8 microtile + 寄存器复用），
纯计算从 430 冲到 3291 GFLOP/s。和 CPU 侧"朴素 GEMM → 分块 SIMD 微内核"是同一个道理：
**提高计算访存比**。GPU 也要"先做对再做快"——tiled 版是 golden，reg 版对拍它一致后提速。

**3. GPU 不是无脑加速。**
朴素 tiled 版有些尺寸还比 CPU 慢（512³/1024³）；要真正超越 CPU 一个数量级，
既要好的 kernel（寄存器分块）又要避开传输瓶颈（数据常驻）。两者缺一不可。

**一句话**：零安装点亮 4060、手写 kernel 对拍一致、寄存器分块冲到 3.3 TFLOP/s（9.6× CPU），
同时用数据说清了传输开销与 kernel 质量如何共同决定成败——这就是最好的学习。

## 下一步（可选）

- float4 向量化载入 + double-buffering，进一步逼近理论峰值。
- "设备张量"抽象：张量常驻显存，多算子链式执行，摊薄传输。
- 把 GPU GEMM 接进 attention / 投影，跑一个全 GPU 的前向。
