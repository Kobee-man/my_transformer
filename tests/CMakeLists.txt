# ============================================================================
# tests/ 的构建配置
# ============================================================================
# 策略：doctest_main.cpp 单独编译一次（含 doctest 32 万行实现），
#       所有 test_*.cpp 只 #include 声明。它们一起链接成一个测试可执行文件。
#
# 随着阶段推进，新增测试文件时，把它加到下面的 TEST_SOURCES 列表即可。
# ============================================================================

set(TEST_SOURCES
    doctest_main.cpp        # doctest 实现 + main（只编译一次）
    test_sanity.cpp         # 阶段 0：工具链冒烟测试
    test_allocator.cpp      # 阶段 0：对齐分配器测试
    test_simd.cpp           # 阶段 0：SIMD 抽象层 (f32x8) 测试
    test_timer.cpp          # 阶段 0：计时与 benchmark 工具测试
    test_threadpool.cpp     # 阶段 0：线程池 + parallel_for 测试
    test_tensor.cpp         # 阶段 1：Tensor 核心测试
    test_tensor_shape.cpp   # 阶段 1：形状操作 (reshape/transpose/contiguous) 测试
    test_elementwise.cpp    # 阶段 1：逐元素运算 (add/sub/mul/div/relu/exp/log) 测试
    test_broadcast.cpp      # 阶段 1：广播语义 (NumPy-style broadcast) 测试
    test_reduce.cpp         # 阶段 1：规约运算 (sum/max/mean, 全局与沿轴) 测试
    test_autograd.cpp       # 阶段 2：自动微分机制 (add/mul/sum + backward) 测试
    test_grad_check.cpp     # 阶段 2：数值梯度检查工具测试
    test_autograd_ops.cpp   # 阶段 2：matmul/add_bias/relu/mse 梯度检查
    test_module.cpp         # 阶段 3：Module 基类 + Linear 层测试
    test_loss.cpp           # 阶段 3：CrossEntropy 损失测试
    test_optimizer.cpp      # 阶段 3：优化器 SGD / Adam 测试
    test_data.cpp           # 阶段 3：DataLoader + 序列化测试
    test_gemm.cpp           # 阶段 4：优化 GEMM 正确性对拍
    test_conv.cpp           # 阶段 4：Conv2d (im2col+GEMM) 前向/反向测试
    test_pooling.cpp        # 阶段 4：MaxPool / AvgPool 测试
    test_batchnorm.cpp      # 阶段 4：BatchNorm1d 前向/反向测试
    test_rnn_ops.cpp        # 阶段 5：tanh/sigmoid/sub/slice/concat 梯度检查
    test_rnn_cells.cpp      # 阶段 5：RNN/LSTM/GRU cell + BPTT 梯度检查
    test_transformer_ops.cpp # 阶段 6：softmax/scale/transpose/reshape/mask + 注意力梯度检查
    test_transformer_layers.cpp # 阶段 6：MHA/FFN/LayerNorm/TransformerBlock 组装 + 梯度检查
    test_flash_attention.cpp # 阶段 6：Flash-Attention 对拍朴素版
    test_seq_data.cpp       # 基础设施：序列数据工具（padding/mask/loader）
    # 后续阶段追加：
    #   test_simd.cpp
    #   test_tensor.cpp
    #   ...
)

add_executable(run_tests ${TEST_SOURCES})

# 把测试可执行文件注册给 ctest
add_test(NAME run_tests COMMAND run_tests)
