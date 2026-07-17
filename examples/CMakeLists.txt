# ============================================================================
# examples/ 的构建配置 —— 端到端可运行示例
# ============================================================================
# 每个阶段的里程碑 demo 放这里，编译成独立可执行文件。

add_executable(xor_mlp xor_mlp.cpp)     # 阶段 2 里程碑：XOR MLP 端到端训练
add_executable(mnist_mlp mnist_mlp.cpp) # 阶段 3 里程碑：MNIST MLP 训练 (>95%)
add_executable(mnist_cnn mnist_cnn.cpp) # 阶段 4 里程碑：LeNet CNN 训练 (>98%)
add_executable(char_rnn char_rnn.cpp)   # 阶段 5 里程碑：char-RNN (LSTM) 生成文本
add_executable(tiny_gpt tiny_gpt.cpp)   # 阶段 6 里程碑：tiny-GPT (Transformer) 生成文本
add_executable(arithmetic arithmetic.cpp) # 推理任务：GPT 学两位数加法（泛化到没见过的数）
