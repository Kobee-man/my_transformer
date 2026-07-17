// ============================================================================
// examples/xor_mlp.cpp —— XOR MLP 端到端训练（阶段 2 里程碑）
// ============================================================================
// 用自己手写的自动微分引擎，训练一个 2 层 MLP 解决 XOR 问题：
//     输入 [0,0]->0  [0,1]->1  [1,0]->1  [1,1]->0
// XOR 是非线性可分的（单层感知机解不了），能收敛就证明：
//   前向、反向传播、梯度累加、参数更新整条链路都通了。
//
// 网络： x[4,2] --W1[2,H]+b1--> relu --W2[H,1]+b2--> pred[4,1]
// 损失： MSE(pred, target)
// 优化： 手写 SGD（这里还没有 nn 模块和 optimizer，阶段 3 才封装）。
//
// 这不是单元测试，是一个可运行的 demo。编译后直接运行看 loss 下降和最终预测。
// ============================================================================

#include "core/autograd.h"
#include "core/autograd_ops.h"

#include <cstdio>
#include <cmath>
#include <random>

using namespace ttr;

int main() {
    // ---- 数据：XOR 真值表 ----
    Tensor X = Tensor::from_data({4, 2}, {0, 0,  0, 1,  1, 0,  1, 1});
    Tensor Y = Tensor::from_data({4, 1}, {0,     1,     1,     0});

    // ---- 参数初始化（小随机数，固定种子可复现）----
    const std::size_t H = 8;   // 隐藏层宽度
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto randn = [&](const Shape& s) {
        Tensor t(s);
        float* p = t.data();
        for (std::size_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
        return t;
    };

    Variable W1(randn({2, H}), true);
    Variable b1(Tensor::zeros({H}), true);
    Variable W2(randn({H, 1}), true);
    Variable b2(Tensor::zeros({1}), true);

    Variable xin(X, false);   // 输入不需要梯度

    const float lr = 0.5f;
    const int epochs = 2000;

    printf("Start training XOR MLP (hidden width H=%zu, lr=%.2f)\n", H, lr);
    printf("-----------------------------------------------\n");

    // 手写 SGD 参数更新：p -= lr * p.grad
    auto sgd_step = [&](Variable& p) {
        float* pv = p.value().data();
        const float* pg = p.grad().data();
        std::size_t n = p.value().numel();
        for (std::size_t i = 0; i < n; ++i) pv[i] -= lr * pg[i];
    };

    for (int epoch = 0; epoch <= epochs; ++epoch) {
        // 前向：pred = relu(X@W1 + b1) @ W2 + b2
        Variable h = relu(add_bias(matmul(xin, W1), b1));
        Variable pred = add_bias(matmul(h, W2), b2);
        Variable loss = mse_loss(pred, Y);

        // 反向
        loss.backward();

        // 参数更新
        sgd_step(W1); sgd_step(b1); sgd_step(W2); sgd_step(b2);

        if (epoch % 200 == 0) {
            printf("epoch %4d   loss = %.6f\n", epoch, loss.value().data()[0]);
        }
    }

    // ---- 最终预测 ----
    printf("-----------------------------------------------\n");
    printf("final predictions:\n");
    {
        NoGradGuard ng;
        Variable h = relu(add_bias(matmul(xin, W1), b1));
        Variable pred = add_bias(matmul(h, W2), b2);
        const float* pp = pred.value().data();
        const float* yt = Y.data();
        const char* inputs[] = {"[0,0]", "[0,1]", "[1,0]", "[1,1]"};
        int correct = 0;
        for (int i = 0; i < 4; ++i) {
            float p = pp[i];
            int cls = p > 0.5f ? 1 : 0;
            int truth = (int)yt[i];
            if (cls == truth) ++correct;
            printf("  %s -> pred=%.4f  (class %d, truth %d) %s\n",
                   inputs[i], p, cls, truth, cls == truth ? "OK" : "WRONG");
        }
        printf("-----------------------------------------------\n");
        printf("accuracy: %d/4\n", correct);
        printf(correct == 4 ? "\n*** XOR learned! stage 2 milestone reached ***\n"
                            : "\n!!! not fully converged, try tuning lr/H/epochs !!!\n");
        return correct == 4 ? 0 : 1;
    }
}
