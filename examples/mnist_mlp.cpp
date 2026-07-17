// ============================================================================
// examples/mnist_mlp.cpp —— MNIST MLP 训练（阶段 3 里程碑，目标 >95%）
// ============================================================================
// 第一个真实任务。用手写框架的全部组件拼起来：
//   Module/Linear（层）+ ReLU（激活）+ CrossEntropy（损失）+ Adam（优化器）
//   + DataLoader（数据）。
//
// 网络：784 → 128 → ReLU → 10（两层 MLP）。
// 数据：MNIST 手写数字，6 万训练 + 1 万测试。
//
// 用法：确保 data/ 下有解压后的 IDX 文件（见 nn/data.h 注释）：
//   train-images-idx3-ubyte  train-labels-idx1-ubyte
//   t10k-images-idx3-ubyte   t10k-labels-idx1-ubyte
// ============================================================================

#include "nn/module.h"
#include "nn/loss.h"
#include "nn/optimizer.h"
#include "nn/data.h"
#include "core/timer.h"

#include <cstdio>
#include <string>

using namespace ttr;

// 两层 MLP：784 -> 128 -> ReLU -> 10
struct MnistMLP : Module {
    Linear fc1{784, 128, 1};
    ReLU act;
    Linear fc2{128, 10, 2};
    MnistMLP() { register_module(&fc1); register_module(&act); register_module(&fc2); }
    Variable forward(const Variable& x) override { return fc2(act(fc1(x))); }
};

// 在给定数据集上算准确率（不建图）。
static float evaluate(MnistMLP& model, const Dataset& ds, std::size_t batch) {
    NoGradGuard ng;
    DataLoader dl(ds, batch, /*shuffle=*/false);
    dl.reset();
    std::size_t correct = 0, total = 0;
    while (dl.has_next()) {
        Batch b = dl.next();
        Variable x(b.X, false);
        Variable logits = model(x);
        auto pred = argmax_rows(logits.value());
        for (std::size_t i = 0; i < pred.size(); ++i)
            if (pred[i] == b.labels[i]) ++correct;
        total += pred.size();
    }
    return 100.0f * correct / total;
}

int main(int argc, char** argv) {
    std::string dir = "data/";
    if (argc > 1) dir = argv[1];

    printf("Loading MNIST data...\n");
    Dataset train, test;
    try {
        train.X = read_idx_images(dir + "train-images-idx3-ubyte");
        train.labels = read_idx_labels(dir + "train-labels-idx1-ubyte");
        test.X = read_idx_images(dir + "t10k-images-idx3-ubyte");
        test.labels = read_idx_labels(dir + "t10k-labels-idx1-ubyte");
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
        printf("make sure the extracted MNIST IDX files are under data/.\n");
        return 1;
    }
    printf("train: %zu samples (%zu dims)   test: %zu samples\n",
           train.size(), train.feature_dim(), test.size());

    MnistMLP model;
    Adam opt(model.parameters(), /*lr=*/1e-3f);

    const std::size_t batch_size = 64;
    const int epochs = 5;
    DataLoader loader(train, batch_size, /*shuffle=*/true, /*seed=*/42);

    printf("\nStart training (2-layer MLP 784->128->10, Adam lr=1e-3, batch=%zu, %d epochs)\n",
           batch_size, epochs);
    printf("=====================================================\n");

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        ScopedTimer timer("epoch " + std::to_string(epoch));
        loader.reset();
        double running_loss = 0.0;
        int steps = 0;
        while (loader.has_next()) {
            Batch b = loader.next();
            Variable x(b.X, false);

            Variable logits = model(x);
            Variable loss = cross_entropy(logits, b.labels);

            opt.zero_grad();
            loss.backward();
            opt.step();

            running_loss += loss.value().data()[0];
            ++steps;
        }
        float train_acc = evaluate(model, train, 1000);
        float test_acc = evaluate(model, test, 1000);
        printf("epoch %d  avg_loss=%.4f  train_acc=%.2f%%  test_acc=%.2f%%\n",
               epoch, running_loss / steps, train_acc, test_acc);
    }

    printf("=====================================================\n");
    float final_acc = evaluate(model, test, 1000);
    printf("final test accuracy: %.2f%%\n", final_acc);

    // 存 checkpoint
    save_params(dir + "mnist_mlp.ckpt", model.parameters());
    printf("model saved to %smnist_mlp.ckpt\n", dir.c_str());

    if (final_acc >= 95.0f) {
        printf("\n*** test accuracy >= 95%%, stage 3 milestone reached! ***\n");
        return 0;
    } else {
        printf("\n!!! below 95%%, try tuning epochs/lr/hidden width !!!\n");
        return 1;
    }
}
