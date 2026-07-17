// ============================================================================
// examples/mnist_cnn.cpp —— LeNet 风格 CNN 训练 MNIST（阶段 4 里程碑，>98%）
// ============================================================================
// 用手写框架的全部 CNN 组件搭一个 LeNet 风格网络：
//   输入 [N,1,28,28]
//   Conv(1->6, 5x5, pad2) -> ReLU -> MaxPool2 -> [N,6,14,14]
//   Conv(6->16,5x5)       -> ReLU -> MaxPool2 -> [N,16,5,5]
//   Flatten -> FC(400->120) -> ReLU -> FC(120->84) -> ReLU -> FC(84->10)
//
// 卷积全部走 im2col + 优化 GEMM。用 CrossEntropy + Adam 训练。
// ============================================================================

#include "nn/module.h"
#include "nn/conv_layers.h"
#include "nn/loss.h"
#include "nn/optimizer.h"
#include "nn/data.h"
#include "core/timer.h"

#include <cstdio>
#include <string>

using namespace ttr;

struct LeNet : Module {
    Conv2d c1{1, 6, 5, 1, 2, 1};    // 28x28 -> 28x28 (pad2)
    MaxPool2d p1{2, 2};             // -> 14x14
    Conv2d c2{6, 16, 5, 1, 0, 2};   // 14x14 -> 10x10
    MaxPool2d p2{2, 2};             // -> 5x5
    Flatten fl;
    Linear f1{16 * 5 * 5, 120, 3};
    Linear f2{120, 84, 4};
    Linear f3{84, 10, 5};
    ReLU relu;

    LeNet() {
        register_module(&c1); register_module(&c2);
        register_module(&f1); register_module(&f2); register_module(&f3);
    }

    Variable forward(const Variable& x) override {
        Variable h = p1(relu(c1(x)));
        h = p2(relu(c2(h)));
        h = fl(h);
        h = relu(f1(h));
        h = relu(f2(h));
        return f3(h);
    }
};

// 把 [B,784] 的 batch reshape 成 [B,1,28,28]
static Variable to_image(const Tensor& flat) {
    std::size_t B = flat.shape()[0];
    Tensor img = reshape(contiguous(flat), {B, 1, 28, 28});
    return Variable(img, false);
}

static float evaluate(LeNet& model, const Dataset& ds, std::size_t batch, std::size_t max_samples) {
    NoGradGuard ng;
    DataLoader dl(ds, batch, false);
    dl.reset();
    std::size_t correct = 0, total = 0;
    while (dl.has_next() && total < max_samples) {
        Batch b = dl.next();
        Variable x = to_image(b.X);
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

    printf("Loading MNIST...\n");
    Dataset train, test;
    try {
        train.X = read_idx_images(dir + "train-images-idx3-ubyte");
        train.labels = read_idx_labels(dir + "train-labels-idx1-ubyte");
        test.X = read_idx_images(dir + "t10k-images-idx3-ubyte");
        test.labels = read_idx_labels(dir + "t10k-labels-idx1-ubyte");
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
        return 1;
    }
    printf("train %zu, test %zu\n", train.size(), test.size());

    LeNet model;
    Adam opt(model.parameters(), 1e-3f);

    const std::size_t batch_size = 64;
    const int epochs = 3;
    DataLoader loader(train, batch_size, true, 42);

    printf("\nTraining LeNet (Conv+Pool+FC, Adam lr=1e-3, batch=%zu, %d epochs)\n",
           batch_size, epochs);
    printf("conv via im2col + optimized GEMM\n");
    printf("=====================================================\n");

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        ScopedTimer timer("epoch " + std::to_string(epoch));
        loader.reset();
        double running = 0.0;
        int steps = 0;
        while (loader.has_next()) {
            Batch b = loader.next();
            Variable x = to_image(b.X);
            Variable logits = model(x);
            Variable loss = cross_entropy(logits, b.labels);
            opt.zero_grad();
            loss.backward();
            opt.step();
            running += loss.value().data()[0];
            ++steps;
            if (steps % 200 == 0)
                printf("  epoch %d step %d/%zu  loss=%.4f\n",
                       epoch, steps, loader.num_batches(), running / steps);
        }
        // 评估用子集（CNN 较慢，测 2000 个够代表）
        float test_acc = evaluate(model, test, 200, 2000);
        printf("epoch %d done  avg_loss=%.4f  test_acc(2k)=%.2f%%\n",
               epoch, running / steps, test_acc);
    }

    printf("=====================================================\n");
    float final_acc = evaluate(model, test, 200, 10000);
    printf("final test accuracy (full): %.2f%%\n", final_acc);
    save_params(dir + "mnist_cnn.ckpt", model.parameters());

    if (final_acc >= 98.0f) {
        printf("\n*** test accuracy >= 98%%, stage 4 milestone reached! ***\n");
        return 0;
    } else {
        printf("\n(below 98%%, try more epochs)\n");
        return 1;
    }
}
