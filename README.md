# 斋藤《深度学习入门》练习代码

跟着《深度学习入门：基于 Python 的理论与实现》（Koki Saitoh）一章一章自己敲的代码。

**学习原则**：合上书重敲，不抄。每个文件头部记敲代码时的日期和卡点。

## 内容

| 文件 | 章节 | 内容 |
|---|---|---|
| `ch03_activation.py` | 第 3 章 | step / sigmoid / ReLU + matplotlib 画曲线 |
| `ch05_backprop.py` | 第 5 章 | 计算图反向传播：Affine / Relu / SoftmaxWithLoss + 梯度确认 |

## 运行前准备

`dataset/` 目录**不在本仓库内**（避免重复分发原书代码和大数据文件）。运行前请：

1. 从原书官方仓库下载 `dataset/` 整个目录到此处：
   https://github.com/oreilly-japan/deep-learning-from-scratch
2. 第一次运行时 `dataset/mnist.py` 会自动下载 MNIST 数据集到 `dataset/mnist.pkl`（约 55MB）

最终目录结构：

```
code/
├── ch03_activation.py
├── ch05_backprop.py
└── dataset/          ← 自己准备
    ├── __init__.py
    └── mnist.py
```

## 环境

- Python 3.x
- numpy
- matplotlib

## 致谢

参考书与配套源代码：[oreilly-japan/deep-learning-from-scratch](https://github.com/oreilly-japan/deep-learning-from-scratch)（MIT License, © 2016 Koki Saitoh）
