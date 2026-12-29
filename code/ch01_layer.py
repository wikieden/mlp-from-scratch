"""第 1 章 · 一层 MLP：加权求和 + 激活。
讲义：mlp-basics/notes/lessons/01-layer.md；运行：uv run python ch01_layer.py
"""

import numpy as np


def relu(z):
    """ReLU：负数变 0，正数不变。"""
    return np.maximum(0, z)


def neuron(x, w, b):
    """一个神经元（一位评委）：先加权求和加偏置，再过 ReLU；返回 (z, h)。"""
    z = float(np.dot(w, x) + b)
    return z, float(relu(z))


def layer(x, W, b):
    """一层：W 的每一行是一位评委的权重，一次矩阵乘法算完全部评委。"""
    return relu(W @ x + b)


def main():
    x = np.array([1.0, 2.0])
    W = np.array([[1.0, 1.0], [1.0, -1.0]])
    v = np.array([2.0, 5.0])

    print("\n第一步 一个神经元")
    print("评委 1：z, h =", neuron(x, W[0], 0.0))
    print("评委 2：z, h =", neuron(x, W[1], 0.0))

    print("\n第二步 偏置：把评委 2 的偏置从 0 改成 1.5")
    print("评委 2：z, h =", neuron(x, W[1], 1.5))

    print("\n第三步 写成矩阵：两位评委一次算完")
    h = layer(x, W, np.zeros(2))
    print("W 的形状", W.shape, "x 的形状", x.shape, "→ h =", h)

    print("\n第四步 输出层：只加权，不过激活")
    print("y = 2×3 + 5×0 =", v @ h)


if __name__ == "__main__":
    main()
