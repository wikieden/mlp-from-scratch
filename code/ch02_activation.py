"""第 2 章 · 为什么一定要有激活函数：没有它，多层等于一层。
讲义：mlp-basics/notes/lessons/02-activation.md；运行：uv run python ch02_activation.py
"""

import numpy as np

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0], dtype=float)


def relu(z):
    """ReLU：负数变 0，正数不变。"""
    return np.maximum(0, z)


def silu(z):
    """SiLU：z 乘以 sigmoid(z)，像圆角版的 ReLU。"""
    return z / (1 + np.exp(-z))


def two_linear(x):
    """两层都不加激活：先 3x + 1，再 2h + 4。"""
    return 2 * (3 * x + 1) + 4


def best_line_xor():
    """用一条加权求和（含偏置）去拟合异或，返回最小二乘的预测。"""
    A = np.c_[XOR_X, np.ones(4)]
    return A @ np.linalg.lstsq(A, XOR_Y, rcond=None)[0]


def relu_xor(x):
    """两个 ReLU 就能算异或：h1 = ReLU(x1+x2)，h2 = ReLU(x1+x2−1)，y = h1 − 2h2。"""
    s = x.sum(axis=-1)
    return relu(s) - 2 * relu(s - 1)


def relu_curve(f, lo, hi, n_units, x):
    """用 n_units 个 ReLU 把曲线 f 拼成折线：每个 ReLU 负责一次转弯。"""
    knots = np.linspace(lo, hi, n_units + 1)
    slopes = np.diff(f(knots)) / np.diff(knots)
    turns = np.diff(slopes, prepend=0.0)  # 每个折点处斜率改变多少，就是那个 ReLU 的输出权重
    return f(lo) + sum(t * relu(x - k) for t, k in zip(turns, knots[:-1]))


def main():
    print("\n第一步 两层加权求和，合并后还是一层")
    for x in (0, 1, 2):
        print(f"x={x}: 两层 {two_linear(x)}，一层 6x+6 = {6 * x + 6}")

    print("\n第二步 异或：一条加权求和做不到")
    print("最好的预测：", best_line_xor().round(3), "正确答案：", XOR_Y)

    print("\n第三步 加两个 ReLU 就做到了")
    print("预测：", relu_xor(XOR_X))

    print("\n第四步 ReLU 越多，折线越贴近曲线（sin，0 到 2π）")
    x = np.linspace(0, 2 * np.pi, 1001)
    for n in (2, 4, 8, 16, 32):
        err = np.abs(relu_curve(np.sin, 0, 2 * np.pi, n, x) - np.sin(x)).max()
        print(f"{n:2d} 个 ReLU：最大误差 {err:.3f}")

    print("\n第五步 几种激活函数")
    z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    print("z   ", z)
    print("ReLU", relu(z))
    print("SiLU", silu(z).round(3))
    print("tanh", np.tanh(z).round(3))


if __name__ == "__main__":
    main()
