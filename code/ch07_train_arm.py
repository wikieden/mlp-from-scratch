"""第 7 章 · 完整训练一次：让 MLP 学会两关节机械臂的逆运动学。
讲义：mlp-basics/notes/lessons/07-train-arm.md；运行：uv run python ch07_train_arm.py
"""

import numpy as np

L1, L2 = 0.4, 0.3  # 两节手臂的长度，单位米


def fk(q):
    """正运动学：两个关节角 → 指尖位置 (x, y)。"""
    a, b = q[:, 0], q[:, 0] + q[:, 1]
    return np.c_[L1 * np.cos(a) + L2 * np.cos(b), L1 * np.sin(a) + L2 * np.sin(b)]


def make_data(n, seed, both_elbows=False):
    """随机摆 n 个姿势，算出指尖位置；输入是位置，答案是角度。"""
    rng = np.random.default_rng(seed)
    q = np.c_[rng.uniform(0, np.pi / 2, n), rng.uniform(0.3, 2.4, n)]
    if both_elbows:  # 同一个指尖位置，一半用“肘朝另一边”的姿势
        flip = rng.random(n) < 0.5
        inner = np.arctan2(L2 * np.sin(q[:, 1]), L1 + L2 * np.cos(q[:, 1]))
        q[flip] = np.c_[q[flip, 0] + 2 * inner[flip], -q[flip, 1]]
    return fk(q), q


class MLP:
    """纯 NumPy 的 MLP：隐藏层用 SiLU，输出层只加权，优化器是 Adam。"""

    def __init__(self, widths, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(widths[:-1], widths[1:])]
        self.b = [np.zeros(b) for b in widths[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.s = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, x):
        """前向，返回输出和每层的中间结果。"""
        hs, zs = [x], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = hs[-1] @ W + b
            zs.append(z)
            hs.append(z if i == len(self.W) - 1 else z / (1 + np.exp(-z)))
        return hs[-1], hs, zs

    def grads(self, x, y):
        """均方误差的梯度，从最后一层往回算。"""
        out, hs, zs = self.forward(x)
        d = 2 * (out - y) / y.size
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, hs[i].T @ d)
            gb.insert(0, d.sum(0))
            if i:
                sig = 1 / (1 + np.exp(-zs[i - 1]))
                d = (d @ self.W[i].T) * (sig + zs[i - 1] * sig * (1 - sig))
        return gW + gb

    def adam(self, grads, lr):
        """Adam：按每个参数自己的梯度大小调步长。"""
        self.t += 1
        for p, g, m, s in zip(self.W + self.b, grads, self.m, self.s):
            m += 0.1 * (g - m)
            s += 0.001 * (g * g - s)
            p -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(s / (1 - 0.999**self.t)) + 1e-8)


def tip_error_cm(net, stats, x):
    """把预测的角度放回手臂，量指尖离目标差几厘米（取平均）。"""
    mean, std = stats
    q = net.forward((x - mean) / std)[0]
    return float(100 * np.linalg.norm(fk(q) - x, axis=1).mean())


def train(x, y, epochs, seed=0, lr=3e-3, batch=64, widths=(2, 64, 64, 2), callback=None):
    """完整的训练循环：打乱、切小批、算梯度、更新；返回网络和归一化用的统计量。"""
    stats = x.mean(0), x.std(0)
    xn = (x - stats[0]) / stats[1]
    net, rng = MLP(widths, seed), np.random.default_rng(seed)
    for ep in range(epochs):
        if callback:
            callback(ep, net, stats)
        rate = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))  # 学习率慢慢降到 0
        order = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            j = order[i : i + batch]
            net.adam(net.grads(xn[j], y[j]), rate)
    if callback:
        callback(epochs, net, stats)
    return net, stats


def outside_targets(n=500, seed=9):
    """训练时没见过的区域：第一个关节转到 90° 到 135° 才够得着的位置。"""
    rng = np.random.default_rng(seed)
    return fk(np.c_[rng.uniform(np.pi / 2, 3 * np.pi / 4, n), rng.uniform(0.3, 2.4, n)])


def main():
    x_test, y_test = make_data(1000, seed=1)

    print("\n第一步 数据：指尖位置 → 关节角")
    x, y = make_data(2000, seed=0)
    print("一条样本：位置", x[0].round(3), "→ 角度", y[0].round(3))

    print("\n第二步 训练 200 轮，每 50 轮看一次没见过的 1000 个位置")
    show = lambda ep, net, st: ep % 50 == 0 and print(f"第 {ep:3d} 轮：指尖平均差 {tip_error_cm(net, st, x_test):.2f} cm")
    net, stats = train(x, y, 200, callback=show)

    print("\n第三步 数据太少会死记硬背")
    for n in (20, 200, 2000):
        xs, ys = x[:n], y[:n]
        nt, st = train(xs, ys, 200 * 2000 // n if n > 20 else 6400)
        print(f"{n:4d} 条数据：见过的 {tip_error_cm(nt, st, xs):.2f} cm，没见过的 {tip_error_cm(nt, st, x_test):.2f} cm")

    print("\n第四步 训练范围之外")
    print(f"范围内 {tip_error_cm(net, stats, x_test):.2f} cm，范围外 {tip_error_cm(net, stats, outside_targets()):.2f} cm")

    print("\n第五步 同一个位置有两种姿势时")
    xb, yb = make_data(2000, seed=0, both_elbows=True)
    nb, sb = train(xb, yb, 200)
    print(f"数据混了两种肘部朝向：指尖平均差 {tip_error_cm(nb, sb, x_test):.2f} cm")


if __name__ == "__main__":
    main()
