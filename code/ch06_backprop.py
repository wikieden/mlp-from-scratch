"""第 6 章 · 反向传播：多层网络里，每个权重该负多少责任。
讲义：mlp-basics/notes/lessons/06-backprop.md；运行：uv run python ch06_backprop.py
"""

import numpy as np


def start():
    """第 1 章那个小网络：2 个输入 → 2 个隐藏 → 1 个输出，偏置都从 0 开始。"""
    return {
        "W": np.array([[1.0, 1.0], [1.0, -1.0]]),
        "b": np.zeros(2),
        "v": np.array([2.0, 5.0]),
        "c": 0.0,
    }


def forward(p, x):
    """前向：算出输出，并把中间结果 z、h 记下来。"""
    z = p["W"] @ x + p["b"]
    h = np.maximum(0, z)
    return p["v"] @ h + p["c"], z, h


def backward(p, x, target):
    """反向：从损失往回，一层层把责任乘回去，得到每个参数的梯度。"""
    y, z, h = forward(p, x)
    dy = 2 * (y - target)  # 输出多 1，损失变多少
    dh = dy * p["v"]  # 沿着输出权重分给两位评委
    dz = dh * (z > 0)  # ReLU 关着的那位不负责
    return {"W": np.outer(dz, x), "b": dz, "v": dy * h, "c": dy}


def numeric_grad(p, x, target, name, eps=1e-5):
    """梯度检查：把某个参数真的动一点，看损失变多少。"""
    base = np.array(p[name], dtype=float)
    g = np.zeros_like(base)
    for i in np.ndindex(base.shape):
        out = []
        for s in (eps, -eps):
            q = dict(p)
            a = base.copy()
            a[i] += s
            q[name] = a
            out.append((forward(q, x)[0] - target) ** 2)
        g[i] = (out[0] - out[1]) / (2 * eps)
    return g


def update(p, g, lr):
    """所有参数同时各挪一小步。"""
    return {k: p[k] - lr * g[k] for k in p}


def main():
    x, target = np.array([1.0, 2.0]), 10.0
    p = start()

    print("\n第一步 前向")
    y, z, h = forward(p, x)
    print("z =", z, "h =", h, "y =", y, "损失 =", (y - target) ** 2)

    print("\n第二步 反向")
    g = backward(p, x, target)
    for k in ("c", "v", "b", "W"):
        print(f"对 {k} 的梯度：", (np.array(g[k]) + 0.0).tolist())

    print("\n第三步 梯度检查")
    print("真的动一点，对 v 的梯度：", numeric_grad(p, x, target, "v").round(4))
    print("真的动一点，对 b 的梯度：", numeric_grad(p, x, target, "b").round(4))

    print("\n第四步 全部参数一起更新，学习率 0.01")
    q = update(p, g, 0.01)
    y2 = forward(q, x)[0]
    print("W =", q["W"].round(3).tolist(), "b =", q["b"].round(3), "v =", q["v"].round(3), "c =", round(q["c"], 3))
    print("新输出", round(y2, 3), "新损失", round((y2 - target) ** 2, 3))


if __name__ == "__main__":
    main()
