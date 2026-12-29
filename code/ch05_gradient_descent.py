"""第 5 章 · 训练：算损失、看梯度、拧一小步。
讲义：mlp-basics/notes/lessons/05-gradient-descent.md；运行：uv run python ch05_gradient_descent.py
"""


def loss(w, x, target):
    """损失：预测和答案差多少，取平方。"""
    return (w * x - target) ** 2


def grad(w, x, target):
    """梯度：w 增加一点点，损失变化得多快；公式是 2 × 误差 × x。"""
    return 2 * (w * x - target) * x


def step(w, x, target, lr):
    """更新一步：新 w = 旧 w − 学习率 × 梯度。"""
    return w - lr * grad(w, x, target)


def descend(w, x, target, lr, n):
    """连续更新 n 步，返回每一步的 w（含起点）。"""
    path = [w]
    for _ in range(n):
        path.append(step(path[-1], x, target, lr))
    return path


def main():
    print("\n第一步 损失：w = 3，x = 2，答案 10")
    print("输出", 3 * 2, "误差", 3 * 2 - 10, "损失", loss(3, 2, 10))

    print("\n第二步 梯度：公式和“真的动一点”对一下")
    h = 1e-4
    print("公式", grad(3, 2, 10), "动一点", round((loss(3 + h, 2, 10) - loss(3 - h, 2, 10)) / (2 * h), 4))

    print("\n第三步 更新一步，学习率 0.1")
    w = step(3, 2, 10, 0.1)
    print("新 w =", w, "输出", round(w * 2, 2), "损失", round(loss(w, 2, 10), 2))

    print("\n第四步 学习率太小、合适、太大（换一个例子：x = 1，答案 5，从 w = 0 出发）")
    for lr in (0.02, 0.3, 0.9, 1.1):
        path = descend(0.0, 1, 5, lr, 6)
        print(f"lr={lr}:", [round(p, 2) for p in path])


if __name__ == "__main__":
    main()
