"""第 8 章 · 真实机器人里的 MLP：SuperSONIC 全身控制器逐块拆开。
讲义：mlp-basics/notes/lessons/08-supersonic.md；运行：uv run python ch08_supersonic.py
"""

import numpy as np

MODULES = {  # 论文表 27：输入 → 隐藏层 → 输出
    "机器人动作编码器": [640, 2048, 1024, 512, 512, 64],
    "人体动作编码器": [840, 2048, 1024, 512, 512, 64],
    "意图编码器": [784, 512, 256, 128, 32],
    "控制解码器": [1026, 4096, 4096, 2048, 2048, 1024, 1024, 512, 512, 33],
    "动作重建解码器（只在训练用）": [64, 2048, 1024, 512, 512, 640],
    "意图重建解码器（只在训练用）": [32, 128, 256, 512, 782],
}
CRITIC = [2283, 4096, 4096, 2048, 2048, 1024, 1024, 512, 512, 1]


def mlp_params(widths):
    """每层 = 输入 × 输出 + 输出，再加起来。"""
    return sum(a * b + b for a, b in zip(widths[:-1], widths[1:]))


def silu(z):
    """SiLU 激活，SuperSONIC 所有隐藏层都用它。"""
    return z / (1 + np.exp(-z))


def run_decoder(motion_token, intention_token, proprio, widths, seed=0):
    """按真实尺寸跑一遍控制解码器；权重是随机的，只看形状。"""
    rng = np.random.default_rng(seed)
    h = np.concatenate([motion_token, intention_token, proprio]).astype(np.float32)
    shapes = [h.size]
    for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
        W = rng.normal(0, np.sqrt(1 / a), (b, a)).astype(np.float32)
        h = W @ h
        if i < len(widths) - 2:
            h = silu(h)
        shapes.append(h.size)
    return h, shapes


def gaussian_push(mean, std, action, advantage, lr):
    """策略梯度的最小例子：动作比预期好，就把平均值往它那边挪。"""
    return mean + lr * advantage * (action - mean) / std**2


def main():
    print("\n第一步 各模块的参数")
    for name, w in MODULES.items():
        print(f"{name}: {mlp_params(w) / 1e6:.2f} M")
    total = sum(mlp_params(w) for w in MODULES.values())
    deploy = sum(mlp_params(w) for n, w in MODULES.items() if "只在训练用" not in n)
    print(f"全部 {total / 1e6:.1f} M（论文 50.9 M）；去掉两个重建解码器 {deploy / 1e6:.1f} M（论文 47.0 M）")
    print(f"每个任务的评论家 {mlp_params(CRITIC) / 1e6:.1f} M（论文 42.7 M）")

    print("\n第二步 数据流过控制解码器")
    out, shapes = run_decoder(np.zeros(64), np.zeros(32), np.ones(930), MODULES["控制解码器"])
    print(" → ".join(map(str, shapes)))

    print("\n第三步 强化学习怎么给 MLP 打分：一个关节的小例子")
    print("平均 0.30，试了 0.35，比预期好（+1）→", round(gaussian_push(0.30, 0.05, 0.35, 1.0, 0.001), 4))
    print("平均 0.30，试了 0.35，比预期差（−1）→", round(gaussian_push(0.30, 0.05, 0.35, -1.0, 0.001), 4))


if __name__ == "__main__":
    main()
