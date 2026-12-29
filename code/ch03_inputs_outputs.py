"""第 3 章 · 输入怎么拼、输出怎么用：固定长度、历史、归一化、动作缩放。
讲义：mlp-basics/notes/lessons/03-inputs-outputs.md；运行：uv run python ch03_inputs_outputs.py
"""

from collections import deque

import numpy as np


class HistoryObs:
    """把最近 n_steps 步的角度、角速度和一个目标位置拼成一条固定长度的向量。"""

    def __init__(self, n_steps):
        self.buf = deque(maxlen=n_steps)

    def reset(self, q, qd):
        """刚启动时没有历史，用第一帧填满。"""
        for _ in range(self.buf.maxlen):
            self.buf.append(np.r_[q, qd])

    def step(self, q, qd, target):
        """放进新的一帧，最旧的一帧自动挤出去；目标只拼一次。"""
        self.buf.append(np.r_[q, qd])
        return np.concatenate([*self.buf, target])


def normalize(x, mean, std):
    """归一化：减平均值，除以标准差，让每个输入都在差不多的范围里。"""
    return (x - mean) / std


def action_to_target(a, q_default, scale, lo, hi):
    """网络输出 → 关节目标：默认姿势 + 缩放 × 输出，再夹到关节限位内。"""
    return np.clip(q_default + scale * a, lo, hi)


def main():
    print("\n第一步 数输入：7 关节机械臂，5 步历史 + 目标位置")
    obs = HistoryObs(5)
    obs.reset(np.zeros(7), np.zeros(7))
    x = obs.step(np.full(7, 0.1), np.full(7, 0.5), np.array([0.4, 0.0, 0.3]))
    print("(7 + 7) × 5 + 3 =", x.size)

    print("\n第二步 SuperSONIC：每步 93 个，10 步历史，再加两种 token")
    per_step = 29 + 29 + 29 + 3 + 3
    print("每步", per_step, "→ 10 步", per_step * 10, "→ 加 64 + 32 =", per_step * 10 + 64 + 32)

    print("\n第三步 只看角度时，两帧才能看出方向")
    print("0.50 → 0.52，间隔 0.02 秒：速度 =", round((0.52 - 0.50) / 0.02, 3), "rad/s")
    print("0.54 → 0.52，间隔 0.02 秒：速度 =", round((0.52 - 0.54) / 0.02, 3), "rad/s")

    print("\n第四步 归一化")
    raw = np.array([0.6, 9.0])
    print("角度 0.6、角速度 9 →", normalize(raw, np.array([0.2, 1.0]), np.array([0.4, 4.0])))

    print("\n第五步 输出变成关节目标")
    print("a = 0.8 →", action_to_target(0.8, 0.3, 0.25, -1.0, 1.0), "；a = 6 →", action_to_target(6, 0.3, 0.25, -1.0, 1.0))


if __name__ == "__main__":
    main()
