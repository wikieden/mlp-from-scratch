"""第 4 章 · 数参数、数计算量：相邻两层宽度的乘积说了算。
讲义：mlp-basics/notes/lessons/04-parameters.md；运行：uv run python ch04_parameters.py
"""


def layer_params(n_in, n_out):
    """一层的参数 = 输入个数 × 输出个数（权重）+ 输出个数（偏置）。"""
    return n_in * n_out + n_out


def mlp_params(widths):
    """整个 MLP 的参数：相邻两层一对一对地加起来；widths 含输入和输出。"""
    return sum(layer_params(a, b) for a, b in zip(widths[:-1], widths[1:]))


def mlp_mults(widths):
    """跑一次要做多少次乘法：等于权重的个数（偏置只做加法）。"""
    return sum(a * b for a, b in zip(widths[:-1], widths[1:]))


ARM = [73, 128, 7]
ARM_DEEP = [73, 128, 128, 7]
SONIC_DECODER = [1026, 4096, 4096, 2048, 2048, 1024, 1024, 512, 512, 33]


def main():
    print("\n第一步 一层一层数：73 → 128 → 7")
    for a, b in zip(ARM[:-1], ARM[1:]):
        print(f"{a} → {b}: {a}×{b} + {b} = {layer_params(a, b):,}")
    print("合计", f"{mlp_params(ARM):,}")

    print("\n第二步 加深一层：73 → 128 → 128 → 7")
    print("新增的 128 → 128 =", f"{layer_params(128, 128):,}", "合计", f"{mlp_params(ARM_DEEP):,}")

    print("\n第三步 加宽一倍：参数怎么涨")
    for w in (128, 256, 512):
        print(f"73 → {w} → {w} → 7: 中间层 {layer_params(w, w):,}，合计 {mlp_params([73, w, w, 7]):,}")

    print("\n第四步 SuperSONIC 控制解码器")
    total = mlp_params(SONIC_DECODER)
    for a, b in zip(SONIC_DECODER[:-1], SONIC_DECODER[1:]):
        print(f"{a:>4} → {b:<4}: {layer_params(a, b):>10,}  {layer_params(a, b) / total:6.1%}")
    print("合计", f"{total:,}")

    print("\n第五步 计算量和显存")
    m = mlp_mults(SONIC_DECODER)
    print(f"跑一次 {m / 1e6:.1f} 百万次乘法；50 Hz 时每秒 {m * 50 / 1e9:.2f} 十亿次")
    print(f"参数存成 float32（每个 4 字节）：{total * 4 / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
