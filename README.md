# 从零读懂 MLP

**在线阅读：<https://wikieden.github.io/mlp-from-scratch/>** · [讲义目录](https://wikieden.github.io/mlp-from-scratch/lessons/index.html) · [全部动画](https://wikieden.github.io/mlp-from-scratch/animations/index.html) · [复习卡片](https://wikieden.github.io/mlp-from-scratch/review.html) · [全部讲义书](https://wikieden.github.io/ai-books/)

> 8 章 · 8 个动画（GIF + 可交互页面）· 21 张静态图 · 16 张复习卡片 · 从一个神经元讲到 SuperSONIC 的 5,090 万参数控制器

## 这本书讲什么

从"加权求和，再过一道门"讲起，一步步走到完整的训练，最后拆开一个真实人形机器人的控制器，看它是不是真的只用了这些东西。

- **适合谁**：会加减乘除就能开始；用到的数学在那一章现场补。
- **读完能做什么**：看到 `1026 → 4096 → … → 33` 能说出每个数的意思，会算参数量；能手算一次反向传播；能自己训练一个小 MLP，并知道它什么时候会失灵。
- **怎么读**：按章顺序读。每章先看讲解和动画，再自己做练习，最后用复习卡片隔几天考自己。

## 讲解的特点

- **一次一小步**：每个概念按"白话类比 → 公式（怎么读）→ 小数字亲手算一遍"讲。
- **两个例子贯穿全书**：7 关节机械臂（小，能手算）和 SuperSONIC（大，是真的）。
- **数字都跑过**：讲义里的数由 `solutions/chapter-code/` 算出，并有测试核对；第 7 章的图和动画来自真实训练。
- **对照原文**：讲到 SuperSONIC 的地方标本地文本行号（如 SS L5578）。
- **保留真实的学习过程**：练习与作答记录里是学习时的原话和点评；没作答的题不给答案。
- **每章收尾有口诀**：全部口诀汇总在本页末尾。

## 示例动画

| | | |
|---|---|---|
| ![](https://wikieden.github.io/mlp-from-scratch/animations/02-activation.gif) | ![](https://wikieden.github.io/mlp-from-scratch/animations/03-inputs-outputs.gif) | ![](https://wikieden.github.io/mlp-from-scratch/animations/04-parameters.gif) |
| **2 · 折线拼曲线** 每个 ReLU 负责一次转弯 · [讲义](https://wikieden.github.io/mlp-from-scratch/lessons/02-activation.html) · [▶ 交互](https://wikieden.github.io/mlp-from-scratch/animations/02-activation.html) | **3 · 历史窗口** 窗口往前滑，长度不变 · [讲义](https://wikieden.github.io/mlp-from-scratch/lessons/03-inputs-outputs.html) · [▶ 交互](https://wikieden.github.io/mlp-from-scratch/animations/03-inputs-outputs.html) | **4 · 参数就是面积** 加宽一倍，中间块变 4 倍 · [讲义](https://wikieden.github.io/mlp-from-scratch/lessons/04-parameters.html) · [▶ 交互](https://wikieden.github.io/mlp-from-scratch/animations/04-parameters.html) |
| ![](https://wikieden.github.io/mlp-from-scratch/animations/05-gradient-descent.gif) | ![](https://wikieden.github.io/mlp-from-scratch/animations/06-backprop.gif) | ![](https://wikieden.github.io/mlp-from-scratch/animations/07-train-arm.gif) |
| **5 · 小球下山** 学习率决定步子 · [讲义](https://wikieden.github.io/mlp-from-scratch/lessons/05-gradient-descent.html) · [▶ 交互](https://wikieden.github.io/mlp-from-scratch/animations/05-gradient-descent.html) | **6 · 往回分责任** 每个权重分到多少 · [讲义](https://wikieden.github.io/mlp-from-scratch/lessons/06-backprop.html) · [▶ 交互](https://wikieden.github.io/mlp-from-scratch/animations/06-backprop.html) | **7 · 学会伸手** 真实训练的快照 · [讲义](https://wikieden.github.io/mlp-from-scratch/lessons/07-train-arm.html) · [▶ 交互](https://wikieden.github.io/mlp-from-scratch/animations/07-train-arm.html) |

## 目录

| 章 | 主题 | 一句话精要 | 动画 | 卡片 | 状态 |
|---|---|---|---|---|---|
| 1 | [一层 MLP](https://wikieden.github.io/mlp-from-scratch/lessons/01-layer.html) | 加权求和，再过一道门 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/01-layer.html) | MP01–02 | ✅ 正文；题 1 已答 |
| 2 | [为什么要有激活函数](https://wikieden.github.io/mlp-from-scratch/lessons/02-activation.html) | 没有门，一百层等于一层 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/02-activation.html) | MP03–04 | ✅ 正文；练习待做 |
| 3 | [输入怎么拼、输出怎么用](https://wikieden.github.io/mlp-from-scratch/lessons/03-inputs-outputs.html) | 没有记忆，就把过去拼进去 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/03-inputs-outputs.html) | MP05–06 | ✅ 正文；题 1 已答 |
| 4 | [数参数、数计算量](https://wikieden.github.io/mlp-from-scratch/lessons/04-parameters.html) | 两边都宽的层最贵 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/04-parameters.html) | MP07–08 | ✅ 正文；题 1 已答 |
| 5 | [训练：一个权重怎么学](https://wikieden.github.io/mlp-from-scratch/lessons/05-gradient-descent.html) | 反着梯度走一小步 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/05-gradient-descent.html) | MP09–10 | ✅ 正文；**题 1 正等作答** |
| 6 | [反向传播](https://wikieden.github.io/mlp-from-scratch/lessons/06-backprop.html) | 从损失往回分责任 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/06-backprop.html) | MP11–12 | ✅ 正文；练习待做 |
| 7 | [完整训练一次](https://wikieden.github.io/mlp-from-scratch/lessons/07-train-arm.html) | 学得会，也会背答案、乱猜、取平均 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/07-train-arm.html) | MP13–14 | ✅ 正文；练习待做 |
| 8 | [SuperSONIC 里的 MLP](https://wikieden.github.io/mlp-from-scratch/lessons/08-supersonic.html) | 六块全是 MLP，难在数据和规模 | [▶](https://wikieden.github.io/mlp-from-scratch/animations/08-supersonic.html) | MP15–16 | ✅ 正文；练习待做 |

## 联系与合作

欢迎来信：<wikieden@gmail.com>。可以合作的方向：

- 讲义勘误与建议
- 课程 / 企业内训
- 内容合作与转载授权
- 赞助本系列持续更新

赞助请发邮件联系。

---

本仓库由私有学习仓库里的脚本 `tools/publish-transformer/build.py` 自动生成，内容摘自讲义目录，不要直接修改这里的文件。
