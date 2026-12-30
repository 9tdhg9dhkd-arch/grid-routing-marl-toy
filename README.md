# grid-routing-marl-toy

一个轻量、自包含的**二维多网（Multi-Net）网格约束布线**实验环境与求解器基准，实现了**共享参数多智能体 PPO（含 GAE 与动作掩码）+ A\* 确定性搜索混合求解**。

全项目**仅依赖 `numpy` 与 `matplotlib`**（无需配置重型深度学习框架），在普通 CPU 上十几秒即可从零完成训练、评测与可视化出图，并配备完全脱离环境状态的独立硬约束校验器。

## 核心设计亮点

1. **完全解耦的独立校验器**：`independent_validate()` 仅从序列化后的路径坐标重算全部硬约束（起终点匹配、步进连续性、防自交、障碍与外部引脚避让、线路碰撞、图块容量上限），绝不信任强化学习环境的内部运行状态。
2. **纯 NumPy 从零手写的动作掩码共享参数 PPO**：所有待布线路（Net）共享一套两层 Tanh Actor-Critic 网络，手写解析反向传播与 Adam 优化器，支持非法动作掩码、GAE 优势估计与 PPO 裁剪更新。
3. **RL + A\* 混合修复与透明归因**：评测时严格拆解“策略保留路径”与“A\* 修复路径”的占比、端到端平均耗时，并在 6 个不可解障碍墙负向场景上核验 **0 假成功**。

## 效果可视化

![多网布线效果对比](assets/routing_demo.png)

![On-Policy PPO 训练与独立验证曲线](assets/training_curve.png)

## 独立测试集评测结果（30 个场景，共 180 条 Net）

直接运行 `python scripts/run_demo.py` 即可完整复现（纯 CPU NumPy 训练耗时约 13 秒）：

| 方法 | 有效布通 Net | 布通率 | 说明 / 路径来源拆解 |
|---|---:|---:|---|
| 未训练 PPO | 44 / 180 | 24.44% | 带动作掩码的随机初始化基线 |
| **训练后 PPO（NumPy + GAE）** | **136 / 180** | **75.56%** | 60 个训练场景从零训练，提升 **+51.12 个百分点** |
| 纯 A\* 搜索（`heapq`） | 180 / 180 | 100.00% | 规则网格下的高效确定性基线（约 1.6 ms/场景） |
| **PPO + A\* 混合求解** | **180 / 180** | **100.00%** | 策略保留 136 条（75.6%）+ A\* 补齐 44 条（24.4%） |
| 不可解负向测试集（6 场景） | 0 / 24 | 0 假成功 | 验证独立校验器无假阳性 |

> **客观适用范围说明**：在结构较为规则的合成网格中，纯 A\* 搜索已能以更低耗时达到 100% 布通率。本仓库刻意完整保留路径贡献比例、真实耗时与负向检查结果，作为研究更复杂高拥堵拓扑与跨智能体全局信用分配（如集中式 Critic / MAPPO）的透明基线。

## 快速开始

```bash
# 1. 运行全部单元测试（校验器 soundness、不可解负向集、A*、PPO 梯度更新）
python -m unittest discover -s tests -v

# 2. 从零训练、运行 4 组方法对照并重新生成 assets/ 下的对比图
python scripts/run_demo.py
```

## 目录结构

```text
grid-routing-marl-toy/
├── grid_routing_marl/
│   ├── __init__.py
│   ├── env.py          # 场景生成器、顺序布线环境与独立约束校验器 independent_validate()
│   ├── astar.py        # 基于 heapq 的零依赖 A* 路由与预算受限混合修复
│   ├── ppo.py          # 纯 NumPy 手写 Actor-Critic MLP + GAE + Clipped PPO + Adam
│   └── visualize.py    # Matplotlib 布线效果对比与训练曲线绘图模块
├── scripts/
│   └── run_demo.py     # 一键训练、基准评测与可视化出图入口
├── tests/
│   └── test_env_and_solvers.py
├── assets/
│   ├── routing_demo.png
│   └── training_curve.png
├── pyproject.toml
├── LICENSE
└── README.md
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
