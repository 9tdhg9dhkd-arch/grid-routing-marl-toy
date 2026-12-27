# grid-routing-marl-toy

A lightweight, self-contained **Multi-Agent Reinforcement Learning (Shared-Parameter PPO + GAE) & A\* Hybrid** playground for **2D Multi-Net Grid Routing** under obstacle, collision, and tile-capacity constraints.

Built with **NumPy + Matplotlib only** (no heavy framework setup required) — trains from scratch on CPU in seconds, includes a completely decoupled independent constraint validator, and generates clean route & learning-curve visualizations.

## Why This Repo?

Multi-net grid routing is a classic constrained combinatorial problem where early paths consume shared routing tracks and can block later nets. This toy benchmark isolates three core themes in constrained RL & search:

1. **Decoupled Independent Verification**: `independent_validate()` recomputes every hard constraint (endpoint match, step continuity, self-overlap, obstacle/pin avoidance, cell collision, and tile capacity) purely from serialized paths — never trusting environment step state.
2. **Action-Masked Shared-Parameter PPO (from scratch in NumPy)**: All nets share one Actor-Critic MLP trained online with GAE, masked categorical sampling, clipped surrogate updates, and Adam.
3. **RL + Deterministic A\* Hybrid Repair & Honest Accounting**: Separately tracks policy-retained routes vs. A\*-repaired routes, runtime overhead, and zero-false-positive verification on provably unsolvable layouts.

## Visual Preview

![Routing Comparison](assets/routing_demo.png)

![Training & Validation Curve](assets/training_curve.png)

## Benchmark Summary (30 Held-Out Scenes, 180 Nets)

Reproduced out of the box via `python scripts/run_demo.py` (CPU-only NumPy training takes ~13s):

| Method | Valid Nets | Routing Rate | Provenance / Notes |
|---|---:|---:|---|
| Untrained PPO | 44 / 180 | 24.44% | Random action-masked baseline |
| **Trained PPO (NumPy + GAE)** | **136 / 180** | **75.56%** | **+51.12 pp** from scratch on 60 training scenes |
| Pure A\* (heapq) | 180 / 180 | 100.00% | Fast deterministic baseline on regular grids (~1.6 ms/scene) |
| **PPO + A\* Hybrid** | **180 / 180** | **100.00%** | 136 policy-retained (75.6%) + 44 A\*-repaired (24.4%) |
| Negative Unsolvable Set (6 layouts) | 0 / 24 | 0 false positives | Independent validator soundness check |

> **Honest Scope Note:** On cleanly structured toy grids, deterministic A\* already reaches 100% at lower latency than a sequential neural policy. This repository intentionally keeps provenance, latency, and negative checks transparent as a foundation for studying harder congestion topologies and multi-agent credit assignment.

## Quick Start

```bash
# 1. Run all unit tests (validator soundness, unsolvable scenes, A*, PPO updates)
python -m unittest discover -s tests -v

# 2. Train from scratch, benchmark all 4 methods, and regenerate figures in assets/
python scripts/run_demo.py
```

## Project Structure

```text
grid-routing-marl-toy/
├── grid_routing_marl/
│   ├── __init__.py
│   ├── env.py          # Scene generator, routing env, decoupled independent_validate()
│   ├── astar.py        # Priority-queue (heapq) A* router & budget-limited hybrid repair
│   ├── ppo.py          # From-scratch NumPy Actor-Critic MLP + GAE + Clipped PPO + Adam
│   └── visualize.py    # Matplotlib route comparison & training-curve plotter
├── scripts/
│   └── run_demo.py     # End-to-end training, evaluation, and figure generation
├── tests/
│   └── test_env_and_solvers.py
├── assets/
│   ├── routing_demo.png
│   └── training_curve.png
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

MIT License. See [LICENSE](LICENSE).
