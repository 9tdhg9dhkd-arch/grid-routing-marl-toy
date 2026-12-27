"""Matplotlib visualization utilities for routing layouts and PPO training curves."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env import GridScene
from .ppo import TrainHistory

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def _draw_scene(
    ax,
    scene: GridScene,
    paths: Dict[str, List[Tuple[int, int]]],
    origins: Dict[str, str],
    title: str,
) -> None:
    ax.set_xlim(-0.5, scene.width - 0.5)
    ax.set_ylim(-0.5, scene.height - 0.5)
    ax.set_facecolor("#F8FAFC")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#CBD5E1", alpha=0.8)

    if scene.obstacles:
        ox, oy = zip(*scene.obstacles)
        ax.scatter(ox, oy, marker="s", s=38, color="#64748B", alpha=0.85, label="Obstacle", zorder=2)

    for idx, net in enumerate(scene.nets):
        color = PALETTE[idx % len(PALETTE)]
        ax.scatter([net.start[0]], [net.start[1]], s=60, facecolors="white", edgecolors=color, linewidths=1.8, zorder=5)
        ax.scatter([net.target[0]], [net.target[1]], s=55, marker="s", color=color, zorder=5)

        if net.name in paths:
            xs, ys = zip(*paths[net.name])
            ls = "--" if origins.get(net.name, "").startswith("search") else "-"
            ax.plot(xs, ys, color=color, linewidth=2.2, linestyle=ls, zorder=4)
        else:
            ax.scatter([net.start[0], net.target[0]], [net.start[1], net.target[1]], marker="x", s=70, color="#DC2626", linewidths=2.0, zorder=6)

    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Grid X", fontsize=9)
    ax.set_ylabel("Grid Y", fontsize=9)


def plot_routing_comparison(
    scene: GridScene,
    untrained_paths: Dict[str, List[Tuple[int, int]]],
    trained_paths: Dict[str, List[Tuple[int, int]]],
    hybrid_paths: Dict[str, List[Tuple[int, int]]],
    hybrid_origins: Dict[str, str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=150)
    total = len(scene.nets)
    _draw_scene(axes[0], scene, untrained_paths, {}, f"Untrained PPO ({len(untrained_paths)}/{total} routed)")
    _draw_scene(axes[1], scene, trained_paths, {}, f"Trained PPO ({len(trained_paths)}/{total} routed)")
    n_pol = sum(1 for v in hybrid_origins.values() if v == "policy_retained")
    n_srch = sum(1 for v in hybrid_origins.values() if v.startswith("search"))
    _draw_scene(
        axes[2],
        scene,
        hybrid_paths,
        hybrid_origins,
        f"PPO + A* Hybrid ({len(hybrid_paths)}/{total}: {n_pol} PPO, {n_srch} A*)",
    )
    fig.suptitle(
        "Multi-Net Grid Routing Comparison (Solid = PPO Retained, Dashed = A* Repaired, Red X = Unrouted)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_curve(history: TrainHistory, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    eps = np.array(history.episodes)
    rates = np.array(history.train_rates) * 100.0
    rews = np.array(history.train_rewards)

    window = min(10, len(rates))
    smooth_rates = np.convolve(rates, np.ones(window) / window, mode="valid")
    smooth_rews = np.convolve(rews, np.ones(window) / window, mode="valid")

    axes[0].plot(eps, rews, alpha=0.25, color="#2563EB", label="Episode Mean Reward")
    axes[0].plot(eps[window - 1 :], smooth_rews, color="#1D4ED8", linewidth=2.2, label=f"{window}-Ep Moving Avg")
    axes[0].set_title("On-Policy PPO Training Reward", fontweight="bold")
    axes[0].set_xlabel("Training Update")
    axes[0].set_ylabel("Mean Scene Reward")
    axes[0].grid(True, linestyle=":", alpha=0.7)
    axes[0].legend()

    axes[1].plot(eps[window - 1 :], smooth_rates, color="#059669", linewidth=2.0, label="Train Routing Rate (MA)")
    axes[1].plot(
        history.val_episodes,
        np.array(history.val_rates) * 100.0,
        marker="o",
        color="#DC2626",
        linewidth=2.2,
        label="Held-Out Validation Rate",
    )
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Independent Valid Routing Rate (%)", fontweight="bold")
    axes[1].set_xlabel("Training Update")
    axes[1].set_ylabel("Valid Nets Routed (%)")
    axes[1].grid(True, linestyle=":", alpha=0.7)
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
