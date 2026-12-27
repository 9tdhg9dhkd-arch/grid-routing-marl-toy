"""End-to-end training, evaluation, negative-set verification, and visualization script."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grid_routing_marl.astar import hybrid_repair, solve_astar
from grid_routing_marl.env import generate_scene, generate_unsolvable_scene, independent_validate
from grid_routing_marl.ppo import SharedPPOPolicy, rollout_scene, train_ppo
from grid_routing_marl.visualize import plot_routing_comparison, plot_training_curve


def main() -> None:
    train_scenes = [generate_scene(f"train_{i:03d}", num_nets=4 + (i % 3) * 2, seed=100 + i) for i in range(60)]
    val_scenes = [generate_scene(f"val_{i:03d}", num_nets=6, seed=500 + i) for i in range(16)]
    test_scenes = [generate_scene(f"test_{i:03d}", num_nets=4 + (i % 3) * 2, seed=1000 + i) for i in range(30)]
    neg_scenes = [generate_unsolvable_scene(f"neg_{i:02d}", num_nets=4) for i in range(6)]

    untrained = SharedPPOPolicy(seed=11)

    t0 = time.perf_counter()
    trained, history = train_ppo(train_scenes, val_scenes, episodes=160, batch_scenes=4, seed=11, val_interval=20)
    print(f"Trained NumPy PPO in {time.perf_counter() - t0:.2f}s | Val: {history.val_rates[0]*100:.1f}% -> {history.val_rates[-1]*100:.1f}%")

    # Benchmark all 4 methods on 30 held-out test scenes
    stats = {k: {"valid": 0, "total": 0, "ms": 0.0} for k in ("untrained_ppo", "trained_ppo", "pure_astar", "ppo_astar_hybrid")}
    pol_retained_total, srch_added_total = 0, 0
    demo_pack = None

    for idx, sc in enumerate(test_scenes):
        # 1. Untrained PPO
        ts = time.perf_counter()
        u_paths, _, _ = rollout_scene(sc, untrained, np.random.default_rng(200 + idx), temperature=0.35)
        stats["untrained_ppo"]["ms"] += (time.perf_counter() - ts) * 1000
        stats["untrained_ppo"]["valid"] += independent_validate(sc, u_paths)["valid_count"]
        stats["untrained_ppo"]["total"] += len(sc.nets)

        # 2. Trained PPO
        ts = time.perf_counter()
        t_paths, _, _ = rollout_scene(sc, trained, np.random.default_rng(200 + idx), temperature=0.35)
        ppo_ms = (time.perf_counter() - ts) * 1000
        stats["trained_ppo"]["ms"] += ppo_ms
        stats["trained_ppo"]["valid"] += independent_validate(sc, t_paths)["valid_count"]
        stats["trained_ppo"]["total"] += len(sc.nets)

        # 3. Pure A*
        ts = time.perf_counter()
        a_paths, _ = solve_astar(sc)
        stats["pure_astar"]["ms"] += (time.perf_counter() - ts) * 1000
        stats["pure_astar"]["valid"] += independent_validate(sc, a_paths)["valid_count"]
        stats["pure_astar"]["total"] += len(sc.nets)

        # 4. PPO + A* Hybrid (total time = PPO rollout + A* repair)
        ts = time.perf_counter()
        h_paths, h_origins, _ = hybrid_repair(sc, initial_paths=t_paths)
        stats["ppo_astar_hybrid"]["ms"] += ppo_ms + (time.perf_counter() - ts) * 1000
        stats["ppo_astar_hybrid"]["valid"] += independent_validate(sc, h_paths)["valid_count"]
        stats["ppo_astar_hybrid"]["total"] += len(sc.nets)
        pol_retained_total += sum(1 for v in h_origins.values() if v == "policy_retained")
        srch_added_total += sum(1 for v in h_origins.values() if v.startswith("search"))

        # Pick a representative 6-net scene near mean performance (~4/6 PPO -> 6/6 Hybrid)
        if demo_pack is None and len(sc.nets) == 6 and len(u_paths) <= 2 and 4 <= len(t_paths) < len(h_paths):
            demo_pack = (sc, u_paths, t_paths, h_paths, h_origins)

    if demo_pack is None:
        sc0 = test_scenes[1]
        u0, _, _ = rollout_scene(sc0, untrained, np.random.default_rng(201), temperature=0.35)
        t0_p, _, _ = rollout_scene(sc0, trained, np.random.default_rng(201), temperature=0.35)
        h0, o0, _ = hybrid_repair(sc0, initial_paths=t0_p)
        demo_pack = (sc0, u0, t0_p, h0, o0)

    # Negative unsolvable check (must be 0 false positives)
    false_pos = 0
    for sc in neg_scenes:
        t_paths, _, _ = rollout_scene(sc, trained, np.random.default_rng(77), temperature=0.35)
        h_paths, _, _ = hybrid_repair(sc, initial_paths=t_paths)
        false_pos += independent_validate(sc, h_paths)["valid_count"]

    print("\n=== Held-Out Test Benchmark (30 Scenes) ===")
    for name, s in stats.items():
        rate = 100.0 * s["valid"] / s["total"]
        avg_ms = s["ms"] / len(test_scenes)
        print(f"  {name:18s}: {s['valid']:3d}/{s['total']:3d} ({rate:5.2f}%) | avg {avg_ms:5.2f} ms/scene")
    print(f"  Hybrid provenance : policy_retained={pol_retained_total}, search_repaired={srch_added_total}")
    print(f"  Negative scenes   : {false_pos} false positives across {len(neg_scenes)} unsolvable layouts")

    assets = ROOT / "assets"
    plot_routing_comparison(*demo_pack, out_path=assets / "routing_demo.png")
    plot_training_curve(history, out_path=assets / "training_curve.png")
    print(f"\nSaved figures to {assets}")


if __name__ == "__main__":
    main()
