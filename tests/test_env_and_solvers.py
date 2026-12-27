"""Unit tests for grid routing validator, unsolvable scenes, A*, and NumPy PPO."""

from __future__ import annotations

import unittest

import numpy as np

from grid_routing_marl.astar import hybrid_repair, solve_astar
from grid_routing_marl.env import GridScene, NetSpec, generate_scene, generate_unsolvable_scene, independent_validate
from grid_routing_marl.ppo import SharedPPOPolicy, rollout_scene, train_ppo


class TestValidatorAndEnv(unittest.TestCase):
    def test_validator_rejects_obstacle_and_collision(self):
        sc = GridScene(
            scene_id="unit_1",
            width=6,
            height=4,
            nets=(
                NetSpec("n0", (0, 1), (4, 1)),
                NetSpec("n1", (0, 2), (4, 2)),
            ),
            obstacles=frozenset({(2, 1)}),
            tile_capacity=3,
        )
        bad_obstacle = {"n0": [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]}
        chk = independent_validate(sc, bad_obstacle)
        self.assertIn("obstacle_collision", chk["issues"]["n0"])
        self.assertEqual(chk["valid_count"], 0)

        # Two nets colliding at (2, 2)
        collide = {
            "n0": [(0, 1), (1, 1), (1, 2), (2, 2), (3, 2), (3, 1), (4, 1)],
            "n1": [(0, 2), (1, 2), (2, 2), (3, 2), (4, 2)],
        }
        chk2 = independent_validate(sc, collide)
        self.assertIn("net_collision", chk2["issues"]["n0"])
        self.assertIn("net_collision", chk2["issues"]["n1"])

    def test_negative_unsolvable_scene_zero_false_positives(self):
        neg = generate_unsolvable_scene("wall_test", num_nets=4)
        paths, _ = solve_astar(neg)
        chk = independent_validate(neg, paths)
        self.assertEqual(chk["valid_count"], 0)
        self.assertFalse(chk["complete"])


class TestSolvers(unittest.TestCase):
    def test_astar_solves_generated_scene(self):
        sc = generate_scene("s0", num_nets=4, seed=12)
        paths, budget = solve_astar(sc)
        chk = independent_validate(sc, paths)
        self.assertEqual(chk["valid_count"], len(sc.nets))
        self.assertGreater(budget["expansions"], 0)

    def test_ppo_training_updates_parameters_finitely(self):
        train_sc = [generate_scene(f"tr_{i}", num_nets=4, seed=i) for i in range(8)]
        val_sc = [generate_scene(f"va_{i}", num_nets=4, seed=50 + i) for i in range(4)]

        init_policy = SharedPPOPolicy(seed=7)
        init_w1 = init_policy.params["W1"].copy()

        trained, hist = train_ppo(train_sc, val_sc, episodes=10, batch_scenes=2, seed=7, val_interval=5)
        self.assertGreater(float(np.linalg.norm(trained.params["W1"] - init_w1)), 0.0)
        self.assertTrue(all(np.isfinite(r) for r in hist.train_rewards))

        # Hybrid repair always returns independently valid paths
        paths, _, _ = rollout_scene(val_sc[0], trained, np.random.default_rng(1))
        repaired, _, _ = hybrid_repair(val_sc[0], initial_paths=paths)
        chk = independent_validate(val_sc[0], repaired)
        self.assertEqual(chk["valid_count"], len(repaired))


if __name__ == "__main__":
    unittest.main()
