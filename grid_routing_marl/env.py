"""2D constrained multi-net grid routing environment and decoupled independent validator."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
from typing import Dict, List, Set, Tuple

import numpy as np

# Forward-biased Manhattan routing moves: right, up, down
MOVES: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 1), (0, -1))
TILE_SIZE = 4
OBS_DIM = 25 + 8  # 5x5 local occupancy window + 8 scalar state features


@dataclass(frozen=True)
class NetSpec:
    name: str
    start: Tuple[int, int]
    target: Tuple[int, int]


@dataclass(frozen=True)
class GridScene:
    scene_id: str
    width: int
    height: int
    nets: Tuple[NetSpec, ...]
    obstacles: frozenset[Tuple[int, int]]
    tile_capacity: int = 3


def tile_of(pt: Tuple[int, int]) -> Tuple[int, int]:
    return (pt[0] // TILE_SIZE, pt[1] // TILE_SIZE)


def independent_validate(
    scene: GridScene,
    paths: Dict[str, List[Tuple[int, int]]],
) -> dict:
    """Recompute every hard routing constraint purely from serialized path coordinates."""
    nets_by_name = {n.name: n for n in scene.nets}
    pin_owner: Dict[Tuple[int, int], str] = {}
    for n in scene.nets:
        pin_owner[n.start] = n.name
        pin_owner[n.target] = n.name

    issues: Dict[str, Set[str]] = defaultdict(set)
    cell_owners: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
    tile_nets: Dict[Tuple[int, int], Set[str]] = defaultdict(set)

    for name, raw in paths.items():
        if name not in nets_by_name:
            issues[name].add("unknown_net")
            continue
        if not raw or len(raw) < 2:
            issues[name].add("incomplete")
            continue
        pts = [tuple(p) for p in raw]
        spec = nets_by_name[name]
        if pts[0] != spec.start or pts[-1] != spec.target:
            issues[name].add("endpoint_mismatch")
        if len(pts) != len(set(pts)):
            issues[name].add("self_overlap")
        for p in pts:
            if not (0 <= p[0] < scene.width and 0 <= p[1] < scene.height):
                issues[name].add("out_of_bounds")
            if p in scene.obstacles:
                issues[name].add("obstacle_collision")
            if p in pin_owner and pin_owner[p] != name:
                issues[name].add("foreign_pin")
            cell_owners[p].add(name)
            tile_nets[tile_of(p)].add(name)
        for a, b in zip(pts, pts[1:]):
            if (b[0] - a[0], b[1] - a[1]) not in MOVES:
                issues[name].add("invalid_step")

    for owners in cell_owners.values():
        if len(owners) > 1:
            for name in owners:
                issues[name].add("net_collision")

    for owners in tile_nets.values():
        if len(owners) > scene.tile_capacity:
            for name in owners:
                issues[name].add("tile_capacity_exceeded")

    for n in scene.nets:
        if n.name not in paths:
            issues[n.name].add("unrouted")

    valid_nets = sorted(n.name for n in scene.nets if not issues[n.name])
    return {
        "valid_nets": valid_nets,
        "valid_count": len(valid_nets),
        "total_nets": len(scene.nets),
        "complete": len(valid_nets) == len(scene.nets),
        "issues": {k: sorted(v) for k, v in issues.items() if v},
    }


class NetRoutingEnv:
    """Single-net sequential routing environment conditioned on previously committed nets."""

    def __init__(
        self,
        scene: GridScene,
        net: NetSpec,
        committed_paths: Dict[str, List[Tuple[int, int]]],
    ) -> None:
        self.scene = scene
        self.net = net
        self.occupied_cells: Set[Tuple[int, int]] = set()
        self.tile_nets: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
        for name, path in committed_paths.items():
            for p in path:
                pt = tuple(p)
                self.occupied_cells.add(pt)
                self.tile_nets[tile_of(pt)].add(name)

        self.foreign_pins: Set[Tuple[int, int]] = {
            pt
            for other in scene.nets
            if other.name != net.name
            for pt in (other.start, other.target)
        }
        self.path: List[Tuple[int, int]] = [net.start]
        self.visited: Set[Tuple[int, int]] = {net.start}
        self.done = False

    def is_legal_move(self, a: Tuple[int, int], b: Tuple[int, int], check_visited: bool = True) -> bool:
        if not (0 <= b[0] <= self.net.target[0] and 0 <= b[1] < self.scene.height):
            return False
        if b in self.scene.obstacles or b in self.foreign_pins or b in self.occupied_cells:
            return False
        if check_visited and b in self.visited:
            return False
        t = tile_of(b)
        used = self.tile_nets[t] | {self.net.name}
        if len(used) > self.scene.tile_capacity:
            return False
        return True

    def action_mask(self) -> np.ndarray:
        x, y = self.path[-1]
        return np.array([self.is_legal_move((x, y), (x + dx, y + dy)) for dx, dy in MOVES], dtype=bool)

    def observation(self) -> np.ndarray:
        x, y = self.path[-1]
        tx, ty = self.net.target
        s = self.scene

        local = []
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = x + dx, y + dy
                blocked = (
                    not (0 <= nx < s.width and 0 <= ny < s.height)
                    or (nx, ny) in s.obstacles
                    or (nx, ny) in self.foreign_pins
                    or (nx, ny) in self.occupied_cells
                    or (nx, ny) in self.visited
                )
                local.append(1.0 if blocked else 0.0)

        t_load = len(self.tile_nets[tile_of((x, y))]) / max(s.tile_capacity, 1)
        mask = self.action_mask().astype(np.float32)
        scalars = [
            (tx - x) / max(s.width, 1),
            (ty - y) / max(s.height, 1),
            x / max(s.width, 1),
            y / max(s.height, 1),
            t_load,
            float(mask[0]),
            float(mask[1]),
            float(mask[2]),
        ]
        return np.asarray(local + scalars, dtype=np.float32)

    def step(self, action: int) -> Tuple[float, bool]:
        a = self.path[-1]
        dx, dy = MOVES[action]
        b = (a[0] + dx, a[1] + dy)
        if not self.is_legal_move(a, b):
            self.done = True
            return -2.5, False

        old_d = abs(self.net.target[0] - a[0]) + abs(self.net.target[1] - a[1])
        new_d = abs(self.net.target[0] - b[0]) + abs(self.net.target[1] - b[1])
        reward = 0.15 * (old_d - new_d) - 0.02
        reward -= 0.02 * len(self.tile_nets[tile_of(b)])

        self.path.append(b)
        self.visited.add(b)
        if b == self.net.target:
            self.done = True
            return reward + 4.0, True
        return reward, False


def generate_scene(scene_id: str, num_nets: int = 6, seed: int = 0, obstacle_rate: float = 0.06) -> GridScene:
    """Generate a guaranteed-solvable 2D grid routing scene without leaking witness paths to solvers."""
    rng = random.Random(seed)
    spacing = 3
    height = spacing * num_nets + 5
    width = 28

    lanes = [2 + spacing * i for i in range(num_nets)]
    nets: List[NetSpec] = []
    reserved: Set[Tuple[int, int]] = set()

    for i, lane in enumerate(lanes):
        sx = rng.randrange(1, 5)
        tx = width - rng.randrange(2, 6)
        sy = max(1, min(height - 2, lane + rng.choice((-1, 0, 1))))
        ty = max(1, min(height - 2, lane + rng.choice((-1, 0, 1))))
        nets.append(NetSpec(name=f"net_{i}", start=(sx, sy), target=(tx, ty)))

        # Construct witness path strictly for carving obstacles (never exposed to solvers)
        cur_x, cur_y = sx, sy
        reserved.add((cur_x, cur_y))
        while cur_y != lane:
            cur_y += 1 if lane > cur_y else -1
            reserved.add((cur_x, cur_y))
        for x in range(sx + 1, tx + 1):
            reserved.add((x, lane))
        cur_y = lane
        while cur_y != ty:
            cur_y += 1 if ty > cur_y else -1
            reserved.add((tx, cur_y))

    obstacles: Set[Tuple[int, int]] = set()
    for x in range(1, width - 1):
        for y in range(1, height - 1):
            if (x, y) not in reserved and rng.random() < obstacle_rate:
                obstacles.add((x, y))

    return GridScene(
        scene_id=scene_id,
        width=width,
        height=height,
        nets=tuple(nets),
        obstacles=frozenset(obstacles),
        tile_capacity=3,
    )


def generate_unsolvable_scene(scene_id: str = "negative_wall", num_nets: int = 4) -> GridScene:
    """Generate a provably unsolvable scene (solid vertical barrier) for 0-false-positive checks."""
    base = generate_scene(scene_id, num_nets=num_nets, seed=999, obstacle_rate=0.02)
    wall_x = base.width // 2
    wall = {(wall_x, y) for y in range(base.height)}
    return GridScene(
        scene_id=scene_id,
        width=base.width,
        height=base.height,
        nets=base.nets,
        obstacles=frozenset(set(base.obstacles) | wall),
        tile_capacity=base.tile_capacity,
    )
