"""Zero-dependency A* heuristic router (heapq) and budget-limited hybrid repair."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Set, Tuple

from .env import GridScene, MOVES, NetRoutingEnv, NetSpec, independent_validate


def _astar_single_net(
    env: NetRoutingEnv,
    blocked_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    budget_state: Dict[str, int],
    max_expansions: int,
) -> Optional[List[Tuple[int, int]]]:
    start = env.net.start
    goal = env.net.target

    def h(p: Tuple[int, int]) -> int:
        return abs(goal[0] - p[0]) + abs(goal[1] - p[1])

    open_heap: List[Tuple[int, int, Tuple[int, int]]] = [(h(start), 0, start)]
    g_score: Dict[Tuple[int, int], int] = {start: 0}
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}

    while open_heap:
        if budget_state["expansions"] >= max_expansions:
            return None
        _, g_cur, cur = heapq.heappop(open_heap)
        if g_cur > g_score.get(cur, 10**9):
            continue
        budget_state["expansions"] += 1

        if cur == goal:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path

        for dx, dy in MOVES:
            nxt = (cur[0] + dx, cur[1] + dy)
            if (cur, nxt) in blocked_edges:
                continue
            if not env.is_legal_move(cur, nxt, check_visited=False):
                continue
            cand_g = g_cur + 1
            if cand_g < g_score.get(nxt, 10**9):
                g_score[nxt] = cand_g
                came_from[nxt] = cur
                heapq.heappush(open_heap, (cand_g + h(nxt), cand_g, nxt))
    return None


def hybrid_repair(
    scene: GridScene,
    initial_paths: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    max_expansions: int = 8000,
    allow_full_reroute: bool = True,
) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, str], Dict[str, int]]:
    """Retain validated initial paths, repair unrouted nets via A*, and track provenance."""
    initial_paths = initial_paths or {}
    check = independent_validate(scene, initial_paths)
    retained = {k: initial_paths[k] for k in check["valid_nets"]}
    origins: Dict[str, str] = {k: "policy_retained" for k in retained}
    original_names = set(retained.keys())
    budget = {"expansions": 0, "search_calls": 0}

    def route_pass(current: Dict[str, List[Tuple[int, int]]], prov: Dict[str, str], order: List[NetSpec]) -> None:
        for net in order:
            if net.name in current:
                continue
            env = NetRoutingEnv(scene, net, current)
            blocked_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
            for _ in range(3):
                budget["search_calls"] += 1
                cand = _astar_single_net(env, blocked_edges, budget, max_expansions)
                if cand is None:
                    break
                trial = {**current, net.name: cand}
                v = independent_validate(scene, trial)
                if all(name in v["valid_nets"] for name in trial):
                    current[net.name] = cand
                    prov[net.name] = "search_replaced" if net.name in original_names else "search_new"
                    break
                mid = len(cand) // 2
                if mid > 0:
                    blocked_edges.add((cand[mid - 1], cand[mid]))

    order = sorted(scene.nets, key=lambda n: (n.start[1], n.name))
    route_pass(retained, origins, order)

    if allow_full_reroute and len(retained) < len(order) and budget["expansions"] < max_expansions:
        alt: Dict[str, List[Tuple[int, int]]] = {}
        alt_prov: Dict[str, str] = {}
        route_pass(alt, alt_prov, order)
        if len(alt) > len(retained):
            retained, origins = alt, alt_prov

    return retained, origins, budget


def solve_astar(scene: GridScene, max_expansions: int = 8000) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, int]]:
    """Pure deterministic A* baseline."""
    paths, _, budget = hybrid_repair(scene, initial_paths=None, max_expansions=max_expansions, allow_full_reroute=False)
    return paths, budget
