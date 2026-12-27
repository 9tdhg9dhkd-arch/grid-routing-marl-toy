"""From-scratch NumPy Shared-Parameter Actor-Critic MLP with Action-Masked PPO + GAE + Adam."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .env import GridScene, MOVES, NetRoutingEnv, OBS_DIM, independent_validate


def _masked_softmax(logits: np.ndarray, mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.where(mask, logits / temperature, -1e9)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.where(mask, np.exp(shifted), 0.0)
    denom = np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
    return exps / denom


class SharedPPOPolicy:
    """Two-layer Tanh Actor-Critic MLP trained via analytical backprop + Adam."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden_dim: int = 48, n_actions: int = len(MOVES), seed: int = 42) -> None:
        rng = np.random.default_rng(seed)

        def ortho_init(r: int, c: int, scale: float) -> np.ndarray:
            return (rng.standard_normal((r, c)) * scale / np.sqrt(r)).astype(np.float64)

        self.params: Dict[str, np.ndarray] = {
            "W1": ortho_init(obs_dim, hidden_dim, np.sqrt(2.0)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": ortho_init(hidden_dim, hidden_dim, np.sqrt(2.0)),
            "b2": np.zeros(hidden_dim, dtype=np.float64),
            "Wa": ortho_init(hidden_dim, n_actions, 0.1),
            "ba": np.zeros(n_actions, dtype=np.float64),
            "Wc": ortho_init(hidden_dim, 1, 1.0),
            "bc": np.zeros(1, dtype=np.float64),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        x = np.asarray(obs, dtype=np.float64)
        z1 = x @ self.params["W1"] + self.params["b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ self.params["W2"] + self.params["b2"]
        h2 = np.tanh(z2)
        logits = h2 @ self.params["Wa"] + self.params["ba"]
        values = (h2 @ self.params["Wc"] + self.params["bc"]).squeeze(-1)
        cache = {"x": x, "h1": h1, "h2": h2}
        return logits, values, cache

    def act(self, obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> Tuple[int, float, float]:
        logits, val, _ = self.forward(obs[None, :])
        probs = _masked_softmax(logits[0], mask, temperature=temperature)
        probs = probs / probs.sum()
        action = int(rng.choice(len(MOVES), p=probs))
        logp = float(np.log(max(probs[action], 1e-12)))
        return action, logp, float(val[0])

    def ppo_update(
        self,
        obs: np.ndarray,
        masks: np.ndarray,
        actions: np.ndarray,
        old_logp: np.ndarray,
        returns: np.ndarray,
        advantages: np.ndarray,
        lr: float = 2e-3,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.015,
        max_grad_norm: float = 1.0,
        epochs: int = 3,
    ) -> dict[str, float]:
        n = obs.shape[0]
        adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        idx = np.arange(n)

        last_pg, last_vf, last_ent = 0.0, 0.0, 0.0
        for _ in range(epochs):
            logits, values, cache = self.forward(obs)
            probs = _masked_softmax(logits, masks, temperature=1.0)
            log_probs_all = np.where(masks, np.log(np.maximum(probs, 1e-12)), 0.0)
            cur_logp = log_probs_all[idx, actions]

            ratio = np.exp(cur_logp - old_logp)
            unclipped = ratio * adv
            clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            surrogate = np.minimum(unclipped, clipped)

            # Policy gradient w.r.t. cur_logp: zeroed when clipping is active and tight
            clipped_mask = ((adv >= 0) & (ratio > 1.0 + clip_eps)) | ((adv < 0) & (ratio < 1.0 - clip_eps))
            d_surr_d_logp = np.where(clipped_mask, 0.0, ratio * adv)
            d_pg_d_logp = -d_surr_d_logp / n  # minimize -surrogate

            # Gradient of log p(a) w.r.t. masked logits = one_hot(a) - probs
            one_hot = np.zeros_like(probs)
            one_hot[idx, actions] = 1.0
            d_logits_pg = d_pg_d_logp[:, None] * (one_hot - probs)

            # Entropy gradient: H = -sum p log p; minimize -ent_coef * H
            ent = -np.sum(np.where(masks, probs * log_probs_all, 0.0), axis=-1)
            d_ent_d_logits = -probs * (log_probs_all + ent[:, None])
            d_logits_ent = (-ent_coef / n) * np.where(masks, d_ent_d_logits, 0.0)
            d_logits = np.where(masks, d_logits_pg + d_logits_ent, 0.0)

            # Value loss gradient: 0.5 * vf_coef * mean((v - R)^2)
            d_values = (vf_coef / n) * (values - returns)

            # Backprop through Actor-Critic heads and two Tanh layers
            h2, h1, x = cache["h2"], cache["h1"], cache["x"]
            grads = {
                "Wa": h2.T @ d_logits,
                "ba": np.sum(d_logits, axis=0),
                "Wc": h2.T @ d_values[:, None],
                "bc": np.array([np.sum(d_values)], dtype=np.float64),
            }
            d_h2 = d_logits @ self.params["Wa"].T + d_values[:, None] @ self.params["Wc"].T
            d_z2 = d_h2 * (1.0 - h2 * h2)
            grads["W2"] = h1.T @ d_z2
            grads["b2"] = np.sum(d_z2, axis=0)

            d_h1 = d_z2 @ self.params["W2"].T
            d_z1 = d_h1 * (1.0 - h1 * h1)
            grads["W1"] = x.T @ d_z1
            grads["b1"] = np.sum(d_z1, axis=0)

            # Global gradient norm clip
            total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
            scale = min(1.0, max_grad_norm / max(total_norm, 1e-12))

            self._step += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            for k, g in grads.items():
                g = g * scale
                self._m[k] = b1 * self._m[k] + (1.0 - b1) * g
                self._v[k] = b2 * self._v[k] + (1.0 - b2) * (g * g)
                m_hat = self._m[k] / (1.0 - b1**self._step)
                v_hat = self._v[k] / (1.0 - b2**self._step)
                self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            last_pg = float(-np.mean(surrogate))
            last_vf = float(0.5 * np.mean((values - returns) ** 2))
            last_ent = float(np.mean(ent))

        return {"pg_loss": last_pg, "vf_loss": last_vf, "entropy": last_ent}


def rollout_scene(
    scene: GridScene,
    policy: SharedPPOPolicy,
    rng: np.random.Generator,
    temperature: float = 1.0,
    gamma: float = 0.98,
    gae_lambda: float = 0.95,
) -> Tuple[Dict[str, List[Tuple[int, int]]], List[dict], float]:
    """Roll out all nets sequentially, validate each net, and compute per-net GAE."""
    committed: Dict[str, List[Tuple[int, int]]] = {}
    transitions: List[dict] = []
    total_reward = 0.0

    order = sorted(scene.nets, key=lambda n: (n.start[1], n.name))
    step_limit = scene.width + 2 * scene.height

    for net in order:
        env = NetRoutingEnv(scene, net, committed)
        traj: List[dict] = []
        success = False
        for _ in range(step_limit):
            mask = env.action_mask()
            if not mask.any():
                break
            obs = env.observation()
            action, logp, val = policy.act(obs, mask, rng, temperature=temperature)
            r, success = env.step(action)
            traj.append({"obs": obs, "mask": mask, "action": action, "logp": logp, "val": val, "reward": r})
            total_reward += r
            if env.done:
                break

        if success:
            cand = {**committed, net.name: list(env.path)}
            chk = independent_validate(scene, cand)
            if all(k in chk["valid_nets"] for k in cand):
                committed[net.name] = list(env.path)
            else:
                success = False

        if not success and traj:
            traj[-1]["reward"] -= 1.5
            total_reward -= 1.5

        # Generalized Advantage Estimation (GAE) per net trajectory
        gae = 0.0
        next_val = 0.0
        for item in reversed(traj):
            delta = item["reward"] + gamma * next_val - item["val"]
            gae = delta + gamma * gae_lambda * gae
            item["adv"] = gae
            item["ret"] = gae + item["val"]
            next_val = item["val"]
        transitions.extend(traj)

    return committed, transitions, total_reward


def evaluate_policy(
    scenes: List[GridScene],
    policy: SharedPPOPolicy,
    seed: int = 101,
    temperature: float = 0.35,
) -> float:
    rng = np.random.default_rng(seed)
    valid_total, net_total = 0, 0
    for sc in scenes:
        paths, _, _ = rollout_scene(sc, policy, rng, temperature=temperature)
        chk = independent_validate(sc, paths)
        valid_total += chk["valid_count"]
        net_total += chk["total_nets"]
    return valid_total / max(net_total, 1)


@dataclass
class TrainHistory:
    episodes: List[int]
    train_rates: List[float]
    train_rewards: List[float]
    val_episodes: List[int]
    val_rates: List[float]


def train_ppo(
    train_scenes: List[GridScene],
    val_scenes: List[GridScene],
    episodes: int = 160,
    batch_scenes: int = 4,
    seed: int = 11,
    val_interval: int = 20,
) -> Tuple[SharedPPOPolicy, TrainHistory]:
    """Train SharedPPOPolicy online across mini-batches of scenes."""
    rng = np.random.default_rng(seed)
    policy = SharedPPOPolicy(seed=seed)

    hist = TrainHistory([], [], [], [0], [evaluate_policy(val_scenes, policy, seed=101)])

    for ep in range(1, episodes + 1):
        batch_trans: List[dict] = []
        ep_valid, ep_nets, ep_rew = 0, 0, 0.0
        chosen = rng.choice(len(train_scenes), size=batch_scenes, replace=True)
        for idx in chosen:
            sc = train_scenes[int(idx)]
            paths, trans, rew = rollout_scene(sc, policy, rng, temperature=1.0)
            batch_trans.extend(trans)
            ep_valid += len(paths)
            ep_nets += len(sc.nets)
            ep_rew += rew

        if batch_trans:
            policy.ppo_update(
                obs=np.stack([t["obs"] for t in batch_trans]),
                masks=np.stack([t["mask"] for t in batch_trans]),
                actions=np.array([t["action"] for t in batch_trans], dtype=np.int64),
                old_logp=np.array([t["logp"] for t in batch_trans], dtype=np.float64),
                returns=np.array([t["ret"] for t in batch_trans], dtype=np.float64),
                advantages=np.array([t["adv"] for t in batch_trans], dtype=np.float64),
            )

        hist.episodes.append(ep)
        hist.train_rates.append(ep_valid / max(ep_nets, 1))
        hist.train_rewards.append(ep_rew / batch_scenes)

        if ep % val_interval == 0 or ep == episodes:
            hist.val_episodes.append(ep)
            hist.val_rates.append(evaluate_policy(val_scenes, policy, seed=101))

    return policy, hist
