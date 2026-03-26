"""
REINFORCE-based RL trainer for the reformulation policy.

Algorithm:
  For each episode:
    1. Sample an ILP instance from the training set
    2. Run policy for max_steps steps:
       a. Encode instance as bipartite graph
       b. Sample action (op_type, var_indices, con_indices)
       c. Apply operator to get new ILP
       d. Compute LP-gap reward
       e. Update the ILP state
    3. Compute cumulative discounted return
    4. Policy gradient update with entropy regularization

Baseline: exponential moving average of returns (reduces variance).
"""

from __future__ import annotations
import time
import random
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..data.ilp_instance import ILPInstance
from ..data.graph import ilp_to_graph_with_lp
from ..operators.registry import OperatorRegistry
from ..operators.base import OperatorAction
from ..rewards.lp_gap import compute_lp_relaxation, compute_reward
from ..models.policy import ReformulationPolicy


@dataclass
class Episode:
    """Stores one episode's transitions for computing returns."""
    log_probs: List[torch.Tensor] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    entropies: List[torch.Tensor] = field(default_factory=list)
    op_choices: List[int] = field(default_factory=list)
    descriptions: List[str] = field(default_factory=list)


class RLTrainer:
    """
    REINFORCE trainer with exponential moving average baseline.
    """

    def __init__(
        self,
        policy: ReformulationPolicy,
        registry: OperatorRegistry,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        baseline_decay: float = 0.99,
        max_steps: int = 3,
        device: str = "cpu",
        ckpt_dir: str = "checkpoints/rl",
    ):
        self.policy = policy.to(device)
        self.registry = registry
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.baseline_decay = baseline_decay
        self.max_steps = max_steps
        self.device = device
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = optim.Adam(
            policy.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.baseline = 0.0  # EMA baseline

        # Logging
        self.episode_rewards: List[float] = []
        self.op_counts = [0] * len(registry)

    def train(
        self,
        instances: List[ILPInstance],
        n_episodes: int = 5000,
        temperature: float = 1.0,
        log_every: int = 50,
        eval_every: int = 200,
        val_instances: Optional[List[ILPInstance]] = None,
        verbose: bool = True,
    ) -> dict:
        """Main training loop."""
        history = {
            "episode_reward": [],
            "val_reward": [],
            "op_distribution": [],
        }

        best_val_reward = -float("inf")

        for episode in range(1, n_episodes + 1):
            # Sample random instance
            ilp = random.choice(instances)

            ep = self._run_episode(ilp, temperature=temperature)

            # Compute returns
            returns = self._compute_returns(ep.rewards)

            # REINFORCE update
            loss = self._policy_gradient_loss(ep, returns)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()

            # Update baseline
            ep_reward = sum(ep.rewards)
            self.baseline = (
                self.baseline_decay * self.baseline
                + (1 - self.baseline_decay) * ep_reward
            )
            self.episode_rewards.append(ep_reward)

            for op_idx in ep.op_choices:
                self.op_counts[op_idx] += 1

            history["episode_reward"].append(ep_reward)

            if verbose and episode % log_every == 0:
                recent = np.mean(self.episode_rewards[-log_every:])
                op_dist = np.array(self.op_counts) / max(sum(self.op_counts), 1)
                print(
                    f"Episode {episode:5d}/{n_episodes} | "
                    f"avg_reward={recent:.4f} | "
                    f"baseline={self.baseline:.4f} | "
                    f"op_dist={[f'{x:.2f}' for x in op_dist]}"
                )
                history["op_distribution"].append(op_dist.tolist())

            if val_instances and episode % eval_every == 0:
                val_r = self.evaluate(val_instances)
                history["val_reward"].append(val_r)
                if verbose:
                    print(f"  [Eval] mean_val_reward={val_r:.4f}")
                if val_r > best_val_reward:
                    best_val_reward = val_r
                    self.save(self.ckpt_dir / "best.pt")

        return history

    def _run_episode(
        self,
        ilp: ILPInstance,
        temperature: float = 1.0,
    ) -> Episode:
        """Roll out one episode."""
        ep = Episode()
        current_ilp = ilp.copy()

        for step in range(self.max_steps):
            graph = ilp_to_graph_with_lp(current_ilp)

            # Sample action
            op_idx, var_indices, con_indices, out = self.policy.sample_action(
                graph, temperature=temperature
            )

            # Log prob and entropy
            lp = self.policy.log_prob(out, op_idx, var_indices, con_indices)
            ent = self.policy.entropy(out)

            # Apply operator
            action = OperatorAction(var_indices=var_indices, con_indices=con_indices)
            op = self.registry[op_idx]
            result = op.apply(current_ilp, action)

            # Reward
            reward = compute_reward(current_ilp, result.ilp, normalize=True)

            ep.log_probs.append(lp)
            ep.rewards.append(reward)
            ep.entropies.append(ent)
            ep.op_choices.append(op_idx)
            ep.descriptions.append(result.description)

            if result.success:
                current_ilp = result.ilp

        return ep

    def _compute_returns(self, rewards: List[float]) -> List[float]:
        """Discounted returns G_t = sum_{t'>=t} gamma^{t'-t} r_{t'}."""
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        return returns

    def _policy_gradient_loss(self, ep: Episode, returns: List[float]) -> torch.Tensor:
        """REINFORCE loss with baseline and entropy bonus."""
        loss = torch.tensor(0.0, device=self.device, requires_grad=True)

        for log_p, G, ent in zip(ep.log_probs, returns, ep.entropies):
            advantage = G - self.baseline
            # REINFORCE: maximize E[log_p * advantage]
            loss = loss + (-log_p * advantage - self.entropy_coef * ent)

        return loss / max(len(ep.rewards), 1)

    def evaluate(
        self,
        instances: List[ILPInstance],
        greedy: bool = True,
    ) -> float:
        """Evaluate mean total reward on a list of instances."""
        self.policy.eval()
        total_rewards = []

        with torch.no_grad():
            for ilp in instances:
                current_ilp = ilp.copy()
                ep_reward = 0.0

                for _ in range(self.max_steps):
                    graph = ilp_to_graph_with_lp(current_ilp)
                    op_idx, var_indices, con_indices, _ = self.policy.sample_action(
                        graph, greedy=greedy
                    )
                    action = OperatorAction(var_indices=var_indices, con_indices=con_indices)
                    result = self.registry[op_idx].apply(current_ilp, action)
                    r = compute_reward(current_ilp, result.ilp, normalize=True)
                    ep_reward += r
                    if result.success:
                        current_ilp = result.ilp

                total_rewards.append(ep_reward)

        self.policy.train()
        return float(np.mean(total_rewards))

    def save(self, path):
        torch.save({
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "baseline": self.baseline,
            "episode_rewards": self.episode_rewards,
            "op_counts": self.op_counts,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.baseline = ckpt["baseline"]
        self.episode_rewards = ckpt.get("episode_rewards", [])
        self.op_counts = ckpt.get("op_counts", [0] * len(self.registry))
