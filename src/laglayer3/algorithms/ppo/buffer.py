"""回合采样记录与优势计算。"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Transition:
    observation: tuple
    hidden: torch.Tensor
    action: np.ndarray
    latent: np.ndarray
    log_prob: float
    value: float
    reward: float
    next_value: float
    episode_end: bool


def advantages_for(transitions, gamma, gae_lambda):
    advantages = np.empty(len(transitions), dtype=np.float32)
    running = 0.0
    for index in reversed(range(len(transitions))):
        step = transitions[index]
        delta = step.reward + gamma * step.next_value - step.value
        running = delta + gamma * gae_lambda * running * (not step.episode_end)
        advantages[index] = running
    returns = advantages + np.asarray([step.value for step in transitions], dtype=np.float32)
    return (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8), returns
