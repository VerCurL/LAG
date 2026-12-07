
"""执行层 PPO。每个训练片段保留采样时的 GRU 状态和时间顺序。"""

import numpy as np
import torch

from laglayer3.algorithms.ppo.buffer import Transition, advantages_for
from laglayer3.algorithms.ppo.distributions import SquashedNormal
from laglayer3.algorithms.ppo.ppo import ppo_update
from laglayer3.layers.execution.observation import OBSERVATION_SCHEMA, ROUTE_FEATURES, STATE_DIM
from laglayer3.layers.execution.models.model import ExecutionRouteNetwork

CHECKPOINT_SCHEMA = "laglayer3.execution_ppo.v2"


def model_kwargs(env, config):
    return dict(route_points=env.window_size, route_features=ROUTE_FEATURES,
                state_dim=STATE_DIM, hidden_dim=config["hidden_dim"])


@torch.no_grad()
def evaluate_action(model, observation, hidden, device, deterministic=False, return_latent=False):
    """输出四维归一化动作；采样器可额外保存压缩前样本供 PPO 重放。"""
    route, state = (torch.as_tensor(x, device=device)[None, None] for x in observation)
    parameters, value, hidden = model.actor_critic(route, state, hidden)
    distribution = SquashedNormal(*parameters)
    action, latent = distribution.sample(deterministic)
    log_prob = distribution.log_prob_from_latent(latent)
    result = (action[0, 0].cpu().numpy(), log_prob.item(), value.item(), hidden)
    if return_latent:
        return result + (latent[0, 0].cpu().numpy(),)
    return result


class ExecutionPPO:
    def __init__(self, env, config, seed, device):
        self.env, self.config, self.device = env, config, torch.device(device)
        self.random = np.random.default_rng(seed)
        self.model_kwargs = model_kwargs(env, config)
        torch.manual_seed(seed)
        self.model = ExecutionRouteNetwork(**self.model_kwargs).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["learning_rate"])
        for key in ("rollout_steps", "update_epochs", "chunk_length", "minibatch_chunks"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("{} 必须是正整数".format(key))
        self.observation = env.reset()
        self.hidden = self.zero_hidden()
        self.episode_return = 0.0
        self.total_steps = 0

    def zero_hidden(self):
        return torch.zeros((1, 1, self.model_kwargs["hidden_dim"]), device=self.device)

    def collect(self):
        transitions = []
        episodes = []
        for _ in range(self.config["rollout_steps"]):
            action, log_prob, value, hidden, latent = evaluate_action(
                self.model, self.observation, self.hidden, self.device, return_latent=True
            )
            observation, reward, terminated, truncated, metrics = self.env.step(action)
            self.episode_return += reward
            if terminated:
                next_value = 0.0
            else:
                next_value = self.bootstrap(observation, hidden)
            done = terminated or truncated
            transitions.append(Transition(self.observation, self.hidden.cpu(), action, latent,
                                          log_prob, value, reward, next_value, done))
            if done:
                episodes.append(dict(metrics, episode_return=self.episode_return))
                self.observation, self.hidden = self.env.reset(), self.zero_hidden()
                self.episode_return = 0.0
            else:
                self.observation, self.hidden = observation, hidden
        self.total_steps += len(transitions)
        return transitions, episodes

    @torch.no_grad()
    def bootstrap(self, observation, hidden):
        route, state = (torch.as_tensor(x, device=self.device)[None, None] for x in observation)
        _, value, _ = self.model.actor_critic(route, state, hidden)
        return value.item()

    def update(self, transitions):
        config = self.config
        advantages, returns = advantages_for(transitions, config["gamma"], config["gae_lambda"])
        # GRU 片段不会跨过 reset，末尾填充通过掩码排除。
        chunks = []
        start = 0
        for index, step in enumerate(transitions, 1):
            if step.episode_end or index - start == config["chunk_length"] or index == len(transitions):
                chunks.append(range(start, index))
                start = index
        losses = []
        width = config["minibatch_chunks"]
        for _ in range(config["update_epochs"]):
            order = self.random.permutation(len(chunks))
            for offset in range(0, len(order), width):
                batch = [chunks[index] for index in order[offset:offset + width]]
                losses.append(self.update_batch(batch, transitions, advantages, returns))
        return {key: float(np.mean([row[key] for row in losses])) for key in losses[0]}

    def update_batch(self, batch, transitions, advantages, returns):
        length = max(map(len, batch))
        indices = np.zeros((len(batch), length), dtype=np.int64)
        valid = np.zeros_like(indices, dtype=bool)
        for row, chunk in enumerate(batch):
            indices[row, :len(chunk)] = chunk
            valid[row, :len(chunk)] = True
        steps = [transitions[index] for index in indices.ravel()]
        def pack(values, dtype=None):
            tensor = torch.as_tensor(np.asarray(values), device=self.device, dtype=dtype)
            return tensor.reshape(*indices.shape, *tensor.shape[1:])
        routes = pack([step.observation[0] for step in steps])
        states = pack([step.observation[1] for step in steps])
        latents = pack([step.latent for step in steps])
        old_log = pack([step.log_prob for step in steps], torch.float32)
        hidden = torch.cat([transitions[chunk.start].hidden for chunk in batch], dim=1).to(self.device)
        mask = torch.as_tensor(valid, device=self.device)
        parameters, value, _ = self.model.actor_critic(routes, states, hidden)
        distribution = SquashedNormal(*(parameter[mask] for parameter in parameters))
        log_prob = distribution.log_prob_from_latent(latents[mask])
        entropy = distribution.entropy().mean()
        advantage = torch.as_tensor(advantages[indices[valid]], device=self.device)
        target = torch.as_tensor(returns[indices[valid]], device=self.device)
        return ppo_update(self.model, self.optimizer, self.config, log_prob, old_log[mask],
                          entropy, advantage, value[mask], target)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        torch.save(dict(schema=CHECKPOINT_SCHEMA, observation_schema=OBSERVATION_SCHEMA,
                        action_spec=self.env.action_codec.signature,
                        model_kwargs=self.model_kwargs, model=self.model.state_dict(),
                        optimizer=self.optimizer.state_dict(), steps=self.total_steps), temp)
        temp.replace(path)


def load_execution_model(path, env, config, device):
    data = torch.load(path, map_location=device, weights_only=True)
    expected = model_kwargs(env, config)
    if (data.get("schema"), data.get("observation_schema"), data.get("model_kwargs")) != (
        CHECKPOINT_SCHEMA, OBSERVATION_SCHEMA, expected
    ):
        raise ValueError("执行层检查点与模型或观测配置不匹配")
    if data.get("action_spec") != env.action_codec.signature:
        raise ValueError("执行层检查点与连续动作配置不匹配")
    model = ExecutionRouteNetwork(**expected).to(device)
    model.load_state_dict(data["model"])
    return model.eval()
