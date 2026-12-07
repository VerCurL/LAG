"""用于航迹跟踪的四维连续执行策略。"""

import torch
from torch import nn


class ExecutionRouteNetwork(nn.Module):
    """编码航迹和单机状态，输出四维高斯参数和值函数。

    四个通道依次对应高度、方向、地速和航迹倾角。高斯样本经 tanh
    变为归一化动作，再由环境的动作适配器换算为有单位的飞控参考量。
    """
    def __init__(self, route_points: int = 20, state_dim: int = 17,
                 hidden_dim: int = 128, route_features: int = 5) -> None:
        """创建航迹编码器、状态编码器、GRU 和动作头。"""
        super().__init__()
        self.route_encoder = nn.Sequential(
            nn.Linear(route_points * route_features, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
        self.action_mean = nn.Linear(hidden_dim, 4)
        self.action_log_std = nn.Parameter(torch.full((4,), -0.5))
        self.value_head = nn.Linear(hidden_dim, 1)
        # 初始目标靠近动作适配器的中心；四个通道仍独立参与采样和学习。
        nn.init.orthogonal_(self.action_mean.weight, gain=0.01)
        nn.init.zeros_(self.action_mean.bias)

    def forward(self, route: torch.Tensor, state: torch.Tensor, hidden=None):
        """处理一个时刻，返回高斯参数和新的隐藏状态。"""
        parameters, _, hidden = self.actor_critic(route.unsqueeze(1), state.unsqueeze(1), hidden)
        return tuple(parameter[:, 0] for parameter in parameters), hidden

    def actor_critic(self, route, state, hidden=None):
        """保留批次和时间维度，让 PPO 按原始时序重放采样片段。"""
        route_features = self.route_encoder(route.flatten(start_dim=-2))
        state_features = self.state_encoder(state)
        features = torch.cat((route_features, state_features), dim=-1)
        output, hidden = self.gru(features, hidden)
        mean = self.action_mean(output)
        log_std = self.action_log_std.clamp(-5.0, 2.0).expand_as(mean)
        return (mean, log_std), self.value_head(output).squeeze(-1), hidden
