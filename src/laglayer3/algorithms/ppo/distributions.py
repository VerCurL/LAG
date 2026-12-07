"""PPO 使用的动作概率分布。"""

import math

from torch.distributions import Normal
from torch.nn import functional as F


class SquashedNormal:
    """tanh 高斯，使用压缩前样本稳定计算联合概率。

    不对采样后的动作再裁剪。即使 float32 的 tanh 已舍入成 +/-1，
    保存的 latent 仍能准确重放其概率，避免 atanh 产生无穷值。
    """

    def __init__(self, mean, log_std):
        self.base = Normal(mean, log_std.exp())

    def sample(self, deterministic=False):
        latent = self.base.mean if deterministic else self.base.sample()
        return latent.tanh(), latent

    def log_prob_from_latent(self, latent):
        # log(1 - tanh(z)^2) 的稳定表达式；最后求和得到联合 log pi。
        log_jacobian = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
        return (self.base.log_prob(latent) - log_jacobian).sum(dim=-1)

    def entropy(self):
        """压缩后分布熵的重参数化单样本估计，可对策略参数求导。"""
        return -self.log_prob_from_latent(self.base.rsample())
