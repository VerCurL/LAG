"""PPO 的损失计算和参数更新。"""

import torch


def ppo_update(model, optimizer, config, log_prob, old_log_prob, entropy,
               advantage, value, target):
    """使用调用方提供的有效样本执行一次 PPO 参数更新。"""
    ratio = (log_prob - old_log_prob).exp()
    clip = config["clip"]
    actor_loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
    value_loss = (value - target).square().mean()
    loss = actor_loss + config["value_coef"] * value_loss - config["entropy_coef"] * entropy
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"],
                                   error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        log_ratio = log_prob - old_log_prob
        approx_kl = ((ratio - 1) - log_ratio).mean()
        clip_fraction = ((ratio - 1).abs() > clip).float().mean()
    return dict(actor_loss=actor_loss.item(), value_loss=value_loss.item(), entropy=entropy.item(),
                approx_kl=approx_kl.item(), clip_fraction=clip_fraction.item())
