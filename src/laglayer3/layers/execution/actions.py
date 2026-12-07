"""连续策略动作与飞控物理参考量之间的唯一单位转换入口。"""

from dataclasses import dataclass
import math

import numpy as np

from laglayer3.domain.models import FlightReference


ACTION_FIELDS = ("height_m", "heading_rad", "ground_speed_mps", "gamma_ref_rad")
ACTION_SCHEMA = "laglayer3.flight_reference.relative.v1"


def ground_speed(aircraft):
    """地速是 NED 三维速度的模长，包含垂直分量。"""
    speed = math.hypot(*aircraft.velocity_ned_mps)
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("连续飞行参考要求当前 NED 速度模长为正有限数")
    return speed


@dataclass(frozen=True)
class FlightReferenceCodec:
    """将四维 [-1,1] 动作转换成相对当前飞机状态的绝对参考量。"""

    height_delta_m: float
    heading_delta_deg: float
    ground_speed_delta_mps: float
    gamma_limit_deg: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (
                not math.isfinite(value) or value <= 0
            ):
                raise ValueError("{} 必须为正有限数".format(name))
        if self.heading_delta_deg > 180:
            raise ValueError("heading_delta_deg 不能超过 180 度")
        if self.gamma_limit_deg >= 90:
            raise ValueError("gamma_limit_deg 必须小于 90 度")

    @property
    def signature(self):
        """写入检查点，防止评估时使用不同的动作语义或范围。"""
        return dict(schema=ACTION_SCHEMA, fields=list(ACTION_FIELDS), **vars(self))

    @property
    def scales(self):
        return np.asarray((self.height_delta_m, math.radians(self.heading_delta_deg),
                           self.ground_speed_delta_mps, math.radians(self.gamma_limit_deg)))

    @staticmethod
    def validate_action(action):
        values = np.asarray(action)
        if values.shape != (4,) or values.dtype.kind not in "fiu" or (
            not np.isfinite(values).all() or (values < -1).any() or (values > 1).any()
        ):
            raise ValueError("连续执行动作须为 [-1,1] 内的四维有限数值")
        return values.astype(np.float64)

    def decode(self, action, aircraft):
        values = self.validate_action(action)
        speed = ground_speed(aircraft)
        # 低速时收窄对称速度幅度，保证零动作保持当前速度，且 -1 仍严格为正。
        # 不裁剪采样动作，从而保持 PPO 的采样概率与执行动作一致。
        speed_span = min(self.ground_speed_delta_mps, float(np.nextafter(speed, 0.0)))
        return FlightReference(
            height_m=aircraft.altitude_m + values[0] * self.height_delta_m,
            heading_rad=math.radians(aircraft.heading_deg + values[1] * self.heading_delta_deg),
            ground_speed_mps=speed + values[2] * speed_span,
            gamma_ref_rad=values[3] * math.radians(self.gamma_limit_deg),
        )

    def current_reference(self, aircraft):
        """仅在 reset 时用实测飞行状态初始化上一参考量。"""
        north, east, down = aircraft.velocity_ned_mps
        return FlightReference(aircraft.altitude_m, math.radians(aircraft.heading_deg),
                               ground_speed(aircraft), math.atan2(-down, math.hypot(north, east)))

    def relative_features(self, reference, aircraft):
        """上一物理指令相对当前状态的误差，作为循环策略的输入。"""
        return np.asarray((
            reference.height_m - aircraft.altitude_m,
            math.remainder(reference.heading_rad - math.radians(aircraft.heading_deg), 2 * math.pi),
            reference.ground_speed_mps - ground_speed(aircraft),
            reference.gamma_ref_rad,
        ), dtype=np.float64) / self.scales

    def change(self, reference, previous):
        """物理参考变化按各维幅度归一化，航向采用最短角差。"""
        delta = np.asarray((
            reference.height_m - previous.height_m,
            math.remainder(reference.heading_rad - previous.heading_rad, 2 * math.pi),
            reference.ground_speed_mps - previous.ground_speed_mps,
            reference.gamma_ref_rad - previous.gamma_ref_rad,
        ))
        return float(np.abs(delta / self.scales).mean())
