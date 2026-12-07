from typing import Mapping, Protocol

from laglayer3.domain.models import TeamObservation


class HeadPolicyProvider(Protocol):
    """首脑层策略提供者的接口。"""

    # 清理首脑策略的记忆状态。
    def reset(self) -> None: ...

    # 根据团队观测生成当前首脑决策。
    def decide(
        self, observation: TeamObservation, timestamp: float
    ) -> Mapping[str, object]: ...
