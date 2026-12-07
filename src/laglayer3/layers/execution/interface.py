from typing import Protocol, Union

from laglayer3.domain.models import ExecutionAction, FlightReference, LocalObservation, RoutePrediction


class ExecutionPolicyProvider(Protocol):
    """执行层策略提供者的接口。"""

    # 清理指定飞机的执行策略记忆状态。
    def reset(self, aircraft_id: str) -> None: ...

    # 根据航迹和局部观测生成执行动作。
    def act(
        self, observation: LocalObservation, route: RoutePrediction
    ) -> Union[FlightReference, ExecutionAction]: ...
