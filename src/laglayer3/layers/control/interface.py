from typing import Any, Mapping, Protocol, Union

from laglayer3.domain.models import ExecutionAction, FlightReference


class FlightControlAdapter(Protocol):
    """飞控适配器的接口声明。"""

    # 清理飞控适配器的每机隐藏状态。
    def reset(self) -> None: ...

    # 将执行动作转换为平台控制量。
    def control(self, aircraft_id: str, aircraft_state: Mapping[str, Any],
                action: Union[FlightReference, ExecutionAction]): ...
