
"""检查固定航迹环境中的 BSL 调用次数和 JSBSim 时钟。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import math
import json
import torch

from laglayer3.config import load_yaml_config
from laglayer3.layers.execution.training.environment import make_execution_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training/execution/fixed_routes_ppo.yaml")
    args = parser.parse_args()
    torch.set_num_threads(1)
    env = make_execution_env(load_yaml_config(args.config), ROOT, seed=0)
    for route in ("straight", "turn_left"):
        env.reset(route)
        for action in ([0.2, 0.15, 0.1, 0.25], [-0.1, -0.1, -0.1, -0.2]):
            _, reward, _, _, info = env.step(action)
            delivered = env.simulation.control_adapter.controller.aircraft[
                env.aircraft.aircraft_id
            ].controller._reference
            for field, value in info["flight_reference"].items():
                assert delivered[field] == value, (field, delivered[field], value)
            print(json.dumps(dict(route=route, elapsed_seconds=env.elapsed,
                                  flight_reference=info["flight_reference"]), allow_nan=False))
        snapshot = env.simulation.snapshot()
        controller = env.simulation.control_adapter.controller
        assert controller.control_steps[env.aircraft.aircraft_id] == 2
        assert math.isclose(snapshot.timestamp, 0.4, abs_tol=1e-9)
        print("route={} t={:.1f} reward={:.4f} position_error_m={:.2f}".format(
            route, snapshot.timestamp, reward, info["position_error_m"]
        ))


if __name__ == "__main__":
    main()
