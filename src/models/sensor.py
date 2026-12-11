import asyncio
import random
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple
from typing_extensions import Self
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName, Geometry
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.components.sensor import Sensor
from viam.components.generic import Generic
from viam.utils import SensorReading, ValueTypes, struct_to_dict

DEFAULT_SCALES = {"container_1_g": "scale-1", "container_2_g": "scale-2"}

# Berry pool masses in grams (must match sim-world props).
BERRY_G: Dict[str, int] = {
    "berry-1": 12, "berry-2": 9, "berry-3": 15, "berry-4": 7, "berry-5": 11,
    "berry-6": 13, "berry-7": 10, "berry-8": 27, "berry-9": 12, "berry-10": 14,
    "berry-11": 8, "berry-12": 11, "berry-13": 10, "berry-14": 13, "berry-15": 15,
    "berry-16": 9, "berry-17": 12, "berry-18": 14, "berry-19": 10, "berry-20": 11,
    "berry-21": 8, "berry-22": 13, "berry-23": 15, "berry-24": 12, "berry-25": 9,
    "berry-26": 10, "berry-27": 14, "berry-28": 11, "berry-29": 13, "berry-30": 12,
}
CONTAINER_G = 50
CONTAINER_CENTERS = [(0.32, -0.22), (0.32, 0.22)]


def _scale_map(config: ComponentConfig) -> Dict[str, str]:
    attrs = struct_to_dict(config.attributes)
    scales = attrs.get("scales")
    if isinstance(scales, dict) and scales:
        return {str(k): str(v) for k, v in scales.items()}
    return dict(DEFAULT_SCALES)


def _world_name(config: ComponentConfig) -> str:
    return str(struct_to_dict(config.attributes).get("world", "sim-world"))


def _plan(min_total: float, max_total: float) -> Optional[List[List[str]]]:
    lo, hi = min_total - CONTAINER_G, max_total - CONTAINER_G
    for _ in range(1000):
        pool = list(BERRY_G.keys())
        random.shuffle(pool)
        plan: List[List[str]] = []
        ok = True
        for _c in CONTAINER_CENTERS:
            target = random.uniform(lo, hi)
            picked: List[str] = []
            total = 0
            for b in list(pool):
                if total + BERRY_G[b] <= target:
                    picked.append(b)
                    total += BERRY_G[b]
                    pool.remove(b)
            if total < lo:
                ok = False
                break
            plan.append(picked)
        if ok:
            return plan
    return None


class Sensor(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "fruits"), "sensor")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        self = super().new(config, dependencies)
        self.scales: Dict[str, Sensor] = {}
        for label, scale_name in _scale_map(config).items():
            dep = dependencies.get(Sensor.get_resource_name(scale_name))
            if dep is None:
                raise ValueError(f"scale '{scale_name}' not found")
            self.scales[label] = dep  # type: ignore[assignment]
        self.world = dependencies.get(Generic.get_resource_name(_world_name(config)))
        return self

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return list(_scale_map(config).values()) + [_world_name(config)], []

    async def _fill_random(self, command: Mapping[str, ValueTypes], timeout: Optional[float]) -> Dict[str, ValueTypes]:
        if self.world is None:
            raise ValueError("world component not found")
        min_total = float(command.get("min_total_g", 200))  # type: ignore[arg-type]
        max_total = float(command.get("max_total_g", 250))  # type: ignore[arg-type]
        plan = _plan(min_total, max_total)
        if plan is None:
            raise ValueError("could not find a berry split in range; widen the range or add berries")
        await self.world.do_command({"command": "park_props", "props": list(BERRY_G.keys())})
        await asyncio.sleep(0.5)
        for (cx, cy), berries in zip(CONTAINER_CENTERS, plan):
            for b in berries:
                pos = [cx + random.uniform(-0.05, 0.05), cy + random.uniform(-0.05, 0.05), 0.26]
                await self.world.do_command({"command": "set_prop_pose", "prop": b, "position": pos, "orientation_wxyz": [1, 0, 0, 0]})
                await asyncio.sleep(0.3)
        await asyncio.sleep(2.0)
        readings = await self.get_readings(timeout=timeout)
        result: Dict[str, ValueTypes] = {"measured": dict(readings)}  # type: ignore[dict-item]
        for i, berries in enumerate(plan, start=1):
            result[f"container_{i}_berries"] = berries  # type: ignore[assignment]
            result[f"container_{i}_planned_g"] = CONTAINER_G + sum(BERRY_G[b] for b in berries)
        return result

    async def get_readings(self, *, extra: Optional[Mapping[str, Any]] = None, timeout: Optional[float] = None, **kwargs) -> Mapping[str, SensorReading]:
        out: Dict[str, SensorReading] = {}
        for label, scale in self.scales.items():
            r = await scale.get_readings(timeout=timeout)
            kg = float(r.get("weight_kg", 0.0))
            out[label] = round(kg * 1000.0, 1)
            out[label.replace("_g", "_stable")] = bool(r.get("stable", False))
        return out

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs) -> Mapping[str, ValueTypes]:
        if command.get("command") == "fill_random":
            return await self._fill_random(command, timeout)
        if command.get("command") == "tare":
            result: Dict[str, ValueTypes] = {}
            for label, scale in self.scales.items():
                result[label] = await scale.do_command({"command": "tare"}, timeout=timeout)
            return result
        raise NotImplementedError(f"unknown command: {command}")

    async def get_geometries(self, *, extra: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Sequence[Geometry]:
        return []
