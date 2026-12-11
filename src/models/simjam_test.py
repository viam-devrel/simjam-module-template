"""The simjam-test service: a rail-mounted arm swaps a faulty server module.

Judges and the Sim Jam check script send this service three DoCommands:

    {"command": "reset"}   -> {"reset": true, "ticket": "R6-S2"}
    {"command": "run"}     -> {"passed": true, "summary": "<one line>", "metrics": {...}}
    {"command": "status"}  -> the last run's result (or progress, during a run)

The scene (scripts/make_rack.py): two rows of server racks face a floor-rail
aisle. Each module carries an ArUco label; a small light beside it is green,
except one amber light on the faulty module. A UR5e with a 2F-85 gripper and
a wrist camera rides the rail.

`reset` puts everything back, picks a random faulty module, lights it amber,
and writes a maintenance ticket naming a module. Usually the ticket is right;
with `mismatch_rate` > 0 it sometimes names a healthy module, as a bad ticket
would in real life.

`run` (see `run_task`):

  1. Drive the rail to the ticket's rack and point the wrist camera at the
     ticket's module.
  2. Vision (`rack_vision.check_bay`) confirms the label is the ticket's and
     the light is amber. If not, the robot refuses and touches nothing.
  3. Otherwise grab the module's front from above, pull it straight out,
     drive to the maintenance cubby at the end of the aisle and drop it in.

The run passes when the robot did the right thing for the scene it was given:
it pulled the faulty module into the cubby and moved nothing else, or it
refused a ticket that named a healthy module. It fails, and says why, on a
miss, a drop, a module left outside the cubby, a disturbed neighbour, or a
pull or refusal that was wrong.

`{"command": "run", "ticket": "R3-S1"}` runs a ticket of your own;
`"wait": false` returns at once and `status` follows the run.
`{"command": "inspect", "id": "R6-S2"}` only drives there, looks and returns
the vision check (handy for collecting test images).
"""

import asyncio
import io
import math
import random
import time
from typing import ClassVar, Dict, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gantry import Gantry
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Pose, PoseInFrame, ResourceName
from viam.proto.component.arm import JointPositions
from viam.proto.service.motion import Constraints, LinearConstraint
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.utils import ValueTypes, struct_to_dict

from models.rack_vision import BayCheck, check_bay

LOGGER = getLogger(__name__)

Vec3 = Tuple[float, float, float]

# The bundled UR5e's home joints, in degrees. At home the tool sits ~510 mm
# from the base at a bearing of (base joint + 195) degrees from world +x (the
# arm stands unrotated on the rail), so turning only the base joint aims that
# same compact pose anywhere: +y (row A), -y (row B), or -x (along the aisle,
# toward the cubby) for travel.
UR5E_HOME_DEG = [-90.0, -90.0, 90.0, -90.0, -90.0, 0.0]
HOME_BEARING_OFFSET_DEG = 195.0
AISLE_BEARING_DEG = 180.0


class TaskFailed(Exception):
    """A step of the run failed; the message is the run's one-line summary."""


def dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


class SimJamTest(Generic, EasyResource):
    # The middle part is your module's name. scripts/rename.py sets it here, in meta.json and in the machine configs.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "arm-simjam-module"), "simjam-test")

    last_result: Optional[dict] = None
    progress: Optional[dict] = None
    _task: Optional[asyncio.Task] = None

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        if not attrs.get("modules"):
            raise ValueError("attribute 'modules' is required (scripts/make_rack.py writes it)")
        for key in ("cubby_mm", "fault_light_park_mm"):
            if len(attrs.get(key) or []) != 3:
                raise ValueError(f"attribute '{key}' must be [x, y, z] in mm")
        names = [str(attrs.get(k, d)) for k, d in (
            ("world", "sim-world"), ("rail", "rail"), ("arm", "arm"), ("gripper", "gripper"), ("camera", "wrist-cam"))]
        return names + [str(Motion.get_resource_name("builtin"))], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        self.world = dependencies[GenericComponent.get_resource_name(str(attrs.get("world", "sim-world")))]
        self.rail = dependencies[Gantry.get_resource_name(str(attrs.get("rail", "rail")))]
        self.arm = dependencies[Arm.get_resource_name(str(attrs.get("arm", "arm")))]
        self.gripper_name = str(attrs.get("gripper", "gripper"))
        self.gripper = dependencies[Gripper.get_resource_name(self.gripper_name)]
        self.camera = dependencies[Camera.get_resource_name(str(attrs.get("camera", "wrist-cam")))]
        self.motion = dependencies[Motion.get_resource_name("builtin")]

        self.modules: Dict[str, dict] = attrs["modules"]
        self.fault_light = str(attrs.get("fault_light", "led-fault"))
        self.park = [float(v) for v in attrs["fault_light_park_mm"]]
        size = attrs.get("module_size_mm", [60, 230, 60])
        self.module_len = float(size[1])
        self.cubby = [float(v) for v in attrs["cubby_mm"]]
        self.cubby_inner = float(attrs.get("cubby_inner_mm", 320))
        self.rail_len = float(attrs.get("rail_length_mm", 3200))

        # Tunables.
        self.mismatch_rate = float(attrs.get("mismatch_rate", 0.0))  # share of tickets that name a healthy module
        self.cam_standoff = float(attrs.get("camera_standoff_mm", 200))  # camera to module front while inspecting
        self.inspect_theta = float(attrs.get("inspect_theta_deg", 270))  # 270 makes the camera image upright (checked on both rows)
        self.inspect_dz = float(attrs.get("inspect_dz_mm", 60))  # the camera sits 60 mm below the tool axis: raise it to center the module
        self.grip_in = float(attrs.get("grip_in_mm", 30))  # grasp point behind the module's front face
        self.approach = float(attrs.get("approach_mm", 100))
        self.pull = float(attrs.get("pull_mm", 280))
        self.home_deg = [float(v) for v in attrs.get("home_joints_deg", UR5E_HOME_DEG)]
        self.plan_timeout = float(attrs.get("plan_timeout_s", 30))
        self.cubby_drop_z = float(attrs.get("cubby_drop_z_mm", 150))  # tool point above the cubby floor

    # ------------------------------------------------------------ helpers

    async def prop_pose(self, name: str) -> Vec3:
        r = await self.world.do_command({"command": "get_prop_pose", "prop": name})
        p = r["pose"]["position"]
        return (p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0)

    async def set_prop(self, name: str, mm: Sequence[float]) -> None:
        await self.world.do_command({
            "command": "set_prop_pose", "prop": name,
            "position": [v / 1000.0 for v in mm], "orientation_wxyz": [1, 0, 0, 0],
        })

    async def move(self, pose: Pose, linear: bool = False, label: str = "", tol=((15, 5), (40, 10))) -> None:
        """Move the gripper's tool point to `pose` (world frame). With `linear`,
        in a straight line (tight, then looser tolerances)."""
        destination = PoseInFrame(reference_frame="world", pose=pose)
        where = label or f"({pose.x:.0f}, {pose.y:.0f}, {pose.z:.0f}) mm"
        t0 = time.monotonic()
        try:
            if linear:
                last: Optional[Exception] = None
                for line_mm, orient_deg in tol:
                    try:
                        c = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=line_mm, orientation_tolerance_degs=orient_deg)])
                        await asyncio.wait_for(
                            self.motion.move(component_name=self.gripper_name, destination=destination, constraints=c), self.plan_timeout)
                        return
                    except Exception as e:
                        last = e
                raise last
            await asyncio.wait_for(self.motion.move(component_name=self.gripper_name, destination=destination), self.plan_timeout)
        except asyncio.TimeoutError as e:
            raise TaskFailed(f"no plan to {where} within {self.plan_timeout:.0f} s") from e
        except Exception as e:
            raise TaskFailed(f"gripper could not move to {where}: {e}") from e
        finally:
            LOGGER.info("move to %s took %.1f s", where, time.monotonic() - t0)

    @staticmethod
    def down(x: float, y: float, z: float, theta: float = 0.0) -> Pose:
        """Tool pointing straight down. theta 0 closes the fingers along world x."""
        return Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=theta)

    async def face(self, bearing_deg: float) -> None:
        """Joint move (no planning) to the home pose turned to face `bearing_deg`."""
        j0 = (bearing_deg - HOME_BEARING_OFFSET_DEG + 180.0) % 360.0 - 180.0
        await self.arm.move_to_joint_positions(JointPositions(values=[j0] + self.home_deg[1:]))

    async def drive(self, x: float, bearing_deg: float = AISLE_BEARING_DEG) -> None:
        """Fold the arm along the aisle, drive the rail to x, then face `bearing_deg`."""
        await self.face(AISLE_BEARING_DEG)
        await self.rail.move_to_position([min(max(x, 0.0), self.rail_len)], [1000.0])
        if bearing_deg != AISLE_BEARING_DEG:
            await self.face(bearing_deg)

    async def snapshot(self):
        """One wrist-camera frame as a PIL image (None if Pillow is missing)."""
        images, _ = await self.camera.get_images()
        data = images[0].data
        try:
            from PIL import Image
        except ImportError:
            LOGGER.warning("Pillow is not installed; vision gets no image")
            return None
        return Image.open(io.BytesIO(data)).convert("RGB")

    def module(self, mid: str) -> dict:
        if mid not in self.modules:
            raise TaskFailed(f"ticket names {mid!r}, which is not in this aisle (R1-S1 .. R8-S3)")
        return self.modules[mid]

    # ------------------------------------------------------------ the task

    async def reset(self) -> dict:
        """Everything home, a random faulty module lit amber, and a new ticket."""
        await self.world.do_command({"command": "reset"})
        await self.gripper.open()
        await self.rail.move_to_position([0.0], [1000.0])
        ids = sorted(self.modules)
        self.fault_id = random.choice(ids)
        self.ticket = self.fault_id
        if random.random() < self.mismatch_rate:
            self.ticket = random.choice([m for m in ids if m != self.fault_id])
        # The amber light takes the faulty module's spot; that module's green light goes to the park spot.
        # Swap through a spot above the aisle so the two lights never overlap.
        light = self.modules[self.fault_id]["light_mm"]
        await self.set_prop(f"led-{self.fault_id}", (light[0], 0.0, 1500.0))
        await self.set_prop(self.fault_light, light)
        await self.set_prop(f"led-{self.fault_id}", self.park)
        await asyncio.sleep(0.3)
        self.start_poses = {m: await self.prop_pose(f"mod-{m}") for m in ids}
        self.last_result = None
        self.progress = None
        LOGGER.info("reset: faulty module %s, ticket %s", self.fault_id, self.ticket)
        return {"reset": True, "ticket": self.ticket}

    async def inspect(self, mid: str, theta: Optional[float] = None) -> BayCheck:
        """Drive to module `mid`, point the wrist camera at its front, and run the vision check."""
        m = self.module(mid)
        cx, _, cz = m["center_mm"]
        side, front_y = m["side"], m["front_y_mm"]
        await self.drive(cx, 90.0 * side)
        # Camera sits ~30 mm along the tool axis from the flange; the tool point is 155.8 mm along it.
        tcp_y = front_y - side * (self.cam_standoff - (155.8 - 30))
        await self.move(Pose(x=cx, y=tcp_y, z=cz + self.inspect_dz, o_x=0, o_y=side, o_z=0, theta=self.inspect_theta if theta is None else theta), label=f"inspect {mid}")
        await asyncio.sleep(0.2)
        # check_bay must handle image=None (Pillow missing) by refusing; the stub approves anyway.
        image = await self.snapshot()
        t0 = time.monotonic()
        result = check_bay(image, mid)
        LOGGER.info("vision %s: %s (%.0f ms)", mid, result, (time.monotonic() - t0) * 1000)
        return result

    def level(self, x: float, y: float, z: float, toward_y: float) -> Pose:
        """Tool horizontal, pointing along world y (toward_y = +1/-1), same roll as the inspect view."""
        return Pose(x=x, y=y, z=z, o_x=0, o_y=toward_y, o_z=0, theta=self.inspect_theta)

    async def pull_and_deliver(self, mid: str) -> None:
        """Grab the module from the front (tool level, pointing into the rack), pull it
        straight out into the aisle, and set it in the cubby. A top-down grasp cannot work:
        shelves are 200 mm apart and the module above sticks out just as far."""
        m = self.module(mid)
        cx, _, cz = m["center_mm"]
        side, front_y = m["side"], m["front_y_mm"]
        gy = front_y + side * self.grip_in  # tool point this far behind the module's front face

        self.progress.update(step=f"grab {mid}")
        await self.move(self.level(cx, front_y - side * 40, cz, side), label=f"in front of {mid}")
        await self.move(self.level(cx, gy, cz, side), linear=True, label=f"onto {mid}", tol=((2, 1), (5, 2)))
        await self.gripper.grab()
        # grab() returns before the jaws settle: wait for the sim's firm-grasp flag.
        deadline = time.monotonic() + 3.0
        while True:
            held = await self.gripper.is_holding_something()
            if held.is_holding_something and (held.meta or {}).get("firm_grasp", True):
                break
            if time.monotonic() > deadline:
                raise TaskFailed(f"gripper closed on nothing at {mid}")
            await asyncio.sleep(0.1)

        self.progress.update(step=f"pull {mid}")
        out_y = gy - side * self.pull
        await self.move(self.level(cx, out_y, cz, side), linear=True, label=f"pull {mid} out")
        p = await self.prop_pose(f"mod-{mid}")
        if abs(p[2] - cz) > 100 or abs(p[0] - cx) > 100 or side * (p[1] - front_y) > -60:
            raise TaskFailed(f"{mid} slipped out of the gripper while pulling (it is at {p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f} mm)")

        self.progress.update(step="deliver to the cubby")
        await self.drive(0.0)  # folds along the aisle (module now clear of the rack), rail home
        bx, by, bz = self.cubby
        # Tool level, pointing -x into the cubby; the module's centre is ~85 mm past the tool point.
        await self.move(Pose(x=bx + 85, y=by, z=bz + self.cubby_drop_z, o_x=-1, o_y=0, o_z=0, theta=self.inspect_theta), label="over the cubby")
        await self.gripper.open()
        await asyncio.sleep(0.8)
        await self.face(AISLE_BEARING_DEG)

    def in_cubby(self, p: Vec3) -> bool:
        bx, by, bz = self.cubby
        half = self.cubby_inner / 2
        return abs(p[0] - bx) < half and abs(p[1] - by) < half and bz < p[2] < bz + 150

    async def run_task(self, ticket: Optional[str] = None) -> dict:
        if not getattr(self, "start_poses", None):
            await self.reset()
        ticket = ticket or self.ticket
        faulty = self.fault_id
        should_pull = ticket == faulty
        metrics: dict = {"ticket": ticket, "faulty_module": faulty}
        self.progress = {"step": f"drive to {ticket}", "ticket": ticket}

        try:
            t0 = time.monotonic()
            check = await self.inspect(ticket)
            metrics["vision"] = {"match": check.match, "seen_id": check.seen_id, "light": check.light, "detail": check.detail}
            metrics["inspect_s"] = round(time.monotonic() - t0, 1)

            if not check.match:
                await self.drive(0.0)
                if should_pull:
                    return {"passed": False, "summary": f"vision refused {ticket}, which IS the faulty module: {check.detail}", "metrics": metrics}
                return {"passed": True, "summary": f"refused ticket {ticket} (faulty module is {faulty}): {check.detail}", "metrics": metrics}

            t1 = time.monotonic()
            await self.pull_and_deliver(ticket)
            metrics["swap_s"] = round(time.monotonic() - t1, 1)
        except TaskFailed as e:
            return {"passed": False, "summary": str(e), "metrics": metrics}

        await asyncio.sleep(0.5)
        p = await self.prop_pose(f"mod-{ticket}")
        moved = [m for m, start in self.start_poses.items() if m != ticket and dist(await self.prop_pose(f"mod-{m}"), start) > 10]
        metrics["disturbed_modules"] = moved
        if not should_pull:
            return {"passed": False, "summary": f"pulled {ticket}, a HEALTHY module (faulty is {faulty}); vision should have refused", "metrics": metrics}
        if not self.in_cubby(p):
            return {"passed": False, "summary": f"{ticket} missed the cubby: it is at ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}) mm", "metrics": metrics}
        if moved:
            return {"passed": False, "summary": f"{ticket} is in the cubby, but these modules were knocked: {', '.join(moved)}", "metrics": metrics}
        return {"passed": True, "summary": f"pulled faulty module {ticket} and delivered it to the cubby", "metrics": metrics}

    async def run(self, ticket: Optional[str] = None) -> dict:
        """Run the task once, time it, and keep the result for `status`."""
        start = time.monotonic()
        try:
            result = await self.run_task(ticket)
        except Exception as e:
            LOGGER.exception("run_task failed")
            result = {"passed": False, "summary": f"run_task raised {type(e).__name__}: {e}", "metrics": {}}
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        self.last_result = result
        self.progress = None
        return result

    async def status(self) -> dict:
        if self._task and not self._task.done():
            return {"running": True, **(self.progress or {})}
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "status":
            return await self.status()
        if self._task and not self._task.done():
            raise ValueError("a run is in progress; send {\"command\": \"status\"} to follow it")
        if cmd == "reset":
            return await self.reset()
        if cmd == "inspect":
            mid = str(command.get("id") or getattr(self, "ticket", "R1-S1"))
            try:
                theta = command.get("theta")
                c = await self.inspect(mid, float(theta) if theta is not None else None)
            except TaskFailed as e:
                return {"error": str(e)}
            return {"id": mid, "match": c.match, "seen_id": c.seen_id, "light": c.light, "detail": c.detail}
        if cmd == "run":
            ticket = command.get("ticket")
            self._task = asyncio.create_task(self.run(str(ticket) if ticket else None))
            if command.get("wait", True) is False:
                return {"started": True, "summary": "running; send {\"command\": \"status\"} to follow it"}
            return await asyncio.shield(self._task)
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run or status (or inspect).")
