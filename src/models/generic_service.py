import math
import struct
import zlib
from typing import ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple
import asyncio

from typing_extensions import Self
from viam.components.arm import Arm
from viam.proto.component.arm import JointPositions
from viam.components.camera import Camera
from viam.components.sensor import Sensor
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Pose, PoseInFrame, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.proto.service.motion import CollisionSpecification, Constraints, LinearConstraint
from viam.services.vision import VisionClient
from viam.utils import ValueTypes, struct_to_dict

# UR5e home pose in degrees (MuJoCo Menagerie 'home' keyframe). Override with the
# 'home_joints_deg' attribute.
DEFAULT_HOME_JOINTS_DEG: List[float] = [-90.0, -90.0, 90.0, -90.0, -90.0, 0.0]

# Named gripper positions in the world frame, millimetres, gripper pointing down.
# Override any of them with the 'positions' attribute, e.g.
#   "positions": {"above_berries": [-450, 0, 220]}
DEFAULT_POSITIONS: Dict[str, List[float]] = {
    "home": [300.0, 0.0, 500.0],
    "above_berries": [-450.0, 0.0, 250.0],
    "above_containers": [320.0, 0.0, 350.0],
    "above_container_1": [320.0, -220.0, 300.0],
    "above_container_2": [320.0, 220.0, 300.0],
}

# Positions that must use a specific arm configuration, as joint angles in degrees.
# These win over DEFAULT_POSITIONS so the planner can't pick an elbow-down solution.
# above_berries: elbow-up solution for gripper at (-450, 0, 250) mm pointing down.
# Override with the 'position_joints_deg' attribute.
DEFAULT_POSITION_JOINTS_DEG: Dict[str, List[float]] = {
    "above_berries": [-17.23, -97.34, 108.88, -101.54, -90.0, -107.23],
}
# Berry masses in grams (must match sim-world props berry-1..berry-30; all 7-20 g).
DEFAULT_BERRIES: Dict[str, float] = {
    "berry-1": 11.62, "berry-2": 9.56, "berry-3": 8.83, "berry-4": 15.84, "berry-5": 11.56,
    "berry-6": 12.62, "berry-7": 12.42, "berry-8": 7.83, "berry-9": 15.71, "berry-10": 15.91,
    "berry-11": 11.49, "berry-12": 7.0, "berry-13": 19.97, "berry-14": 8.5, "berry-15": 11.26,
    "berry-16": 15.38, "berry-17": 16.14, "berry-18": 7.76, "berry-19": 10.06, "berry-20": 9.99,
    "berry-21": 7.17, "berry-22": 8.53, "berry-23": 7.43, "berry-24": 10.56, "berry-25": 8.8,
    "berry-26": 20.0, "berry-27": 9.79, "berry-28": 11.16, "berry-29": 7.37, "berry-30": 11.78,
}

# Strawberry geometry for grasping from camera detections.
BERRY_HEIGHT_MM = 41.0       # average strawberry height
FLOOR_Z_MM = 0.0             # surface the berry pool rests on (world z, mm)
ABOVE_BERRY_CLEARANCE_MM = 100.0
MIN_GRASP_Z_MM = 4.0         # never send the fingertips lower than this (table/floor)
GRASP_Z_MM = 8.0             # fingertip height for the grasp: pads wrap the berry's fattest part
MIN_DETECTION_PX = 15        # ignore detections smaller than this on either side (noise)


def decode_png(data: bytes) -> Tuple[int, int, int, List[bytes]]:
    """Minimal PNG decoder (8-bit RGB/RGBA, non-interlaced). Returns (w, h, channels, rows)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat = 8, b""
    w = h = depth = ctype = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or ctype not in (2, 6) or interlace:
                raise ValueError("unsupported PNG format")
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        pos += 12 + length
    ch = 3 if ctype == 2 else 4
    raw = zlib.decompress(idat)
    stride = w * ch
    rows: List[bytes] = []
    prev = bytearray(stride)
    i = 0
    for _ in range(h):
        f = raw[i]
        line = bytearray(raw[i + 1:i + 1 + stride])
        i += 1 + stride
        for x in range(stride):
            a = line[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 255
        rows.append(bytes(line))
        prev = line
    return w, h, ch, rows


def red_mask_pixels(png: Tuple[int, int, int, List[bytes]], x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    """Pixels inside the box that look strawberry-red."""
    w, h, ch, rows = png
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w - 1, x1), min(h - 1, y1)
    out: List[Tuple[int, int]] = []
    for y in range(y0, y1 + 1):
        row = rows[y]
        for x in range(x0, x1 + 1):
            r, g, b = row[x * ch], row[x * ch + 1], row[x * ch + 2]
            if r > 90 and r > 1.4 * g and r > 1.4 * b:
                out.append((x, y))
    return out


def nearest_equivalent_yaw(theta: float, current: float) -> float:
    """Fingers are symmetric, so theta and theta+180 grip the same way: pick the one
    closest to the gripper's current yaw so the wrist turns as little as possible."""
    best = theta
    for k in range(-3, 4):
        cand = theta + 180.0 * k
        if abs(cand - current) < abs(best - current):
            best = cand
    return best


def thickest_cross_section(pts: List[Tuple[int, int]], bins: int = 12) -> Tuple[float, float, float, float]:
    """From mask pixels, find the berry's long axis and its widest slice.

    Returns (u, v, minor_du, minor_dv): the pixel at the middle of the widest
    slice and the unit direction across the berry there (where the fingers close).
    """
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts) / n
    syy = sum((p[1] - my) ** 2 for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts) / n
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)          # long (major) axis angle
    ax, ay = math.cos(ang), math.sin(ang)               # major axis
    bx, by = -ay, ax                                    # minor axis (across the berry)
    along = [((p[0] - mx) * ax + (p[1] - my) * ay, (p[0] - mx) * bx + (p[1] - my) * by) for p in pts]
    lo = min(a for a, _ in along)
    hi = max(a for a, _ in along)
    step = (hi - lo) / bins or 1.0
    best_w, best_c, best_m = -1.0, 0.0, 0.0
    for i in range(bins):
        a0, a1 = lo + i * step, lo + (i + 1) * step
        across = [c for a, c in along if a0 <= a < a1 or (i == bins - 1 and a == hi)]
        if len(across) < 3:
            continue
        width = max(across) - min(across)
        if width > best_w:
            best_w = width
            best_c = (a0 + a1) / 2
            best_m = (max(across) + min(across)) / 2
    u = mx + best_c * ax + best_m * bx
    v = my + best_c * ay + best_m * by
    return u, v, bx, by


def ov_to_matrix(ox: float, oy: float, oz: float, theta_deg: float) -> List[List[float]]:
    """Viam orientation vector -> 3x3 rotation matrix (ZYZ: Rz(lon) * Ry(lat) * Rz(theta))."""
    n = math.sqrt(ox * ox + oy * oy + oz * oz) or 1.0
    ox, oy, oz = ox / n, oy / n, oz / n
    lat = math.acos(max(-1.0, min(1.0, oz)))
    lon = 0.0 if abs(oz) > 1 - 1e-9 else math.atan2(oy, ox)
    th = math.radians(theta_deg)

    def rz(a: float) -> List[List[float]]:
        c, s = math.cos(a), math.sin(a)
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

    def ry(a: float) -> List[List[float]]:
        c, s = math.cos(a), math.sin(a)
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]

    def mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    return mul(mul(rz(lon), ry(lat)), rz(th))


def mat_vec(m: List[List[float]], v: Sequence[float]) -> List[float]:
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]

def best_subset(weights: Dict[str, float], target: float) -> List[str]:
    """Largest total at or under target (0/1 knapsack on whole grams)."""
    best: Dict[int, List[str]] = {0: []}
    for name, w in weights.items():
        g = int(round(w))
        for total in sorted(best.keys(), reverse=True):
            new = total + g
            if new <= target and new not in best:
                best[new] = best[total] + [name]
    return best[max(best.keys())]



class GenericService(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "fruits"), "generic-service")

    world: GenericComponent
    gripper: Gripper
    arm: Arm
    motion: Motion

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        for key in ("world", "gripper"):
            if not attrs.get(key):
                raise ValueError(f"attribute '{key}' (non-empty string) is required")
        deps = [attrs["world"], attrs["gripper"], attrs.get("motion", "builtin")]
        if attrs.get("arm"):
            deps.append(attrs["arm"])
        # Optional dependencies: the module still starts if these are missing.
        return deps, [
            attrs.get("camera", "berry-cam"),
            attrs.get("weights", "container-weights"),
            attrs.get("detector", "berry-detector"),
        ]

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        self = super().new(config, dependencies)
        attrs = struct_to_dict(config.attributes)
        self.world = dependencies[GenericComponent.get_resource_name(attrs["world"])]
        self.gripper_name = attrs["gripper"]
        self.gripper = dependencies[Gripper.get_resource_name(self.gripper_name)]
        self.motion = dependencies[Motion.get_resource_name(attrs.get("motion", "builtin"))]
        self.arm_name = attrs.get("arm", "pick-arm")
        self.arm = dependencies[Arm.get_resource_name(self.arm_name)]  # type: ignore[assignment]
        self.camera_name = attrs.get("camera", "berry-cam")
        self.camera: Optional[Camera] = dependencies.get(Camera.get_resource_name(self.camera_name))  # type: ignore[assignment]
        self.detector: Optional[VisionClient] = dependencies.get(  # type: ignore[assignment]
            VisionClient.get_resource_name(attrs.get("detector", "berry-detector")))
        self.min_detection_px = float(attrs.get("min_detection_px", MIN_DETECTION_PX))
        self.home_joints_deg: List[float] = [float(v) for v in (attrs.get("home_joints_deg") or DEFAULT_HOME_JOINTS_DEG)]
        self.weights: Optional[Sensor] = dependencies.get(Sensor.get_resource_name(attrs.get("weights", "container-weights")))  # type: ignore[assignment]
        self.positions: Dict[str, List[float]] = {k: list(v) for k, v in DEFAULT_POSITIONS.items()}
        for k, v in (attrs.get("positions") or {}).items():
            self.positions[str(k)] = [float(c) for c in v]
        self.position_joints: Dict[str, List[float]] = {k: list(v) for k, v in DEFAULT_POSITION_JOINTS_DEG.items()}
        for k, v in (attrs.get("position_joints_deg") or {}).items():
            self.position_joints[str(k)] = [float(c) for c in v]
        self.container_prop = attrs.get("container_prop", "container-1")
        # Camera mount offset from the arm flange, mm (matches berry-cam's frame).
        off = attrs.get("camera_offset_mm") or [0.0, -50.0, 0.0]
        self.camera_offset_mm = [float(c) for c in off]
        self.berry_height_mm = float(attrs.get("berry_height_mm", BERRY_HEIGHT_MM))
        self.floor_z_mm = float(attrs.get("berry_floor_z_mm", FLOOR_Z_MM))
        self.grasp_z_mm = float(attrs.get("grasp_z_mm", GRASP_Z_MM))
        # Obstacles the gripper may touch while grasping off the floor.
        self.floor_frames: List[str] = [str(f) for f in (attrs.get("floor_frames") or ["floor", "table"])]
        # Straight-line moves over the containers: allowed sideways drift (mm) and
        # the lowest height (mm) to travel at so the fingers clear the container rims.
        self.line_tolerance_mm = float(attrs.get("line_tolerance_mm", 5))
        self.container_travel_z_mm = float(attrs.get("container_travel_z_mm", 300))
        # Which way joint 6 turns the gripper's yaw (learned on the first rotate).
        self.wrist_yaw_sign = 1.0
        cxy = attrs.get("container_xy_mm") or [320, -220]
        self.container_xy = (float(cxy[0]), float(cxy[1]))
        self.berries: Dict[str, float] = dict(attrs.get("berries") or DEFAULT_BERRIES)
        self.target_g = float(attrs.get("target_g", 300))
        self.approach_mm = float(attrs.get("approach_mm", 120))
        self.grasp_offset_mm = float(attrs.get("grasp_offset_mm", 0))
        self.drop_height_mm = float(attrs.get("drop_height_mm", 250))
        self.container_radius_mm = float(attrs.get("container_radius_mm", 100))
        self.container_weight_g = 0.0
        self.packed: List[str] = []
        # Run counters, reset at the start of every fill/run.
        self.berries_attempted = 0   # pick attempts (each time it goes for a detected berry)
        self.berries_placed = 0      # berries that landed in a container (scale went up)
        return self

    async def _see(self) -> Dict[str, ValueTypes]:
        """Run the berry detector on the camera and report what it found."""
        if self.detector is None:
            raise ValueError("no vision service (set the 'detector' attribute, e.g. 'berry-detector')")
        detections = await self.detector.get_detections_from_camera(self.camera_name)
        self.logger.info(f"Found {len(detections)} detection(s) from {self.camera_name}")
        found: List[Dict[str, ValueTypes]] = []
        for i, d in enumerate(detections):
            self.logger.info(
                f"[{i}] label={d.class_name} confidence={d.confidence:.3f} "
                f"bbox=(x_min={d.x_min}, y_min={d.y_min}, x_max={d.x_max}, y_max={d.y_max})"
            )
            found.append({
                "label": d.class_name, "confidence": d.confidence,
                "x_min": d.x_min, "y_min": d.y_min, "x_max": d.x_max, "y_max": d.y_max,
            })
        return {"count": len(detections), "detections": found}  # type: ignore[dict-item]

    async def _current_theta(self) -> float:
        """The gripper's current yaw (orientation-vector theta, degrees)."""
        p = await self.arm.get_end_position()
        return float(p.theta)

    async def _move(self, x: float, y: float, z: float, theta: Optional[float] = None,
                    allow_floor: bool = False, linear: bool = False):
        """Planned move of the gripper, pointing down, at yaw theta degrees.

        With no theta, keeps the gripper's current yaw so the wrist doesn't spin.
        allow_floor lets the gripper's planning shapes touch the floor/table obstacles,
        for the last few mm of a grasp (the closed-finger shapes reach below the
        fingertips, so the planner otherwise refuses any pose near the floor).
        linear keeps the gripper on a straight line with a fixed orientation, so the
        arm slides there instead of folding through some other joint configuration.
        """
        if theta is None:
            theta = await self._current_theta()
        pose = Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=theta)
        constraints = None
        if allow_floor or linear:
            constraints = Constraints()
            if allow_floor:
                constraints.collision_specification.append(CollisionSpecification(allows=[
                    CollisionSpecification.AllowedFrameCollisions(frame1=self.gripper_name, frame2=f)
                    for f in self.floor_frames
                ]))
            if linear:
                constraints.linear_constraint.append(
                    LinearConstraint(line_tolerance_mm=self.line_tolerance_mm, orientation_tolerance_degs=2.0))
        try:
            await self.motion.move(component_name=self.gripper_name,
                                   destination=PoseInFrame(reference_frame="world", pose=pose),
                                   constraints=constraints)
        except Exception as e:
            self.logger.error(f"move to ({x:.0f}, {y:.0f}, {z:.0f}) theta={theta:.0f} failed: {e}")
            raise

    async def _intrinsics(self) -> Tuple[float, float, float, float]:
        """Camera fx, fy, cx, cy in pixels (falls back to a 60 deg vertical FOV, 1280x720)."""
        if self.camera is not None:
            try:
                props = await self.camera.get_properties()
                ip = props.intrinsic_parameters
                if ip.focal_x_px > 0 and ip.focal_y_px > 0:
                    return ip.focal_x_px, ip.focal_y_px, ip.center_x_px, ip.center_y_px
            except Exception as e:
                self.logger.warning(f"camera intrinsics unavailable, using defaults: {e}")
        f = 360.0 / math.tan(math.radians(30.0))
        return f, f, 640.0, 360.0

    async def _camera_pose(self) -> Tuple[List[float], List[List[float]]]:
        """Camera position (mm) and rotation in the world frame, from the arm flange pose."""
        p = await self.arm.get_end_position()
        r = ov_to_matrix(p.o_x, p.o_y, p.o_z, p.theta)
        off = mat_vec(r, self.camera_offset_mm)
        return [p.x + off[0], p.y + off[1], p.z + off[2]], r

    async def pixel_to_world(self, u: float, v: float, z: float) -> List[float]:
        """World (x, y) mm where the camera ray through pixel (u, v) crosses height z.

        Assumes the camera looks along its frame's +z with image x right and y down.
        """
        fx, fy, cx, cy = await self._intrinsics()
        cam_p, cam_r = await self._camera_pose()
        ray = mat_vec(cam_r, [(u - cx) / fx, (v - cy) / fy, 1.0])
        if abs(ray[2]) < 1e-6:
            raise ValueError("camera ray is parallel to the table; can't locate the berry")
        t = (z - cam_p[2]) / ray[2]
        if t <= 0:
            raise ValueError("berry plane is behind the camera; check the camera orientation")
        return [cam_p[0] + t * ray[0], cam_p[1] + t * ray[1], z]

    async def berry_middle(self, det: Mapping[str, ValueTypes]) -> List[float]:
        """World (x, y, z) mm of the middle of a detected berry's bounding box."""
        u = (float(det["x_min"]) + float(det["x_max"])) / 2.0  # type: ignore[arg-type]
        v = (float(det["y_min"]) + float(det["y_max"])) / 2.0  # type: ignore[arg-type]
        return await self.pixel_to_world(u, v, self.floor_z_mm + self.berry_height_mm / 2.0)

    async def berry_grasp(self, det: Mapping[str, ValueTypes]) -> Tuple[List[float], float, str]:
        """Where and how to grip a berry: (world x, y, z mid) of its thickest part,
        the gripper yaw theta in degrees so the fingers close across that part,
        and which method was used.

        Segments the red pixels in the detection box, finds the berry's long axis,
        and picks the widest slice across it. Falls back to the box centre, closing
        across the box's short side, if the image can't be read.
        """
        x0, y0 = int(det["x_min"]), int(det["y_min"])  # type: ignore[arg-type]
        x1, y1 = int(det["x_max"]), int(det["y_max"])  # type: ignore[arg-type]
        z_mid = self.floor_z_mm + self.berry_height_mm / 2.0
        u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        du, dv = (0.0, 1.0) if (x1 - x0) >= (y1 - y0) else (1.0, 0.0)
        method = "bbox"
        if self.camera is not None:
            try:
                img = await self.camera.get_image(mime_type="image/png")
                pts = red_mask_pixels(decode_png(bytes(img.data)), x0, y0, x1, y1)
                if len(pts) >= 30:
                    u, v, du, dv = thickest_cross_section(pts)
                    method = "mask"
            except Exception as e:
                self.logger.warning(f"berry segmentation failed, using bbox: {e}")
        # Turn the image-space closing direction into a world-space direction.
        p0 = await self.pixel_to_world(u, v, z_mid)
        p1 = await self.pixel_to_world(u + 20 * du, v + 20 * dv, z_mid)
        wx, wy = p1[0] - p0[0], p1[1] - p0[1]
        # Gripper pointing down (o = 0,0,-1) with yaw theta has its finger axis
        # (gripper x) along world (-cos theta, sin theta).
        theta = math.degrees(math.atan2(wy, -wx))
        # Pick the equivalent yaw closest to where the wrist already is.
        theta = nearest_equivalent_yaw(theta, await self._current_theta())
        return p0, theta, method

    async def pick_detected(self) -> Optional[Dict[str, ValueTypes]]:
        """Snap, then pick up the first detected berry by its thickest part. None if nothing was seen."""
        # Snap: run the detector on the camera.
        seen = await self._see()
        dets = [d for d in (seen.get("detections") or [])  # type: ignore[union-attr]
                if (d["x_max"] - d["x_min"]) >= self.min_detection_px  # type: ignore[index,operator]
                and (d["y_max"] - d["y_min"]) >= self.min_detection_px]  # type: ignore[index,operator]
        if not dets:
            return None
        first = dets[0]
        self.logger.info(f"picking detection {first}")

        # Open the gripper.
        await self.gripper.open()

        # Find the thickest part of the berry and the yaw that closes across it.
        (bx, by, _), theta, method = await self.berry_grasp(first)  # type: ignore[arg-type]
        top_z = self.floor_z_mm + self.berry_height_mm
        grasp_z = max(self.grasp_z_mm, self.floor_z_mm + MIN_GRASP_Z_MM)

        approach_z = top_z + ABOVE_BERRY_CLEARANCE_MM

        # Slide in a straight line (current yaw) to 100 mm above the top of the berry.
        await self._move(bx, by, approach_z, linear=True)

        # Turn the wrist in place to the grip angle, without moving the gripper.
        await self.rotate_in_place(theta)

        # Move straight down, close to the table (gripper may touch the floor shapes).
        await self._move(bx, by, grasp_z, theta, allow_floor=True, linear=True)

        # Grab it.
        await self.gripper.grab()
        await asyncio.sleep(0.5)  # let the jaws close fully before lifting

        # Lift straight back up to 100 mm above the berry top.
        await self._move(bx, by, approach_z, theta, allow_floor=True, linear=True)

        return {"detection": first, "berry_xyz_mm": [bx, by, grasp_z],  # type: ignore[dict-item]
                "theta_deg": theta, "method": method, "count_seen": seen.get("count", 0)}

    async def rotate_in_place(self, theta: float) -> None:
        """Spin only the last wrist joint so the gripper's yaw becomes theta.

        With the gripper pointing straight down, joint 6 turns it about vertical, so
        this changes the grip angle without moving the gripper or any other joint.
        """
        current = await self._current_theta()
        delta = theta - current
        if abs(delta) < 0.5:
            return
        joints = list((await self.arm.get_joint_positions()).values)
        joints[-1] += self.wrist_yaw_sign * delta
        await self.arm.move_to_joint_positions(JointPositions(values=joints))
        # If the sign was wrong the yaw moved the other way; fix it and remember.
        err = abs((await self._current_theta()) - theta)
        if err > 2.0:
            self.wrist_yaw_sign *= -1
            joints[-1] += 2 * self.wrist_yaw_sign * delta
            await self.arm.move_to_joint_positions(JointPositions(values=joints))

    async def move_to(self, name: str) -> List[float]:
        """Move to a named position: by joint angles if it has them, otherwise a planned gripper move."""
        if name in self.position_joints:
            joints = self.position_joints[name]
            await self.arm.move_to_joint_positions(JointPositions(values=joints))
            return joints
        if name not in self.positions:
            raise ValueError(f"unknown position {name!r}; use one of {list(self.positions)}")
        x, y, z = self.positions[name]
        await self._move(x, y, z)
        return [x, y, z]

    async def move_to_home(self) -> List[float]:
        """Go to the home position, then square the wrist: joint 6 to 0 deg."""
        await self.gripper.open()
        await self.move_to("home")
        joints = list((await self.arm.get_joint_positions()).values)
        joints[-1] = 0.0
        await self.arm.move_to_joint_positions(JointPositions(values=joints))
        return joints

    async def move_over_container(self, n: int) -> List[float]:
        """Slide the gripper in a straight line, at its current height (never below
        container_travel_z_mm), to directly above container n, keeping its yaw."""
        cx, cy, _ = self.positions[f"above_container_{n}"]
        here = await self.arm.get_end_position()
        # The gripper's fingertips are below the flange; use the planner's gripper frame height.
        z = max(self.container_travel_z_mm, float(here.z) - 155.8)
        await self._move(cx, cy, z, linear=True)
        return [cx, cy, z]

    async def _berry_in_pool(self) -> Optional[str]:
        """First berry still in the pool behind the arm (x < 0)."""
        for b in self.berries:
            try:
                x, _, _ = await self._prop_mm(b)
            except Exception:
                continue
            if x < 0:
                return b
        return None

    async def _weights_g(self) -> Tuple[float, float]:
        if self.weights is None:
            raise ValueError("container-weights sensor not available")
        r = await self.weights.get_readings()
        return float(r.get("container_1_g", 0)), float(r.get("container_2_g", 0))  # type: ignore[arg-type]

    async def pick_one(self) -> Dict[str, ValueTypes]:
        """Home -> above berries -> pick one -> above containers -> drop in the lighter one -> home."""
        await self.move_to_home()
        await self.move_to("above_berries")
        berry = await self._berry_in_pool()
        if berry is None:
            await self.move_to_home()
            return {"ok": False, "reason": "no berries left in the pool"}
        await self._pick(berry)
        await self.move_to("above_containers")
        w1, w2 = await self._weights_g()
        target = 1 if w1 <= w2 else 2
        await self.move_to(f"above_container_{target}")
        await self.gripper.open()
        await self.move_to_home()
        return {"ok": True, "berry": berry, "berry_g": self.berries.get(berry, 0.0),
                "container": target, "before_g": [w1, w2]}  # type: ignore[dict-item]

    async def fill_containers(self, target_g: float = 300.0, tolerance_g: float = 10.0,
                              max_berries: int = 40) -> Dict[str, ValueTypes]:
        """Keep adding strawberries to the lighter unfinished container until both are full.

        A container is done once it weighs at least target_g - tolerance_g
        (e.g. 290 g for 300 g with a 10 g tolerance); no more berries go into it.
        """
        done = {1: False, 2: False}
        log: List[Dict[str, ValueTypes]] = []
        self.berries_attempted = 0
        self.berries_placed = 0

        w1, w2 = await self._weights_g()
        done[1] = w1 >= target_g - tolerance_g
        done[2] = w2 >= target_g - tolerance_g

        for _ in range(max_berries):
            if done[1] and done[2]:
                break

            # 1. Start at home.
            await self.move_to_home()

            # 2. Move above the strawberries.
            await self.move_to("above_berries")

            # 3. Snap, find the first berry's middle, and pick it up.
            picked = await self.pick_detected()
            if picked is None:
                self.logger.info("no berries detected; stopping")
                break
            berry = str(picked["berry_xyz_mm"])
            self.berries_attempted += 1

            # 3A. Make sure the gripper is actually holding a berry; if not, try again.
            status = await self.gripper.is_holding_something()
            if not status.is_holding_something:
                self.logger.info("dropped or missed the berry; retrying")
                await self.gripper.open()
                continue

            # 4. Move above the containers.
            await self.move_to("above_containers")

            # 5. Put the strawberry in the lighter container that isn't done yet:
            #    slide in a straight line, at a fixed height, to above it, then drop.
            w1, w2 = await self._weights_g()
            open_ones = [c for c in (1, 2) if not done[c]]
            target = min(open_ones, key=lambda c: w1 if c == 1 else w2)
            before_w = w1 if target == 1 else w2
            await self.move_over_container(target)
            await self.gripper.open()

            # 6. Let it settle, re-weigh, and close out a container that's full.
            await asyncio.sleep(1.5)
            w1, w2 = await self._weights_g()
            new_w = w1 if target == 1 else w2
            placed = new_w - before_w >= 3.0  # the scale went up: the berry landed in it
            if placed:
                self.berries_placed += 1
            self.logger.info(f"berries attempted={self.berries_attempted} placed={self.berries_placed}")
            if new_w >= target_g - tolerance_g:
                done[target] = True
                self.logger.info(f"container {target} done at {new_w:.0f} g")
            log.append({"berry": berry, "container": target, "container_g": new_w, "placed": placed})

        await self.move_to_home()
        w1, w2 = await self._weights_g()
        return {
            "container_1_g": w1, "container_2_g": w2,
            "container_1_done": done[1], "container_2_done": done[2],
            "target_g": target_g, "tolerance_g": tolerance_g,
            "berries_attempted": self.berries_attempted,
            "berries_placed": self.berries_placed,
            "drops": log,  # type: ignore[dict-item]
        }

    async def _prop_mm(self, prop: str) -> Tuple[float, float, float]:
        r = await self.world.do_command({"command": "get_prop_pose", "prop": prop})
        p = r["pose"]["position"]
        return p[0] * 1000, p[1] * 1000, p[2] * 1000

    async def _container_xy(self) -> Tuple[float, float]:
        try:
            x, y, _ = await self._prop_mm(self.container_prop)
            return x, y
        except Exception:
            return self.container_xy

    async def _pick(self, berry: str) -> Tuple[float, float, float]:
        """Grab a berry and lift it to the approach height; returns its start position (mm)."""
        bx, by, bz = await self._prop_mm(berry)
        await self.gripper.open()
        await self._move(bx, by, bz + self.approach_mm)
        await self._move(bx, by, bz + self.grasp_offset_mm)
        await self.gripper.grab()
        await self._move(bx, by, bz + self.approach_mm)
        return bx, by, bz

    async def _pick_and_drop(self, berry: str, cx: float, cy: float):
        await self._pick(berry)
        await self._move(cx, cy, self.drop_height_mm)
        await self.gripper.open()

    async def run(self) -> Dict[str, ValueTypes]:
        """The main program ({"command": "run"}): fill both containers to target_g."""
        return await self.fill_containers(target_g=self.target_g)

    async def run_legacy(self) -> Dict[str, ValueTypes]:
        """Old single-container knapsack demo (sim ground truth, no camera)."""
        await self.world.do_command({"command": "reset"})
        self.container_weight_g = 0.0
        self.packed = []
        cx, cy = await self._container_xy()
        plan = best_subset(self.berries, self.target_g)
        best_total = sum(self.berries[b] for b in plan)
        errors: List[str] = []
        for berry in plan:
            cx, cy = await self._container_xy()
            try:
                await self._pick_and_drop(berry, cx, cy)
            except Exception as e:  # keep going, report at the end
                errors.append(f"{berry}: {e}")
                continue
            bx, by, _ = await self._prop_mm(berry)
            if math.hypot(bx - cx, by - cy) <= self.container_radius_mm:
                self.packed.append(berry)
                self.container_weight_g += self.berries[berry]
                self.logger.info(f"packed {berry}; container now {self.container_weight_g:.0f} g")
            else:
                errors.append(f"{berry} missed the container")
        passed = self.container_weight_g <= self.target_g and self.container_weight_g == best_total
        return {
            "result": "PASS" if passed else "FAIL",
            "container_weight_g": self.container_weight_g,
            "target_g": self.target_g,
            "best_possible_g": best_total,
            "planned": plan,
            "packed": self.packed,
            "errors": errors,
        }

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None,
                         **kwargs) -> Mapping[str, ValueTypes]:
        cmd = command.get("command", "run")
        if cmd == "run":
            return await self.run()
        if cmd == "plan":
            plan = best_subset(self.berries, self.target_g)
            return {"planned": plan, "best_possible_g": sum(self.berries[b] for b in plan)}
        if cmd == "status":
            return {"container_weight_g": self.container_weight_g, "packed": self.packed}
        if cmd == "pick":
            berry = str(command.get("berry", ""))
            if berry not in self.berries:
                raise ValueError(f"'berry' must be one of {list(self.berries)}")
            start = await self._pick(berry)
            _, _, z_now = await self._prop_mm(berry)
            held = z_now - start[2] > self.approach_mm / 2
            return {"berry": berry, "weight_g": self.berries[berry], "held": held,
                    "berry_z_mm": z_now}
        if cmd == "home":
            return {"ok": True, "position": await self.move_to_home()}  # type: ignore[dict-item]
        if cmd == "goto":
            name = str(command.get("position", ""))
            return {"ok": True, "position": name, "xyz_mm": await self.move_to(name)}  # type: ignore[dict-item]
        if cmd == "pick_one":
            return await self.pick_one()
        if cmd == "fill":
            return await self.fill_containers(
                target_g=float(command.get("target_g", 300)),  # type: ignore[arg-type]
                tolerance_g=float(command.get("tolerance_g", 10)),  # type: ignore[arg-type]
                max_berries=int(command.get("max_berries", 40)),  # type: ignore[arg-type]
            )
        if cmd == "snap":
            return await self._see()
        if cmd == "over_container":
            return {"ok": True, "xyz_mm": await self.move_over_container(int(command.get("container", 1)))}  # type: ignore[arg-type,dict-item]
        if cmd == "reset":
            return await self.world.do_command({"command": "reset"})
        if cmd == "pick_detected":
            return (await self.pick_detected()) or {"ok": False, "reason": "no berries detected"}
        if cmd == "move-test":
            await self._move(465, -112, 350)
            return {"ok": True}
        raise ValueError(f"unknown command {cmd!r}; use run, plan, status, pick, home, goto, pick_one, snap or move-test")

    async def get_status(self, *, timeout: Optional[float] = None, **kwargs) -> Mapping[str, ValueTypes]:
        return {"container_weight_g": self.container_weight_g, "packed": self.packed}
