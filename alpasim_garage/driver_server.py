"""The driver end of AlpaSim's protocol, served from the harness's own process.

AlpaSim's runtime is the gRPC client (``egodriver.proto``). For a rollout it calls ``start_session``, then at every
step ``submit_image_observation`` (one JPEG per camera), ``submit_egomotion_observation``, ``submit_route`` and
``drive``, and at the end ``close_session``. :class:`EgoDriver` keeps what each session sent and turns every
``drive`` into a :class:`DriveCall` on its :attr:`EgoDriver.events` queue, then waits until the harness answers it
(:meth:`DriveCall.respond`), for as long as :attr:`EgoDriver.drive_timeout_s`. AlpaSim's runtime puts no deadline on
the call, so a harness may think for hours: the simulation waits in ``drive``.

What a session keeps follows the DrivoR adapter (``drivers/drivor/drivor_alpasim/driver.py``): the last 4 JPEGs of
each camera, the last 32 ego poses with the dynamic states sent with them, and the last route. At a ``drive`` call,
:meth:`Session.snapshot` gives the latest camera set at or before the call's time (all of :attr:`EgoDriver.cameras`
at one timestamp), the ego pose at that set's time with its velocity and acceleration (rig frame, as the runtime sent
them, else derived from the poses), and the current pose, where the returned trajectory starts.

A harness that wants the runtime's raw messages can wrap the RPC methods of the class (``start_session``,
``submit_image_observation``, ...) before creating the env: the server is built from the methods it finds then.
"""

from __future__ import annotations

import math
import os
import queue
import threading
from collections import OrderedDict
from concurrent import futures
from dataclasses import dataclass, field

import numpy as np

from alpasim_garage.trajectory import yaw_from_quat

KEEP_IMAGES = 4
KEEP_POSES = 32


def _local_to_rig(vec_xy: np.ndarray, pose) -> np.ndarray:
    yaw = yaw_from_quat(pose.pose.quat)
    c, s = math.cos(yaw), math.sin(yaw)
    return (np.array([[c, s], [-s, c]], dtype=np.float64) @ vec_xy).astype(np.float32)


def dynamics_from_poses(poses: list) -> tuple[np.ndarray, np.ndarray]:
    """Velocity and acceleration (rig frame) from the last three poses by finite differences, for a pose that came
    without a dynamic state (the DrivoR adapter's ``_derive_dynamics_from_poses``)."""
    zero = np.zeros(2, dtype=np.float32)
    if len(poses) < 2:
        return zero, zero.copy()

    def xy(p):
        return np.array([p.pose.vec.x, p.pose.vec.y], dtype=np.float64)

    prev, cur = poses[-2:]
    dt = (cur.timestamp_us - prev.timestamp_us) / 1e6
    if dt <= 1e-6:
        return zero, zero.copy()
    v_local = (xy(cur) - xy(prev)) / dt
    if len(poses) < 3:
        return _local_to_rig(v_local, cur), zero.copy()
    older = poses[-3]
    dt_prev = (prev.timestamp_us - older.timestamp_us) / 1e6
    if dt_prev <= 1e-6:
        return _local_to_rig(v_local, cur), zero.copy()
    a_local = (v_local - (xy(prev) - xy(older)) / dt_prev) / (0.5 * (dt + dt_prev))
    return _local_to_rig(v_local, cur), _local_to_rig(a_local, cur)


@dataclass
class Snapshot:
    """What the driver sees at one ``drive`` call."""

    time_now_us: int
    image_time_us: int
    jpegs: dict  # camera -> JPEG bytes, the set at image_time_us
    pose: object  # PoseAtTime (local frame) at image_time_us: the plan's anchor
    current_pose: object  # PoseAtTime at time_now_us: where the returned trajectory starts
    velocity: np.ndarray  # (2,) rig frame, at image_time_us
    acceleration: np.ndarray  # (2,) rig frame, at image_time_us
    route_xy: np.ndarray  # (N, 2) rig frame, as sent (NaN-padded)
    derived_dynamics: bool = False  # velocity/acceleration derived from poses (none were sent with that pose)
    current_velocity: np.ndarray | None = None  # (2,) rig frame, at time_now_us


@dataclass
class Session:
    uuid: str
    available_cameras: dict = field(default_factory=dict)  # logical id -> AvailableCamera (calibration)
    bounding_box: object = None  # the ego's AABB (size_x, size_y, size_z)
    rig_to_bounding_box: object = None  # Pose of the box's centre in the rig frame
    scene_id: str | None = None
    jpegs: dict = field(default_factory=dict)  # camera -> OrderedDict(frame_end_us -> bytes)
    poses: list = field(default_factory=list)  # PoseAtTime by time
    dynamics: dict = field(default_factory=dict)  # timestamp_us -> (velocity, acceleration), rig frame
    route_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    closed: bool = False

    def add_jpeg(self, camera: str, t_us: int, data: bytes) -> None:
        cache = self.jpegs.setdefault(camera, OrderedDict())
        cache[int(t_us)] = data
        for t in sorted(cache)[:-KEEP_IMAGES]:
            del cache[t]

    def add_egomotion(self, poses: list, states: list) -> None:
        by_t = {int(p.timestamp_us): p for p in self.poses}
        by_t.update({int(p.timestamp_us): p for p in poses})
        self.poses = [by_t[t] for t in sorted(by_t)[-KEEP_POSES:]]
        for p in poses:
            self.dynamics.pop(int(p.timestamp_us), None)
        for p, s in zip(poses, states):
            self.dynamics[int(p.timestamp_us)] = (
                np.array([s.linear_velocity.x, s.linear_velocity.y], np.float32),
                np.array([s.linear_acceleration.x, s.linear_acceleration.y], np.float32),
            )
        for t in sorted(self.dynamics)[:-KEEP_POSES]:
            del self.dynamics[t]

    def synchronized_jpegs(self, time_now_us: int, cameras: tuple) -> tuple[int, dict]:
        """The latest set of ``cameras`` at one timestamp at or before ``time_now_us`` (or, without a common
        timestamp, each camera's latest, if they are within 1 ms of each other)."""
        eligible = {c: [t for t in self.jpegs.get(c, ()) if t <= time_now_us] for c in cameras}
        missing = [c for c, ts in eligible.items() if not ts]
        if missing:
            raise LookupError(f"no image yet from {missing} at {time_now_us}")
        common = set(eligible[cameras[0]]).intersection(*(eligible[c] for c in cameras[1:]))
        if common:
            t = max(common)
            return t, {c: self.jpegs[c][t] for c in cameras}
        latest = {c: max(ts) for c, ts in eligible.items()}
        if max(latest.values()) - min(latest.values()) > 1_000:
            raise LookupError("camera timestamps differ by more than 1 ms")
        return max(latest.values()), {c: self.jpegs[c][latest[c]] for c in cameras}

    def ego_at(self, t_us: int):
        """``(pose, velocity, acceleration, derived)``: the last pose at or before ``t_us``."""
        eligible = [p for p in self.poses if p.timestamp_us <= t_us]
        if not eligible:
            raise LookupError(f"no ego pose at or before {t_us}")
        pose = eligible[-1]
        state = self.dynamics.get(int(pose.timestamp_us))
        if state is not None:
            return pose, state[0].copy(), state[1].copy(), False
        v, a = dynamics_from_poses(eligible)
        return pose, v, a, True

    def snapshot(self, time_now_us: int, cameras: tuple) -> Snapshot:
        current, current_v, _, _ = self.ego_at(time_now_us)
        image_t, jpegs = self.synchronized_jpegs(time_now_us, cameras)
        pose, v, a, derived = self.ego_at(image_t)
        return Snapshot(time_now_us, image_t, jpegs, pose, current, v, a, self.route_xy.copy(), derived, current_v)


class DriveCall:
    """One pending ``drive``: the runtime's call waits in :meth:`wait` until :meth:`respond` or :meth:`cancel`."""

    _CANCELLED = object()

    def __init__(self, session_uuid: str, time_now_us: int, time_query_us: int):
        self.session_uuid = session_uuid
        self.time_now_us = int(time_now_us)
        self.time_query_us = int(time_query_us)
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._reply = None

    def respond(self, response) -> bool:
        with self._lock:
            if self._done.is_set():
                return False
            self._reply = response
            self._done.set()
            return True

    def cancel(self) -> None:
        with self._lock:
            if self._done.is_set():
                return
            self._reply = self._CANCELLED
            self._done.set()

    def wait(self, timeout_s: float | None):
        if not self._done.wait(timeout=timeout_s):
            raise queue.Empty
        if self._reply is self._CANCELLED:
            raise InterruptedError("drive call cancelled")
        return self._reply


class EgoDriver:
    """The ``EgodriverService`` servicer.

    ``cameras``: the logical ids a snapshot holds (all of them at one timestamp); it may be changed until the
    session starts. Every camera's JPEGs are kept, so a camera added late is still there. ``drive_timeout_s``: how
    long a ``drive`` waits for the harness (None: for ever)."""

    def __init__(self, cameras: tuple, drive_timeout_s: float | None = 1800.0):
        self.cameras = tuple(cameras)
        self.drive_timeout_s = drive_timeout_s
        self.sessions: dict[str, Session] = {}
        self.events: queue.Queue = queue.Queue()  # ("start" | "close", uuid) or ("drive", DriveCall)
        self.lock = threading.Lock()
        self._pending: set[DriveCall] = set()
        self.server = None
        self.port: int | None = None

    # --- gRPC ---------------------------------------------------------------------------------------------------

    def serve(self, port: int, host: str = "localhost", max_workers: int = 16) -> "EgoDriver":
        import grpc
        from alpasim_grpc.v0 import egodriver_pb2_grpc

        opts = [("grpc.max_receive_message_length", 256 << 20), ("grpc.max_send_message_length", 256 << 20)]
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers), options=opts)
        # The registration looks the RPC methods up on this object now: wrap them on the class before.
        egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(self, server)
        if server.add_insecure_port(f"{host}:{port}") == 0:
            server.stop(0).wait()
            raise RuntimeError(f"cannot listen on {host}:{port}")
        server.start()
        self.server = server
        self.port = port
        return self

    def stop(self, grace_s: float = 5.0) -> None:
        with self.lock:
            pending = list(self._pending)
        for call in pending:
            call.cancel()
        if self.server is not None:
            self.server.stop(grace_s).wait()
            self.server = None

    def _session(self, uuid: str, context) -> Session:
        with self.lock:
            s = self.sessions.get(uuid)
        if s is None:
            import grpc

            context.abort(grpc.StatusCode.NOT_FOUND, f"unknown session {uuid}")
        return s

    # --- the RPCs -----------------------------------------------------------------------------------------------

    def start_session(self, request, context):
        from alpasim_grpc.v0 import common_pb2

        vehicle = request.rollout_spec.vehicle
        s = Session(
            uuid=request.session_uuid,
            available_cameras={c.logical_id: c for c in vehicle.available_cameras},
            bounding_box=vehicle.bounding_box,
            rig_to_bounding_box=vehicle.rig_to_bounding_box,
            scene_id=request.debug_info.scene_id if request.HasField("debug_info") else None,
        )
        missing = [c for c in self.cameras if c not in s.available_cameras]
        if missing:
            import grpc

            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"the rig has no {missing}")
        with self.lock:
            self.sessions[s.uuid] = s
        self.events.put(("start", s.uuid))
        return common_pb2.SessionRequestStatus()

    def close_session(self, request, context):
        from alpasim_grpc.v0 import common_pb2

        with self.lock:
            s = self.sessions.get(request.session_uuid)
            if s is not None:
                s.closed = True
        self.events.put(("close", request.session_uuid))
        return common_pb2.Empty()

    def submit_image_observation(self, request, context):
        from alpasim_grpc.v0 import common_pb2

        img = request.camera_image
        s = self._session(request.session_uuid, context)
        with self.lock:
            s.add_jpeg(img.logical_id, img.frame_end_us, bytes(img.image_bytes))
        return common_pb2.Empty()

    def submit_egomotion_observation(self, request, context):
        from alpasim_grpc.v0 import common_pb2

        s = self._session(request.session_uuid, context)
        poses, states = list(request.trajectory.poses), list(request.dynamic_states)
        if states and len(states) != len(poses):
            import grpc

            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "dynamic_states must match poses 1:1")
        with self.lock:
            s.add_egomotion(poses, states)
        return common_pb2.Empty()

    def submit_route(self, request, context):
        from alpasim_grpc.v0 import common_pb2

        s = self._session(request.session_uuid, context)
        xy = np.array([[w.x, w.y] for w in request.route.waypoints], np.float32).reshape(-1, 2)
        with self.lock:
            s.route_xy = xy
        return common_pb2.Empty()

    def submit_recording_ground_truth(self, request, context):
        from alpasim_grpc.v0 import common_pb2

        return common_pb2.Empty()

    def drive(self, request, context):
        self._session(request.session_uuid, context)
        call = DriveCall(request.session_uuid, request.time_now_us, request.time_query_us)
        if context is not None and hasattr(context, "add_callback"):
            context.add_callback(call.cancel)
        with self.lock:
            self._pending.add(call)
        self.events.put(("drive", call))
        try:
            return call.wait(self.drive_timeout_s)
        except queue.Empty:
            import grpc

            context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED, f"the harness did not answer within {self.drive_timeout_s} s"
            )
        except InterruptedError:
            import grpc

            context.abort(grpc.StatusCode.CANCELLED, "drive call cancelled")
        finally:
            with self.lock:
                self._pending.discard(call)

    def get_version(self, request, context):
        from alpasim_grpc import API_VERSION_MESSAGE
        from alpasim_grpc.v0 import common_pb2

        return common_pb2.VersionId(
            version_id="alpasim_garage_harness",
            git_hash=os.environ.get("ALPASIM_GARAGE_SHA", "local"),
            grpc_api_version=API_VERSION_MESSAGE,
        )

    # --- for the env ----------------------------------------------------------------------------------------------

    def snapshot(self, call: DriveCall) -> Snapshot:
        with self.lock:
            return self.sessions[call.session_uuid].snapshot(call.time_now_us, self.cameras)

    def session(self, uuid: str) -> Session | None:
        with self.lock:
            return self.sessions.get(uuid)

    def drop(self, uuid: str) -> None:
        with self.lock:
            self.sessions.pop(uuid, None)
