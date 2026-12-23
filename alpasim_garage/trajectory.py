"""A rig-frame plan -> the local-frame ``Trajectory`` a ``drive`` call returns.

Frames (AlpaSim's "Coordinate Systems"): *local* is the rollout's inertial frame, poses are ``PoseAtTime`` with
absolute microsecond timestamps; *rig* is the ego at a given time, x forward, y left, z up, origin at the rear axle.

A plan is ``(T, 3)`` = (x, y, yaw) of the rig origin, ``timestep_s`` apart, relative to the pose it was planned from
(its *anchor*: the ego pose at the time of the images it was planned on). :func:`anchor_plan` puts it in the local
frame once, its clock starting at the anchor's time; :func:`plan_trajectory` samples it at 10 Hz on that clock from
"now" on, as AlpaSim's controller expects.

This is the DrivoR adapter's ``make_cached_plan`` and ``build_trajectory_from_plan``
(``drivers/drivor/drivor_alpasim/trajectory.py``), for any number of poses and any time step instead of DrivoR's
8 at 0.5 s; for that plan both give the same trajectory (``tests/test_trajectory.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CONTROL_HZ = 10.0


@dataclass(frozen=True)
class AnchoredPlan:
    """A plan in the local frame: poses at ``times_s`` after ``created_time_us``, the anchor first (time 0)."""

    created_time_us: int
    times_s: np.ndarray
    positions_xy: np.ndarray
    yaws: np.ndarray


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw: float):
    from alpasim_grpc.v0.common_pb2 import Quat

    return Quat(w=float(math.cos(0.5 * yaw)), x=0.0, y=0.0, z=float(math.sin(0.5 * yaw)))


def rig_to_local_xy(anchor, offsets_xy: np.ndarray) -> np.ndarray:
    """``(N, 2)`` rig-frame offsets from ``anchor`` (a ``PoseAtTime``) -> local-frame positions."""
    yaw = yaw_from_quat(anchor.pose.quat)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    origin = np.array([anchor.pose.vec.x, anchor.pose.vec.y], dtype=np.float64)
    return np.asarray(offsets_xy, dtype=np.float64).reshape(-1, 2) @ rot.T + origin


def local_to_rig_xy(anchor, points_xy: np.ndarray) -> np.ndarray:
    """The inverse of :func:`rig_to_local_xy`."""
    yaw = yaw_from_quat(anchor.pose.quat)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    origin = np.array([anchor.pose.vec.x, anchor.pose.vec.y], dtype=np.float64)
    return (np.asarray(points_xy, dtype=np.float64).reshape(-1, 2) - origin) @ rot.T


def anchor_plan(created_time_us: int, anchor, plan: np.ndarray, timestep_s: float) -> AnchoredPlan:
    """``plan``: ``(T, 3)`` finite rig-frame (x, y, yaw) relative to ``anchor``, ``timestep_s`` apart, the first
    pose ``timestep_s`` after ``created_time_us``."""
    plan = np.asarray(plan, dtype=np.float64)
    if plan.ndim != 2 or plan.shape[1] != 3 or len(plan) < 1 or not np.isfinite(plan).all():
        raise ValueError(f"a plan is (T, 3) finite (x, y, yaw); got shape {plan.shape}")
    if not math.isfinite(timestep_s) or timestep_s <= 0:
        raise ValueError(f"timestep_s must be finite and positive, not {timestep_s}")
    times_s = np.arange(len(plan) + 1, dtype=np.float64) * timestep_s
    anchor_xy = np.array([[anchor.pose.vec.x, anchor.pose.vec.y]], dtype=np.float64)
    positions = np.vstack((anchor_xy, rig_to_local_xy(anchor, plan[:, :2])))
    anchor_yaw = yaw_from_quat(anchor.pose.quat)
    yaws = np.concatenate(([anchor_yaw], anchor_yaw + plan[:, 2]))
    return AnchoredPlan(int(created_time_us), times_s, positions, yaws)


def covers_query(plan: AnchoredPlan | None, time_now_us: int, time_query_us: int, hz: float = CONTROL_HZ) -> bool:
    """Whether ``plan`` reaches ``time_query_us`` with at least two samples from now on."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError(f"hz must be finite and positive, not {hz}")
    if plan is None or len(plan.times_s) < 2:
        return False
    dt = 1.0 / hz
    elapsed = max(0.0, (time_now_us - plan.created_time_us) / 1e6)
    first = int(math.ceil(elapsed / dt - 1e-9))
    last = int(math.floor(float(plan.times_s[-1]) / dt + 1e-9))
    if last - first < 1:
        return False
    return plan.created_time_us + int(round(last * dt * 1e6)) >= time_query_us


def straight_trajectory(start, time_now_us: int, speed_mps: float, horizon_s: float, hz: float = CONTROL_HZ):
    """Constant speed along the current heading: the fallback when a plan does not reach the query time."""
    from alpasim_grpc.v0.common_pb2 import Pose, PoseAtTime, Trajectory, Vec3

    yaw = yaw_from_quat(start.pose.quat)
    dx, dy, dt = math.cos(yaw), math.sin(yaw), 1.0 / hz
    traj = Trajectory()
    for i in range(max(2, int(math.ceil(horizon_s * hz)) + 1)):
        t = i * dt
        traj.poses.append(
            PoseAtTime(
                timestamp_us=time_now_us + int(round(t * 1e6)),
                pose=Pose(
                    vec=Vec3(
                        x=float(start.pose.vec.x + dx * speed_mps * t),
                        y=float(start.pose.vec.y + dy * speed_mps * t),
                        z=float(start.pose.vec.z),
                    ),
                    quat=start.pose.quat,
                ),
            )
        )
    return traj


def plan_trajectory(
    plan: AnchoredPlan | None,
    current_pose,
    time_now_us: int,
    time_query_us: int,
    fallback_speed_mps: float = 5.0,
    hz: float = CONTROL_HZ,
):
    """The ``Trajectory`` for ``drive(time_now_us, time_query_us)``: ``plan`` sampled every ``1/hz`` s on its own
    clock, the samples at or after now only (the points never move; the trajectory only gets shorter), at the current
    pose's height. A plan that does not reach the query time gives a straight line at ``fallback_speed_mps`` (1 m/s at
    least) instead. Returns ``(trajectory, used_fallback)``."""
    from alpasim_grpc.v0.common_pb2 import Pose, PoseAtTime, Trajectory, Vec3

    if not covers_query(plan, time_now_us, time_query_us, hz):
        horizon = max(4.0, (time_query_us - time_now_us) / 1e6)
        return straight_trajectory(current_pose, time_now_us, max(1.0, fallback_speed_mps), horizon, hz), True
    dt = 1.0 / hz
    elapsed = max(0.0, (time_now_us - plan.created_time_us) / 1e6)
    first = int(math.ceil(elapsed / dt - 1e-9))
    last = int(math.floor(float(plan.times_s[-1]) / dt + 1e-9))
    t = np.arange(first, last + 1, dtype=np.float64) * dt
    xs = np.interp(t, plan.times_s, plan.positions_xy[:, 0])
    ys = np.interp(t, plan.times_s, plan.positions_xy[:, 1])
    yaws = np.interp(t, plan.times_s, np.unwrap(plan.yaws))
    z = float(current_pose.pose.vec.z)
    traj = Trajectory()
    for ti, x, y, yaw in zip(t, xs, ys, yaws, strict=True):
        traj.poses.append(
            PoseAtTime(
                timestamp_us=plan.created_time_us + int(round(float(ti) * 1e6)),
                pose=Pose(vec=Vec3(x=float(x), y=float(y), z=z), quat=quat_from_yaw(float(yaw))),
            )
        )
    return traj, False
