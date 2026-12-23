import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from alpasim_garage.trajectory import anchor_plan, plan_trajectory, yaw_from_quat

REPO = Path(__file__).resolve().parent.parent


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def as_array(traj):
    return np.array([[p.timestamp_us, p.pose.vec.x, p.pose.vec.y, p.pose.vec.z, yaw_from_quat(p.pose.quat)]
                     for p in traj.poses])


def test_rig_offsets_are_rotated_by_the_anchor_yaw(make_pose):
    anchor = make_pose(1_000_000, 10.0, 5.0, math.pi / 2)
    plan = anchor_plan(1_000_000, anchor, np.array([[2.0, 1.0, 0.1]]), 0.1)
    np.testing.assert_allclose(plan.positions_xy, [[10.0, 5.0], [9.0, 7.0]], atol=1e-12)  # forward is +y, left is -x
    np.testing.assert_allclose(plan.yaws, [math.pi / 2, math.pi / 2 + 0.1])
    np.testing.assert_allclose(plan.times_s, [0.0, 0.1])


def test_bad_plans_are_refused(make_pose):
    anchor = make_pose(0, 0, 0, 0)
    for bad in (np.zeros((4, 2)), np.full((4, 3), np.nan), np.zeros((0, 3))):
        with pytest.raises(ValueError):
            anchor_plan(0, anchor, bad, 0.1)
    with pytest.raises(ValueError):
        anchor_plan(0, anchor, np.zeros((2, 3)), math.inf)


def test_covers_query_checks_last_sampled_grid_point(make_pose):
    anchor = make_pose(0, 0.0, 0.0, 0.0)
    current = make_pose(0, 0.0, 0.0, 0.0)
    # 3 poses at 0.05 s end at 0.15 s, so the last 10 Hz sample is at 0.10 s (< 0.15 s query)
    traj, fallback = plan_trajectory(anchor_plan(0, anchor, np.zeros((3, 3)), 0.05), current, 0, 150_000, 3.0)
    assert fallback and traj.poses[-1].timestamp_us >= 150_000


def test_same_trajectory_as_the_drivor_adapter_for_its_plan(make_pose):
    """For DrivoR's (8, 3) plan at 0.5 s, the trajectory the DrivoR adapter returns, pose for pose."""
    drivor = load(REPO / "drivers/drivor/drivor_alpasim/trajectory.py", "drivor_trajectory")
    rng = np.random.default_rng(0)
    for _ in range(50):
        created = int(rng.integers(1, 10**7))
        anchor = make_pose(created, *rng.normal(0, 50, 2), rng.uniform(-math.pi, math.pi), z=rng.normal())
        current = make_pose(created + int(rng.integers(0, 600_000)), *rng.normal(0, 50, 2), rng.uniform(-3, 3),
                            z=rng.normal())
        plan = np.cumsum(rng.normal([2.0, 0.0, 0.0], [0.5, 0.3, 0.05], (8, 3)), axis=0)
        now = current.timestamp_us
        query = now + int(rng.choice([100_000, 500_000, 3_000_000, 5_000_000]))
        ours, fallback = plan_trajectory(anchor_plan(created, anchor, plan, 0.5), current, now, query, 4.0)
        theirs = drivor.build_trajectory_from_plan(drivor.make_cached_plan(created, anchor, plan), current, now,
                                                   query, fallback_speed_mps=4.0)
        assert ours.SerializeToString() == theirs.SerializeToString()
        assert fallback == (not drivor.cached_plan_covers_query(drivor.make_cached_plan(created, anchor, plan), now, query))


def test_a_40_pose_plan_starts_now_and_reaches_the_query(make_pose):
    created = 5_000_000
    anchor = make_pose(created, 1.0, 2.0, 0.3)
    current = make_pose(created + 100_000, 1.5, 2.2, 0.31)
    s = np.cumsum(np.full(40, 0.8))
    plan = np.column_stack([s, np.zeros(40), np.zeros(40)])
    traj, fallback = plan_trajectory(anchor_plan(created, anchor, plan, 0.1), current, current.timestamp_us,
                                     current.timestamp_us + 100_000)
    a = as_array(traj)
    assert not fallback
    assert a[0, 0] == current.timestamp_us and a[-1, 0] == created + 4_000_000
    np.testing.assert_array_equal(np.diff(a[:, 0]), 100_000)
    assert (a[:, 3] == current.pose.vec.z).all()  # at the current pose's height
    # the sample at now is the plan's first pose (0.8 m ahead of the anchor, along its yaw)
    np.testing.assert_allclose(a[0, 1:3], [1.0 + 0.8 * math.cos(0.3), 2.0 + 0.8 * math.sin(0.3)])


def test_a_plan_that_ends_before_the_query_gives_a_straight_line(make_pose):
    anchor = make_pose(0, 0.0, 0.0, 0.0)
    current = make_pose(0, 0.0, 0.0, 1.0)
    traj, fallback = plan_trajectory(anchor_plan(0, anchor, np.zeros((5, 3)), 0.1), current, 0, 2_000_000, 3.0)
    a = as_array(traj)
    assert fallback and len(a) == 41  # 4 s at least, 10 Hz
    np.testing.assert_allclose(a[10, 1:3], [3.0 * math.cos(1.0), 3.0 * math.sin(1.0)])


@pytest.mark.skipif(not os.environ.get("DRIVE_GYM"), reason="set DRIVE_GYM to a Drive_gym checkout to compare with it")
def test_same_trajectory_as_drive_gym(make_pose):
    """Optional: the same anchoring and trajectory as Drive_gym's env (its drive_gym/env/alpasim/trajectory.py),
    for Reins' 40 poses at 0.1 s. Needs Drive_gym importable (its environment)."""
    sys.path.insert(0, os.environ["DRIVE_GYM"])
    dg = pytest.importorskip("drive_gym.env.alpasim.trajectory")
    rng = np.random.default_rng(1)
    for _ in range(200):
        created = int(rng.integers(1, 10**7))
        anchor = make_pose(created, *rng.normal(0, 80, 2), rng.uniform(-math.pi, math.pi), z=rng.normal())
        current = make_pose(created + int(rng.choice([0, 100_000, 200_000])), *rng.normal(0, 80, 2),
                            rng.uniform(-3, 3), z=rng.normal())
        plan = np.cumsum(rng.normal([0.6, 0.0, 0.0], [0.3, 0.05, 0.01], (40, 3)), axis=0)
        now, query = current.timestamp_us, current.timestamp_us + int(rng.choice([100_000, 4_000_000]))
        ours = plan_trajectory(anchor_plan(created, anchor, plan, 0.1), current, now, query, 3.0)
        theirs = dg.plan_trajectory(dg.anchor_plan(created, anchor, plan, 0.1), current, now, query, 3.0)
        assert ours[0].SerializeToString() == theirs[0].SerializeToString() and ours[1] == theirs[1]
