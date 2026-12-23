"""The env's loop against a fake runtime: a thread that calls the env's driver over gRPC as AlpaSim's runtime does
(start_session, six cameras' JPEGs, egomotion, route, drive, ..., close_session), moves the ego along each
trajectory it gets back, and writes a results-summary.json. No GPU, no AlpaSim."""

import dataclasses
import io
import json
import math
import threading
import time

import numpy as np
import pytest

from alpasim_garage import env as env_mod
from alpasim_garage.driver_server import EgoDriver
from alpasim_garage.ftheta import PAI_CAMERA_IDS
from alpasim_garage.trajectory import yaw_from_quat

from conftest import pose_at

T0, DT = 1_700_000, 100_000


def jpeg(value: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 16), (value % 256, 0, 0)).save(buf, format="JPEG")
    return buf.getvalue()


class FakeStack:
    """Stands in for alpasim_garage.stack.Stack: start() runs a fake runtime in a thread."""

    instances = []

    def __init__(self, log_dir, scene_id, driver_port, baseport, gpu=0, overrides=(), hood=True, video=False,
                 n_steps=12, hold_s=0.0):
        self.log_dir, self.scene_id, self.driver_port = log_dir, scene_id, driver_port
        self.overrides, self.hood = overrides, hood
        self.hood_file = "hood.png" if hood else None
        self.n_steps, self.hold_s = n_steps, hold_s
        self.rc = None
        self.responses = []
        self.poses = []
        self.thread = None
        FakeStack.instances.append(self)

    def write_config(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        import grpc
        from alpasim_grpc.v0 import common_pb2, egodriver_pb2, egodriver_pb2_grpc
        from alpasim_grpc.v0.sensorsim_pb2 import AvailableCamerasReturn, CameraSpec, FthetaCameraParam

        stub = egodriver_pb2_grpc.EgodriverServiceStub(grpc.insecure_channel(f"localhost:{self.driver_port}"))
        req = egodriver_pb2.DriveSessionRequest(session_uuid="sess-1")
        vehicle = req.rollout_spec.vehicle
        for cam in PAI_CAMERA_IDS:
            vehicle.available_cameras.append(AvailableCamerasReturn.AvailableCamera(
                logical_id=cam, intrinsics=CameraSpec(logical_id=cam, ftheta_param=FthetaCameraParam())))
        vehicle.bounding_box.CopyFrom(common_pb2.AABB(size_x=4.8, size_y=2.0, size_z=1.6))
        vehicle.rig_to_bounding_box.vec.x = 1.4
        stub.start_session(req)
        x, y, yaw = 0.0, 0.0, 0.0
        for k in range(self.n_steps):
            t = T0 + k * DT
            for i, cam in enumerate(PAI_CAMERA_IDS):
                stub.submit_image_observation(egodriver_pb2.RolloutCameraImage(
                    session_uuid="sess-1", camera_image=egodriver_pb2.RolloutCameraImage.CameraImage(
                        frame_start_us=t - 1000, frame_end_us=t, image_bytes=jpeg(k * 10 + i), logical_id=cam)))
            ego = egodriver_pb2.RolloutEgoTrajectory(session_uuid="sess-1")
            ego.trajectory.poses.append(pose_at(t, x, y, yaw))
            state = ego.dynamic_states.add()
            state.linear_velocity.x, state.linear_acceleration.x, state.linear_acceleration.y = 5.0, 0.5, -0.25
            stub.submit_egomotion_observation(ego)
            route = egodriver_pb2.RouteRequest(session_uuid="sess-1")
            for wx, wy in ((40.0, 0.0), (60.0, 2.0)):
                route.route.waypoints.add(x=wx, y=wy)
            stub.submit_route(route)
            resp = stub.drive(egodriver_pb2.DriveRequest(session_uuid="sess-1", time_now_us=t, time_query_us=t + DT))
            if resp.terminate_session:  # the env abandoned the episode
                break
            self.responses.append(resp)
            self.poses.append((x, y, yaw))
            nxt = next(p for p in resp.trajectory.poses if p.timestamp_us == t + DT)
            x, y, yaw = nxt.pose.vec.x, nxt.pose.vec.y, yaw_from_quat(nxt.pose.quat)
        stub.close_session(egodriver_pb2.DriveSessionCloseRequest(session_uuid="sess-1"))
        time.sleep(self.hold_s)
        summary = {"schema_version": 1, "rollouts": [{
            "clipgt_id": self.scene_id, "rollout_id": "r1", "score": 0.625, "status": "pass", "failure_reason": None,
            "metrics": {"dist_traveled_m": round(x, 3), "progress_clipped_rel": 0.5}}]}
        (self.log_dir / "aggregate").mkdir(parents=True, exist_ok=True)
        (self.log_dir / "aggregate" / "results-summary.json").write_text(json.dumps(summary))
        self.rc = 0

    def poll(self):
        return self.rc

    def wait(self, timeout_s):
        self.thread.join(timeout_s)
        return self.rc

    def stop(self, grace_s=60.0):
        pass

    def failure_log(self):
        return "(fake)"

    def results(self):
        path = self.log_dir / "aggregate" / "results-summary.json"
        return json.loads(path.read_text())["rollouts"][0] if path.exists() else None


@pytest.fixture
def fake_stack(monkeypatch):
    FakeStack.instances = []
    monkeypatch.setattr(env_mod, "Stack", FakeStack)
    monkeypatch.delenv("ALPASIM_GARAGE_PORTS", raising=False)
    return FakeStack


def reins_env(tmp_path, **kw):
    """Built as Reins' AlpaSim session builds Drive_gym's env."""
    env = env_mod.AlpasimDriveEnv(env_mod.EnvConfig(
        track="pai", scenes=("clipgt-test",), rig="pai_views", skip_force_gt_drive=True, renderer_cache_size=2,
        plan_poses=40, plan_timestep=0.1, log_dir=str(tmp_path / "run"), drive_timeout_s=86400.0, gpu=0,
        wizard_overrides=("controller=default",), **kw))
    env.cfg = dataclasses.replace(env.cfg, render=False)
    env.driver.cameras = (*env.driver.cameras, "camera_front_tele_30fov")
    return env


def straight(speed=8.0):
    s = np.arange(1, 41) * speed * 0.1
    return np.column_stack([s, np.zeros(40), np.zeros(40)])


def test_a_scene_from_reset_to_its_score(tmp_path, fake_stack):
    env = reins_env(tmp_path)
    try:
        obs, info = env.reset(options={"scenario": "clipgt-test"})
        stack = fake_stack.instances[0]
        assert stack.overrides == ("runtime.simulation_config.skip_driver_during_force_gt=true",
                                   "defines.nre_cache_size=2", "controller=default")
        assert obs == {}  # render=False: nothing decoded
        snap = env._ep.snapshot
        assert sorted(snap.jpegs) == sorted(PAI_CAMERA_IDS)  # all six, the telephoto included
        assert snap.image_time_us == T0
        session = env.driver.session(env._ep.uuid)
        assert session.bounding_box.size_x == pytest.approx(4.8) and session.rig_to_bounding_box.vec.x == pytest.approx(1.4)
        assert sorted(session.available_cameras) == sorted(PAI_CAMERA_IDS)
        assert info["speed"] == 5.0 and list(info["acceleration"]) == [0.5, -0.25]
        np.testing.assert_allclose(info["route_xy"], [[40, 0], [60, 2]])
        done, steps = False, 0
        while not done:
            assert info["timestamp_us"] == T0 + steps * DT
            obs, reward, terminated, done, info = env.step(straight())
            steps += 1
        assert steps == 12 and not terminated
        m = info["episode_metrics"]
        assert m["alpasim_score"] == reward == 0.625 and m["alpasim_failure"] == "" and m["steps"] == 12
        assert m["plan_fallbacks"] == 0 and m["alpasim_progress_clipped_rel"] == 0.5
        # each trajectory starts at now and the ego moved 0.8 m per step along it
        first = stack.responses[0].trajectory.poses[0]
        assert first.timestamp_us == T0
        np.testing.assert_allclose(stack.poses[-1][0], 11 * 0.8, atol=1e-4)  # Vec3 is float32
    finally:
        env.close()


def test_ego_pose_is_the_pose_at_the_images_time(tmp_path, fake_stack):
    env = reins_env(tmp_path)
    try:
        _, info = env.reset()
        _, _, _, _, info = env.step(straight(10.0))
        np.testing.assert_allclose(info["ego_pose"], [1.0, 0.0, 0.0], atol=1e-5)
        assert info["image_time_us"] == T0 + DT
    finally:
        env.close()


def test_a_long_drive_call_waits_for_the_harness(tmp_path, fake_stack):
    """The runtime waits inside drive while the harness thinks (here 3 s; a GPU test holds 40 min)."""
    env = reins_env(tmp_path)
    try:
        _, info = env.reset()
        time.sleep(3.0)
        done = False
        while not done:
            _, _, _, done, info = env.step(straight())
        assert info["episode_metrics"]["alpasim_score"] == 0.625
    finally:
        env.close()


def test_drive_timeout_ends_a_drive_call_that_nobody_answers():
    import grpc
    from alpasim_grpc.v0 import egodriver_pb2, egodriver_pb2_grpc

    from alpasim_garage.ports import free_port_block

    driver = EgoDriver(("camera_front_wide_120fov",), drive_timeout_s=0.5).serve(free_port_block(1))
    try:
        stub = egodriver_pb2_grpc.EgodriverServiceStub(grpc.insecure_channel(f"localhost:{driver.port}"))
        req = egodriver_pb2.DriveSessionRequest(session_uuid="s")
        req.rollout_spec.vehicle.available_cameras.add(logical_id="camera_front_wide_120fov")
        stub.start_session(req)
        with pytest.raises(grpc.RpcError) as e:
            stub.drive(egodriver_pb2.DriveRequest(session_uuid="s", time_now_us=1, time_query_us=2))
        assert e.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    finally:
        driver.stop()


def test_a_session_without_a_wanted_camera_is_refused():
    import grpc
    from alpasim_grpc.v0 import egodriver_pb2, egodriver_pb2_grpc

    from alpasim_garage.ports import free_port_block

    driver = EgoDriver(("camera_front_tele_30fov",)).serve(free_port_block(1))
    try:
        stub = egodriver_pb2_grpc.EgodriverServiceStub(grpc.insecure_channel(f"localhost:{driver.port}"))
        req = egodriver_pb2.DriveSessionRequest(session_uuid="s")
        req.rollout_spec.vehicle.available_cameras.add(logical_id="camera_front_wide_120fov")
        with pytest.raises(grpc.RpcError) as e:
            stub.start_session(req)
        assert e.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    finally:
        driver.stop()


def test_the_runtimes_raw_messages_can_be_recorded(tmp_path, fake_stack, monkeypatch):
    """Reins' Recorder wraps the servicer class's RPC methods before the env exists, and replays the raw messages
    to a perception service."""
    seen = {"start_session": [], "submit_image_observation": [], "submit_egomotion_observation": []}
    for name, store in seen.items():
        original = getattr(EgoDriver, name)

        def method(servicer, request, context, _original=original, _store=store):
            _store.append(request.SerializeToString())
            return _original(servicer, request, context)
        monkeypatch.setattr(EgoDriver, name, method)
    env = reins_env(tmp_path)
    try:
        env.reset()
        env.step(straight())
        assert len(seen["start_session"]) == 1
        assert len(seen["submit_image_observation"]) == 12  # 6 cameras x 2 steps
        assert len(seen["submit_egomotion_observation"]) == 2
    finally:
        env.close()


def test_render_decodes_the_snapshot(tmp_path, fake_stack):
    env = env_mod.AlpasimDriveEnv(env_mod.EnvConfig(scenes=("clipgt-test",), log_dir=str(tmp_path / "r")))
    try:
        obs, _ = env.reset()
        assert sorted(obs) == sorted(PAI_CAMERA_IDS) and obs["camera_front_wide_120fov"].shape == (16, 32, 3)
    finally:
        env.close()


def test_config_is_checked(tmp_path):
    with pytest.raises(ValueError):
        env_mod.AlpasimDriveEnv(env_mod.EnvConfig(track="nuplan", scenes=("x",), log_dir=str(tmp_path)))
    with pytest.raises(ValueError):
        env_mod.AlpasimDriveEnv(env_mod.EnvConfig(scenes=(), log_dir=str(tmp_path)))
    with pytest.raises(ValueError):
        env_mod.AlpasimDriveEnv(env_mod.EnvConfig(scenes=("x",), cameras=("CAM_F0",), log_dir=str(tmp_path)))
    with pytest.raises(ValueError):
        env_mod.AlpasimDriveEnv(env_mod.EnvConfig(scenes=("x",), cameras=(), log_dir=str(tmp_path)))
    with pytest.raises(TypeError):
        env_mod.EnvConfig(no_such_field=1)


def test_stop_unblocks_pending_drive_call():
    import grpc
    from alpasim_grpc.v0 import egodriver_pb2, egodriver_pb2_grpc

    from alpasim_garage.ports import free_port_block

    driver = EgoDriver(("camera_front_wide_120fov",), drive_timeout_s=None).serve(free_port_block(1))
    errors = []
    t = None
    try:
        stub = egodriver_pb2_grpc.EgodriverServiceStub(grpc.insecure_channel(f"localhost:{driver.port}"))
        req = egodriver_pb2.DriveSessionRequest(session_uuid="s")
        req.rollout_spec.vehicle.available_cameras.add(logical_id="camera_front_wide_120fov")
        stub.start_session(req)
        assert driver.events.get(timeout=5.0)[0] == "start"

        def call_drive():
            try:
                stub.drive(egodriver_pb2.DriveRequest(session_uuid="s", time_now_us=1, time_query_us=2))
            except grpc.RpcError as exc:
                errors.append(exc.code())

        t = threading.Thread(target=call_drive)
        t.start()
        kind, _ = driver.events.get(timeout=5.0)
        assert kind == "drive"
        t0 = time.monotonic()
        driver.stop(grace_s=1.0)
        t.join(timeout=5.0)
        assert not t.is_alive() and time.monotonic() - t0 < 5.0
        assert errors == [grpc.StatusCode.CANCELLED]
    finally:
        driver.stop(grace_s=1.0)
        if t is not None:
            t.join(timeout=5.0)


def test_cancelled_drive_rpc_frees_worker_thread():
    import grpc
    from alpasim_grpc.v0 import egodriver_pb2, egodriver_pb2_grpc

    from alpasim_garage.ports import free_port_block

    driver = EgoDriver(("camera_front_wide_120fov",), drive_timeout_s=None).serve(free_port_block(1))
    try:
        stub = egodriver_pb2_grpc.EgodriverServiceStub(grpc.insecure_channel(f"localhost:{driver.port}"))
        req = egodriver_pb2.DriveSessionRequest(session_uuid="s")
        req.rollout_spec.vehicle.available_cameras.add(logical_id="camera_front_wide_120fov")
        stub.start_session(req)
        assert driver.events.get(timeout=5.0)[0] == "start"
        future = stub.drive.future(egodriver_pb2.DriveRequest(session_uuid="s", time_now_us=1, time_query_us=2))
        kind, call = driver.events.get(timeout=5.0)
        assert kind == "drive"
        future.cancel()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with driver.lock:
                if call not in driver._pending:
                    break
            time.sleep(0.02)
        with driver.lock:
            assert call not in driver._pending
    finally:
        driver.stop(grace_s=1.0)


def test_session_snapshot_rules(make_pose):
    from alpasim_garage.driver_server import Session

    s = Session(uuid="u")
    for t in (100, 200, 300, 400, 500):
        s.add_jpeg("a", t, b"a%d" % t)
    s.add_jpeg("b", 300, b"b300")
    assert sorted(s.jpegs["a"]) == [200, 300, 400, 500]  # the last 4 kept
    t, imgs = s.synchronized_jpegs(450, ("a", "b"))
    assert t == 300 and imgs == {"a": b"a300", "b": b"b300"}  # the latest common timestamp
    # poses without dynamic states: velocity and acceleration from finite differences, in the rig frame
    s.add_egomotion([make_pose(0, 0.0, 0.0, math.pi / 2), make_pose(100_000, 0.0, 1.0, math.pi / 2),
                     make_pose(200_000, 0.0, 2.2, math.pi / 2)], [])
    pose, v, a, derived = s.ego_at(250_000)
    assert derived and pose.timestamp_us == 200_000
    np.testing.assert_allclose(v, [12.0, 0.0], atol=1e-5)  # forward (local +y)
    np.testing.assert_allclose(a, [20.0, 0.0], atol=1e-4)
