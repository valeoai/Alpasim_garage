"""AlpaSim's PAI track one ``drive`` call at a time: the harness is the driver.

    from alpasim_garage.env import AlpasimDriveEnv, EnvConfig

    env = AlpasimDriveEnv(EnvConfig(scenes=("clipgt-...",), skip_force_gt_drive=True, plan_poses=40,
                                    plan_timestep=0.1, drive_timeout_s=86400, wizard_overrides=("controller=default",)))
    obs, info = env.reset(options={"scenario": "clipgt-..."})
    done = False
    while not done:
        plan = my_planner(info, env._ep.snapshot)        # (plan_poses, 3): x, y, yaw of the rig origin
        obs, reward, terminated, done, info = env.step(plan)
    print(info["episode_metrics"]["alpasim_score"])
    env.close()

AlpaSim owns the episode. Its runtime plays the scene (NRE renders it, the controller drives the ego along the
trajectory it is given, traffic replays the recording), calls the driver every 0.1 s and scores the rollout. The env
is that driver, served from this process (:class:`~alpasim_garage.driver_server.EgoDriver`). :meth:`reset` starts the
scene's stack (:class:`~alpasim_garage.stack.Stack`: the wizard, then ``lib/run_alpasim_local.py``) and returns at
the first ``drive`` call. :meth:`step` answers the pending call with a plan and returns at the next one; when the
runtime closes the session it waits for the rollout's score and returns ``done=True``.

The action: ``(plan_poses, 3)`` poses (x forward, y left, yaw) of the rig origin, ``plan_timestep`` s apart, in the
rig frame at the time of the images the observation holds. The env anchors it at the ego pose of that time and
returns the trajectory from now to the query time, sampled on the plan's clock at or after now
(:func:`~alpasim_garage.trajectory.anchor_plan`, :func:`~alpasim_garage.trajectory.plan_trajectory`).

``info``: ``scenario``, ``ego_pose`` (x, y, yaw of the rig in the scene's local frame at the images' time), ``speed``,
``velocity`` and ``acceleration`` (rig frame), ``route_xy`` (the route section as sent, rig frame, NaN-padded),
``timestamp_us`` (the call's time), ``time_query_us``, ``image_time_us``, ``step``, ``plan_fallback`` (on ``step()``
only: the plan did not reach the query time, so a straight line was sent), and at the end ``episode_metrics``:
``alpasim_score``, ``alpasim_failure`` ("" or AlpaSim's failure reason), ``alpasim_status`` and AlpaSim's other
per-rollout metrics as ``alpasim_<name>``.

``env._ep.snapshot`` is the last call's :class:`~alpasim_garage.driver_server.Snapshot` (``jpegs``: camera id -> JPEG
bytes of the set at ``image_time_us``), ``env._ep.uuid`` the session, ``env.driver.session(uuid)`` its calibration
(``available_cameras``, ``bounding_box``, ``rig_to_bounding_box``). ``env.driver.cameras`` are the cameras a snapshot
holds; change them before the session starts (i.e. before :meth:`reset`).

One stack per episode: each :meth:`reset` starts the services again (1 to 3 min with NRE), since the runtime plays one
scene and exits. Several envs can run side by side on one GPU, each with its own ports (``ALPASIM_GARAGE_PORTS``,
:mod:`alpasim_garage.ports`) and its own ``log_dir``.
"""

from __future__ import annotations

import dataclasses
import io
import os
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from alpasim_garage.driver_server import EgoDriver
from alpasim_garage.ftheta import PAI_CAMERA_IDS, PAI_SOURCE_IDS
from alpasim_garage.ports import free_port_block
from alpasim_garage.stack import Stack
from alpasim_garage.trajectory import anchor_plan, plan_trajectory, yaw_from_quat

#: The cameras a snapshot holds, by rig: all six PAI cameras, or the five the nuPlan-like views are made from.
CAMERAS = {"pai": PAI_CAMERA_IDS, "pai_views": PAI_SOURCE_IDS}


@dataclass(frozen=True)
class EnvConfig:
    # The PAI track (NRE with its harmonizer, the physics service, the ego hood). The only track here.
    track: str = "pai"
    # The scenes reset() may play (clipgt ids); reset(options={"scenario": id}) picks one, else the first.
    scenes: tuple = ()
    # The cameras a snapshot holds: "pai" (all six) or "pai_views" (the five without the telephoto); or `cameras`.
    # The runtime renders all six either way.
    rig: str = "pai"
    cameras: tuple | None = None
    # The runtime makes no drive call while it replays the recording at the start (1.7 s on PAI), whose plans it
    # never drives (runtime.simulation_config.skip_driver_during_force_gt). It still renders those frames and sends
    # their photos and egomotion, so the driven steps are the same; the episode starts at the first driven call.
    skip_force_gt_drive: bool = False
    # NRE's scene cache (defines.nre_cache_size; None: the preset's). A stack plays one scene: 2 is plenty and leaves
    # GPU memory to other stacks on the GPU. The photos are the same.
    renderer_cache_size: int | None = None
    # The action: plan_poses poses, plan_timestep s apart.
    plan_poses: int = 40
    plan_timestep: float = 0.1
    # Where the wizard and the runtime write (default: $ALPASIM_GARAGE_OUTPUTS or ./runs, then harness/<time>_<pid>).
    log_dir: str | None = None
    # The GPU the renderer and physics run on: an index among the visible GPUs.
    gpu: int = 0
    # More wizard (Hydra) overrides, e.g. "controller=default" (AlpaSim's linear MPC).
    wizard_overrides: tuple = ()
    # The ego hood on the front camera, as in the challenge (checked: refused if its image is missing).
    ego_hood: bool = True
    # Seconds: services and the first drive call (start_timeout_s); the runtime's next call after a step, and the
    # rollout's scoring at the end (step_timeout_s); how long a drive call waits for step() (drive_timeout_s; None:
    # for ever). The runtime itself puts no deadline on a drive call.
    start_timeout_s: float = 1800.0
    step_timeout_s: float = 900.0
    drive_timeout_s: float | None = 1800.0
    # Decode the snapshot's JPEGs into the observation (camera -> HxWx3 uint8). False: obs is {}; the JPEGs are
    # still in env._ep.snapshot.jpegs.
    render: bool = True
    # AlpaSim's own video of the rollout (eval.video.render_video).
    video: bool = False


class RolloutFailed(RuntimeError):
    """The runtime ended the scene before its first drive call. ``metrics``: the scene's score as AlpaSim counts it
    (0, and why in ``alpasim_failure``)."""

    def __init__(self, scene_id: str, metrics: dict, log: str = ""):
        super().__init__(f"{scene_id}: the rollout ended before its first drive call: {metrics.get('alpasim_failure')}\n{log}")
        self.scene_id = scene_id
        self.metrics = metrics


@dataclass
class _Episode:
    scene_id: str
    stack: Stack
    t0: float
    uuid: str | None = None
    call: object = None
    snapshot: object = None
    steps: int = 0
    fallbacks: int = 0
    responses: list = field(default_factory=list)  # serialized DriveResponse, one per step


class AlpasimDriveEnv:
    """See the module's docstring. ``config`` and keyword overrides of its fields."""

    def __init__(self, config: EnvConfig | None = None, **overrides):
        cfg = dataclasses.replace(config or EnvConfig(), **overrides)
        if cfg.track != "pai":
            raise ValueError(f"track {cfg.track!r}: this env plays the PAI track only")
        if cfg.cameras is None:
            if cfg.rig not in CAMERAS:
                raise ValueError(f"rig {cfg.rig!r}: one of {tuple(CAMERAS)}")
            cfg = dataclasses.replace(cfg, cameras=CAMERAS[cfg.rig])
        if not cfg.cameras:
            raise ValueError("EnvConfig.cameras must not be empty")
        unknown = set(cfg.cameras) - set(PAI_CAMERA_IDS)
        if unknown:
            raise ValueError(f"the PAI rig has no {sorted(unknown)}")
        if isinstance(cfg.scenes, str):
            cfg = dataclasses.replace(cfg, scenes=(cfg.scenes,))
        else:
            cfg = dataclasses.replace(cfg, scenes=tuple(cfg.scenes))
        if not cfg.scenes:
            raise ValueError("EnvConfig.scenes: the scene ids reset() may play")
        if cfg.plan_poses < 1 or not cfg.plan_timestep > 0:
            raise ValueError("plan_poses >= 1 and plan_timestep > 0")
        self.cfg = cfg
        root = Path(os.environ.get("ALPASIM_GARAGE_OUTPUTS", Path.cwd() / "runs"))
        self.log_dir = Path(cfg.log_dir or root / "harness" / f"{time.strftime('%m%d_%H%M%S')}_{os.getpid()}").resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # The driver's port and the wizard's after it, in this stack's range (ALPASIM_GARAGE_PORTS) or a free block.
        base = free_port_block(16)
        self.driver = EgoDriver(cfg.cameras, drive_timeout_s=cfg.drive_timeout_s).serve(base)
        self.baseport = base + 2
        self._ep: _Episode | None = None
        self._episodes = 0
        self._obs: dict = {}
        self._last_info: dict = {}
        self.steps = 0

    # --- episodes ---------------------------------------------------------------------------------------------------

    def _make_stack(self, scene_id: str) -> Stack:
        """The stack of one episode, in its own folder (``log_dir`` for the first, ``log_dir/episode_<k>`` after)."""
        cfg = self.cfg
        overrides = []
        if cfg.skip_force_gt_drive:
            overrides.append("runtime.simulation_config.skip_driver_during_force_gt=true")
        if cfg.renderer_cache_size is not None:
            overrides.append(f"defines.nre_cache_size={int(cfg.renderer_cache_size)}")
        overrides += list(cfg.wizard_overrides)
        folder = self.log_dir if self._episodes == 0 else self.log_dir / f"episode_{self._episodes}"
        return Stack(folder, scene_id, self.driver.port, self.baseport, gpu=cfg.gpu, overrides=tuple(overrides),
                     hood=cfg.ego_hood, video=cfg.video)

    def reset(self, seed=None, options=None):
        """Start a rollout of ``options["scenario"]`` (a scene id of ``EnvConfig.scenes``; default the first) and
        return ``(obs, info)`` at its first drive call."""
        self.abandon()
        options = options or {}
        scene_id = options.get("scenario") or self.cfg.scenes[0]
        scene_id = getattr(scene_id, "scene_id", scene_id)
        if scene_id not in self.cfg.scenes:
            raise ValueError(f"scene {scene_id!r} is not in EnvConfig.scenes {self.cfg.scenes}")
        while True:  # events of an earlier episode
            try:
                self.driver.events.get_nowait()
            except queue.Empty:
                break
        stack = self._make_stack(scene_id)
        self._episodes += 1
        self._ep = _Episode(scene_id=scene_id, stack=stack, t0=time.time())
        self.steps = 0
        stack.write_config()
        stack.start()
        call = None
        try:
            kind, call = self._next_event(self.cfg.start_timeout_s)
            if kind != "drive":
                metrics = self._finish()
                raise RolloutFailed(scene_id, metrics, stack.failure_log())
            obs, info = self._observe(call)
            self._ep.call = call
            return obs, info
        except RolloutFailed:
            raise
        except Exception:
            if call is not None:
                from alpasim_grpc.v0 import egodriver_pb2

                call.respond(egodriver_pb2.DriveResponse(terminate_session=True))
            self.abandon()
            raise

    def step(self, action):
        ep = self._ep
        if ep is None or ep.call is None:
            raise RuntimeError("step() before reset(), or after the episode ended")
        from alpasim_grpc.v0 import egodriver_pb2

        snap = ep.snapshot
        plan = np.asarray(action, dtype=np.float64).reshape(self.cfg.plan_poses, 3)
        anchored = anchor_plan(snap.image_time_us, snap.pose, plan, self.cfg.plan_timestep)
        fallback_vel = snap.current_velocity if snap.current_velocity is not None else snap.velocity
        traj, fallback = plan_trajectory(
            anchored,
            snap.current_pose,
            ep.call.time_now_us,
            ep.call.time_query_us,
            fallback_speed_mps=float(np.linalg.norm(fallback_vel)),
        )
        ep.fallbacks += int(fallback)
        response = egodriver_pb2.DriveResponse(trajectory=traj)
        ep.responses.append(response.SerializeToString())
        ep.call.respond(response)
        ep.call = None
        ep.steps += 1
        self.steps = ep.steps

        kind, call = self._next_event(self.cfg.step_timeout_s)
        if kind == "drive":
            obs, info = self._observe(call)
            ep.call = call
            info["plan_fallback"] = fallback
            return obs, 0.0, False, False, info
        # The runtime closed the session: the scene is over. Wait for its score.
        metrics = self._finish()
        info = dict(self._last_info, plan_fallback=fallback, episode_metrics=metrics)
        return self._obs, float(metrics["alpasim_score"]), False, True, info

    def _next_event(self, timeout_s: float):
        """The next drive call or session close of this episode's rollout."""
        from alpasim_grpc.v0 import egodriver_pb2

        ep = self._ep
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                kind, payload = self.driver.events.get(timeout=1.0)
            except queue.Empty:
                rc = ep.stack.poll()
                if rc is not None:
                    return "close", None  # the runner ended (scored, or failed: _finish tells)
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{ep.scene_id}: no call from the runtime in {timeout_s:.0f} s; {ep.stack.failure_log()}")
                continue
            if kind == "start":
                if ep.uuid is None:
                    ep.uuid = payload
                continue
            if kind == "drive":
                if ep.uuid is None:
                    ep.uuid = payload.session_uuid
                if payload.session_uuid == ep.uuid:
                    return "drive", payload
                payload.respond(egodriver_pb2.DriveResponse(terminate_session=True))
            elif kind == "close" and payload == ep.uuid:
                return "close", None

    def _observe(self, call):
        ep = self._ep
        snap = self.driver.snapshot(call)
        ep.snapshot = snap
        obs = {}
        if self.cfg.render:
            from PIL import Image

            for cam, data in snap.jpegs.items():
                with Image.open(io.BytesIO(data)) as im:
                    obs[cam] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        p = snap.pose.pose
        info = {
            "scenario": ep.scene_id,
            "step": ep.steps,
            "timestamp_us": call.time_now_us,
            "time_query_us": call.time_query_us,
            "image_time_us": snap.image_time_us,
            "speed": float(np.linalg.norm(snap.velocity)),
            "velocity": snap.velocity.copy(),
            "acceleration": snap.acceleration.copy(),
            "route_xy": snap.route_xy.copy(),
            "ego_pose": np.array([p.vec.x, p.vec.y, yaw_from_quat(p.quat)]),
        }
        self._obs, self._last_info = obs, info
        return obs, info

    def _finish(self) -> dict:
        """Wait for the runner to end (the runtime scores the rollout, then the services stop) and read the score."""
        ep = self._ep
        try:
            ep.stack.wait(self.cfg.step_timeout_s)
        except Exception:
            ep.stack.stop()
        if ep.uuid is not None:
            self.driver.drop(ep.uuid)
        self._ep = None
        metrics = {"steps": ep.steps, "plan_fallbacks": ep.fallbacks, "wall_s": time.time() - ep.t0,
                   "log_dir": str(ep.stack.log_dir), "ego_hood": ep.stack.hood_file}
        rollout = ep.stack.results()
        if rollout is None:
            metrics.update(alpasim_score=0.0, alpasim_failure=f"no score: the run failed ({ep.stack.failure_log()})",
                           alpasim_status="crashed")
            return metrics
        metrics.update(
            alpasim_score=float(rollout.get("score") or 0.0),
            alpasim_failure=rollout.get("failure_reason") or "",
            alpasim_status=rollout.get("status"),
            rollout_uuid=rollout.get("rollout_id"),
        )
        for k, v in (rollout.get("metrics") or {}).items():
            metrics[f"alpasim_{k}"] = v
        return metrics

    def abandon(self) -> None:
        """End a running episode early: the pending call is answered with terminate_session and the stack stopped.
        AlpaSim counts that as a failed rollout."""
        ep = self._ep
        if ep is None:
            return
        from alpasim_grpc.v0 import egodriver_pb2

        stop = egodriver_pb2.DriveResponse(terminate_session=True)
        if ep.call is not None:
            ep.call.respond(stop)
            ep.call = None
        deadline = time.monotonic() + 30
        while ep.stack.poll() is None and time.monotonic() < deadline:
            try:
                kind, payload = self.driver.events.get(timeout=0.5)
            except queue.Empty:
                continue
            if kind == "drive":
                payload.respond(stop)
        ep.stack.stop()
        if ep.uuid is not None:
            self.driver.drop(ep.uuid)
        self._ep = None

    def close(self) -> None:
        try:
            self.abandon()
        finally:
            if getattr(self, "driver", None) is not None:
                self.driver.stop()
