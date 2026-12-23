#!/usr/bin/env python
"""Drive one PAI scene with a scripted plan through a step-wise env, and record every step.

    source env.sh
    python tools/scripted_drive.py clipgt-<id> runs/scripted_one           # this repository's env
    python tools/scripted_drive.py clipgt-<id> out --replay other/trace.json  # the plans of an earlier run
    python tools/scripted_drive.py clipgt-<id> out --block-at 20 --block-s 2400  # wait 40 min before step 20

The plan: along the route AlpaSim announces, accelerating to --speed and holding it, and stopping where the
announced route ends (or braking when none is announced). It reads nothing but ``info``, so two envs that give the
same observations get the same plans.

The env is set up as Reins' AlpaSim sessions set it up: rig "pai_views" plus the telephoto (all six cameras reach
the driver), no drive call during the replayed start, NRE's cache 2, 40 poses 0.1 s apart, AlpaSim's linear MPC
(controller=default), a drive call that may wait a day, nothing decoded.

``<out>/trace.json`` records, per step: the call's times, the ego pose, speed and acceleration, the route, the plan
sent and the SHA-1 of the DriveResponse sent; and the episode's metrics. tools/compare_traces.py compares two.

``--backend drive_gym`` runs the same through Drive_gym's env instead (``drive_gym.env.alpasim``, its environment
sourced, ``ALPASIM_PAI_ROOT`` a root with the hood images): the parity check's reference.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TELE = "camera_front_tele_30fov"
HORIZON, STEP_S = 40, 0.1


def scripted_plan(info: dict, speed: float = 6.0, accel: float = 1.5, brake: float = 3.0,
                  n: int = HORIZON, dt: float = STEP_S) -> np.ndarray:
    """``(n, 3)`` rig-frame poses: along the announced route at up to ``speed``, stopping at its end."""
    route = np.asarray(info["route_xy"], dtype=np.float64).reshape(-1, 2)
    route = route[np.isfinite(route).all(axis=1)]
    v = max(float(info["speed"]), 0.0)
    s, dist = [], 0.0
    for _ in range(n):
        v = min(speed, v + accel * dt) if len(route) else max(0.0, v - brake * dt)
        dist += v * dt
        s.append(dist)
    s = np.asarray(s)
    # the path: the origin then the route's points (none announced: straight on while braking)
    path = np.vstack([[0.0, 0.0], route]) if len(route) else np.array([[0.0, 0.0], [s[-1] + 1.0, 0.0]])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6])
    path = path[keep]
    if len(path) < 2:  # every announced point at the origin: stay
        return np.zeros((n, 3))
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.minimum(s, cum[-1])  # stop where the route ends
    heading = np.arctan2(np.diff(path[:, 1]), np.diff(path[:, 0]))
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(heading) - 1)
    return np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1]), heading[i]])


def make_env(backend: str, scene: str, log_dir: Path, gpu: int):
    """The env as Reins' sessions build it (reins/alpasim_session.py)."""
    if backend == "garage":
        from alpasim_garage.env import AlpasimDriveEnv, EnvConfig
    elif backend == "drive_gym":
        from drive_gym.env.alpasim.env import AlpasimDriveEnv, EnvConfig
    else:
        raise SystemExit(f"--backend garage or drive_gym, not {backend!r}")
    env = AlpasimDriveEnv(EnvConfig(
        track="pai", scenes=(scene,), rig="pai_views", skip_force_gt_drive=True,
        renderer_cache_size=2, plan_poses=HORIZON, plan_timestep=STEP_S, log_dir=str(log_dir),
        drive_timeout_s=86400.0, gpu=gpu, wizard_overrides=("controller=default",)))
    env.cfg = dataclasses.replace(env.cfg, render=False)
    env.driver.cameras = (*env.driver.cameras, TELE)
    return env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scene")
    ap.add_argument("out")
    ap.add_argument("--backend", default="garage", choices=("garage", "drive_gym"))
    ap.add_argument("--gpu", type=int, default=int(os.environ.get("GPU_RANK", 0)))
    ap.add_argument("--speed", type=float, default=6.0, help="m/s the plan holds (default 6)")
    ap.add_argument("--replay", help="trace.json of an earlier run: send its plans, step by step")
    ap.add_argument("--block-at", type=int, default=None, help="wait --block-s seconds before answering this step")
    ap.add_argument("--block-s", type=float, default=0.0)
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    replay = json.loads(Path(args.replay).read_text())["steps"] if args.replay else None
    t0 = time.time()
    env = make_env(args.backend, args.scene, out / "alpasim", args.gpu)
    trace = {"scene": args.scene, "backend": args.backend, "speed": args.speed, "replay": args.replay,
             "cameras": list(env.driver.cameras), "services_s": round(time.time() - t0, 1), "steps": []}
    status = 1
    try:
        t1 = time.time()
        _, info = env.reset(options={"scenario": args.scene})
        trace["reset_s"] = round(time.time() - t1, 1)
        snap = env._ep.snapshot
        trace["first_jpegs"] = sorted(snap.jpegs)
        session = env.driver.session(env._ep.uuid)
        trace["available_cameras"] = sorted(session.available_cameras)
        trace["box"] = [session.bounding_box.size_x, session.bounding_box.size_y]
        done, k = False, 0
        while not done:
            if replay is not None:
                if k >= len(replay):
                    raise RuntimeError(f"the replayed trace has {len(replay)} steps; this run has more")
                plan = np.asarray(replay[k]["plan"], dtype=np.float64)
            else:
                plan = scripted_plan(info, speed=args.speed)
            rec = {"step": k, "time_now_us": int(info["timestamp_us"]),
                   "image_time_us": int(env._ep.snapshot.image_time_us),
                   "ego_pose": [float(v) for v in info["ego_pose"]], "speed": float(info["speed"]),
                   "acceleration": [float(v) for v in info["acceleration"][:2]],
                   "route_n": int(np.isfinite(np.asarray(info["route_xy"], float).reshape(-1, 2)).all(axis=1).sum()),
                   "jpegs": len(env._ep.snapshot.jpegs), "plan": plan.tolist()}  # full precision: a replay sends the same bytes
            if args.block_at is not None and k == args.block_at and args.block_s > 0:
                print(f"[scripted] step {k}: holding the drive call for {args.block_s:.0f} s", flush=True)
                tb = time.time()
                time.sleep(args.block_s)
                rec["blocked_s"] = round(time.time() - tb, 1)
            ep = env._ep
            ts = time.time()
            _, _, _, done, info = env.step(plan)
            rec["step_s"] = round(time.time() - ts, 3)
            responses = ep.responses
            rec["response_sha1"] = hashlib.sha1(responses[-1]).hexdigest()
            trace["steps"].append(rec)
            k += 1
        metrics = info["episode_metrics"]
        trace["metrics"] = {key: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                            for key, v in metrics.items()}
        trace["status"] = "completed"
        status = 0
        print(f"[scripted] {args.scene}: {k} steps, alpasim_score {metrics['alpasim_score']:.4f} "
              f"({metrics.get('alpasim_failure') or 'no failure'})", flush=True)
    except Exception as e:  # noqa: BLE001 - recorded, then re-raised
        trace["status"] = f"failed: {e!r}"
        raise
    finally:
        trace["wall_s"] = round(time.time() - t0, 1)
        (out / "trace.json").write_text(json.dumps(trace, indent=1))
        env.close()
    return status


if __name__ == "__main__":
    sys.exit(main())
