"""ROUTE_FIX=yaw: score the 10 navtest scenes whose map route folds back, by rebuilding that route with the recorded yaw.

On the nuPlan track the runtime builds the ego's route when a rollout starts (``RouteGenerator.create`` in
``EventBasedRollout.__post_init__``, ``RouteGeneratorMap``), and raises before any drive call when two consecutive
segments of it are more than 150 deg apart: "Waypoint N fails sanity check: route folds back on itself". That is 10 of
navtest's 1,485 scenes (README, section 11), for every driver, and AlpaSim's aggregation scores them 0.

``RouteGeneratorMap`` matches lanes to each recorded position with the heading of the motion to the next one (lanes
within 4 m and pi/8 of it). In each of those scenes the ego stands at a stop and its recorded position drifts back a
few cm while its yaw stays steady: the motion heading turns by 180 deg, the lane matched is the opposing one beside
it, and the route projected onto it runs backwards.

With ``ROUTE_FIX=yaw``, a map route that fails that check is built again, each position's lanes matched with the
ego's recorded yaw (the rollout's ``gt_ego_trajectory.yaws``) instead of its motion's heading; the lane sequence,
projections and checks are the runtime's. A route that passes the check is the runtime's own, unchanged: every other
scene runs exactly as without the fix. This is not the challenge's protocol: report such scores as run with it.

AlpaSim's checkout is not modified: :func:`install` wraps ``RouteGenerator.create`` in the runtime's processes (its
spawned workers too: ``sitecustomize.py`` beside this file installs it when ``alpasim_runtime.event_loop`` is
imported), after checking that the code it relies on is the pinned one (:data:`PINNED`).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.util
import inspect
import os
import sys

#: The fix the runtime runs with (set by lib/run_alpasim_local.py from ROUTE_FIX): "yaw", or unset / "none".
VAR = "ALPASIM_ROUTE_FIX"
#: A file each rebuilt route's scene is appended to (one per line), when set.
LOG_VAR = "ALPASIM_ROUTE_FIX_LOG"
FIXES = ("none", "yaw")
#: sha256[:16] of the source of what this relies on, at AlpaSim e121e59 (and 2023534, 1b024f0): the factory it wraps,
#: the map route's construction and lane matching it repeats with the yaw, the base's downsampling and check, and
#: the one caller whose rollout gives the yaw. `python lib/route_fix/alpasim_route_fix.py --hashes` prints them.
PINNED = {
    "alpasim_runtime.route_generator:RouteGenerator.create": "3e53acb6f6160ae3",
    "alpasim_runtime.route_generator:RouteGenerator.__init__": "0c3d40ad3e3d4cf8",
    "alpasim_runtime.route_generator:RouteGenerator.sanity_check_waypoints_for_foldback": "47a62f9b3c320a28",
    "alpasim_runtime.route_generator:RouteGeneratorMap.__init__": "d7f281560f828700",
    "alpasim_runtime.route_generator:RouteGeneratorMap._determine_waypoints": "1d8b5533c75556c8",
    "alpasim_runtime.event_loop:EventBasedRollout.__post_init__": "a0e354911470fd5a",
}
_installed = False


def _resolve(name):
    module, attr = name.split(":")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def source_hashes() -> dict:
    return {name: hashlib.sha256(inspect.getsource(_resolve(name)).encode()).hexdigest()[:16] for name in PINNED}


def _check_pinned():
    found = source_hashes()
    moved = sorted(name for name, digest in found.items() if digest != PINNED[name])
    if moved:
        raise RuntimeError(
            "ROUTE_FIX: AlpaSim's code differs from the pinned one in "
            + ", ".join(f"{n} (source {found[n]}, pinned {PINNED[n]})" for n in moved)
            + ": check what lib/route_fix/alpasim_route_fix.py relies on there and update PINNED, or run without "
            "ROUTE_FIX (AlpaSim's own route)"
        )


def map_route_with_yaws(waypoints, vector_map, route_start_offset_m, yaws):
    """``RouteGeneratorMap(waypoints, vector_map, route_start_offset_m)`` with each position's lanes matched by its
    recorded yaw instead of its motion's heading; every other step is ``_determine_waypoints``'. Raises as the
    runtime does on a route it would refuse."""
    import numpy as np
    from alpasim_runtime.route_generator import RouteGenerator, RouteGeneratorMap

    gen = RouteGeneratorMap.__new__(RouteGeneratorMap)
    gen._map = vector_map
    gen._current_lane = None
    possible = []
    for i in range(len(waypoints)):
        heading = np.array([float(yaws[i])])
        lanes = [lane.id for lane in vector_map.get_current_lane(np.concatenate((waypoints[i], heading)), max_dist=4.0)]
        if not lanes:  # no lane found: the closest one, as the runtime does
            lanes.append(vector_map.get_closest_lane(waypoints[i]).id)
        possible.append(lanes)
    best = gen._determine_best_lane_sequence(possible)
    resolved = []
    lane = vector_map.get_road_lane(best[0])
    for i in range(len(waypoints)):
        if lane.id != best[i]:
            lane = vector_map.get_road_lane(best[i])
        projected = lane.center.project_onto(waypoints[i].reshape(1, 3))[0, 0:3]
        resolved.append(projected)
        offset = np.linalg.norm(waypoints[i] - projected)
        if offset > RouteGeneratorMap.OFF_MAP_THRESHOLD_M:
            raise ValueError(
                f"Waypoint {i} does not pass sanity check: route too far from original trajectory "
                f"{offset=} > {RouteGeneratorMap.OFF_MAP_THRESHOLD_M=}"
            )
    gen._current_lane = lane
    RouteGenerator.__init__(gen, np.array(resolved), route_start_offset_m=route_start_offset_m)
    return gen


def install(fix: str | None = None):
    """Wrap the runtime's route factory for ``fix`` (default: :data:`VAR`; unset, empty or "none": nothing)."""
    global _installed
    fix = os.environ.get(VAR, "") if fix is None else fix
    if fix in ("", "none") or _installed:
        return
    if fix not in FIXES:
        raise ValueError(f"{VAR}={fix!r}: one of {FIXES}")
    import numpy as np
    from alpasim_runtime import event_loop
    from alpasim_runtime.config import RouteGeneratorType
    from alpasim_runtime.route_generator import RouteGenerator

    _check_pinned()
    create = RouteGenerator.create.__func__

    def fixed_create(cls, recorded_waypoints_in_local, vector_map, route_generator_type, route_start_offset_m=0.0):
        try:
            return create(cls, recorded_waypoints_in_local, vector_map, route_generator_type, route_start_offset_m)
        except ValueError as e:
            if route_generator_type != RouteGeneratorType.MAP or "folds back" not in str(e):
                raise
            caller = sys._getframe(1).f_locals.get("self")  # EventBasedRollout.__post_init__'s rollout
            if not isinstance(caller, event_loop.EventBasedRollout):
                raise
            truth = caller.unbound.gt_ego_trajectory
            waypoints = np.asarray(recorded_waypoints_in_local)
            if not np.array_equal(np.asarray(truth.positions), waypoints):
                raise
            scene = caller.unbound.scene_id
            print(f"[route_fix] {scene}: {e}; the route is rebuilt with the recorded ego yaw", flush=True)
            route = map_route_with_yaws(waypoints, vector_map, route_start_offset_m, np.asarray(truth.yaws))
            if os.environ.get(LOG_VAR):
                with open(os.environ[LOG_VAR], "a") as f:
                    f.write(f"{scene}\n")
            return route

    RouteGenerator.create = classmethod(fixed_create)
    _installed = True
    print(f"[route_fix] {fix}: a nuPlan map route that folds back is rebuilt with the recorded ego yaw", flush=True)


class _InstallAfterImport(importlib.abc.MetaPathFinder):
    """Runs :func:`install` once ``alpasim_runtime.event_loop`` (which imports the route generator) is imported."""

    target = "alpasim_runtime.event_loop"

    def find_spec(self, name, path, target=None):
        if name != self.target:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_then_install(module):
            exec_module(module)
            install()

        spec.loader.exec_module = exec_then_install
        return spec


def install_on_import():
    """Install the fix as soon as the runtime imports its event loop (in the main process and in each worker)."""
    if os.environ.get(VAR, "") in ("", "none"):
        return
    if "alpasim_runtime.event_loop" in sys.modules:
        install()
    else:
        sys.meta_path.insert(0, _InstallAfterImport())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--hashes"]:  # PINNED's names and their hashes in this env, to pin another AlpaSim
        for name, digest in source_hashes().items():
            print(f'    "{name}": "{digest}",')
