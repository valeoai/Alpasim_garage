"""One PAI scene's AlpaSim stack, started for a driver that already listens: the wizard, then
``lib/run_alpasim_local.py``, as ``run_eval.sh TRACK=pai`` runs them.

:meth:`Stack.write_config` runs the wizard (``wizard.run_method=NONE``) for one scene into ``log_dir``;
:meth:`Stack.start` runs ``lib/run_alpasim_local.py <log_dir>`` in a subprocess. That script is unchanged: it starts
the renderer (NRE, in its container), the controller and the physics service, then the runtime, which drives the
scene through the driver and exits once the rollout is scored; then it stops the services. :meth:`Stack.results`
reads the scene's score from AlpaSim's own ``aggregate/results-summary.json``, the file the baselines are scored
from (``tools/summarize_run.py``).

The scene root. The wizard's ``defines.filesystem`` is a folder of the run's own, ``<log_dir>/scene_root``:
``nre-artifacts/all-usdzs`` links to ``$ALPASIM_PAI_ROOT``'s scenes, and ``nre-artifacts/ego-hoods`` holds a copy of
the hood images (from ``$ALPASIM_PAI_ROOT``, or from the AlpaSim checkout when that folder has none, which happens:
NRE then silently draws no hood). The wizard writes its scene set there, so stacks of the same scene never share
it, and a read-only shared copy of the scenes is enough. The link's target is bound into the renderer's container
(``SINGULARITY_BIND`` / ``APPTAINER_BIND``), which would not follow it otherwise.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO / "lib" / "run_alpasim_local.py"
#: The hood NRE draws on the front camera (AlpaSim's runtime.simulation_config.ego_mask_rig_config_id).
HOOD_RIG = "hyperion_8_1"
HOOD_CAMERA = "camera_front_wide_120fov"


def alpasim_repo() -> Path:
    """The AlpaSim checkout: ``$ALPASIM_REPO`` (this repository's name for it) or ``$ALPASIM_ROOT``."""
    path = os.environ.get("ALPASIM_REPO") or os.environ.get("ALPASIM_ROOT")
    if not path:
        raise RuntimeError("set ALPASIM_REPO (or ALPASIM_ROOT) to the AlpaSim checkout: source env.sh first")
    return Path(path)


def hood_source(pai_root: Path) -> Path:
    """The folder of hood images to give NRE: ``pai_root``'s, else the AlpaSim checkout's. Raises if neither
    has the front camera's hood."""
    for folder in (pai_root / "nre-artifacts" / "ego-hoods", alpasim_repo() / "data" / "nre-artifacts" / "ego-hoods"):
        if (folder / HOOD_RIG / f"{HOOD_CAMERA}.png").is_file():
            return folder
    raise RuntimeError(
        f"no ego hood ({HOOD_RIG}/{HOOD_CAMERA}.png) in {pai_root}/nre-artifacts/ego-hoods or in the AlpaSim checkout: "
        "NRE would render the front camera without the car's hood"
    )


def make_scene_root(root: Path, pai_root: Path, hood: bool = True) -> tuple[Path, list[str], str | None]:
    """``root/nre-artifacts`` with ``all-usdzs`` linked to ``pai_root``'s and the hood images copied in.
    Returns ``(root, paths the renderer's container must see, the front hood's file or None)``."""
    scenes = pai_root / "nre-artifacts" / "all-usdzs"
    if not scenes.is_dir():
        raise RuntimeError(f"no NuRec scenes in {scenes} (ALPASIM_PAI_ROOT; setup/download_pai_scenes.sh)")
    art = root / "nre-artifacts"
    art.mkdir(parents=True, exist_ok=True)
    link = art / "all-usdzs"
    target = scenes.resolve()
    if link.is_symlink() or link.exists():
        if link.resolve() != target:
            link.unlink()
    if not link.exists():
        link.symlink_to(target)
    hoods = art / "ego-hoods"
    hood_file = None
    if hood:
        src = hood_source(pai_root)
        if hoods.is_symlink():
            hoods.unlink()
        elif hoods.exists() and not (hoods / HOOD_RIG / f"{HOOD_CAMERA}.png").is_file():
            shutil.rmtree(hoods)
        if not hoods.exists():
            shutil.copytree(src, hoods)
        hood_file = str(hoods / HOOD_RIG / f"{HOOD_CAMERA}.png")
    else:
        hoods.mkdir(exist_ok=True)
    return root, [str(target)], hood_file


def scene_catalogs(repo: Path) -> list[str]:
    """Both NuRec catalogs (26.01 and 26.04), as AlpaSim's nurec_scenes configs and slurm/run_shard.sh load them."""
    return [str(p) for p in (repo / "data/scenes/sim_scenes.csv", repo / "data/scenes/sim_scenes_2604.csv") if p.is_file()]


def tail(path: Path, n: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return f"(no {path})"


class Stack:
    """``scene_id`` on the PAI track, its services on ``gpu`` (an index among the visible GPUs), the wizard's
    ports from ``baseport`` on, the driver at ``localhost:driver_port``. ``overrides``: more wizard overrides.
    ``hood``: draw the ego hood (checked; False passes ``ego_mask_rig_config_id=null``)."""

    def __init__(
        self,
        log_dir: str | Path,
        scene_id: str,
        driver_port: int,
        baseport: int,
        gpu: int = 0,
        overrides: tuple = (),
        hood: bool = True,
        pai_root: str | Path | None = None,
        video: bool = False,
    ):
        self.log_dir = Path(log_dir).resolve()
        self.scene_id = scene_id
        self.driver_port = int(driver_port)
        self.baseport = int(baseport)
        self.gpu = int(gpu)
        self.overrides = tuple(overrides)
        self.hood = hood
        self.pai_root = Path(pai_root or os.environ.get("ALPASIM_PAI_ROOT", "")).expanduser()
        if not str(pai_root or os.environ.get("ALPASIM_PAI_ROOT", "")):
            raise RuntimeError("set ALPASIM_PAI_ROOT (the PAI scenes' root): source env.sh first")
        self.video = video
        self.proc: subprocess.Popen | None = None
        self.binds: list[str] = []
        self.hood_file: str | None = None
        self.wizard_s: float | None = None

    def wizard_args(self, scene_root: Path) -> list[str]:
        repo = alpasim_repo()
        args = [
            "+e2e_challenge=dev",
            f"defines.filesystem={scene_root}",
            f"services.physics.gpus=[{self.gpu}]",
            f"services.renderer.gpus=[{self.gpu}]",
            "wizard.run_method=NONE",
            f"wizard.log_dir={self.log_dir}",
            f"wizard.baseport={self.baseport}",
            f"hydra.run.dir={self.log_dir / 'hydra'}",
            f"scenes.scene_ids=['{self.scene_id}']",
            "scenes.limit_to_first_n=0",
            f"eval.video.render_video={'true' if self.video else 'false'}",
        ]
        catalogs = scene_catalogs(repo)
        if catalogs:
            args.append("scenes.scenes_csv=[" + ",".join(f"'{c}'" for c in catalogs) + "]")
        if not self.hood:
            args.append("runtime.simulation_config.ego_mask_rig_config_id=null")
        return args + list(self.overrides)

    def write_config(self) -> None:
        """The scene root, then the wizard: the service configs and docker-compose.yaml, nothing started."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        root, self.binds, self.hood_file = make_scene_root(self.log_dir / "scene_root", self.pai_root, self.hood)
        args = self.wizard_args(root)
        (self.log_dir / "wizard_args.json").write_text(json.dumps(args, indent=1))
        wizard = shutil.which("alpasim_wizard")
        argv = [wizard, *args] if wizard else [sys.executable, "-m", "alpasim_wizard", *args]
        env = dict(os.environ, ALPASIM_DRIVER_HOST="localhost", ALPASIM_DRIVER_PORT=str(self.driver_port))
        env.setdefault("GIT_PYTHON_REFRESH", "quiet")
        t0 = time.time()
        # From the run's own dir: the wizard's Hydra apps write outputs/ in their working directory.
        with open(self.log_dir / "wizard.log", "w") as log:
            rc = subprocess.run(argv, cwd=self.log_dir, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        self.wizard_s = time.time() - t0
        if rc != 0 or not (self.log_dir / "docker-compose.yaml").is_file():
            raise RuntimeError(f"alpasim_wizard failed ({rc}); {self.log_dir / 'wizard.log'}:\n{tail(self.log_dir / 'wizard.log')}")

    def nre_tmp(self) -> Path:
        """The renderer container's /tmp: a folder of this stack's own (Apptainer binds the host's /tmp otherwise,
        which stacks on one node would share), under $TMPDIR (a job's own temp space) or the run's folder."""
        base = Path(os.environ.get("TMPDIR") or self.log_dir)
        return base / f"nre_tmp_{socket.gethostname()}_{self.baseport}"

    def runner_env(self) -> dict:
        env = dict(os.environ)
        env.setdefault("ALPASIM_REPO", str(alpasim_repo()))
        env.setdefault("GIT_PYTHON_REFRESH", "quiet")
        # The scene root's link leads out of the folders compose binds: bind its target at its own path. And the
        # container's /tmp, per stack.
        tmp = self.nre_tmp()
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        binds = [*self.binds, f"{tmp}:/tmp"]
        for var in ("SINGULARITY_BIND", "APPTAINER_BIND"):
            env[var] = ",".join([p for p in env.get(var, "").split(",") if p] + binds)
        # AlpaSim splits the scenes again by SLURM array task: this is one scene, hide the array
        for var in [v for v in env if v.startswith("SLURM_ARRAY_")]:
            del env[var]
        return env

    def start(self) -> None:
        """``lib/run_alpasim_local.py <log_dir>`` in the background (its output in ``<log_dir>/runner.log``)."""
        env = self.runner_env()
        with open(self.log_dir / "runner.log", "w") as log:
            self.proc = subprocess.Popen(
                [sys.executable, "-u", str(RUNNER), str(self.log_dir)],
                env=env,
                cwd=self.log_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def poll(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def wait(self, timeout_s: float | None) -> int:
        rc = self.proc.wait(timeout=timeout_s)
        shutil.rmtree(self.nre_tmp(), ignore_errors=True)
        return rc

    def _descendant_pgids(self, root_pid: int) -> list[int]:
        pgids: list[int] = []
        seen = {root_pid}
        stack = [root_pid]
        while stack:
            pid = stack.pop()
            try:
                pgid = os.getpgid(pid)
                if pgid not in pgids:
                    pgids.append(pgid)
                for task_dir in Path(f"/proc/{pid}/task").iterdir():
                    children = (task_dir / "children").read_text().split()
                    for child in children:
                        cpid = int(child)
                        if cpid not in seen:
                            seen.add(cpid)
                            stack.append(cpid)
            except (OSError, ValueError):
                continue
        return pgids

    def stop(self, grace_s: float = 60.0) -> None:
        """Stop the run early: SIGINT, so the runner stops the services it started (its ``finally``), then SIGKILL."""
        if self.proc is None or self.proc.poll() is not None:
            shutil.rmtree(self.nre_tmp(), ignore_errors=True)
            return
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            for pgid in reversed(self._descendant_pgids(self.proc.pid)):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        except ProcessLookupError:
            pass
        finally:
            shutil.rmtree(self.nre_tmp(), ignore_errors=True)

    def failure_log(self) -> str:
        return f"{self.log_dir / 'runner.log'}:\n{tail(self.log_dir / 'runner.log')}"

    def results(self) -> dict | None:
        """The scene's rollout in ``aggregate/results-summary.json``, or None if there is none."""
        path = self.log_dir / "aggregate" / "results-summary.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
            rollouts = [r for r in data["rollouts"] if r.get("clipgt_id") in (None, self.scene_id)]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            return None
        return rollouts[0] if rollouts else None
