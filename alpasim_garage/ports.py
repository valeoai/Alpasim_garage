"""Ports for several AlpaSim stacks on one node, one stack per scene.

A stack is the driver this process serves plus the services ``lib/run_alpasim_local.py`` starts (renderer,
controller, physics), each on a port. Stacks started at the same time on one node can probe the same free ports and
then both bind them. So each stack gets a port range of its own: :func:`worker_ports` gives the ``j``-th stack on a
GPU the range that no other stack on the node has, whichever job it belongs to, since the range follows the node's
index of the GPU (:func:`node_gpu`). The env reads the range from ``ALPASIM_GARAGE_PORTS`` (``"lo-hi"``).

The layout is 200 ranges of 100 ports in 40000-60000, 25 for each of up to 8 GPUs: above torch.distributed's usual
ports, and the same ranges Drive_gym used, so the two never overlap on a shared node. Without a range, a stack takes a
random free block in 61000-65000.

The older names ``DRIVE_GYM_ALPASIM_PORTS`` and ``DRIVE_GYM_ALPASIM_NODE_GPU`` are read too.
"""

from __future__ import annotations

import os
import random
import socket

PORTS_FROM, PORTS_EACH, PORT_RANGES, RANGES_PER_GPU = 40000, 100, 200, 25
#: Where a stack without a range of its own looks for free ports, ``[lo, hi)``.
DEFAULT_PORTS = (61000, 65000)

ENV_PORTS = ("ALPASIM_GARAGE_PORTS", "DRIVE_GYM_ALPASIM_PORTS")
ENV_NODE_GPU = ("ALPASIM_GARAGE_NODE_GPU", "DRIVE_GYM_ALPASIM_NODE_GPU")


def _env(names: tuple[str, ...]) -> str | None:
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    return None


def port_range(index: int) -> str:
    """Range ``index`` (0 to ``PORT_RANGES - 1``) as ``"lo-hi"`` (``hi`` excluded)."""
    if not 0 <= index < PORT_RANGES:
        raise ValueError(f"port range {index}: there are {PORT_RANGES}")
    lo = PORTS_FROM + index * PORTS_EACH
    return f"{lo}-{lo + PORTS_EACH}"


def _job_gpus() -> list[int]:
    """The node indices of the job's GPUs, from ``SLURM_JOB_GPUS`` ("0,2-3")."""
    gpus: list[int] = []
    for part in os.environ.get("SLURM_JOB_GPUS", "").split(","):
        lo, _, hi = part.strip().partition("-")
        if lo.isdigit() and (not hi or hi.isdigit()):
            gpus += range(int(lo), int(hi or lo) + 1)
    return gpus


def node_gpu() -> int:
    """The node's index of the GPU this process uses.

    ``ALPASIM_GARAGE_NODE_GPU`` if set; else the ``LOCAL_RANK``-th of the job's GPUs (``SLURM_JOB_GPUS``, node
    indices); else the GPU ``CUDA_VISIBLE_DEVICES`` names (its ``LOCAL_RANK``-th if it names several); else
    ``LOCAL_RANK``, or 0."""
    forced = _env(ENV_NODE_GPU)
    if forced is not None:
        return int(forced)
    local = int(os.environ.get("LOCAL_RANK", 0))
    gpus = _job_gpus()
    if not gpus:
        visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
        if visible and all(v.isdigit() for v in visible):
            gpus = [int(v) for v in visible]
            if len(gpus) == 1:
                local = 0
    return gpus[local] if local < len(gpus) else local


def worker_ports(worker: int, gpu: int | None = None) -> str:
    """The port range of the ``worker``-th stack (0 to ``RANGES_PER_GPU - 1``) on node GPU ``gpu`` (default
    :func:`node_gpu`), as ``"lo-hi"`` for ``ALPASIM_GARAGE_PORTS``."""
    if not 0 <= worker < RANGES_PER_GPU:
        raise ValueError(f"worker {worker}: at most {RANGES_PER_GPU} stacks per GPU have a port range of their own")
    gpu = node_gpu() if gpu is None else gpu
    if not 0 <= gpu < PORT_RANGES // RANGES_PER_GPU:
        raise ValueError(f"node GPU {gpu}: ranges exist for GPUs 0 to {PORT_RANGES // RANGES_PER_GPU - 1}")
    return port_range(gpu * RANGES_PER_GPU + worker)


def env_range() -> tuple[int, int]:
    """``ALPASIM_GARAGE_PORTS`` as ``(lo, hi)``, else :data:`DEFAULT_PORTS`."""
    value = _env(ENV_PORTS)
    if not value:
        return DEFAULT_PORTS
    lo, _, hi = value.partition("-")
    lo_i, hi_i = int(lo), int(hi)
    if not 0 < lo_i < hi_i <= 65536:
        raise ValueError(f"port range {value!r}: expected lo-hi with 0 < lo < hi <= 65536")
    return lo_i, hi_i


def port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


def free_port_block(n: int, lo: int | None = None, hi: int | None = None, tries: int = 200) -> int:
    """The first of ``n`` consecutive ports that are all free, in ``[lo, hi)`` (default :func:`env_range`).

    In a stack's own range the lowest free block is taken, so a stack started again reuses its ports; in the shared
    default range a random one, so stacks started together rarely meet."""
    env_lo, env_hi = env_range()
    lo, hi = env_lo if lo is None else lo, env_hi if hi is None else hi
    if hi - lo < n:
        raise ValueError(f"[{lo}, {hi}) has fewer than {n} ports")
    if _env(ENV_PORTS) and (lo, hi) == (env_lo, env_hi):
        bases = range(lo, hi - n + 1)
    else:
        bases = [random.randrange(lo, hi - n + 1) for _ in range(tries)]
    for base in bases:
        if all(port_free(base + i) for i in range(n)):
            return base
    raise RuntimeError(f"no {n} consecutive free ports in [{lo}, {hi})")


if __name__ == "__main__":  # python -m alpasim_garage.ports WORKER [GPU]: the range for a job script
    import sys

    args = [int(a) for a in sys.argv[1:]]
    print(worker_ports(*args) if args else node_gpu())
