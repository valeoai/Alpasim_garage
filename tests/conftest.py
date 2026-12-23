"""Unit tests of alpasim_garage: no GPU, no AlpaSim stack.

    pip install numpy grpcio "protobuf>=4,<5" pytest pillow    # or the alpasim env (source env.sh)
    python -m pytest tests

They need AlpaSim's gRPC package (``alpasim_grpc``): the alpasim env has it; elsewhere put AlpaSim's
``src/grpc`` on PYTHONPATH (with a ``alpasim_grpc-<version>.dist-info/METADATA``: the package reads its version).
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("alpasim_grpc")


def pose_at(t_us: int, x: float, y: float, yaw: float, z: float = 0.0):
    from alpasim_grpc.v0.common_pb2 import Pose, PoseAtTime, Quat, Vec3

    return PoseAtTime(
        timestamp_us=int(t_us),
        pose=Pose(vec=Vec3(x=x, y=y, z=z), quat=Quat(w=math.cos(yaw / 2), x=0.0, y=0.0, z=math.sin(yaw / 2))),
    )


@pytest.fixture
def make_pose():
    return pose_at
