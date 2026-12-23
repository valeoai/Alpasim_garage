import socket

import pytest

from alpasim_garage import ports


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (*ports.ENV_PORTS, *ports.ENV_NODE_GPU, "LOCAL_RANK", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)


def test_every_stack_of_a_node_has_a_range_of_its_own():
    seen = set()
    for gpu in range(8):
        for worker in range(ports.RANGES_PER_GPU):
            lo, hi = map(int, ports.worker_ports(worker, gpu).split("-"))
            assert hi - lo == ports.PORTS_EACH and 40000 <= lo and hi <= 60000
            seen.update(range(lo, hi))
    assert len(seen) == 8 * ports.RANGES_PER_GPU * ports.PORTS_EACH


def test_ranges_follow_the_node_gpu_and_refuse_too_many_stacks(monkeypatch):
    monkeypatch.setenv("ALPASIM_GARAGE_NODE_GPU", "2")
    assert ports.worker_ports(0) == "45000-45100"
    assert ports.worker_ports(24) == "47400-47500"
    with pytest.raises(ValueError):
        ports.worker_ports(25)
    with pytest.raises(ValueError):
        ports.worker_ports(0, gpu=8)


def test_node_gpu_from_slurm_then_cuda_visible_devices(monkeypatch):
    assert ports.node_gpu() == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert ports.node_gpu() == 3
    monkeypatch.setenv("SLURM_JOB_GPUS", "4-5,7")
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert ports.node_gpu() == 7
    monkeypatch.setenv("DRIVE_GYM_ALPASIM_NODE_GPU", "6")  # the older name is read too
    assert ports.node_gpu() == 6
    monkeypatch.setenv("ALPASIM_GARAGE_NODE_GPU", "1")  # and this one wins
    assert ports.node_gpu() == 1


def test_free_block_stays_in_the_stacks_range_and_skips_taken_ports(monkeypatch):
    lo, hi = map(int, ports.worker_ports(3, gpu=7).split("-"))
    monkeypatch.setenv("ALPASIM_GARAGE_PORTS", f"{lo}-{hi}")
    assert ports.env_range() == (lo, hi)
    with socket.socket() as s:
        s.bind(("", lo + 1))
        s.listen()
        base = ports.free_port_block(4)
        assert lo + 2 <= base and base + 4 <= hi  # lowest free block above the taken port


def test_bad_range_is_refused(monkeypatch):
    monkeypatch.setenv("ALPASIM_GARAGE_PORTS", "7000-6000")
    with pytest.raises(ValueError):
        ports.env_range()
