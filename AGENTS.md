# AGENTS.md

Instructions for AI coding agents working in `Alpasim_garage`.

## Overview

`Alpasim_garage` runs closed-loop [AlpaSim E2E Challenge](https://github.com/NVlabs/alpasim/tree/e2e_challenge/e2e_challenge) evaluations on SLURM HPC clusters without Docker across two tracks:

- **nuPlan (MTGS):** open-source Gaussian-splat renderer, 1,485 `navtest` scenes (x86_64 and aarch64).
- **PAI (NuRec):** closed-source NVIDIA NRE image under Apptainer/Singularity (or `pcocc-rs` where configured), 441 `nurec_curated_val` scenes (x86_64 only).

See `README.md` for full setup and usage details, and `drivers/README.md` for the driver contract.

## Repository Layout

- `config.sh` — site configuration (`PROJECT`, modules, `SLURM_*`, `ALPASIM_REPO`, `NRE_*`, env manager).
- `run_eval.sh` — evaluate one driver process on one GPU (`TRACK=nuplan|pai`).
- `setup/` — environment creation, kernel checks, data/checkpoint downloads, and NRE `.sif` build.
- `drivers/` — driver launcher scripts (`starter`, `drivor`, `transfuser`, `diffusiondrive`, `gtrs_dense`), the DrivoR adapter (`drivers/drivor/drivor_alpasim/`, including `pai_views.py`), and SimScale sample drivers (`drivers/simscale/`).
- `slurm/` — sharded multi-GPU SLURM job-array submission and aggregation.
- `lib/` — shared shell helpers (`common.sh`) and host-process runner (`run_alpasim_local.py`).
- `configs/` — scene lists for nuPlan and PAI.
- `tools/` — driver probes, metric summaries, video utilities, and (on `main`) `scripted_drive.py` / `compare_traces.py`.
- `alpasim_garage/`, `env.sh`, `tests/` (on `main`) — opt-in step-wise environment hosting `EgodriverService` in-process for external harnesses on the PAI track (`README.md` section 16).

## Invariants & Guidelines

- **Keep baseline evaluation untouched:** opt-in harness features belong in `alpasim_garage/`, `env.sh`, `tests/`, and dedicated tools—do not alter `run_eval.sh`, `slurm/`, `lib/`, `config.sh`, `setup/`, `drivers/drivor/`, or `drivers/simscale/` unless explicitly asked.
- **Keep `env.sh` safe to source interactively:** validate `config.sh` without letting `lib/common.sh`'s `exit 1` terminate the caller's shell.
- **Never commit large artifacts or secrets:** checkpoints, `.sif` images, `.pt`/`.pth`/`.ckpt`, `.tar.gz`, `runs/`, `ckpts/`, and credentials stay untracked.
- **Run the NRE image as shipped:** do not attempt to bypass its protections or licensing constraints.
- **Verify changes proportionally:**
  - Shell scripts: `bash -n <script>`
  - Python files: `python3 -m py_compile <files>`
  - Unit tests (when `alpasim_garage/` / `tests/` are present, inside the `alpasim` env): `python -m pytest tests` (no GPU required)
  - GPU smoke check (when modifying simulation/env runtime code, on an allocated GPU): `source env.sh && python tools/scripted_drive.py clipgt-01d503d4-449b-46fc-8d78-9085e70d3554 runs/scripted_dev`

## Conventions

- Keep changes minimal, opt-in, and scoped to the request.
- Keep commit messages and PR titles/descriptions clear and focused on the change itself.
- Keep shared agent instructions in `AGENTS.md`; `CLAUDE.md` and `GEMINI.md` are symlinks to `AGENTS.md`—edit `AGENTS.md` directly.
