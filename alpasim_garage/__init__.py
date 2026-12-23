"""AlpaSim from an external harness: a step-wise environment over this repository's runner.

The rest of the repository evaluates a driver *process* (``run_eval.sh``, ``slurm/``). This package is for a program
that wants to be the driver itself and step the simulation one ``drive`` call at a time, as a gym loop does (for
example a coding agent that thinks for minutes or hours between two calls). See README section 16.

    from alpasim_garage.env import AlpasimDriveEnv, EnvConfig

Modules:

* :mod:`alpasim_garage.env`: ``AlpasimDriveEnv`` (``reset`` / ``step`` / ``close``) and ``EnvConfig``.
* :mod:`alpasim_garage.driver_server`: ``EgoDriver``, the ``EgodriverService`` servicer the env hosts in its process.
* :mod:`alpasim_garage.trajectory`: a rig-frame plan -> the local-frame ``Trajectory`` a ``drive`` call returns.
* :mod:`alpasim_garage.ftheta`: the PAI cameras' f-theta model (rays -> pixels).
* :mod:`alpasim_garage.ports`: port ranges for several stacks on one GPU.
* :mod:`alpasim_garage.stack`: the wizard and ``lib/run_alpasim_local.py`` for one scene.

Nothing here changes how ``run_eval.sh`` and ``slurm/`` evaluate drivers: the baselines' scores are untouched.
"""
