"""The PAI cameras' f-theta model: rig-frame rays -> pixels of the delivered JPEG.

The code is the one the learned drivers of this repository already use on the PAI track
(``drivers/drivor/drivor_alpasim/pai_views.py``), loaded from that file rather than copied, so the drivers and a
harness project rays the same way. That module needs only numpy (OpenCV is optional there).

    from alpasim_garage.ftheta import FthetaCamera, PAI_SOURCE_IDS

    cam = FthetaCamera(available_camera)          # an AvailableCamera of start_session's rollout_spec.vehicle
    pixels, theta, ok = cam.project(rays, (h, w)) # rays: (N, 3) unit vectors in the rig frame (x fwd, y left, z up)

``pixels`` are (u, v) in an image of the delivered size ``(h, w)`` (the calibration is for the native resolution and
is scaled), ``theta`` the angle to the optical axis, ``ok`` whether the ray lands in the image within the lens's
maximum angle. ``_FthetaSource`` is the same class under the name Drive_gym's ``pai_views`` gave it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PAI_VIEWS_FILE = Path(__file__).resolve().parent.parent / "drivers" / "drivor" / "drivor_alpasim" / "pai_views.py"


def _load():
    name = "alpasim_garage._pai_views"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PAI_VIEWS_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


_pai_views = _load()

FthetaCamera = _pai_views._FthetaSource
_FthetaSource = FthetaCamera
#: The five PAI cameras the nuPlan-like views are made from (front wide, cross left / right, rear left / right).
PAI_SOURCE_IDS: tuple[str, ...] = tuple(_pai_views.PAI_SOURCE_IDS)
#: All six cameras of the PAI rig: the five above and the front telephoto.
PAI_CAMERA_IDS: tuple[str, ...] = (
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
)
#: nuPlan's pinhole views (CAM_F0, CAM_B0, CAM_L0, CAM_R0) synthesized from the PAI cameras, as the drivers see them.
NuplanViews = _pai_views.NuplanViews
quat_to_matrix = _pai_views._quat_to_matrix

__all__ = ["FthetaCamera", "_FthetaSource", "PAI_SOURCE_IDS", "PAI_CAMERA_IDS", "NuplanViews", "quat_to_matrix"]
