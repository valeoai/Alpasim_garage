import math

import numpy as np
import pytest

from alpasim_garage import ftheta

# A camera looking forward along the rig's x axis: camera z (forward) = rig x, camera x (right) = rig -y,
# camera y (down) = rig -z. Quaternion of that rotation (w, x, y, z).
FORWARD_QUAT = (0.5, -0.5, 0.5, -0.5)


def camera(poly=(0.0, 800.0, 0.0, -30.0), backward=None, w=3848, h=2168, max_angle=1.2, quat=FORWARD_QUAT):
    from alpasim_grpc.v0.common_pb2 import Pose, Quat, Vec3
    from alpasim_grpc.v0.sensorsim_pb2 import AvailableCamerasReturn, CameraSpec, FthetaCameraParam

    param = FthetaCameraParam(principal_point_x=w / 2 + 3.0, principal_point_y=h / 2 - 2.0, max_angle=max_angle)
    if backward is None:
        param.angle_to_pixeldist_poly.extend(poly)
    else:
        param.pixeldist_to_angle_poly.extend(backward)
    spec = CameraSpec(ftheta_param=param, logical_id="camera_front_wide_120fov", resolution_h=h, resolution_w=w)
    q = Quat(w=quat[0], x=quat[1], y=quat[2], z=quat[3])
    return AvailableCamerasReturn.AvailableCamera(
        intrinsics=spec, rig_to_camera=Pose(vec=Vec3(x=1.5, y=0.0, z=1.4), quat=q), logical_id=spec.logical_id
    )


def test_it_is_the_drivers_own_class():
    assert ftheta._FthetaSource is ftheta.FthetaCamera
    assert ftheta.FthetaCamera.__module__ == "alpasim_garage._pai_views"
    assert ftheta.PAI_SOURCE_IDS == (
        "camera_front_wide_120fov", "camera_cross_left_120fov", "camera_cross_right_120fov",
        "camera_rear_left_70fov", "camera_rear_right_70fov",
    )
    assert set(ftheta.PAI_SOURCE_IDS) < set(ftheta.PAI_CAMERA_IDS) and len(ftheta.PAI_CAMERA_IDS) == 6


def test_the_optical_axis_lands_on_the_principal_point_scaled_to_the_delivered_image():
    cam = ftheta.FthetaCamera(camera())
    px, theta, ok = cam.project(np.array([[1.0, 0.0, 0.0]]), (1080, 1920))
    assert ok[0] and theta[0] == pytest.approx(0.0)
    assert px[0, 0] == pytest.approx((3848 / 2 + 3.0) * 1920 / 3848)
    assert px[0, 1] == pytest.approx((2168 / 2 - 2.0) * 1080 / 2168)


def test_left_is_left_up_is_up_and_behind_is_invalid():
    cam = ftheta.FthetaCamera(camera())
    a = math.radians(20)
    rays = np.array([[math.cos(a), math.sin(a), 0.0], [math.cos(a), 0.0, math.sin(a)], [-1.0, 0.0, 0.0]])
    px, theta, ok = cam.project(rays, (2168, 3848))
    centre = np.array([3848 / 2 + 3.0, 2168 / 2 - 2.0])
    assert px[0, 0] < centre[0] and px[0, 1] == pytest.approx(centre[1])  # a ray to the left: left of centre
    assert px[1, 1] < centre[1] and px[1, 0] == pytest.approx(centre[0])  # a ray up: above
    r = 800.0 * a - 30.0 * a**3
    assert np.linalg.norm(px[0] - centre) == pytest.approx(r)  # the forward polynomial
    assert theta[0] == pytest.approx(a) and ok[:2].all() and not ok[2]


def test_beyond_the_max_angle_is_invalid():
    cam = ftheta.FthetaCamera(camera(max_angle=0.3))
    a = 0.35
    _, _, ok = cam.project(np.array([[math.cos(a), math.sin(a), 0.0]]), (2168, 3848))
    assert not ok[0]


def test_a_backward_polynomial_is_inverted():
    k = 1 / 800.0
    fwd = ftheta.FthetaCamera(camera(poly=(0.0, 800.0)))
    bwd = ftheta.FthetaCamera(camera(backward=(0.0, k), max_angle=1.2))
    rays = np.array([[math.cos(a), math.sin(a), 0.0] for a in (0.05, 0.3, 0.7)])
    pf, _, _ = fwd.project(rays, (1080, 1920))
    pb, _, _ = bwd.project(rays, (1080, 1920))
    np.testing.assert_allclose(pb, pf, atol=0.2)
