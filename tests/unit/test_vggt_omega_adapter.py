"""VGGT-Omega pose scaling and mapping depth back to the calibrated grid."""

import numpy as np
import pytest

from percepta.backends.vggt_omega_adapter import _baseline_scale, _crop_and_resize, _restore


def test_scale_uses_camera_centres_from_world_to_camera_predictions():
    calibrated = np.repeat(np.eye(4)[None], 3, axis=0)
    calibrated[:, :3, 3] = [[2, -1, 0], [1, -1, 0], [2, 2, 2]]
    arbitrary_rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    predicted_centres = (calibrated[:, :3, 3] @ arbitrary_rotation.T) / 2.5 + [5, 1, 3]
    rotations = np.stack([np.eye(3), arbitrary_rotation, arbitrary_rotation.T])
    extrinsics = np.concatenate((rotations, -(rotations @ predicted_centres[..., None])), axis=-1)
    scale, residual = _baseline_scale(extrinsics, calibrated)
    assert scale == pytest.approx(2.5)
    assert residual == pytest.approx(0)


@pytest.mark.parametrize("centres, error", [
    ([[0, 0, 0], [0, 0, 0], [1, 1, 0]], "distinct"),
    ([[0, 0, 0], [1, 0, 0], [1, 10, 0]], "inconsistent"),
])
def test_unreliable_pose_fit_rejects_metric_geometry(centres, error):
    calibrated = np.repeat(np.eye(4)[None], 3, axis=0)
    calibrated[:, :3, 3] = [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    extrinsics = calibrated[:, :3].copy()
    extrinsics[:, :3, 3] = -np.asarray(centres)
    with pytest.raises(ValueError, match=error):
        _baseline_scale(extrinsics, calibrated)


def test_adapted_depth_preserves_crop_offsets_and_original_pixel_centres():
    crop, processed = _crop_and_resize((2, 7))
    assert (crop, processed) == ((1, 0, 5, 2), (256, 512))
    low_res = np.repeat([[[2, 3]]], 3, axis=0)
    expected = np.repeat([[[0, 2, 2, 3, 3, 0, 0]]], 2, axis=1)
    restored = _restore(low_res, (2, 7), crop)
    np.testing.assert_array_equal(restored, np.repeat(expected, 3, axis=0))
    assert restored.dtype == np.float32
