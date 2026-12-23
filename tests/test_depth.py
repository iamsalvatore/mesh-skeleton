"""The depth of thin shapes is searched, that of bulky ones transformed; both must agree."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter

from mesh_skeleton.core import depth


def _random_solid(threshold: float) -> np.ndarray:
    noise = gaussian_filter(np.random.default_rng(0).normal(size=(30, 41, 36)), 2)
    return np.pad(noise > threshold * noise.std(), 1)


@pytest.mark.parametrize("threshold", [-3, -1, 0, 1, 2, 9])
@pytest.mark.parametrize("max_steps", [0, np.inf], ids=["transform", "search"])
def test_depth_is_exact(monkeypatch, threshold, max_steps):
    monkeypatch.setattr(depth, "_MAX_STEPS_PER_VOXEL", max_steps)
    solid = _random_solid(threshold)
    expected = distance_transform_edt(solid).astype(np.float32)
    np.testing.assert_array_equal(depth.depth_of(solid), expected)
