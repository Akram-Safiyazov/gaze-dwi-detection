"""Region geometry, on the definitions actually shipped.

The membership test is the hinge of the whole fixation-based half of the
catalog: if a fixation is filed under the wrong region, every allocation,
glance and transition feature inherits the error while still looking plausible.
So the geometry is checked against the real definition files rather than a
fixture.
"""

from __future__ import annotations

import numpy as np
import pytest

from gaze_dwi import aoi


@pytest.mark.parametrize("eye", ["L", "R"])
def test_each_region_recovers_its_own_centre(eye: str) -> None:
    """A region's own centre must come back labelled as that region."""
    aoi.check_centres(aoi.load_aois(eye), name=eye)


def test_both_definition_files_are_consistent() -> None:
    aoi.check_both_eyes()


@pytest.mark.parametrize("eye", ["L", "R"])
def test_every_named_region_is_present(eye: str) -> None:
    names = {region.name for region in aoi.load_aois(eye)}
    assert names == set(aoi.NAMED_AOIS)


def test_points_outside_every_ellipse_are_labelled_other() -> None:
    regions = aoi.load_aois("L")
    far_away = np.array([10.0, -10.0])
    labels = aoi.assign_aoi(far_away, far_away, regions)
    assert list(labels) == [aoi.OTHER, aoi.OTHER]


def test_rotation_is_applied() -> None:
    """A point outside a rotated ellipse must not be counted as inside it.

    Ignoring the rotation would test against an axis-aligned ellipse, which
    covers different ground; this pins the rotation down with a point that the
    two versions disagree about.
    """
    tilted = aoi.AOI(id=0, name="tilted", cx=0.0, cy=0.0, a=1.0, b=0.2,
                     angle_deg=90.0)
    # Rotated a quarter turn, the long axis runs vertically.
    assert aoi.ellipse_mask(np.array([0.0]), np.array([0.9]), tilted)[0]
    assert not aoi.ellipse_mask(np.array([0.9]), np.array([0.0]), tilted)[0]


def test_buffer_widens_the_region() -> None:
    tight = aoi.AOI(id=0, name="r", cx=0.0, cy=0.0, a=1.0, b=1.0, angle_deg=0.0)
    padded = aoi.AOI(id=0, name="r", cx=0.0, cy=0.0, a=1.0, b=1.0, angle_deg=0.0,
                     buffer=0.5)
    just_outside = np.array([1.2])
    zero = np.array([0.0])
    assert not aoi.ellipse_mask(just_outside, zero, tight)[0]
    assert aoi.ellipse_mask(just_outside, zero, padded)[0]
