import numpy as np
import pytest

from CFDCRN_KeroH2.util.vectors import angle_between, angle_between_deg, angle_between_signed, unit_vector


@pytest.mark.parametrize(
    ("v", "expected"),
    [
        (np.array([15, 0, 0]), np.array([1, 0, 0])),
        (np.array([0, -20, 0]), np.array([0, -1, 0])),
        (np.array([10, 20, 20]), np.array([1 / 3, 2 / 3, 2 / 3])),
    ],
)
def test_unit_vector(v, expected):
    assert unit_vector(v) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("v1", "v2", "expected"),
    [
        (np.array([1, 0, 0]), np.array([1, 0, 0]), 0),
        (np.array([0, 0, 1]), np.array([0, 1, 0]), np.pi / 2),
        (np.array([0, 1, 0]), np.array([0, 1, 1]), np.pi / 4),
    ],
)
def test_angle_between(v1, v2, expected):
    assert angle_between(v1, v2) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("v1", "v2", "expected"),
    [
        (np.array([1, 0, 0]), np.array([1, 0, 0]), 0),
        (np.array([0, 0, 1]), np.array([0, 1, 0]), 90),
        (np.array([0, 1, 0]), np.array([0, 1, 1]), 45),
    ],
)
def test_angle_between_deg(v1, v2, expected):
    assert angle_between_deg(v1, v2) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("v1", "v2", "expected"),
    [
        (np.array([1, 0]), np.array([1, 0]), 0),
        (np.array([1, 0]), np.array([0, 1]), np.pi / 2),
        (np.array([0, 1]), np.array([1, 1]), -np.pi / 4),
        (np.array([1, 1]), np.array([0, 1]), np.pi / 4),
        (np.array([1, 0]), np.array([-1, 0]), np.pi),
        (np.array([-1, 1]), np.array([1, 0]), -3 * np.pi / 4),
    ],
)
def test_angle_between_signed(v1, v2, expected):
    assert angle_between_signed(v1, v2) == pytest.approx(expected)


def test_angle_between_signed_error():
    with pytest.raises(ValueError, match="v1 and v2 must be 2D vectors"):
        angle_between_signed(np.array([1, 0, 0]), np.array([1, 0, 0]))
