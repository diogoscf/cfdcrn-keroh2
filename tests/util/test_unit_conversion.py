import pytest

from CFDCRN_KeroH2.util.unit_conversion import c_to_k, k_to_c, kg_to_N


@pytest.mark.parametrize(
    ("kg", "expected"), [(-1, -9.80665), (0.0000000001, 9.80665e-10), (1, 9.80665), (100, 980.665), (1000, 9806.65)]
)
def test_kg_to_N(kg, expected):
    assert kg_to_N(kg) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("c", "expected"), [(-273.15, 0), (0, 273.15), (0.0000000001, 273.1500000001), (100, 373.15), (1000, 1273.15)]
)
def test_c_to_k(c, expected):
    assert c_to_k(c) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("k", "expected"), [(0, -273.15), (273.15, 0), (273.1500000001, 0.0000000001), (373.15, 100), (1273.15, 1000)]
)
def test_k_to_c(k, expected):
    assert k_to_c(k) == pytest.approx(expected)
