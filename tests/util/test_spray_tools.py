import math

import numpy as np
import pytest

from CFDCRN_KeroH2.util import spray_tools


@pytest.mark.parametrize(
    ("D", "X", "q", "expected_Q"),
    [
        # if X = D, then Q = 1-e^-1
        (1, 1, 3, 1 - math.exp(-1)),
        (40, 40, 2, 1 - math.exp(-1)),
        (1e-6, 1e-6, 8, 1 - math.exp(-1)),
        # other values
        (5, 10, 3, 1 - math.exp(-1 / 8)),
        (1, 10, 2, 1 - math.exp(-1 / 100)),
        (25, 1, 1.5, 1 - math.exp(-125)),
    ],
)
def test_Q_RR_unmod_float(D, X, q, expected_Q):
    assert spray_tools.Q_RR(D, X, q, modified=False) == pytest.approx(expected_Q)


@pytest.mark.parametrize(
    ("D", "X", "q", "expected_Q"),
    [
        # if X = D, then Q = 1-e^-1
        (2, 2, 3, 1 - math.exp(-1)),
        (40, 40, 2, 1 - math.exp(-1)),
        (1e-6, 1e-6, 8, 1 - math.exp(-1)),
        # other values
        (5, 10, 3, 1 - math.exp(-((math.log(5) / math.log(10)) ** 3))),
        (1, 10, 2, 0),  # ln(1) = 0, so Q=0 for D=1, regardless of D
        (25, 5, 1.5, 1 - math.exp(-((math.log(25) / math.log(5)) ** 1.5))),
    ],
)
def test_Q_RR_mod_float(D, X, q, expected_Q):
    assert spray_tools.Q_RR(D, X, q, modified=True) == pytest.approx(expected_Q)


# expected ratios from Lefebvre (table 3.4)
@pytest.mark.parametrize(
    ("q", "SMDX_ratio_expected"),
    [
        (1.2, 0.17965),
        (1.4, 0.31755),
        (1.6, 0.42187),
        (1.8, 0.50180),
        (2.0, 0.56418),
        (2.2, 0.61388),
        (2.4, 0.65415),
        (2.6, 0.68732),  # lefebvre has 0.68788 here, but I think that's wrong
        (2.8, 0.71506),
        (3.0, 0.73848),
        (3.2, 0.75857),
        (3.4, 0.77591),
        (3.6, 0.79103),
        (3.8, 0.80430),
        (4.0, 0.81613),
        (math.inf, 1.0),
    ],
)
def test_SMD_to_from_X(q, SMDX_ratio_expected):
    N = 20
    X_vals = np.random.rand(N) * 1e3  # from 0 to 1000
    for X in X_vals:
        assert spray_tools.SMD_RR(X, q) / X == pytest.approx(SMDX_ratio_expected, rel=1e-4)

    SMD_vals = np.random.rand(N) * 1e3  # from 0 to 1000
    for SMD in SMD_vals:
        assert spray_tools.X_from_SMD(SMD, q) / SMD == pytest.approx(1 / SMDX_ratio_expected, rel=1e-4)


def test_SMD_X_reciprocal():
    N = 20
    SMD_vals = np.random.rand(N) * 1e3  # from 0 to 1000
    q_vals = 30 * np.random.rand(N) + 1  # at least 1, up to 30 (most sprays are between 1 and 7)
    for q, SMD in zip(q_vals, SMD_vals, strict=True):
        assert spray_tools.SMD_RR(spray_tools.X_from_SMD(SMD, q), q) == pytest.approx(SMD)


def test_notimplemented_modified():
    with pytest.raises(NotImplementedError):
        spray_tools.X_from_SMD(1, modified=True)

    with pytest.raises(NotImplementedError):
        spray_tools.SMD_RR(1, modified=True)


@pytest.mark.parametrize(
    ("Q", "X", "expected_D"),
    [
        (0.5, 10, 10 * (-math.log(1 - 0.5)) ** (1 / 3)),
        (0.9, 20, 20 * (-math.log(1 - 0.9)) ** (1 / 3)),
        (0.99, 5, 5 * (-math.log(1 - 0.99)) ** (1 / 3)),
        (0.0, 10, 0.0),
        (1.0, 1000, math.inf),
        (1 - math.exp(-1), 10, 10),  # Q = 1-e^-1 => D=X
    ],
)
def test_D_from_Q(Q, X, expected_D):
    assert spray_tools.D_from_Q(Q, X) == pytest.approx(expected_D)


def test_D_from_Q_reciprocal():
    N = 20
    Q_vals = np.random.rand(N)  # from 0 to 1
    X_vals = np.random.rand(N) * 1e3  # from 0 to 1000
    q_vals = 30 * np.random.rand(N) + 1  # at least 1, up to 30 (most sprays are between 1 and 7)
    for q, X, Q in zip(q_vals, X_vals, Q_vals, strict=True):
        assert spray_tools.Q_RR(spray_tools.D_from_Q(Q, X, q=q), X, q=q) == pytest.approx(Q)


def test_D_from_Q_invalid():
    with pytest.raises(ValueError, match="Q must be in the range \\[0, 1\\]"):
        spray_tools.D_from_Q(-0.1, 1)

    with pytest.raises(ValueError, match="Q must be in the range \\[0, 1\\]"):
        spray_tools.D_from_Q(1.1, 1)


@pytest.mark.parametrize(
    ("D1", "D2", "X", "expected_SMD"),
    [
        (0, math.inf, spray_tools.X_from_SMD(10.0), 10.0),
        (0, math.inf, spray_tools.X_from_SMD(0.1), 0.1),
        (0, math.inf, spray_tools.X_from_SMD(54.6853), 54.6853),
        (10, 20, 15, 14.004007687078525),
        (0, 1, 1, 0.6021982367736571),
        (100.0, 105.0, 1, 100.0),  # SMD = D1 if D1,D2 >> X
        (1000.0, math.inf, 1, 1000.0),
    ],
)
def test_SMD_on_interval(D1, D2, X, expected_SMD):
    assert spray_tools.SMD_on_interval(D1, D2, X) == pytest.approx(expected_SMD)


def test_SMD_on_interval_invalid():
    with pytest.raises(ValueError, match="D1 cannot be greater than D2"):
        spray_tools.SMD_on_interval(1, 0, 1)


def test_SprayBin_RosinRammler():
    N = 50
    lu_vals = np.random.rand(N, 2) * 10  # from 0 to 10
    lu_vals.sort()  # ensure D2 > D1
    q_vals = 6 * np.random.rand(N) + 1  # at least 1, up to 7
    X_vals = np.random.rand(N) * 1e3  # from 0 to 1000
    for (D1, D2), q, X in zip(lu_vals, q_vals, X_vals, strict=True):
        sbrr = spray_tools.SprayBin_RosinRammler.init_from_edges(D1, D2, X, q=q)
        assert spray_tools.SMD_on_interval(D1, D2, X, q=q) == pytest.approx(sbrr.SMD)
        assert (
            spray_tools.SprayBin_RosinRammler(SMD=spray_tools.SMD_on_interval(D1, D2, X, q=q), lower=D1, upper=D2, q=q)
            == sbrr
        )
        assert sbrr.lower == D1
        assert sbrr.upper == D2
        assert sbrr.q == q
        assert sbrr.radius_SMD == pytest.approx(sbrr.SMD / 2.0)


def test_split_equal_bins():
    N = 50
    N_bins = np.random.randint(1, 20, size=N)
    SMD_vals = np.random.rand(N) * 1e3  # from 0 to 1000
    q_vals = 6 * np.random.rand(N) + 1  # at least 1, up to 7
    for Nb, SMD, q in zip(N_bins, SMD_vals, q_vals, strict=True):
        single_bin_SMD = next(spray_tools.split_equal_bins(1, SMD, q=q)).SMD
        assert single_bin_SMD == pytest.approx(SMD)  # single bin => same SMD

        X_val = spray_tools.X_from_SMD(SMD, q)
        for i, sbrr in enumerate(spray_tools.split_equal_bins(Nb, SMD, q=q)):
            assert spray_tools.Q_RR(sbrr.lower, X_val, q) == pytest.approx(i / Nb)
            assert spray_tools.Q_RR(sbrr.upper, X_val, q) == pytest.approx((i + 1) / Nb)
            assert sbrr.lower < sbrr.upper
            assert sbrr.q == q
            assert spray_tools.SMD_on_interval(sbrr.lower, sbrr.upper, X_val, q=q) == pytest.approx(sbrr.SMD)


@pytest.mark.parametrize(
    ("mf", "deltaP", "kwargs", "expected_SMD_um"),
    [(2.3e-4, 2.5e6, {}, 12.7062776), (0.0, 1.5e6, {}, 0.0), (1.0e-4, 1e30, {}, 0.0), (1.0, 0.0, {}, 0.0)],
)
def test_lefebvre_simplex_SMD(mf, deltaP, kwargs, expected_SMD_um):
    assert spray_tools.lefebvre_simplex_SMD(mf, deltaP, **kwargs) == pytest.approx(expected_SMD_um * 1e-6)
