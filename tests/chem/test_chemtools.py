import random
import string

import pytest

from CFDCRN_KeroH2.chem import chemtools, composition

# these tests assume gas object is Dagaut/Luche mechanism (DEFAULT_GAS in chemtools)
KERO, AIR = composition.dagaut, composition.air


@pytest.mark.parametrize(
    ("fuel", "expected"),
    [
        ("H2", 119.96),
        ("CH4", 50.01),
        (composition.dagaut, 44.12),
        ({"CH4": 0.11163408826623845, "H2": 0.8883659117337617}, 84.985),  # CH4: 0.5, H2: 0.5 by mass
        ("N2", 0.0),
    ],
)
def test_LHV(fuel, expected):
    assert chemtools.LHV(fuel) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(
    ("X", "expected_Y"),
    [
        ({"H2": 1.0}, {"H2": 1.0}),
        ({"CH4": 1.0}, {"CH4": 1.0}),
        ({"CH4": 0.11163408826623845, "H2": 0.8883659117337617}, {"CH4": 0.5, "H2": 0.5}),
        ({"O2": 0.5, "N2": 0.5}, {"O2": 0.5331934, "N2": 0.4668066}),
    ],
)
def test_Y_from_X(X, expected_Y):
    assert chemtools.Y_from_X(X) == pytest.approx(expected_Y)


@pytest.mark.parametrize(
    ("Y", "expected_X"),
    [
        ({"H2": 1.0}, {"H2": 1.0}),
        ({"CH4": 1.0}, {"CH4": 1.0}),
        ({"CH4": 0.5, "H2": 0.5}, {"CH4": 0.11163408826623845, "H2": 0.8883659117337617}),
        ({"O2": 0.5331934, "N2": 0.4668066}, {"O2": 0.5, "N2": 0.5}),
    ],
)
def test_X_from_Y(Y, expected_X):
    assert chemtools.X_from_Y(Y) == pytest.approx(expected_X)


@pytest.mark.parametrize(
    ("HPS", "PW", "expected_H2", "expected_kero"),
    [
        (1.0, 10e3, 83.36e-6, 0),
        (0.0, 10e3, 0, 226.64e-6),
        (0.6, 10e3, 50.01e-6, 90.66e-6),
        (1.0, 119.96e6, 1.0, 0),
        (0.0, 44.12e6, 0, 1.0),
        (0, 0, 0, 0),
    ],
)
def test_mfuel_from_HPS_PW(HPS, PW, expected_H2, expected_kero):
    assert chemtools.mfuel_from_HPS_PW(HPS, PW) == pytest.approx((expected_H2, expected_kero), rel=1e-4)


@pytest.mark.parametrize(
    ("HPS", "PW", "expected_H2"),
    [
        (1.0, 10e3, 83.36e-6),
        (1.0, 119.96e6, 1.0),
    ],
)
def test_mfuel_from_HPS_PW_nokero(HPS, PW, expected_H2):
    assert chemtools.mfuel_from_HPS_PW(HPS, PW, kero=None) == pytest.approx((expected_H2, 0.0), rel=1e-4)


def test_mfuel_from_HPS_PW_errors():
    # impossible HPS
    with pytest.raises(ValueError, match="HPS must be between 0 and 1"):
        chemtools.mfuel_from_HPS_PW(-0.1, 10e3)
    with pytest.raises(ValueError, match="HPS must be between 0 and 1"):
        chemtools.mfuel_from_HPS_PW(1.1, 10e3)

    # nonsensical PW
    with pytest.raises(ValueError, match="Power \\(W\\) must be greater than 0"):
        chemtools.mfuel_from_HPS_PW(0.5, -0.1)

    # Non-one HPS but kero=None
    with pytest.raises(ValueError, match="kero must be provided if HPS is not 1"):
        chemtools.mfuel_from_HPS_PW(0.5, 10e3, kero=None)
    assert chemtools.mfuel_from_HPS_PW(0.5, 10e3, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("m_H2", "m_kero", "expected_PW"),
    [
        (1.0, 0, 119.96e6),
        (0, 1.0, 44.12e6),
        (1.0, 1.0, 44.12e6 + 119.96e6),
        (83.36e-6, 0, 10e3),
        (50.01e-6, 90.66e-6, 10e3),
        (0, 0, 0),
    ],
)
def test_PW_from_mfuel(m_H2, m_kero, expected_PW):
    assert chemtools.PW_from_mfuel(m_H2, m_kero) == pytest.approx(expected_PW, rel=1e-4)


@pytest.mark.parametrize(
    ("m_H2", "expected_PW"),
    [
        (1.0, 119.96e6),
        (83.36e-6, 10e3),
        (0, 0),
    ],
)
def test_PW_from_mfuel_nokero(m_H2, expected_PW):
    assert chemtools.PW_from_mfuel(m_H2, 0.0, kero=None) == pytest.approx(expected_PW, rel=1e-4)


def test_PW_from_mfuel_error():
    with pytest.raises(ValueError, match="kero must be provided if mdot_kero is not 0"):
        chemtools.PW_from_mfuel(1.0, 1.0, kero=None)
    assert chemtools.PW_from_mfuel(1.0, 1.0, kero=None, error_no_kero=False) is None


KERO_Y = chemtools.Y_from_X(KERO)  # test above already!


@pytest.mark.parametrize(
    ("HPS", "expected_Y"),
    [
        (1.0, {"H2": 1.0} | dict.fromkeys(KERO_Y, 0)),
        (0.0, {"H2": 0.0} | KERO_Y),
        (0.731107, {"H2": 0.5} | {k: 0.5 * v for k, v in KERO_Y.items()}),
        (0.5, {"H2": 0.268893} | {k: 0.731107 * v for k, v in KERO_Y.items()}),
        (0.6, {"H2": 0.355539} | {k: 0.644461 * v for k, v in KERO_Y.items()}),
    ],
)
def test_fuel_Y_from_HPS(HPS, expected_Y):
    Y_H2, Y_kero, fuel_Y = chemtools.fuel_Y_from_HPS(HPS)

    assert Y_H2 + Y_kero == pytest.approx(1.0)
    assert fuel_Y["H2"] == Y_H2
    assert sum(v for k, v in fuel_Y.items() if k != "H2") == pytest.approx(Y_kero)
    assert sum(fuel_Y.values()) == pytest.approx(1.0)

    assert fuel_Y == pytest.approx(expected_Y, rel=1e-4)


def test_fuel_Y_from_HPS_nokero():
    assert chemtools.fuel_Y_from_HPS(1.0, kero=None) == (1.0, 0.0, {"H2": 1.0})

    with pytest.raises(ValueError, match="HPS given as 0\\.5 \\(not 1\\) but no kerosene composition given"):
        chemtools.fuel_Y_from_HPS(0.5, kero=None)
    assert chemtools.fuel_Y_from_HPS(0.5, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("YH2", "expected_HPS"),
    [
        (1.0, 1.0),
        (0.0, 0.0),
        (0.268893, 0.5),
        (0.5, 0.731107),
        (0.355539, 0.6),
    ],
)
def test_HPS_from_YH2(YH2, expected_HPS):
    assert chemtools.HPS_from_YH2(YH2) == pytest.approx(expected_HPS, rel=1e-4)


def test_HPS_from_YH2_nokero():
    assert chemtools.HPS_from_YH2(1.0, kero=None) == pytest.approx(1.0)


def test_HPS_from_YH2_PW_errors():
    # nonsensical HPS
    with pytest.raises(ValueError, match="Hydrogen mass fraction must be between 0 and 1"):
        chemtools.HPS_from_YH2(-0.1)
    with pytest.raises(ValueError, match="Hydrogen mass fraction must be between 0 and 1"):
        chemtools.HPS_from_YH2(1.1)

    # non-one HPS with kero=None
    with pytest.raises(ValueError, match="kero must be provided if Y_H2 is not 1"):
        chemtools.HPS_from_YH2(0.5, kero=None)
    assert chemtools.HPS_from_YH2(0.5, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("m_H2", "m_kero", "expected_HPS"),
    [
        (1.0, 0, 1.0),
        (0, 1.0, 0.0),
        (1.0, 2.71895, 0.5),
        (1.0, 1.0, 0.731107),
        (50.01, 90.66, 0.6),
    ],
)
def test_HPS_from_mfuel(m_H2, m_kero, expected_HPS):
    assert chemtools.HPS_from_mfuel(m_H2, m_kero) == pytest.approx(expected_HPS, rel=1e-4)


@pytest.mark.parametrize(
    ("HPS", "expected_X"),
    [
        (1.0, {"H2": 1.0} | dict.fromkeys(KERO, 0)),
        (0.0, {"H2": 0.0} | KERO),
        (0.731107, {"H2": 0.9854573} | {k: 0.0145427106 * v for k, v in KERO.items()}),
        (0.1, {"H2": 0.7355419} | {k: 0.26445813 * v for k, v in KERO.items()}),
    ],
)
def test_fuel_X_from_HPS(HPS, expected_X):
    assert chemtools.fuel_X_from_HPS(HPS) == pytest.approx(expected_X, rel=5e-3)


def test_fuel_X_from_HPS_nokero():
    assert chemtools.fuel_X_from_HPS(1.0, kero=None) == {"H2": 1.0}

    with pytest.raises(ValueError, match="HPS given as 0\\.8 \\(not 1\\) but no kerosene composition given"):
        chemtools.fuel_X_from_HPS(0.8, kero=None)
    assert chemtools.fuel_X_from_HPS(0.8, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("HPS", "mdot_fuel", "mdot_air", "expected_phi"),
    [
        (1.0, 0.0, 1.0, 0.0),
        (1.0, 83.5e-6, 6.68e-3, 0.425918),
        (0.0, 232e-6, 6.68e-3, 0.513108),
        (0.6, 93e-6 + 50.1e-6, 6.68e-3, 0.463484),
        (1.0, 0.0293484, 1.0, 1.0),
    ],
)
def test_phi_from_HPS_mdot(HPS, mdot_fuel, mdot_air, expected_phi):
    assert chemtools.phi_from_HPS_mdot(HPS, mdot_fuel, mdot_air) == pytest.approx(expected_phi, rel=1e-4)


def test_phi_from_HPS_mdot_nokero():
    with pytest.raises(ValueError, match="HPS given as 0\\.3 \\(not 1\\) but no kerosene composition given"):
        chemtools.phi_from_HPS_mdot(0.3, 1.0, 1.0, kero=None)
    assert chemtools.phi_from_HPS_mdot(0.3, 1.0, 1.0, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("HPS", "PW", "mdot_air", "expected_phi"),
    [
        (1.0, 0.0, 1.0, 0.0),
        (1.0, 10e3, 6.68e-3, 0.425192),
        (0.0, 10e3, 6.68e-3, 0.501259),
        (0.6, 10e3, 6.68e-3, 0.455619),
        (1.0, 3520633, 1.0, 1.0),
    ],
)
def test_phi_from_HPS_PW_mair(HPS, PW, mdot_air, expected_phi):
    assert chemtools.phi_from_HPS_PW_mair(HPS, PW, mdot_air) == pytest.approx(expected_phi, rel=1e-4)


def test_phi_from_HPS_PW_mair_nokero():
    with pytest.raises(ValueError, match="kero must be provided if HPS is not 1"):
        chemtools.phi_from_HPS_PW_mair(0.4, 1e3, 1.0, kero=None)
    assert chemtools.phi_from_HPS_PW_mair(0.4, 1e3, 1.0, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("phi", "HPS", "expected_X"),
    [
        (1.0, 1.0, {"H2": 0.295775} | {k: v * (1 - 0.295775) for k, v in composition.air.items()}),
        (1.0, 0.0, {k: v * 0.01403274 for k, v in KERO.items()} | {k: v * (1 - 0.01403274) for k, v in AIR.items()}),
        (
            0.467,
            0.6,
            {"H2": 0.0986964}
            | {k: v * 0.00262859 for k, v in KERO.items()}
            | {k: v * 0.898675 for k, v in AIR.items()},
        ),
    ],
)
def test_X_from_phi_HPS(phi, HPS, expected_X):
    assert chemtools.X_from_phi_HPS(phi, HPS) == pytest.approx(expected_X, rel=1e-4)


def test_X_from_phi_HPS_nokero_error():
    with pytest.raises(ValueError, match="HPS given as 0\\.65 \\(not 1\\) but no kerosene composition given"):
        chemtools.X_from_phi_HPS(0.5, 0.65, kero=None)
    assert chemtools.X_from_phi_HPS(0.5, 0.65, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("phi", "HPS", "PW", "expected_mair", "expected_mH2", "expected_mkero"),
    [
        (0.430, 1.0, 10e3, 6.605e-3, 83.36e-6, 0.0),
        (0.522, 0.0, 10e3, 6.41458e-3, 0.0, 226.64e-6),
        (0.467, 0.6, 10e3, 6.5172e-3, 50.01e-6, 90.66e-6),
        (1.0, 1.0, 3520633, 1.0, 0.02934726, 0.0),
        (0.5, 0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    ],
)
def test_mdot_from_phi_HPS_PW(phi, HPS, PW, expected_mair, expected_mH2, expected_mkero):
    mair, mH2, mkero = chemtools.mdot_from_phi_HPS_PW(phi, HPS, PW)
    assert (mair, mH2, mkero) == pytest.approx((expected_mair, expected_mH2, expected_mkero), rel=1e-4)


def test_mdot_from_phi_HPS_PW_nokero_error():
    with pytest.raises(ValueError, match="kero must be provided if HPS is not 1"):
        chemtools.mdot_from_phi_HPS_PW(0.5, 0.5, 10e3, kero=None)
    assert chemtools.mdot_from_phi_HPS_PW(0.5, 0.5, 10e3, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("phi", "mdot_kero", "mdot_H2", "expected_mair"),
    [
        (0.430, 0.0, 83.36e-6, 6.605e-3),
        (0.522, 226.64e-6, 0.0, 6.41458e-3),
        (0.467, 90.66e-6, 50.01e-6, 6.5172e-3),
        (1.0, 0.0, 0.02934726, 1.0),
        (48.847, 1.0, 1.0, 1.0),
    ],
)
def test_mair_from_phi_mfuel(phi, mdot_kero, mdot_H2, expected_mair):
    assert chemtools.mair_from_phi_mfuel(phi, mdot_kero, mdot_H2) == pytest.approx(expected_mair, rel=1e-4)


@pytest.mark.parametrize(
    ("phi", "mdot_H2", "expected_mair"),
    [
        (0.430, 83.36e-6, 6.605e-3),
        (1.0, 0.02934726, 1.0),
    ],
)
def test_mair_from_phi_mfuel_nokero(phi, mdot_H2, expected_mair):
    assert chemtools.mair_from_phi_mfuel(phi, 0.0, mdot_H2, kero=None) == pytest.approx(expected_mair, rel=1e-4)


def test_mair_from_phi_mfuel_error():
    with pytest.raises(ValueError, match="kero must be provided if mdot_kero is not 0\\.0"):
        chemtools.mair_from_phi_mfuel(1.0, 1.0, 1.0, kero=None)
    assert chemtools.mair_from_phi_mfuel(1.0, 1.0, 1.0, kero=None, error_no_kero=False) is None


@pytest.mark.parametrize(
    ("X_tot", "AAI", "expected_X_premix"),
    [
        ({"H2": 0.1, "O2": 0.4, "N2": 0.5}, 0, {"H2": 0.1, "O2": 0.4, "N2": 0.5}),
        ({"H2": 0.01, "O2": 0.04, "N2": 0.05, "NC10H22": 0.9}, 0, {"H2": 0.1, "O2": 0.4, "N2": 0.5}),
        ({"H2": 0.01, "O2": 0.04, "N2": 0.05, "NC10H22": 0.9}, 1, {"H2": 1.0, "O2": 0.0, "N2": 0.0}),
        ({"H2": 0.1, "O2": 0.4, "N2": 0.5}, 0.5, {"H2": 0.1 / 0.55, "O2": 0.2 / 0.55, "N2": 0.25 / 0.55}),
        ({"H2": 0.05, "O2": 0.2, "N2": 0.25, "CH4": 0.5}, 0.5, {"H2": 0.1 / 0.55, "O2": 0.2 / 0.55, "N2": 0.25 / 0.55}),
    ],
)
def test_X_premix_from_totX(X_tot, AAI, expected_X_premix):
    assert chemtools.X_premix_from_totX(X_tot, AAI) == pytest.approx(expected_X_premix)


@pytest.mark.parametrize(
    ("phi", "HPS", "AAI", "expected_X_premix"),
    [
        (1.0, 1.0, 1.0, {"H2": 1.0, "O2": 0.0, "N2": 0.0}),
        (1.0, 1.0, 0.0, {"H2": 0.295775} | {k: v * (1 - 0.295775) for k, v in AIR.items()}),
        (
            1.0,
            1.0,
            0.5,
            {"H2": 0.295775 / (0.5 * 1.295775)} | {k: v * (1 - 0.295775) / 1.295775 for k, v in AIR.items()},
        ),
        (
            1.0,
            1.0,
            0.2,
            {"H2": 0.295775 / (0.2 * 0.295775 + 0.8)}
            | {k: v * (1 - 0.295775) * 0.8 / (0.2 * 0.295775 + 0.8) for k, v in AIR.items()},
        ),
        (1.0, 0.0, 0.0, {"H2": 0.0} | AIR),
        (
            0.467,
            0.6,
            0.0,
            {"H2": 0.0989565171} | {k: v * 0.9010434829 for k, v in AIR.items()},
        ),
    ],
)
def test_X_premix_from_phi_HPS(phi, HPS, AAI, expected_X_premix):
    assert chemtools.X_premix_from_phi_HPS(phi, HPS, AAI) == pytest.approx(expected_X_premix, rel=1e-4)


def test_X_premix_from_phi_HPS_nokero_error():
    with pytest.raises(ValueError, match="HPS given as 0\\.1 \\(not 1\\) but no kerosene composition given"):
        chemtools.X_premix_from_phi_HPS(0.5, 0.1, 0.5, kero=None)
    assert chemtools.X_premix_from_phi_HPS(0.5, 0.1, 0.5, kero=None, error_no_kero=False) is None


units_and_ratios = [  # unit_in, unit_out, expected_ratio, ratio_in_fraction
    ("fraction", "fraction", 1, 1),
    ("fraction", "ppm", 1e6, 1),
    ("fraction", "ppb", 1e9, 1),
    ("ppm", "fraction", 1e-6, 1e6),
    ("ppm", "ppm", 1, 1e6),
    ("ppm", "ppb", 1e3, 1e6),
    ("ppb", "fraction", 1e-9, 1e9),
    ("ppb", "ppm", 1e-3, 1e9),
    ("ppb", "ppb", 1, 1e9),
]


def check_all_units(X_in, X_out_expected, *, rel_tol=1e-7, adj_frac_in=False, **kwargs):
    for unit_in, unit_out, expected_ratio, ratio_in_fraction in units_and_ratios:
        curr_X_in, curr_X_expected = X_in.copy(), X_out_expected.copy()
        if adj_frac_in:
            curr_X_in = {k: v * ratio_in_fraction for k, v in curr_X_in.items()}
            curr_X_expected = {k: v * ratio_in_fraction for k, v in curr_X_expected.items()}

        X_out = chemtools.concentration_units(curr_X_in, unit_in=unit_in, unit_out=unit_out, **kwargs)
        assert all(
            res / exp == pytest.approx(expected_ratio, rel=rel_tol)
            for exp, res in zip(curr_X_expected.values(), X_out.values(), strict=True)
        )


def random_key():
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=random.randint(1, 5)))


def test_concentration_units_basic():
    X_in = {random_key(): random.random() for _ in range(20)}
    check_all_units(X_in, X_in)


@pytest.mark.parametrize(
    ("X_in", "expected_X_out"),
    [
        ({"H2": 1.0}, {"H2": 1.0}),
        ({"H2": 0.8, "H2O": 0.2}, {"H2": 1.0}),
        ({"CH4": 0.1, "O2": 0.4, "H2O": 0.5}, {"CH4": 0.2, "O2": 0.8}),
        ({"N2": 0.04, "NO": 0.66, "H2O": 0.3}, {"N2": 0.05714285714, "NO": 0.94285714}),
    ],
)
def test_concentration_units_dry(X_in, expected_X_out):
    check_all_units(X_in, expected_X_out, adj_frac_in=True, dry=True)


@pytest.mark.parametrize(
    ("X_in", "expected_X_out", "kwargs"),
    [
        ({"H2": 0.5}, {"H2": 0.142857}, {}),
        ({"H2": 0.5, "O2": 0.15}, {"H2": 0.5, "O2": 0.15}, {}),
        ({"H2": 0.5, "O2": 0.12}, {"H2": 0.333333, "O2": 0.08}, {}),  # Adjustment is not really correct for O2 but alas
        ({"H2": 0.5, "O2": 0.12}, {"H2": 0.5, "O2": 0.12}, {"O2_ref": 0.12}),
        ({"CH4": 0.8, "H2O": 0.2}, {"CH4": 0.2285714, "H2O": 0.05714286}, {}),
        ({"CH4": 0.8, "H2O": 0.2}, {"CH4": 0.2857143}, {"dry": True}),
        ({"CH4": 0.65, "H2O": 0.2, "O2": 0.15}, {"CH4": 0.65, "H2O": 0.2, "O2": 0.15}, {}),
        ({"CH4": 0.65, "H2O": 0.2, "O2": 0.15}, {"CH4": 0.8125, "O2": 0.1875}, {"dry": True}),
    ],
)
def test_concentration_units_O2adj(X_in, expected_X_out, kwargs):
    check_all_units(X_in, expected_X_out, O2_adj=True, rel_tol=1e-4, adj_frac_in=True, **kwargs)


def test_concentration_units_errors():
    with pytest.raises(ValueError, match="Unknown unit_in: asdsad"):
        chemtools.concentration_units({"H2": 0.5}, unit_in="asdsad", unit_out="fraction")

    with pytest.raises(ValueError, match="Unknown unit_out: asdsad"):
        chemtools.concentration_units({"H2": 0.5}, unit_in="ppm", unit_out="asdsad")
