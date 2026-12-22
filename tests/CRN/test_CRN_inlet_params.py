import pytest

from CFDCRN_KeroH2.chem import composition, init_gas_kero, mechanisms
from CFDCRN_KeroH2.CRN.inlet_params import CRN_inlet_params, is_mapping_str_float

# use z79 by default as cheaper
_GAS, _KERO = init_gas_kero(mechanisms.z79)


# TODO: add more!!
@pytest.mark.parametrize(
    # expected params is any subset opf expected parameters from init_params
    ("init_params", "expected_params", "kwargs"),
    [
        # most standard initialisation. AAI is 0.0 by default (so axial air is also zero)
        (
            {"phi": 1.0, "HPS": 1.0, "PW": 1e3},
            {"mdot_kero": 0.0, "AAI": 0.0, "mdot_axial_air": 0.0, "X_fuel": composition.H2},
            {"h2_only": True},
        ),
        (
            {"phi": 1.0, "HPS": 0.0, "PW": 1e3},
            {"mdot_H2": 0.0, "AAI": 0.0, "mdot_axial_air": 0.0, "X_fuel": composition.z79 | {"H2": 0.0}},
            {},
        ),
        # if AAI is 1.0, then no swirl air
        (
            {"phi": 1.0, "HPS": 1.0, "PW": 1e3, "AAI": 1.0},
            {"mdot_kero": 0.0, "mdot_swirl_air": 0.0, "X_fuel": composition.H2, "X_air": composition.air},
            {"h2_only": True},
        ),
        # specify mass flows
        (
            {"mdot_H2": 1.0, "mdot_kero": 1.0, "mdot_swirl_air": 1.0, "mdot_axial_air": 1.0},
            {"mdot_fuel": 2.0, "mdot_air": 2.0, "mdot_overall": 4.0, "AAI": 0.5},
            {},
        ),
        (
            {"mdot_H2": 1.0, "mdot_fuel": 1.0, "mdot_swirl_air": 0.5, "mdot_axial_air": 1.0},
            {"mdot_kero": 0.0, "HPS": 1.0, "mdot_air": 1.5, "mdot_overall": 2.5, "AAI": 2 / 3},
            {},
        ),
        (
            {"mdot_H2": 1.0, "mdot_premix": 1.5, "mdot_air": 1.0, "mdot_kero": 0.0},
            {"HPS": 1.0, "mdot_swirl_air": 0.5, "mdot_axial_air": 0.5, "AAI": 0.5},
            {},
        ),
        (
            {"mdot_H2": 1.0, "mdot_gas": 3.0, "AAI": 0.2, "mdot_kero": 0.0},
            {"HPS": 1.0, "mdot_air": 2.0, "mdot_axial_air": 0.4, "mdot_swirl_air": 1.6},
            {},
        ),
        (
            {"mdot_fuel": 0.8, "mdot_kero": 0.2, "mdot_air": 3.0},
            {"mdot_overall": 3.8, "mdot_axial_air": 0.0, "mdot_H2": 0.6},
            {},
        ),
        (
            {"mdot_fuel": 0.8, "mdot_kero": 0.2, "mdot_swirl_air": 3.0, "AAI": 0.4},
            {"mdot_air": 5.0, "mdot_axial_air": 2.0, "mdot_H2": 0.6, "mdot_overall": 5.8},
            {},
        ),
        (
            {"mdot_fuel": 1.4, "mdot_kero": 0.2, "mdot_axial_air": 3.0, "AAI": 0.4},
            {"mdot_air": 7.5, "mdot_swirl_air": 4.5, "mdot_H2": 1.2, "mdot_overall": 8.9},
            {},
        ),
        (
            {"mdot_H2": 0.0, "mdot_kero": 0.2, "mdot_axial_air": 3.0, "mdot_air": 4.0},
            {"mdot_swirl_air": 1.0, "AAI": 0.75, "HPS": 0.0, "mdot_overall": 4.2},
            {},
        ),
        # specify composition directly
        (
            {"X_fuel": composition.H2, "X_air": composition.air, "HPS": 1.0, "phi": 1.0, "PW": 1e3},
            {"HPS": 1.0},
            {"h2_only": True},
        ),
        (
            {
                "mdot_air": 5.0,
                "Y_overall": {"H2": 0.2, "O2": composition.air["O2"] * 0.8, "N2": composition.air["N2"] * 0.8},
            },
            {"HPS": 1.0, "mdot_H2": 1.25, "mdot_overall": 6.25, "X_kero": None},
            {"h2_only": True},
        ),
        (
            {
                "mdot_fuel": 1.0,
                "X_fuel": composition.H2,
                "Y_overall": {"H2": 0.1, "O2": composition.air["O2"] * 0.9, "N2": composition.air["N2"] * 0.9},
            },
            {"HPS": 1.0, "mdot_H2": 1.0, "mdot_air": 9.0, "mdot_overall": 10.0, "mdot_swirl_air": 9.0},
            {},
        ),
        (
            {
                "mdot_air": 5.0,
                "Y_gas": {"H2": 0.2, "O2": composition.air["O2"] * 0.8, "N2": composition.air["N2"] * 0.8},
            },
            {"HPS": 1.0, "mdot_fuel": 1.25, "mdot_overall": 6.25, "mdot_gas": 6.25},
            {"h2_only": True},
        ),
        (
            {
                "mdot_swirl_air": 5.0,
                "Y_premix": {"H2": 0.2, "O2": composition.air["O2"] * 0.8, "N2": composition.air["N2"] * 0.8},
                "Y_gas": {"H2": 0.2, "O2": composition.air["O2"] * 0.8, "N2": composition.air["N2"] * 0.8},
            },
            {"HPS": 1.0, "mdot_fuel": 1.25, "mdot_overall": 6.25, "mdot_gas": 6.25, "mdot_axial_air": 0.0},
            {"h2_only": True},
        ),
    ],
)
def test_full_calculation(init_params, expected_params, kwargs):
    kwargs = {"gas": _GAS, "kero": _KERO, **kwargs}
    inlet_params = CRN_inlet_params(init_params, **kwargs)
    for key, expected_value in expected_params.items():
        assert inlet_params._getitem_or_none(key) == pytest.approx(expected_value)


@pytest.mark.parametrize(
    ("init_params", "expected_error_type", "error_match", "kwargs"),
    [
        ({"phi": 1.0, "HPS": 0.5, "PW": 1e3}, ValueError, "kero must be provided if h2_only is False", {"kero": None}),
        ({"phi": {"value": 1.0}, "HPS": 1.0, "PW": 1e3}, TypeError, "Value for phi must be a number", {}),
        ({"phi": 1.0, "HPS": 1.0, "PW": 1e3, "X_kero": 1.0}, TypeError, "Value for X_kero must be a dict", {}),
        (
            {"phi": 1.0, "HPS": 1.0, "PW": 1e3, "X_kero": {"C11H22": "0"}},
            TypeError,
            "All values in the dict for X_kero must be numbers",
            {},
        ),
        ({"abc": 1.0}, KeyError, "Unknown input parameter: abc", {}),  # unknown param key
        ({"phi": 1.0}, ValueError, "Please ensure your input fully describes the input flow", {}),
        ({"phi": 1.0, "HPS": 0.0}, ValueError, "Please ensure your input fully describes the input flow", {}),
        # HPS != 1.0 for h2_only (quite hard to get to there without uncalculatable values,
        # but possible if user specifies some values directly)
        (
            {
                "mdot_kero": 1.0,
                "mdot_air": 5.0,
                "X_gas": composition.air,
                "X_premix": composition.air,
                "X_overall": composition.air,
                "PW": 1e3,
                "phi": 1.0,
            },
            ValueError,
            "HPS must be 1.0 when h2_only is True",
            {"h2_only": True},
        ),
    ],
)
def test_invalid_init_params(init_params, expected_error_type, error_match, kwargs):
    kwargs = {"gas": _GAS, "kero": _KERO, **kwargs}
    with pytest.raises(expected_error_type, match=error_match):
        CRN_inlet_params(init_params, **kwargs)


@pytest.mark.parametrize(
    ("init_params", "mechanism", "h2_only", "expected_params", "expected_h2_only"),
    [
        # mechanism has no kero
        (
            {"phi": 1.0, "HPS": 1.0, "PW": 1e3},
            mechanisms.wen,
            True,
            {"mdot_kero": 0.0, "AAI": 0.0, "mdot_axial_air": 0.0, "X_fuel": composition.H2, "X_kero": None},
            True,
        ),
        # mechanism has kero
        (
            {"phi": 1.0, "HPS": 0.0, "PW": 1e3},
            mechanisms.z79,
            False,
            {
                "mdot_H2": 0.0,
                "AAI": 0.0,
                "mdot_axial_air": 0.0,
                "X_fuel": composition.z79 | {"H2": 0.0},
                "X_kero": composition.z79,
            },
            False,
        ),
        # infer H2_only value
        (
            {"phi": 1.0, "HPS": 1.0, "PW": 1e3},
            mechanisms.wen,
            None,
            {"mdot_kero": 0.0, "AAI": 0.0, "mdot_axial_air": 0.0, "X_fuel": composition.H2, "X_kero": None},
            True,
        ),
        (
            {"phi": 1.0, "HPS": 1.0, "PW": 1e3},
            mechanisms.z79,
            None,
            {"mdot_kero": 0.0, "AAI": 0.0, "mdot_axial_air": 0.0, "X_fuel": composition.H2, "X_kero": None},
            True,
        ),
        (
            {"phi": 1.0, "HPS": 0.0, "PW": 1e3},
            mechanisms.z79,
            None,
            {
                "mdot_H2": 0.0,
                "AAI": 0.0,
                "mdot_axial_air": 0.0,
                "X_fuel": composition.z79 | {"H2": 0.0},
                "X_kero": composition.z79,
            },
            False,
        ),
        (
            {"phi": 1.0, "mdot_kero": 0.0, "mdot_H2": 1.0},
            mechanisms.z79,
            None,
            {"HPS": 1.0, "AAI": 0.0, "mdot_axial_air": 0.0, "X_fuel": composition.H2, "X_kero": None},
            True,
        ),
        (
            {"phi": 1.0, "mdot_kero": 1.0, "mdot_H2": 0.0},
            mechanisms.z79,
            None,
            {
                "HPS": 0.0,
                "mdot_axial_air": 0.0,
                "X_fuel": composition.z79 | {"H2": 0.0},
                "X_kero": composition.z79,
            },
            False,
        ),
        # if it knows nothing (too early to tell HPS for sure), then assume h2_only = False
        (
            {
                "mdot_air": 5.0,
                "Y_overall": {"H2": 0.2, "O2": composition.air["O2"] * 0.8, "N2": composition.air["N2"] * 0.8},
            },
            mechanisms.z79,
            None,
            {
                "HPS": 1.0,
                "mdot_H2": 1.25,
                "X_fuel": dict.fromkeys(composition.z79, 0.0) | composition.H2,
                "X_kero": composition.z79,
            },
            False,
        ),
    ],
)
def test_init_from_mech(init_params, mechanism, h2_only, expected_params, expected_h2_only):
    inlet_params = CRN_inlet_params.init_from_mechanism(init_params, mechanism, h2_only=h2_only)
    for key, expected_value in expected_params.items():
        assert inlet_params._getitem_or_none(key) == pytest.approx(expected_value)
    assert inlet_params.h2_only == expected_h2_only


@pytest.mark.parametrize(
    ("HPS", "mechanism", "further_params", "expected_params"),
    [
        (0.0, mechanisms.z79, {}, {"PW": 10e3, "mdot_air": 6.68e-3, "AAI": 0.2}),  # default params
        (1.0, mechanisms.wen, {}, {"PW": 10e3, "mdot_air": 6.68e-3, "AAI": 0.2}),
        (1.0, mechanisms.wen, {"PW": 20e3}, {"PW": 20e3, "mdot_air": 6.68e-3, "AAI": 0.2}),  # change default
    ],
)
def test_init_from_default(HPS, mechanism, further_params, expected_params):
    inlet_params = CRN_inlet_params.init_from_default(HPS, mechanism, further_inlet_params=further_params)
    for key, expected_value in expected_params.items():
        assert inlet_params._getitem_or_none(key) == pytest.approx(expected_value)


@pytest.mark.parametrize(
    ("init_params", "mechanism", "h2_only", "expected_error_type", "error_match"),
    [
        ({"HPS": "a"}, mechanisms.wen, None, TypeError, "HPS must be a number"),
        ({"mdot_kero": "a"}, mechanisms.wen, None, TypeError, "mdot_kero must be a number"),
        ({}, mechanisms.wen, False, ValueError, "Mechanism wen.yaml does not support kero, despite h2_only=False"),
        ({"HPS": 0.5}, mechanisms.wen, None, ValueError, "Mechanism wen.yaml does not support kero, despite non-pure"),
        ({"mdot_kero": 0.5}, mechanisms.wen, None, ValueError, "Mechanism wen.yaml does not support kero, despite non"),
    ],
)
def test_invalid_init_from_mech_params(init_params, mechanism, h2_only, expected_error_type, error_match):
    with pytest.raises(expected_error_type, match=error_match):
        CRN_inlet_params.init_from_mechanism(init_params, mechanism, h2_only=h2_only)


def test_internal_errors():
    inlet_params = CRN_inlet_params({"phi": 1.0, "HPS": 1.0, "PW": 1e3}, gas=_GAS, h2_only=True)

    with pytest.raises(TypeError, match="If keys is a list, values must be an iterable as well"):
        inlet_params._setifnone(["phi", "HPS"], 1.0)  # list should be passed with iterable, not float

    with pytest.raises(TypeError, match="If keys is a single key, values must be a single value"):
        inlet_params._setifnone("phi", [1.0, 2.0])  # cannot set iterable to single key

    with pytest.raises(TypeError, match="If values is a dict, all keys must be strings and all values must be numbers"):
        inlet_params._setifnone("X_kero", {"v": "a"})  # cannot set dict with non-number values

    with pytest.raises(KeyError):
        inlet_params._setifnone("unknown_key", 1.0)  # unknown key

    with pytest.raises(KeyError):
        inlet_params["unknown_key"]

    with pytest.raises(ValueError, match="Value for X_kero has not been calculated"):
        inlet_params["X_kero"]  # None for h2_only = True, raises ValueError with __getitem__

    with pytest.raises(RuntimeError, match="Cannot set item after full parameters have been calculated"):
        inlet_params["phi"] = 2.0  # cannot set after fully calculated

    inlet_params.fully_calculated = False  # so some things can be tested

    with pytest.raises(TypeError, match="Value for phi must be a float"):
        inlet_params["phi"] = {"value": 1.0}  # dict for number param

    with pytest.raises(TypeError, match="Value for X_kero must be a mapping"):
        inlet_params["X_kero"] = 2.0  # should be a dict

    with pytest.raises(TypeError, match="All values in the dict for X_kero must be numbers"):
        inlet_params["X_kero"] = {"C11H22": "0"}  # dict with non-number value

    with pytest.raises(KeyError):
        inlet_params["unknown_key"] = 1.0  # unknown key


def test_dictlike_behaviour():
    inlet_params = CRN_inlet_params({"phi": 1.0, "HPS": 1.0, "PW": 1e3}, gas=_GAS, h2_only=True)

    # __contains__
    assert "phi" in inlet_params
    assert "X_H2" in inlet_params
    assert "unknown_key" not in inlet_params

    # keys
    keys = inlet_params.keys()
    assert "phi" in keys
    assert "X_H2" in keys
    assert "unknown_key" not in keys

    # __iter__
    assert set(iter(inlet_params)) == set(keys)
    assert next(iter(inlet_params)) in keys

    # items
    items = inlet_params.items()
    assert ("phi", inlet_params["phi"]) in items
    assert ("X_H2", inlet_params["X_H2"]) in items

    # values
    values = inlet_params.values()
    assert inlet_params["phi"] in values
    assert inlet_params["X_H2"] in values


def test_is_mapping_str_float():
    assert is_mapping_str_float({"a": 1.0, "b": 2.0})
    assert not is_mapping_str_float({"a": 1.0, "b": "2.0"})
    assert not is_mapping_str_float({"a": 1.0, 2: 2.0})
    assert not is_mapping_str_float({"a": 1.0, "b": None})
    assert not is_mapping_str_float({"a": 1.0, "b": [1.0]})
    assert not is_mapping_str_float(10)
