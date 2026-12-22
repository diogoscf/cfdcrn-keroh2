import pickle
from unittest import mock

import cantera as ct
import pytest

from CFDCRN_KeroH2.chem import composition, init_gas, init_gas_kero, mechanisms


@pytest.mark.parametrize(
    ("mechanism", "expected_kero"),
    [
        # (mechanisms.dagaut, composition.dagaut), => slow to load, similar to luche so avoid
        (mechanisms.luche1, composition.dagaut),
        # mechanisms.c1c16 (comp would be aachen) => very slow due to very large mechanism
        (mechanisms.z79, composition.z79),
    ],
)
def test_init_gas_kero_mech(mechanism, expected_kero):
    gas, kero = init_gas_kero(mechanism)

    assert isinstance(gas, ct.Solution)
    assert kero == expected_kero

    assert all(sp in gas.species_names for sp in kero)
    assert sum(kero.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("mechanism"),
    [
        # (mechanisms.dagaut), => slow to load, similar to luche so avoid
        mechanisms.luche1,
        mechanisms.wen,
        mechanisms.gri30,
        # mechanisms.c1c16 => very slow due to very large mechanism
        mechanisms.z79,
    ],
)
def test_init_gas_mech(mechanism):
    gas = init_gas(mechanism)
    assert isinstance(gas, ct.Solution)


class MockGas:
    pass


thermoname_map = {
    "T": "T",
    "P": "P",
    "D": "density",
    "H": "h",
    "U": "u",
    "S": "s",
    "V": "v",
}


@pytest.mark.parametrize(
    ("init_thermo", "init_X"),
    [
        (None, {"H2": 1.0}),
        ({"T": 300.0, "P": 1.0e5}, None),
        ({"T": 300.0, "P": 1.0e5}, {"H2": 1.0}),
        ({"T": 300.0, "D": 1.0}, {"H2": 1.0}),
        ({"H": -1e6, "P": 1.2e5}, {"H2": 1.0}),
        ({"U": -2e6, "V": 10}, {"H2": 1.0}),
        ({"S": 5.2e4, "P": 0.5e5}, {"H2": 1.0}),
        ({"S": 8.5e4, "V": 6}, {"H2": 1.0}),
    ],
)
def test_init_with_X_and_thermo(init_thermo, init_X):
    gas = init_gas(mechanisms.wen, init_thermo=init_thermo, init_X=init_X)
    assert gas.mole_fraction_dict() == init_X if init_X is not None else True
    if init_thermo is not None:
        for k, v in init_thermo.items():
            assert getattr(gas, thermoname_map[k]) == pytest.approx(v)

    gas, _ = init_gas_kero(mechanisms.dagaut, init_thermo=init_thermo, init_X=init_X)
    assert gas.mole_fraction_dict() == init_X if init_X is not None else True
    if init_thermo is not None:
        for k, v in init_thermo.items():
            assert getattr(gas, thermoname_map[k]) == pytest.approx(v)


def test_argument_passing():
    g = mock.Mock()
    kw_args = {"asd": 123, "qwe": ["h", (1, 2), 5]}
    with mock.patch("CFDCRN_KeroH2.chem.init_gas._PatchSolution", g):
        init_gas_kero(mechanisms.dagaut, init_thermo=None, init_X=None, **kw_args)
    assert g.call_count == 1
    g.assert_called_once_with(mock.ANY, **kw_args)

    g = mock.Mock()
    kw_args = {"asd": 123, "qwe": ["h", (1, 2), 5]}
    with mock.patch("CFDCRN_KeroH2.chem.init_gas._PatchSolution", g):
        init_gas(mechanisms.wen, init_thermo=None, init_X=None, **kw_args)
    assert g.call_count == 1
    g.assert_called_once_with(mock.ANY, **kw_args)


def test_pickle_solution():
    g = init_gas(mechanisms.wen)
    g_reloaded = pickle.loads(pickle.dumps(g))

    assert isinstance(g_reloaded, ct.Solution)
    ct.Quantity(g_reloaded)  # would raise an error without the patch to _references in _PatchSolution


def test_invalid_keromech():
    with pytest.raises(ValueError, match="Mechanism wen\\.yaml not mapped to a kerosene composition"):
        init_gas_kero(mechanisms.wen)

    with pytest.raises(ValueError, match="Mechanism gri30\\.yaml not mapped to a kerosene composition"):
        init_gas_kero(mechanisms.gri30)

    g, k = init_gas_kero(mechanisms.wen, raise_error_nokero=False)
    assert isinstance(g, ct.Solution)
    assert k == {}

    g, k = init_gas_kero(mechanisms.gri30, raise_error_nokero=False)
    assert isinstance(g, ct.Solution)
    assert k == {}


def test_setthermo_error():
    with pytest.raises(ValueError, match="Invalid thermo state"):
        init_gas(mechanisms.wen, init_thermo={"T": 300.0, "S": 1.0e5})
