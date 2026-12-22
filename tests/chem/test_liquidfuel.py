import pytest

from CFDCRN_KeroH2.chem import composition, init_gas, mechanisms
from CFDCRN_KeroH2.chem.liquid_fuel import LiquidFuelProperties  # , jp5_props


def test_LiquidFuelProperties_init():
    # Test initialization of LiquidFuelProperties
    fuel_props = LiquidFuelProperties(T_bn=1, T_cr=1, WF=1, rho_F0=1, LTbn=1, a_value=1, b_value=1)
    assert isinstance(fuel_props, LiquidFuelProperties)


def test_LFP_XY_fuel(capfd):
    # We'll use some gas objects
    gas_dagaut = init_gas(mechanisms.dagaut)
    gas_gri30 = init_gas(mechanisms.gri30)
    # Test X_fuel and Y_fuel properties
    fuel_props = LiquidFuelProperties(T_bn=1, T_cr=1, WF=1, rho_F0=1, LTbn=1, a_value=1, b_value=1)

    assert fuel_props.X_fuel == composition.dagaut  # default composition
    _, err = capfd.readouterr()
    assert "Using default fuel composition" in err  # Check for warning message
    assert fuel_props.X_fuel == composition.dagaut  # still using default
    _, err = capfd.readouterr()
    assert err == ""  # only warn once

    with pytest.raises(
        ValueError, match="LiquidFuelProperties: 'gas' attribute not set\\. Cannot compute Y_fuel without a gas object"
    ):
        fuel_props.Y_fuel  # gas is not set

    fuel_props.gas = gas_dagaut
    assert isinstance(fuel_props.Y_fuel, dict)  # Now Y_fuel should be computed without error
    assert fuel_props.Y_fuel.keys() == composition.dagaut.keys()  # Y_fuel should have the same keys as X_fuel

    # Set a custom composition and gas at startup
    custom_X_fuel = {"CH4": 0.8, "H2": 0.2}  # not liq obv, but just testing
    fuel_props = LiquidFuelProperties(
        T_bn=1, T_cr=1, WF=1, rho_F0=1, LTbn=1, a_value=1, b_value=1, X_fuel=custom_X_fuel, gas=gas_gri30
    )
    assert fuel_props.X_fuel == custom_X_fuel
    assert fuel_props.Y_fuel.keys() == custom_X_fuel.keys()  # Y_fuel should have the same keys as X_fuel
    out, err = capfd.readouterr()
    assert out == err == ""  # no warning expected since we set X_fuel explicitly

    # Setting X_fuel after initialization
    custom_X_fuel = {"CH4": 0.8, "H2": 0.2}  # not liq obv, but just testing
    fuel_props = LiquidFuelProperties(T_bn=1, T_cr=1, WF=1, rho_F0=1, LTbn=1, a_value=1, b_value=1, gas=gas_gri30)
    fuel_props.X_fuel = custom_X_fuel
    assert fuel_props.X_fuel == custom_X_fuel
    assert fuel_props.Y_fuel.keys() == custom_X_fuel.keys()  # Y_fuel should have the same keys as X_fuel
    out, err = capfd.readouterr()
    assert out == err == ""  # no warning expected since we set X_fuel explicitly


def test_init_from_CP():
    # Test initialization from CP file
    fuel_props = LiquidFuelProperties.init_from_CP("Dodecane")
    assert isinstance(fuel_props, LiquidFuelProperties)

    # TODO: actually test something
