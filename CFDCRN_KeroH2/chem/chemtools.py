from __future__ import annotations

import math
from typing import Literal, TypedDict, overload  # need overload at runtime

from CFDCRN_KeroH2.chem import composition, init_gas, mechanisms
from CFDCRN_KeroH2.util import constants, freezecache, proxy

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Mapping

    import cantera as ct

DEFAULT_MECHANISM = mechanisms.luche1
DEFAULT_KERO = mechanisms.MECH_KERO_MAP[DEFAULT_MECHANISM]
DEFAULT_AIR = composition.air
DEFAULT_GAS = proxy(lambda: init_gas(DEFAULT_MECHANISM))  # delay creation until needed

# NOTE: For speed, all functions are cached.
# NOTE: They all also include **_ such that arbitrary keyword arguments can be passed and ignored


# Based on https://cantera.org/dev/userguide/heating-value.html
@freezecache
def LHV(fuel: str | Mapping[str, float], *, gas: ct.Solution = DEFAULT_GAS, **_: object) -> float:
    """
    Returns the LHV for the specified fuel

    Parameters
    ---------
    fuel : str or Mapping[str, float]
        The fuel (e.g "H2" or {"CH4": 0.5, "C2H6": 0.5}) for which to calculate the heating value.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism.
        If not provided, Dagaut mechanism is used

    Returns
    -------
    float
        The LHV in MJ/kg.
    """
    gas.TP = 298.15, constants.P_0

    if isinstance(fuel, str):
        fuel = {fuel: 1.0}

    gas.set_equivalence_ratio(1.0, fuel, "O2:1.0")
    h1 = gas.enthalpy_mass
    gasY = gas.Y.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    Y_fuel: float = sum(gasY[gas.species_index(f)] for f in fuel)  # fuel mass fraction
    if TYPE_CHECKING:
        assert Y_fuel != 0  # not possible as fuel = {} would have thrown an error at set_equivalence_ratio

    # complete combustion products, assumes only CO2, H2O are produced, which is true for our fuels
    X_products = {
        "CO2": gas.elemental_mole_fraction("C") if "C" in gas.element_names else 0.0,
        "H2O": 0.5 * gas.elemental_mole_fraction("H") if "H" in gas.element_names else 0.0,
        "N2": 0.5 * gas.elemental_mole_fraction("N") if "N" in gas.element_names else 0.0,
    }

    X_products = {k: v for k, v in X_products.items() if v > 0.0}
    gas.TPX = None, None, X_products
    h2 = gas.enthalpy_mass

    return -(h2 - h1) / Y_fuel / 1e6


@freezecache
def Y_from_X(X: Mapping[str, float], *, gas: ct.Solution = DEFAULT_GAS, **_: object) -> Mapping[str, float]:
    """
    Convert mole fractions to mass fractions

    Parameters
    ---------
    X : Mapping[str, float]
        The mole fractions of the species.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating molecular weights.
        If not provided, Dagaut mechanism is used.

    Returns
    -------
    Mapping[str, float]
        The mass fractions of the species.
    """

    gas.TPX = None, None, X
    # we don't just use Y = gas.Y as that has a bunch of unnecessary species
    gasY = gas.Y.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    return {s: gasY[gas.species_index(s)] for s in X}


@freezecache
def X_from_Y(Y: Mapping[str, float], *, gas: ct.Solution = DEFAULT_GAS, **_: object) -> Mapping[str, float]:
    """
    Convert mass fractions to mole fractions

    Parameters
    ---------
    Y : Mapping[str, float]
        The mass fractions of the species.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating molecular weights.
        If not provided, Dagaut mechanism is used.

    Returns
    -------
    Mapping[str, float]
        The mole fractions of the species.
    """

    gas.TPY = None, None, Y
    # we don't just use X = gas.X as that has a bunch of unnecessary species
    gasX = gas.X.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    return {s: gasX[gas.species_index(s)] for s in Y}


@overload  # error_no_kero = True => never None
def mfuel_from_HPS_PW(
    HPS: float,
    PW: float,
    *,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> tuple[float, float]: ...


@overload  # kero provided => never None
def mfuel_from_HPS_PW(
    HPS: float,
    PW: float,
    *,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> tuple[float, float]: ...


@overload  # no kero and no error => None possible
def mfuel_from_HPS_PW(
    HPS: float,
    PW: float,
    *,
    kero: None = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> tuple[float, float] | None: ...


@freezecache
def mfuel_from_HPS_PW(
    HPS: float,
    PW: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> tuple[float, float] | None:
    """
    Calculate the (fuel) mass flow rates based on HPS and total power

    Parameters
    ---------
    HPS : float
        Hydrogen power share (0 to 1)
    PW : float
        Total power in W
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.
        If False, returns None in that case.

    Returns
    -------
    tuple[float, float] (or None)
        The mass flow rates of hydrogen and kerosene in kg/s.
        None if kero is None and HPS is not 1 and `error_no_kero` is False.
    """

    if HPS < 0 or HPS > 1:
        raise ValueError("HPS must be between 0 and 1")

    if PW < 0:
        raise ValueError("Power (W) must be greater than 0")

    hydrogen_power = PW * HPS
    kero_power = PW - hydrogen_power

    mdot_H2 = hydrogen_power / (LHV(composition.H2, gas=gas) * 1e6)  # kg/s

    if kero is None:
        if HPS != 1:
            if error_no_kero:
                raise ValueError("kero must be provided if HPS is not 1")
            return None
        return mdot_H2, 0.0

    mdot_kero = kero_power / (LHV(kero, gas=gas) * 1e6)  # kg/s
    return mdot_H2, mdot_kero


@overload  # error_no_kero = True => never None
def PW_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> float: ...


@overload  # kero provided => never None
def PW_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float: ...


@overload  # no kero and no error => None possible
def PW_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: None = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float | None: ...


def PW_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> float | None:
    """
    Calculate power output from mass flow rates of fuel

    Parameters
    ---------
    mdot_H2 : float
        The mass flow of hydrogen
    mdot_kero : float
        The mass flow of kerosene
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.
        If False, returns None in that case.

    Returns
    -------
    float (or None)
        The power output in W. None if kero is None and mdot_kero is not 0 and `error_no_kero` is False.
    """
    PW_H2 = mdot_H2 * LHV(composition.H2, gas=gas) * 1e6
    if kero is None:
        if mdot_kero != 0:
            if error_no_kero:
                raise ValueError("kero must be provided if mdot_kero is not 0")
            return None
        return PW_H2

    PW_kero = mdot_kero * LHV(kero, gas=gas) * 1e6
    return PW_H2 + PW_kero


@overload  # error_no_kero = True => never None
def fuel_Y_from_HPS(
    HPS: float,
    *,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> tuple[float, float, Mapping[str, float]]: ...


@overload  # kero provided => never None
def fuel_Y_from_HPS(
    HPS: float,
    *,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> tuple[float, float, Mapping[str, float]]: ...


@overload  # no kero and no error => None possible
def fuel_Y_from_HPS(
    HPS: float,
    *,
    kero: None = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> tuple[float, float, Mapping[str, float]] | None: ...


# @freezecache
def fuel_Y_from_HPS(
    HPS: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> tuple[float, float, Mapping[str, float]] | None:
    """
    Calculate the mass fractions of hydrogen and kerosene based on HPS

    Parameters
    ---------
    HPS : float
        Hydrogen power share (0 to 1)
    kero : Mapping[str, float] or None, optional
        The kerosene composition. Defaults to Dagaut surrogate.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.
        If False, returns None in that case.

    Returns
    -------
    tuple[float, float, Mapping[str, float]] (or None)
        The mass fractions of hydrogen and kerosene, along with the entire fuel mass fractions.
        None if kero is None and HPS is not 1 and `error_no_kero` is False.
    """
    if kero is None:  # allow for the no kerosene case
        if math.isclose(HPS, 1.0):
            return 1.0, 0.0, {"H2": 1.0}

        if error_no_kero:
            raise ValueError(f"HPS given as {HPS} (not 1) but no kerosene composition given")
        return None

    # no need to forward error_no_kero to mfuel_from_HPS_PW as we already know kero is not None
    mdot_H2, mdot_kero = mfuel_from_HPS_PW(HPS, 1.0, kero=kero, gas=gas)  # Get mass flow rates for 1 W total power
    Y_H2 = mdot_H2 / (mdot_H2 + mdot_kero)

    gas.TPX = None, None, kero
    gasY = gas.Y.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    fuel_Y = {s: (1 - Y_H2) * gasY[gas.species_index(s)] for s in kero} | {"H2": Y_H2}

    return Y_H2, 1 - Y_H2, fuel_Y


@overload  # error_no_kero = True => never None
def HPS_from_YH2(
    Y_H2: float,
    *,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> float: ...


@overload  # kero provided => never None
def HPS_from_YH2(
    Y_H2: float,
    *,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float: ...


@overload  # no kero => None possible
def HPS_from_YH2(
    Y_H2: float,
    *,
    kero: None = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float | None: ...


@freezecache
def HPS_from_YH2(
    Y_H2: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> float | None:
    """
    Calculate the hydrogen power share (HPS) based on the mass fraction (Y_H2) of hydrogen (in fuel!!)

    Parameters
    ---------
    Y_H2 : float
        The mass fraction of hydrogen (0 to 1) in the fuel
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.

    Returns
    -------
    float
        The hydrogen power share (HPS) corresponding to the given mass fraction of hydrogen.
    """
    if Y_H2 < 0 or Y_H2 > 1:
        raise ValueError("Hydrogen mass fraction must be between 0 and 1")

    # speed up for basic cases
    if math.isclose(Y_H2, 1.0):
        return 1.0  # Y_H2 = 1 => HPS = 1
    if math.isclose(Y_H2, 0.0):
        return 0.0  # Y_H2 = 0 => HPS = 0

    if kero is None:
        # we know Y_H2 != 1 as otherwise would have returned above
        if error_no_kero:
            raise ValueError("kero must be provided if Y_H2 is not 1")
        return None

    power_H2 = Y_H2 * LHV(composition.H2, gas=gas) * 1e6
    power_kero = (1 - Y_H2) * LHV(kero, gas=gas) * 1e6

    return power_H2 / (power_H2 + power_kero)


@overload  # error_no_kero = True => never None
def HPS_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> float: ...


@overload  # kero provided => never None
def HPS_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float: ...


@overload  # no kero and no error => None possible
def HPS_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: None = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float | None: ...


@freezecache
def HPS_from_mfuel(
    mdot_H2: float,
    mdot_kero: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> float | None:
    """
    Calculate the hydrogen power share (HPS) based on the fuel mass flow rates

    Parameters
    ---------
    mdot_H2 : float
        The mass flow of hydrogen
    mdot_kero : float
        The mass flow of kerosene
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.

    Returns
    -------
    float
        The hydrogen power share (HPS) corresponding to the given mass fraction of hydrogen.
    """
    Y_H2_fuel = mdot_H2 / (mdot_H2 + mdot_kero)
    return HPS_from_YH2(Y_H2_fuel, kero=kero, gas=gas, error_no_kero=error_no_kero)


@overload  # error_no_kero = True => never None
def fuel_X_from_HPS(
    HPS: float,
    *,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **__: object,
) -> Mapping[str, float]: ...


@overload  # kero provided => never None
def fuel_X_from_HPS(
    HPS: float,
    *,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **__: object,
) -> Mapping[str, float]: ...


@overload  # no kero and no error => None possible
def fuel_X_from_HPS(
    HPS: float,
    *,
    kero: None = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **__: object,
) -> Mapping[str, float] | None: ...


@freezecache
def fuel_X_from_HPS(
    HPS: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **__: object,
) -> Mapping[str, float] | None:
    """
    Calculate the mole fractions of hydrogen and kerosene based on HPS

    Parameters
    ---------
    HPS : float
        Hydrogen power share (0 to 1)
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.

    Returns
    -------
    Mapping[str, float]
        The mole fractions of hydrogen and kerosene.
    """
    fuel_Ys = fuel_Y_from_HPS(HPS, kero=kero, gas=gas, error_no_kero=error_no_kero)
    if fuel_Ys is None:
        return None

    _, _, fuel_Y = fuel_Ys
    return X_from_Y(fuel_Y, gas=gas)


@overload  # error_no_kero = True => never None
def phi_from_HPS_mdot(
    HPS: float,
    mdot_fuel: float,
    mdot_air: float,
    *,
    kero: Mapping[str, float] | None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **__: object,
) -> float: ...


@overload  # kero provided => never None
def phi_from_HPS_mdot(
    HPS: float,
    mdot_fuel: float,
    mdot_air: float,
    *,
    kero: Mapping[str, float] = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **__: object,
) -> float: ...


@overload  # no kero and no error => None possible
def phi_from_HPS_mdot(
    HPS: float,
    mdot_fuel: float,
    mdot_air: float,
    *,
    kero: None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **__: object,
) -> float | None: ...


@freezecache
def phi_from_HPS_mdot(
    HPS: float,
    mdot_fuel: float,
    mdot_air: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    air: Mapping[str, float] = DEFAULT_AIR,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **__: object,
) -> float | None:
    """
    Calculate the equivalence ratio (phi) based on HPS and mass flow rates

    Parameters
    ---------
    HPS : float
        Hydrogen power share (0 to 1)
    mdot_fuel : float
        The total mass flow rate of fuel (H2 + kerosene)
    mdot_air : float
        The mass flow rate of air (same units as mdot_fuel)
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air (79% N2, 21% O2).
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.

    Returns
    -------
    float (or None)
        The equivalence ratio (phi) corresponding to the given HPS and mass flow rates.
        None if kero is None and HPS is not 1 and `error_no_kero` is False.
    """

    mdot_total = mdot_fuel + mdot_air
    fuel_Ys = fuel_Y_from_HPS(HPS, kero=kero, gas=gas, error_no_kero=error_no_kero)
    if fuel_Ys is None:
        return None  # no need for further checks, only possible if error_no_kero is False
    _, _, fuel_Y = fuel_Ys

    gas.TPX = None, None, air  # so we can get the air mass fractions

    overall_Y = {k: v * (mdot_fuel / mdot_total) for k, v in fuel_Y.items()}
    gasY = gas.Y.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    overall_Y.update({s: gasY[gas.species_index(s)] * (mdot_air / mdot_total) for s in air})

    gas.TPY = None, None, overall_Y

    return gas.equivalence_ratio()


@overload  # error_no_kero = True => never None
def phi_from_HPS_PW_mair(
    HPS: float,
    PW: float,
    mdot_air: float,
    *,
    kero: Mapping[str, float] | None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> float: ...


@overload  # kero provided => never None
def phi_from_HPS_PW_mair(
    HPS: float,
    PW: float,
    mdot_air: float,
    *,
    kero: Mapping[str, float] = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float: ...


@overload  # no kero + no error => None possible
def phi_from_HPS_PW_mair(
    HPS: float,
    PW: float,
    mdot_air: float,
    *,
    kero: None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float | None: ...


@freezecache
def phi_from_HPS_PW_mair(
    HPS: float,
    PW: float,
    mdot_air: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    air: Mapping[str, float] = DEFAULT_AIR,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> float | None:
    """
    Calculate the equivalence ratio (phi) based on HPS, total power and mass flow rate of air

    Parameters
    ---------
    HPS : float
        Hydrogen power share (0 to 1)
    PW : float
        Total power in W
    mdot_air : float
        The mass flow rate of air (kg/s)
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air (79% N2, 21% O2).
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.

    Returns
    -------
    float
        The equivalence ratio (phi) corresponding to the given HPS, total power, and mass flow rate of air.
    """

    mdots = mfuel_from_HPS_PW(HPS, PW, kero=kero, gas=gas, error_no_kero=error_no_kero)
    if mdots is None:
        return None  # no need for further checks, only possible if error_no_kero is False

    mdot_H2, mdot_kero = mdots
    mdot_fuel = mdot_H2 + mdot_kero

    return phi_from_HPS_mdot(HPS, mdot_fuel, mdot_air, kero=kero, air=air, gas=gas, error_no_kero=error_no_kero)


@overload  # error_no_kero = True => never None
def X_from_phi_HPS(
    phi: float,
    HPS: float,
    *,
    kero: Mapping[str, float] | None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> Mapping[str, float]: ...


@overload  # kero provided => never None
def X_from_phi_HPS(
    phi: float,
    HPS: float,
    *,
    kero: Mapping[str, float] = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> Mapping[str, float]: ...


@overload  # no kero + no error => None possible
def X_from_phi_HPS(
    phi: float,
    HPS: float,
    *,
    kero: None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> Mapping[str, float] | None: ...


@freezecache
def X_from_phi_HPS(
    phi: float,
    HPS: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    air: Mapping[str, float] = DEFAULT_AIR,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> Mapping[str, float] | None:
    """
    Calculate the mole fractions of all species based on equivalence ratio and HPS

    Parameters
    ---------
    phi : float
        The equivalence ratio
    HPS : float
        Hydrogen power share (0 to 1)
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air (79% N2, 21% O2).
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.

    Returns
    -------
    Mapping[str, float]
        The mole fractions of all species in the mixture.
    """
    fuel_X = fuel_X_from_HPS(HPS, kero=kero, gas=gas, error_no_kero=error_no_kero)
    if fuel_X is None:
        return None  # no need for further checks, only possible if error_no_kero is False

    gas.set_equivalence_ratio(phi, fuel_X, air)

    gasX = gas.X.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    all_species = {s: gasX[gas.species_index(s)] for s in gas.species_names}

    return {k: v for k, v in all_species.items() if v > 0.0}


@overload  # error_no_kero = True => never None
def mdot_from_phi_HPS_PW(
    phi: float,
    HPS: float,
    PW: float,
    *,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    air: Mapping[str, float] = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> tuple[float, float, float]: ...


@overload  # kero provided => never None
def mdot_from_phi_HPS_PW(
    phi: float,
    HPS: float,
    PW: float,
    *,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    air: Mapping[str, float] = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> tuple[float, float, float]: ...


@overload  # no kero + no error => None possible
def mdot_from_phi_HPS_PW(
    phi: float,
    HPS: float,
    PW: float,
    *,
    kero: None = ...,
    gas: ct.Solution = ...,
    air: Mapping[str, float] = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> tuple[float, float, float] | None: ...


@freezecache
def mdot_from_phi_HPS_PW(
    phi: float,
    HPS: float,
    PW: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    air: Mapping[str, float] = DEFAULT_AIR,
    error_no_kero: bool = True,
    **_: object,
) -> tuple[float, float, float] | None:
    """
    Calculate the mass flow rates based on equivalence ratio, HPS and total power

    Parameters
    ---------
    phi : float
        The equivalence ratio
    HPS : float
        Hydrogen power share (0 to 1)
    PW : float
        Total power in W
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air (79% N2, 21% O2).
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.

    Returns
    -------
    tuple[float, float, float]
        The mass flow rates of air, hydrogen, kerosene in kg/s.
    """
    mdots = mfuel_from_HPS_PW(HPS, PW, kero=kero, gas=gas, error_no_kero=error_no_kero)
    if mdots is None:
        return None
    mdot_H2, mdot_kero = mdots
    mdot_fuel = mdot_H2 + mdot_kero

    # no need to pass error_no_kero to X_from_phi_HPS => has returned None/errored  as appropriate in mfuel_from_HPS_PW
    gas.TPX = None, None, X_from_phi_HPS(phi, HPS, kero=kero, air=air, gas=gas)
    gasY = gas.Y.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    Y_air = {s: gasY[gas.species_index(s)] for s in air}  # air mass fractions

    mdot_air = mdot_fuel * sum(Y_air.values()) / (1 - sum(Y_air.values()))  # from mass fractions of fuel and air

    return mdot_air, mdot_H2, mdot_kero


@overload  # error_no_kero = True => never None
def mair_from_phi_mfuel(
    phi: float,
    mdot_kero: float,
    mdot_H2: float,
    *,
    kero: Mapping[str, float] | None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> float: ...


@overload  # kero provided => never None
def mair_from_phi_mfuel(
    phi: float,
    mdot_kero: float,
    mdot_H2: float,
    *,
    kero: Mapping[str, float] = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float: ...


@overload  # no kero + no error => None possible
def mair_from_phi_mfuel(
    phi: float,
    mdot_kero: float,
    mdot_H2: float,
    *,
    kero: None = ...,
    air: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> float | None: ...


@freezecache
def mair_from_phi_mfuel(
    phi: float,
    mdot_kero: float,
    mdot_H2: float,
    *,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    air: Mapping[str, float] = DEFAULT_AIR,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> float | None:
    """
    Calculate the mass flow rate of air based on equivalence ratio and fuel mass flow rate

    Parameters
    ---------
    phi : float
        The equivalence ratio
    mdot_kero : float
        The mass flow rate of kerosene (kg/s)
    mdot_H2 : float
        The mass flow rate of hydrogen (kg/s)
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air (79% N2, 21% O2).
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and mdot_kero is not 0.
        If False, returns None in that case.

    Returns
    -------
    float (or None)
        The mass flow rate of air (kg/s) corresponding to the given equivalence ratio and fuel mass flow rate.
        None if kero is None and mdot_kero is not 0 and `error_no_kero` is False.
    """
    mdot_fuel = mdot_H2 + mdot_kero
    Y_H2 = mdot_H2 / (mdot_fuel)

    if kero is None:
        if not math.isclose(mdot_kero, 0.0):
            if error_no_kero:
                raise ValueError("kero must be provided if mdot_kero is not 0.0")
            return None
        fuel_Y = {"H2": 1.0}
    else:
        gas.TPX = None, None, kero
        gasY = gas.Y.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
        fuel_Y = {s: (1 - Y_H2) * gasY[gas.species_index(s)] for s in kero} | {"H2": Y_H2}

    fuel_X = X_from_Y(fuel_Y, gas=gas)

    # sets the gas state to the correct overall composition based on phi and fuel composition
    gas.set_equivalence_ratio(phi, fuel_X, air)

    gasY = gas.Y.flat  # using flat for typing, so indexing returns float, minor performance hit, less than casting
    Y_air = {s: gasY[gas.species_index(s)] for s in air}  # air mass fractions

    return mdot_fuel * sum(Y_air.values()) / (1 - sum(Y_air.values()))  # from mass fractions of fuel and air


@freezecache
def X_premix_from_totX(
    X_tot: Mapping[str, float],
    AAI: float = 0.0,
    *,
    air: Mapping[str, float] = DEFAULT_AIR,
    gas: ct.Solution = DEFAULT_GAS,
    **_: object,
) -> Mapping[str, float]:
    """
    Calculate the mole fractions of the H2-air premixed gas, based on overall mole fractions
    If AAI is provided, the premixed gas is only taken as hydrogen with swirl air

    Parameters
    ---------
    X_tot: Mapping[str, float]
        The overall mole fractions
    AAI : float, optional
        The air-assist injection (AAI) mass flow rate as a fraction of total air flow.
        The premixed gas is considered to be only the hydrogen and the swirl air (non-AAI)
        By default, AAI is set to 0 (i.e. all air is mixed with H2).
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air (79% N2, 21% O2).
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.

    Returns
    -------
    Mapping[str, float]
        The mole fractions of all species in the premixed gas.
    """

    premix_X = {s: X_tot.get(s, 0) * (1 - AAI) for s in gas.species_names if s in air}
    premix_X |= {"H2": X_tot.get("H2", 0)}

    # renormalize to ensure sum of mole fractions is 1
    tot_X = sum(premix_X.values())
    return {s: X_s / tot_X for s, X_s in premix_X.items()}


@overload  # error_no_kero = True => never None
def X_premix_from_phi_HPS(
    phi: float,
    HPS: float,
    AAI: float = ...,
    *,
    air: Mapping[str, float] = ...,
    kero: Mapping[str, float] | None = ...,
    gas: ct.Solution = ...,
    error_no_kero: Literal[True] = ...,
    **_: object,
) -> Mapping[str, float]: ...


@overload  # kero provided => never None
def X_premix_from_phi_HPS(
    phi: float,
    HPS: float,
    AAI: float = ...,
    *,
    air: Mapping[str, float] = ...,
    kero: Mapping[str, float] = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> Mapping[str, float]: ...


@overload  # no kero + no error => None possible
def X_premix_from_phi_HPS(
    phi: float,
    HPS: float,
    AAI: float = ...,
    *,
    air: Mapping[str, float] = ...,
    kero: None = ...,
    gas: ct.Solution = ...,
    error_no_kero: bool = ...,
    **_: object,
) -> Mapping[str, float] | None: ...


@freezecache
def X_premix_from_phi_HPS(
    phi: float,
    HPS: float,
    AAI: float = 0.0,
    *,
    air: Mapping[str, float] = DEFAULT_AIR,
    kero: Mapping[str, float] | None = DEFAULT_KERO,
    gas: ct.Solution = DEFAULT_GAS,
    error_no_kero: bool = True,
    **_: object,
) -> Mapping[str, float] | None:
    """
    Calculate the mole fractions of the H2-air premixed gas.

    Parameters
    ---------
    phi : float
        The equivalence ratio
    HPS : float
        Hydrogen power share (0 to 1)
    AAI : float, optional
        The air-assist injection (AAI) mass flow rate as a fraction of total air flow.
        The premixed gas is considered to be only the hydrogen and the swirl air (non-AAI)
        By default, AAI is set to 0 (i.e. all air is premixed with H2).
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air (79% N2, 21% O2).
    kero : Mapping[str, float], optional
        The kerosene composition. Defaults to Dagaut surrogate.
        This is needed because air rate is defined by phi - so X_air depends on kerosene composition.
    gas : ct.Solution, optional
        A Cantera Solution with the appropriate mechanism for calculating LHV.
        If not provided, Dagaut mechanism is used.
    error_no_kero : bool, default True
        Whether to raise an error if kero is None and HPS is not 1.

    Returns
    -------
    Mapping[str, float] (or None)
        The mole fractions of all species in the premixed gas.
        None if kero is None and HPS is not 1 and `error_no_kero` is False.
    """
    burner_X = X_from_phi_HPS(phi, HPS, kero=kero, air=air, gas=gas, error_no_kero=error_no_kero)
    if burner_X is None:
        return None  # no need for further checks, only possible if error_no_kero is False
    return X_premix_from_totX(burner_X, AAI, air=air, gas=gas)


if TYPE_CHECKING:
    type ConcentrationUnits = Literal["fraction", "ppm", "ppb"]

    class ConcentrationUnits_Kwargs_NoBasis(TypedDict, total=False):
        unit_in: ConcentrationUnits
        unit_out: ConcentrationUnits
        dry: bool
        O2_adj: bool
        O2_ref: float
        air: Mapping[str, float]
        gas: ct.Solution

    # separate basis so CRN_Hope function can have properly typed kwargs
    class ConcentrationUnits_Kwargs(ConcentrationUnits_Kwargs_NoBasis, TypedDict, total=False):
        basis: Literal["mole", "mass"]


# NOTE: doesn't have **_ as not called by _run_chemtools
def concentration_units(
    X_or_Y: Mapping[str, float],
    *,
    unit_in: ConcentrationUnits = "fraction",
    unit_out: ConcentrationUnits = "fraction",
    dry: bool = False,
    O2_adj: bool = False,
    O2_ref: float = 0.15,
    basis: Literal["mole", "mass"] = "mole",
    air: Mapping[str, float] = DEFAULT_AIR,
    gas: ct.Solution = DEFAULT_GAS,
) -> Mapping[str, float]:
    """
    Convert between different units of species concentration

    Parameters
    ---------
    X_or_Y : Mapping[str, float]
        The concentration of the species in the gas.

    unit_in, unit_out : {"fraction", "ppm", "ppb"}, default "fraction"
        The unit of the concentration to convert from/to.

    dry : bool, default False
        Whether the (out) concentration should be dry, i.e. ignoring water.
        Note that this assumes `X_or_Y` includes all species (i.e. adds up to 1 or equivalent in unit).

    O2_adj : bool, default False
        Whether the (out) concentration should be adjusted for O2 concentration.
    O2_ref : float, default 0.15
        The reference concentration (molar basis) of O2 in the air.
        Relevant when `O2_adj` is True.
    basis : {"mole", "mass"}, default "mole"
        The basis of the concentration.
        Only relevant when `O2_adj` is True. (to get the measured O2 concentration).
    air : Mapping[str, float], optional
        The air composition. Defaults to standard air. Only relevant when `O2_adj` is True.
    gas : ct.Solution, optional
        A cantera solution with the appropriate mechanism for calculating various parameters.
        Used to convert mass to mole fractions if `O2_adj` is True and basis is mass.
        If not provided, Dagaut mechanism is used.

    Returns
    -------
    Mapping[str, float]
        The concentration of the species in the gas in the desired units

    Raises
    ------
    ValueError
        If unit_from or unit_to is not a known unit.
    """
    if unit_in == "fraction":
        as_fractions = X_or_Y
    elif unit_in == "ppm":
        as_fractions = {k: v / 1e6 for k, v in X_or_Y.items()}
    elif unit_in == "ppb":
        as_fractions = {k: v / 1e9 for k, v in X_or_Y.items()}
    else:
        raise ValueError(f"Unknown unit_in: {unit_in}")

    dry_corr = 1 - as_fractions.get("H2O", 0)  # must be calculated before O2 adjustment

    if O2_adj:
        X_fractions = X_from_Y(as_fractions, gas=gas) if basis == "mass" else as_fractions
        O2_meas = X_fractions.get("O2", 0)
        adj_val = (air["O2"] - O2_ref) / (air["O2"] - O2_meas)

        as_fractions = {k: v * adj_val for k, v in as_fractions.items()}

    if dry:
        as_fractions = {k: v / dry_corr for k, v in as_fractions.items() if k != "H2O"}

    if unit_out == "fraction":
        out = as_fractions
    elif unit_out == "ppm":
        out = {k: v * 1e6 for k, v in as_fractions.items()}
    elif unit_out == "ppb":
        out = {k: v * 1e9 for k, v in as_fractions.items()}
    else:
        raise ValueError(f"Unknown unit_out: {unit_out}")

    return out
