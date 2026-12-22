from typing import overload

from CFDCRN_KeroH2.chem.nox_reactions import MECH_TO_NOPATHS, NOxPath
from CFDCRN_KeroH2.CRN.spray_reactors import SprayReactorBase

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    import cantera as ct

    from CFDCRN_KeroH2.CRN import CRN_HOPE
    from CFDCRN_KeroH2.CRN.layout import CRN_PSR


@overload
def get_noxpaths_rates(
    reactor: ct.Reactor,
    mech: str = ...,
    *,
    gas: ct.Solution | None = ...,
    volume: float | None = ...,
    bulk: bool = ...,
    minval: float = ...,
) -> dict[NOxPath, float]: ...
@overload
def get_noxpaths_rates(
    reactor: None = ...,
    mech: str = ...,
    *,
    gas: ct.Solution,
    volume: float | None = ...,
    bulk: Literal[False] = ...,
    minval: float = ...,
) -> dict[NOxPath, float]: ...
@overload
def get_noxpaths_rates(
    reactor: None = ...,
    mech: str = ...,
    *,
    gas: ct.Solution,
    volume: float,
    bulk: bool = ...,
    minval: float = ...,
) -> dict[NOxPath, float]: ...
def get_noxpaths_rates(
    reactor: ct.Reactor | None = None,
    mech: str = "",
    *,
    gas: ct.Solution | None = None,
    volume: float | None = None,
    bulk: bool = False,
    minval: float = 0.0,
) -> dict[NOxPath, float]:
    """
    Get the NOx rates per pathway for a given reactor.
    The rates are calculated as the net rate of N2 consumption per pathway.

    Parameters
    ----------
    reactor : ct.Reactor
        The reactor to get the NOx rates from.
    mech : str
        The mechanism name to use for the NOx pathways.

    bulk : bool, default False
        If True, returns the rate in kmol/s rather than kmol/m³/s.

    Returns
    -------
    dict[NOxPath, float]
        A dictionary mapping each NOx pathway to its corresponding rate.
        Rates are given in kmol/m³/s unless `bulk` is True, in which case they are in kmol/s.
    """
    if mech not in MECH_TO_NOPATHS:
        raise ValueError(f"Mechanism {mech} not supported for NOx pathways.")
    if gas is None:
        if reactor is None:
            raise ValueError("Either reactor or gas must be provided.")
        gas = reactor.phase
    if volume is None:
        if bulk:
            if reactor is None:
                raise ValueError("Either reactor or volume must be provided.")
            vol_mult = reactor.volume
        else:
            vol_mult = 1.0
    else:
        vol_mult = volume if bulk else 1.0

    nox_rates: dict[NOxPath, float] = {}
    net_rates = gas.net_rates_of_progress.flat  # flat for type checking
    reactions = gas.reactions()
    for path, rindices in MECH_TO_NOPATHS[mech].items():
        # positive if N2 is in reactants => being consumed (i.e. NOx will be produced)
        rate = sum(net_rates[ridx] * (1 if "N2" in reactions[ridx].reactants else -1) for ridx in rindices)
        if abs(rate) <= minval:
            continue

        nox_rates[path] = rate * vol_mult

    return nox_rates


def set_noxrates_units(
    noxrates_kmols: dict[NOxPath, float],
    *,
    unit_out: Literal["rates", "fraction", "total"] = "fraction",
    res_time: float | None = None,
) -> dict[NOxPath, float]:
    if unit_out == "rates":
        return noxrates_kmols  # already in kmol/s

    if unit_out == "fraction":
        total_rate = sum(noxrates_kmols.values())
        return {path: (rate / total_rate if total_rate != 0 else 0.0) for path, rate in noxrates_kmols.items()}

    if unit_out == "total":
        if res_time is None:
            raise ValueError("res_time must be provided for unit_out='total'")
        return {path: rate * res_time for path, rate in noxrates_kmols.items()}  # kmol

    raise ValueError(f"Invalid unit_out value: {unit_out}. Must be one of 'rates', 'fraction', or 'total'.")


def _reactor_mass(reactor: ct.Reactor) -> float:
    """
    Get the total mass of a reactor, including the liquid mass if it has a spray.

    Parameters
    ----------
    reactor : ct.Reactor
        The reactor to get the mass from.

    Returns
    -------
    float
        The total mass of the reactor in kg.
    """
    mass = reactor.mass  # gas mass
    if isinstance(reactor, SprayReactorBase):
        mass += reactor.spray.mliq_tot  # add liquid mass if spray
    return mass


def crn_net_nox_rates(
    crn: CRN_HOPE,
    *,
    mechanism: str | None = None,
    unit_out: Literal["rates", "fraction", "total"] = "fraction",
    kmol: bool = False,
    minval: float = 0.0,
    filter_method: Callable[[CRN_PSR], bool] | None = None,
) -> dict[NOxPath, float]:
    """
    Get the net NOx rates per pathway for a given CRN_HOPE object.
    The rates are calculated as the net rate of N2 consumption per pathway.

    Parameters
    ----------
    crn : CRN_HOPE
        The CRN_HOPE object to get the NOx rates from.
    unit_out : {"rates", "fraction", "total"}, default "fraction"
        The unit of the output rates. `"fraction"` will return the rates as a fraction of the total NOx rate.
        `"rates"` and `"total"` both return the total NOx values, in kmol/s for `rates` and as `kmol` for `total`.
        For the latter case, the residence time is estimated as the total volume of all reactors divided by
        the total mass flow rate.
    kmol : bool, default False
        If True, the rates are returned in kmol/s. If False, they are in mol/s.
        Equivalent logic applied to the other units.
    minval : float, default 0.0
        Minimum value for the rates. Rates below this value will be set to 0.0.

    Returns
    -------
    dict[NOxPath, float]
        A dictionary mapping each NOx pathway to its corresponding rate.
        Rates are given in kmol/s.
    """
    nox_rates: dict[NOxPath, float] = {}
    mechanism = mechanism or crn.inlet_params.mechanism
    if mechanism is None:
        raise ValueError("Mechanism not available from CRN object, must be provided as parameter.")

    mult = 1 if kmol else 1000  # convert to mol/s if not kmol
    for reactor in crn.reactors:
        if filter_method is not None and not filter_method(reactor):
            continue
        reactor_rates = get_noxpaths_rates(reactor.reactor, mechanism, bulk=True, minval=minval)
        for path, rate in reactor_rates.items():
            nox_rates[path] = nox_rates.get(path, 0.0) + (rate * mult)  # immediately convert to mol if needed

    # kg / (kg/s) => s
    res_time = sum(_reactor_mass(r.reactor) for r in crn.reactors) / crn.inlet_params["mdot_overall"]

    return set_noxrates_units(nox_rates, unit_out=unit_out, res_time=res_time)
