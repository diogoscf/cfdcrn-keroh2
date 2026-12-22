import math
from typing import Literal, overload

import numpy as np

from CFDCRN_KeroH2.CRN.layout import CRN_PSR
from CFDCRN_KeroH2.CRN.spray_reactors import SprayReactorBase
from CFDCRN_KeroH2.postprocessing.known_data import recirc_reactors
from CFDCRN_KeroH2.postprocessing.util import get_cfd_conditions
from CFDCRN_KeroH2.util import logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import cantera as ct

    from CFDCRN_KeroH2.CRN import CRN_HOPE
    from CFDCRN_KeroH2.CRN.layout import CRN_PFR, ReactorParams

    type PFR_data_callable = Callable[[CRN_PFR, Callable[[ct.Reactor], float]], float]

    type KnownPFRMethod = Literal["sum", "min", "max", "product", "gasmass_avg", "volume_avg", "first", "last"]

_known_pfr_methods: dict[KnownPFRMethod, PFR_data_callable] = {
    "sum": lambda pfr, data_callable: sum(data_callable(psr.reactor) for psr in pfr.component_psrs),
    "min": lambda pfr, data_callable: min(data_callable(psr.reactor) for psr in pfr.component_psrs),
    "max": lambda pfr, data_callable: max(data_callable(psr.reactor) for psr in pfr.component_psrs),
    "product": lambda pfr, data_callable: math.prod(data_callable(psr.reactor) for psr in pfr.component_psrs),
    "gasmass_avg": lambda pfr, data_callable: (
        sum(data_callable(psr.reactor) * psr.reactor.mass for psr in pfr.component_psrs)
        / sum(psr.reactor.mass for psr in pfr.component_psrs)
    ),
    "volume_avg": lambda pfr, data_callable: (
        sum(data_callable(psr.reactor) * psr.volume for psr in pfr.component_psrs)
        / sum(psr.volume for psr in pfr.component_psrs)
    ),
    "first": lambda pfr, data_callable: data_callable(pfr.component_psrs[0].reactor),
    "last": lambda pfr, data_callable: data_callable(pfr.component_psrs[-1].reactor),
}


def _filter_mainpath_for_conditions(crnmodel: CRN_HOPE) -> Callable[[CRN_PSR | CRN_PFR], bool]:
    """
    Returns a filter function that checks if a reactor's conditions match the given conditions.
    """

    solver, hps, _ = get_cfd_conditions(crnmodel.layout.name)
    recircs = recirc_reactors.get(solver, {}).get(f"{hps:.2f}", ())

    def filter_fc(reactor: CRN_PSR | CRN_PFR) -> bool:
        return reactor.name not in recircs

    return filter_fc


def get_phase_attr_fc(attr: str) -> Callable[[ct.Reactor], float]:
    """
    Returns a callable that takes a Cantera reactor and returns the value of the specified attribute of its phase.

    Parameters
    ----------
    attr : str
        The name of the attribute to retrieve from the reactor's phase.

    Returns
    -------
    (ct.Reactor) -> float
        A function that takes a Cantera reactor and returns the value of the specified attribute of its phase.
    """

    def _fc(reactor: ct.Reactor) -> float:
        if not hasattr(reactor.phase, attr):
            raise AttributeError(f"Reactor phase does not have attribute '{attr}'")
        val: object = getattr(reactor.phase, attr)
        if not isinstance(val, (int, float)):
            raise TypeError(f"Attribute '{attr}' of reactor phase is not a float or int")
        return val

    return _fc


def psr_at_ax(ax: float, crnmodel: CRN_HOPE) -> PFR_data_callable:
    pfrs_to_minmaxx: dict[CRN_PFR, tuple[float, float]] = {}
    for rp, psr_or_pfr in crnmodel.layout.name_to_reactor_map.values():
        if isinstance(psr_or_pfr, CRN_PSR):
            continue
        bounding_xs = [p.bounding_box[0] for p in rp.polys]
        minx = min(minmax[0] for minmax in bounding_xs)
        maxx = max(minmax[1] for minmax in bounding_xs)
        pfrs_to_minmaxx[psr_or_pfr] = (minx, maxx)

    def pfr_data_at_axval(pfr: CRN_PFR, data_callable: Callable[[ct.Reactor], float]) -> float:
        minx, maxx = pfrs_to_minmaxx[pfr]
        if not (minx <= ax <= maxx):
            raise ValueError(f"PFR {pfr.name} not located at axial position {ax}.")
        psridx = math.floor((ax - minx) / (maxx - minx) * (len(pfr.component_psrs)))
        if psridx == len(pfr.component_psrs):
            psridx = -1  # if ax is exactly at maxx, use the last PSR

        return data_callable(pfr.component_psrs[psridx].reactor)

    return pfr_data_at_axval


def data_per_region(
    crnmodel: CRN_HOPE,
    data_callable: Callable[[ct.Reactor], float],
    *,
    pfr_method: KnownPFRMethod | PFR_data_callable = "sum",
    filter_method: Callable[[CRN_PSR | CRN_PFR], bool] | None = None,
) -> dict[str, tuple[ReactorParams, CRN_PSR | CRN_PFR, float]]:
    """
    Get a mapping of reactor names to the average value of a given data field in that reactor.
    This considers reactors as top-level PFRs or PSRs, not the PSR components of PFRs
    """
    name_to_reactor_map = crnmodel.layout.name_to_reactor_map
    data_per_region: dict[str, tuple[ReactorParams, CRN_PSR | CRN_PFR, float]] = {}
    combine_psrs = pfr_method if callable(pfr_method) else _known_pfr_methods[pfr_method]

    for rname, (rparams, psr_or_pfr) in name_to_reactor_map.items():
        if filter_method is not None and not filter_method(psr_or_pfr):
            continue
        if isinstance(psr_or_pfr, CRN_PSR):
            data_per_region[rname] = (rparams, psr_or_pfr, data_callable(psr_or_pfr.reactor))
        else:
            data_per_region[rname] = (rparams, psr_or_pfr, combine_psrs(psr_or_pfr, data_callable))

    return data_per_region


@overload
def get_evap_rates(
    crnmodel: CRN_HOPE, *, asratio: bool = ..., include_per_bin: Literal[True] = ..., volumetric: bool = ...
) -> dict[str, tuple[ReactorParams, CRN_PSR | CRN_PFR, tuple[float, list[float]]]]: ...
@overload
def get_evap_rates(
    crnmodel: CRN_HOPE, *, asratio: bool = ..., include_per_bin: Literal[False] = ..., volumetric: bool = ...
) -> dict[str, tuple[ReactorParams, CRN_PSR | CRN_PFR, float]]: ...
def get_evap_rates(
    crnmodel: CRN_HOPE, *, asratio: bool = False, include_per_bin: bool = False, volumetric: bool = False
) -> Mapping[str, tuple[ReactorParams, CRN_PSR | CRN_PFR, tuple[float, list[float]] | float]]:

    def filter_spray(reactor: CRN_PSR | CRN_PFR) -> bool:
        if isinstance(reactor, CRN_PSR):
            return isinstance(reactor.reactor, SprayReactorBase)
        return all(isinstance(psr.reactor, SprayReactorBase) for psr in reactor.component_psrs)

    divisor_tot: Callable[[ct.Reactor], float]
    divisor_bin: Callable[[ct.Reactor], float]
    divisor_tot, divisor_bin = lambda _r: 1.0, lambda _r: 1.0

    first_spray_reactor = next((r.reactor for r in crnmodel.reactors if isinstance(r.reactor, SprayReactorBase)), None)
    Nbins = first_spray_reactor.spray.N_bins if first_spray_reactor is not None else 1

    if asratio and volumetric:
        logtools.warn("asratio and volumetric are both True. Using asratio (volumetric ignored).")
    if asratio:
        total_evap = crnmodel.inlet_params["mdot_kero"]  # total kerosene mass flow rate
        divisor_tot, divisor_bin = lambda _r: total_evap, lambda _r: total_evap / Nbins
    elif volumetric:

        def divisor_volume(r: ct.Reactor) -> float:
            return r.volume

        divisor_tot, divisor_bin = divisor_volume, divisor_volume

    evap_rates_tot = data_per_region(
        crnmodel,
        lambda r: sum(r.mvQ()[1]) / divisor_tot(r) if isinstance(r, SprayReactorBase) else 0,
        filter_method=filter_spray,
    )
    if include_per_bin:

        def evap_fc_ith(i: int) -> Callable[[ct.Reactor], float]:
            return lambda r: r.mvQ()[1][i] / divisor_bin(r) if isinstance(r, SprayReactorBase) else 0.0

        per_bin = [data_per_region(crnmodel, evap_fc_ith(i), filter_method=filter_spray) for i in range(Nbins)]
        evap_rates_dict = {}
        for rname, (rparams, psr_or_pfr, evap_tot) in evap_rates_tot.items():
            evap_per_bin = [per_bin[i][rname][2] for i in range(Nbins)]
            evap_rates_dict[rname] = (rparams, psr_or_pfr, (evap_tot, evap_per_bin))
        return evap_rates_dict

    return evap_rates_tot


def reactors_at_ax(crnmodel: CRN_HOPE, ax: float) -> dict[str, tuple[ReactorParams, CRN_PSR | CRN_PFR, float]]:
    """
    Get a mapping of reactor names to the value of a given data field at a given axial position in that reactor.
    This considers reactors as top-level PFRs or PSRs, not the PSR components of PFRs

    Parameters
    ----------
    crnmodel : CRN_HOPE
        The CRN model to analyse.
    ax : float
        The axial position to consider.

    Returns
    -------
    dict like: {str: (ReactorParams, CRN_PSR | CRN_PFR, float)}
        A dictionary mapping reactor names to a tuple of reactor parameters, the reactor object,
        and the width of the reactor at the given axial position, for all reactors present at that position.
    """
    name_to_reactor_map = crnmodel.layout.name_to_reactor_map
    rdict: dict[str, tuple[ReactorParams, CRN_PSR | CRN_PFR, float]] = {}
    for rname, (rparams, psr_or_pfr) in name_to_reactor_map.items():
        polys = rparams.polys
        width = 0.0
        for p in polys:
            if p.bounding_box[0][0] <= ax <= p.bounding_box[0][1]:
                uc, lc = p.chain_arrs
                width += np.interp(ax, uc[:, 0], uc[:, 1]) - np.interp(ax, lc[:, 0], lc[:, 1])
                break

        if width > 0.0:
            rdict[rname] = (rparams, psr_or_pfr, width)

    return rdict


def data_at_axval(
    crnmodel: CRN_HOPE,
    data_callable: Callable[[ct.Reactor], float],
    ax: float,
    *,
    avg_method: Literal["width_avg", "sum"] = "width_avg",
    pfr_method: KnownPFRMethod | PFR_data_callable | None = None,
    filter_method: Callable[[CRN_PSR | CRN_PFR], bool] | Literal["mainpath_only"] | None = None,
) -> float:
    """
    Get the average value of a given data field at a given axial position in the CRN model.

    Parameters
    ----------
    crnmodel : CRN_HOPE
        The CRN model to analyse.
    data_callable : (ct.Reactor) -> float
        A callable that takes a Cantera reactor and returns the value of the data field to be averaged.
    ax : float
        The axial position to consider.

    avg_method : {"width_avg", "sum"}, default "width_avg"
        Average method to use for the data field.
        "width_avg" will weight the data by the width of the reactor at the given axial position.
        "sum" will simply sum the data values at the given axial position, ignoring relative sizes.
    pfr_method : (PFR, (ct.Reactor) -> float) -> float or str (`KnownPFRMethod`), optional
        Method to use for combining the data from the PSRs in a PFR.
        If None, tries to determine which PSR within the PFR is at the given axial position and uses that PSR's value.
    filter_method : (CRN_PSR | CRN_PFR) -> bool, optional
        A callable that takes a reactor and returns a boolean indicating whether to include it in the average.
        If None, all reactors are included.

    Returns
    -------
    float
        The average value of the data field at the given axial position, according to the specified averaging method.
    """
    reactors_at_axval = reactors_at_ax(crnmodel, ax)
    if not reactors_at_axval:
        raise ValueError(f"No reactors found at axial position {ax}.")

    if pfr_method is None:
        pfr_method = psr_at_ax(ax, crnmodel)
    elif not callable(pfr_method):
        pfr_method = _known_pfr_methods[pfr_method]

    values_sum = 0.0
    total_width = 0.0
    if filter_method == "mainpath_only":
        filter_method = _filter_mainpath_for_conditions(crnmodel)

    for _, psr_or_pfr, width in reactors_at_axval.values():
        total_width += width
        if filter_method is not None and not filter_method(psr_or_pfr):
            continue
        if isinstance(psr_or_pfr, CRN_PSR):
            val = data_callable(psr_or_pfr.reactor)
        else:
            val = pfr_method(psr_or_pfr, data_callable)  # ensure that the PFR is valid at this axial position

        if avg_method == "sum":
            values_sum += val
        elif avg_method == "width_avg":
            values_sum += val * width

    if avg_method == "width_avg":
        return values_sum / total_width if total_width > 0.0 else 0.0
    if avg_method == "sum":
        return values_sum

    raise ValueError(f"Unknown integral_method: {avg_method}")


def flame_length(crn: CRN_HOPE, minhrr: float = 1e6) -> float:
    maxx = 0.0
    for rp, _, val in data_per_region(crn, lambda r: r.phase.heat_release_rate, pfr_method="volume_avg").values():
        if val > minhrr and (x := max(p.vtx_arr[:, 0].max() for p in rp.polys)) > maxx:
            maxx = x
    return maxx


def weighted_flamepos(crn: CRN_HOPE, minhrr: float = 1e6) -> tuple[float, float]:
    xvals: list[float] = []
    yvals: list[float] = []
    hrr_vals: list[float] = []
    for rp, _, val in data_per_region(crn, lambda r: r.phase.heat_release_rate, pfr_method="volume_avg").values():
        if val > minhrr:
            centroids = [p.centroid() for p in rp.polys]
            areas = [p.area() for p in rp.polys]
            xvals.append(sum(centroid.x * area for centroid, area in zip(centroids, areas, strict=True)) / sum(areas))
            yvals.append(sum(centroid.y * area for centroid, area in zip(centroids, areas, strict=True)) / sum(areas))
            hrr_vals.append(val)
    hrr_tot = sum(hrr_vals)
    xc = sum(x * hrr for x, hrr in zip(xvals, hrr_vals, strict=True)) / hrr_tot if hrr_vals else 0.0
    yc = sum(y * hrr for y, hrr in zip(yvals, hrr_vals, strict=True)) / hrr_tot if hrr_vals else 0.0
    return xc, yc


def peak_loc(
    crn: CRN_HOPE,
    data_callable: Callable[[ct.Reactor], float] | str,
    *,
    pfr_method: KnownPFRMethod | PFR_data_callable = "gasmass_avg",
) -> tuple[float, float]:
    xloc, yloc = 0.0, 0.0
    max_val = 0.0
    data_callable = get_phase_attr_fc(data_callable) if isinstance(data_callable, str) else data_callable
    for rp, _, val in data_per_region(crn, data_callable, pfr_method=pfr_method).values():
        if val > max_val:
            max_val = val
            centroids = [p.centroid() for p in rp.polys]
            areas = [p.area() for p in rp.polys]
            xloc = sum(centroid.x * area for centroid, area in zip(centroids, areas, strict=True)) / sum(areas)
            yloc = sum(centroid.y * area for centroid, area in zip(centroids, areas, strict=True)) / sum(areas)
    return xloc, yloc


def peak_spray_loc(
    crn: CRN_HOPE,
    data_callable: Callable[[SprayReactorBase], float],
    *,
    pfr_method: KnownPFRMethod | PFR_data_callable = "gasmass_avg",
) -> tuple[float, float]:
    def _allreactor_callable(r: ct.Reactor) -> float:
        if isinstance(r, SprayReactorBase):
            return data_callable(r)
        return float("-inf")  # nothing can be smaller!

    return peak_loc(crn, _allreactor_callable, pfr_method=pfr_method)


def peak_hrr_loc(crn: CRN_HOPE) -> tuple[float, float]:
    return peak_loc(crn, lambda r: r.phase.heat_release_rate, pfr_method="volume_avg")
