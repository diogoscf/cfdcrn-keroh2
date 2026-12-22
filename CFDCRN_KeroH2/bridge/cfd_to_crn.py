from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

import numpy as np

from CFDCRN_KeroH2.bridge.defaults import DEFAULT_LAYOUTS_PARAMS
from CFDCRN_KeroH2.bridge.mod_layout import consistent_mass_flows, set_inlets_outlets
from CFDCRN_KeroH2.bridge.util import crn_layout_name
from CFDCRN_KeroH2.CFD import CFDData, clustering
from CFDCRN_KeroH2.CRN import CRN_inlet_params, CRN_layout, ReactorParams
from CFDCRN_KeroH2.CRN.spray_reactors import SprayReactorBase, spray_reactor_map
from CFDCRN_KeroH2.util import config, geometry, logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Literal, TypeIs, Unpack

    from typing_extensions import TypedDict  # such that closed= is supported

    from CFDCRN_KeroH2.bridge.mod_layout import InletIdxTypes
    from CFDCRN_KeroH2.CRN.layout import InletReservoirNames, LiqInletNames
    from CFDCRN_KeroH2.util.types import AvailableSprayReactors, IntType

    type RecombineClustersType = Sequence[Sequence[int | str]] | Mapping[str, Sequence[int | str]] | Sequence[int | str]

    class LayoutFromCFD_Kwargs(TypedDict, total=False):
        # solve_energy: bool  =>  we use a separate keyword argument for it!
        polys: Iterable[geometry.MonotoneXPoly] | None
        mf_factor: float | None
        single_flow_pairs: bool | Collection[tuple[int | str, int | str]] | Literal["gas_pairs", "ifsame_dir"] | None
        no_flow_pairs: Collection[tuple[int | str, int | str]] | None
        min_f_threshold: float | None
        relative_threshold: float | None
        ensure_consistent_massflows: bool | None
        force_spray_reactors: bool | Collection[int | str] | None
        force_non_spray_reactors: bool | Collection[int | str] | None
        N_spray_bins: int | None
        inlet_idxs: dict[InletReservoirNames, InletIdxTypes] | None
        inj_spray_idxs: dict[LiqInletNames, InletIdxTypes] | None
        outlet_idx: InletIdxTypes | None
        pfrs: Iterable[int | str] | Iterable[tuple[int | str, int | None]] | None
        recombine_clusters: RecombineClustersType | None
        mf_conn_rgt_threshold: float | None
        layout_name: str | None

    # kwargs actually passed to _layout_from_cfd, with None values filtered out
    class Adjusted_LayoutFromCFD_Kwargs(TypedDict, total=False):
        # solve_energy: bool  =>  we use a separate keyword argument for it!
        polys: Iterable[geometry.MonotoneXPoly]
        mf_factor: float
        single_flow_pairs: bool | Collection[tuple[int | str, int | str]] | Literal["gas_pairs", "ifsame_dir"]
        no_flow_pairs: Collection[tuple[int | str, int | str]]
        min_f_threshold: float
        relative_threshold: float
        ensure_consistent_massflows: bool
        force_spray_reactors: bool | Collection[int | str]
        force_non_spray_reactors: bool | Collection[int | str]
        N_spray_bins: int
        inlet_idxs: dict[InletReservoirNames, InletIdxTypes]
        inj_spray_idxs: dict[LiqInletNames, InletIdxTypes]
        outlet_idx: InletIdxTypes
        pfrs: Iterable[int | str] | Iterable[tuple[int | str, int | None]]
        recombine_clusters: RecombineClustersType
        mf_conn_rgt_threshold: float
        layout_name: str

    # this is a pain to maintain
    # probably much easier if https://github.com/python/mypy/issues/16821 gets fixed
    type Allowed_LayoutFromCFD_Kwargs = Literal[
        "mf_factor",
        "single_flow_pairs",
        "no_flow_pairs",
        "min_f_threshold",
        "relative_threshold",
        "ensure_consistent_massflows",
        "force_spray_reactors",
        "force_non_spray_reactors",
        "N_spray_bins",
        "inlet_idxs",
        "inj_spray_idxs",
        "outlet_idx",
        "pfrs",
        "recombine_clusters",
        "mf_conn_rgt_threshold",
    ]

    # can be a real function if https://github.com/python/mypy/issues/12535 gets fixed maybe
    def _is_valid_kwarg(_k: str) -> TypeIs[Allowed_LayoutFromCFD_Kwargs]:
        logtools.warn("This function should not be called at runtime, only for type checking")
        return True


def _combine_kwargs_with_default(
    user_kwargs: LayoutFromCFD_Kwargs, default_kwargs: LayoutFromCFD_Kwargs
) -> Adjusted_LayoutFromCFD_Kwargs:
    combined_kwargs: Adjusted_LayoutFromCFD_Kwargs = {}
    for k in default_kwargs | user_kwargs:
        if TYPE_CHECKING:
            assert _is_valid_kwarg(k)
        if (v := user_kwargs.get(k)) is not None or (v := default_kwargs.get(k)) is not None:
            combined_kwargs[k] = v

    return combined_kwargs


@logtools.logcompletion
def layout_from_cfd(
    cfddata: CFDData,
    inlet_params: CRN_inlet_params,
    *,
    solve_energy: bool = True,
    **kwargs: Unpack[LayoutFromCFD_Kwargs],
) -> CRN_layout:
    """
    Generate a CRN layout from CFD data.

    Parameters
    ---------
    cfddata : CFDData
        The CFD data object.
    polys : Iterable of geometry.MonotonePoly
        The polygons that define the boundaries of the CRN layout.
    inlet_params : CRN_inlet_params
        The inlet parameters for the CRN layout.

    mf_factor : float, optional
        The mass flow factor to multiply the mass flow rates by.
        This is to account for CFD data of only slices of the plane (e.g. RANS cases are usually 60deg only).
        By default, value from `cfddata.mult_factor_to_full` (1 for SBES and 6 for RANS).
    solve_energy : bool, default True
        Whether to solve the energy equation in the CRN, will be a parameter of the layout object.

    single_flow_pairs : bool or collection of tuple of int
        Whether to only use one flow rate per connection (i.e. pos-neg).
        By default, reactors can have flows in both directions to account for recirculation.
        Single flow pairs can lead to faster convergence, but are only accurate if
        the clusters are chosen such that there is no bi-directional flow.
        Specific pairs of clusters can be specified to be single flow pairs by providing a
        collection of tuples of cluster index pairs.
    no_flow_pairs : collection of tuple of int
        Pairs of clusters that should have no flow between them.
    min_f_threshold : float, default 1e-6
        The threshold for the minimum mass flow rate between two clusters.
        If a flow rate is below this, it is clipped to 0.
    relative_threshold : float or None, default 50
        Ratio between the positive and negative flow rates beyond which the smaller is clipped to 0.
        Note that the remaining flow rate is set to the *total flow rate*, ensuring consistency.
        This is in addition to `min_f_threshold`, and only relevant it `single_flow_pairs` is False.
        If None, no threshold between pos and neg is applied

    ensure_consistent_massflows : bool, default True
        Ensure that the total mass flow rate is consistent between the reactors.
        This uses the `consistent_mass_flows` function to adjust the flow rates to ensure mass conservation.

    force_spray_reactors or collection of int : bool, default False
        If True, all reactors will be spray reactors, regardless of the inlet parameters.
        If a collection, only the reactors with those indices will be forced as spray reactors.
        By default, spray reactors are only used if the inlet parameters indicate a spray (HPS != 1.0).
        Some reactors may still be forced to spray if this option is not provided,
        depending on default params for a given case.
    force_non_spray_reactors : bool, optional
        If True, all reactors will be non-spray reactors, regardless of the inlet parameters.
        If a collection, only the reactors with those indices will be forced as non-spray reactors.
        Cannot overlap with `force_spray_reactors`
        (i.e. error if either is True and the other is not False, or both are collections with common indices).
        Some reactors may still be forced to non-spray if this option is not provided,
        depending on default params for a given case.
    N_spray_bins : int or None, default None
        The number of bins to use for spray reactors.
        By default, uses the value in `config.DEFAULT_N_SPRAY_BINS`.
    liq_mass_threshold : float, default 1e-5
        The threshold for the minimum liquid mass fraction in a spray reactor.
        If `m_liquid / m_gas < liq_mass_threshold`, the reactor will be treated as a non-spray reactor.
        Only relevant if neither `force_spray_reactors` nor `force_non_spray_reactors` are True,
        and the inlet parameters indicate a spray.

    inlet_idxs : dict[str, int], optional
        A dictionary mapping inlet types to their corresponding reactor indices.
        The keys must be valid inlet reservoir name.
        By default, tries to use the default inlet/outlet layout for the given HPS.
        Required if no default for that HPS.
        Note that the indexes refer to the reactors in the layout, i.e. AFTER clustering and recombination,
        but ignoring any extra reactors to represent PFRs.
    inj_spray_idxs : dict[str, int], optional
        A dictionary mapping spray injector types to their corresponding reactor indices.
        The keys must be valid liquid injector names.
        By default, tries to use the default inlet/outlet layout for the given HPS.
        Required if no default for that HPS.
        Note that the indexes refer to the reactors in the layout, i.e. AFTER clustering and recombination,
        but ignoring any extra reactors to represent PFRs.
    outlet_idx : int, optional
        The index of the reactor connected to the outlet.
        By default, tries to use the default inlet/outlet layout for the given HPS.
        Required if no default for that HPS.
        Note that the indexes refer to the reactors in the layout, i.e. AFTER clustering and recombination,
        but ignoring any extra reactors to represent PFRs.

    pfrs: iterable of int or iterable of tuple of (int, int or None), optional
        List of reactor indices to be converted to PFRs.
        Each entry identifies the index of a PFR, and the number of components to be used for the PFR.
        If an iterable of only integers is provided, the number of components in each PFR will be set to
        `config.DEFAULT_PFR_N_COMPONENTS`.
        This number will also be used if tuples are provided but the second element is None.

    recombine_clusters : Sequence of Sequence of int or Sequence of int, optional
        List of lists of cluster indices to recombine into a single cluster.
        If a single list of indices is provided, it will be treated as a single group to recombine.
        If an empty list is provided, no recombination will be performed.
        Note than when recombining clusters, indices for other parameters
        (namely, `inlet_gas_idx`, `inj_spray_idx`, `outlet_idx`, `single_flow_pairs`, and `no_flow_pairs`)
        must match the NEW indices of the recombined clusters, as they will be shifted after recombination.
        The new clusters are placed in order where the first cluster in the list of indices is located,
        and the rest are removed from the list of clusters.

    tot_var_spray : {"m_liquid", "N_droplets"}, optional
        The variable describing the total liquid state of a (spray) reactor.
        Only relevant if `force_spray_reactors` is True or the inlet parameters indicate a spray.
        By default, will use the value in `config.DEFAULT_SPRAY_REACTOR_TYPE`.

    Returns
    -------
    CRN_layout
        The CRN layout object based on the cfd data provided.
    """
    default_params = DEFAULT_LAYOUTS_PARAMS.get(cfddata.model, {}).get(f"{inlet_params['HPS']:.2f}")
    adjusted_kwargs = _combine_kwargs_with_default(kwargs, default_params or {})

    if not all(k in adjusted_kwargs for k in ("inlet_idxs", "inj_spray_idxs", "outlet_idx")):
        raise ValueError(
            f"No default inlet/outlet layout for HPS={inlet_params['HPS']:.2f}. "
            "inlet_idxs, inj_spray_idxs, and outlet_idx must thus be explicitly provided."
        )

    return _layout_from_cfd(cfddata, inlet_params, solve_energy=solve_energy, **adjusted_kwargs)


def get_intidx_fc(
    cltd_regions: list[clustering.ClusteredRegion], conv_regions: Mapping[str, str] = {}
) -> Callable[[IntType | str], int]:
    name_idx_map = {rg.name: i for i, rg in enumerate(cltd_regions)}
    for old_rgname, new_rgname in conv_regions.items():
        name_idx_map[old_rgname] = name_idx_map[new_rgname]  # map any names from the old regions to the new regions

    def intidx(origidx: str | IntType) -> int:
        return name_idx_map[origidx] if isinstance(origidx, str) else int(origidx)

    return intidx


def _layout_from_cfd(
    cfddata: CFDData,
    inlet_params: CRN_inlet_params,
    *,  # pass all remaining arguments as keyword arguments
    polys: Iterable[geometry.MonotoneXPoly] | None = None,
    inlet_idxs: dict[InletReservoirNames, InletIdxTypes],
    inj_spray_idxs: dict[LiqInletNames, InletIdxTypes],
    outlet_idx: InletIdxTypes,
    mf_factor: float | None = None,
    solve_energy: bool = True,
    single_flow_pairs: bool | Collection[tuple[int | str, int | str]] | Literal["gas_pairs", "ifsame_dir"] = False,
    no_flow_pairs: Collection[tuple[int | str, int | str]] = (),
    min_f_threshold: float = 1e-6,
    relative_threshold: float | None = 50,
    ensure_consistent_massflows: bool = True,
    force_spray_reactors: bool | Collection[int | str] = False,
    force_non_spray_reactors: bool | Collection[int | str] = False,
    N_spray_bins: int | None = None,
    liq_mass_threshold: float = 5e-6,
    pfrs: Iterable[int | str] | Iterable[tuple[int | str, int | None]] = (),
    recombine_clusters: RecombineClustersType = (),
    tot_var_spray: AvailableSprayReactors | None = None,
    mf_conn_rgt_threshold: float | None = None,
    layout_name: str | None = None,
) -> CRN_layout:
    t_counter = logtools.get_time()

    cltd_regions = clustering.cluster_from_polys(cfddata, polys=polys)
    intidx_fc = get_intidx_fc(cltd_regions)
    if len(recombine_clusters) != 0:
        cltd_regions, intidx_fc = _combine_clusters_from_list(
            cfddata, cltd_regions, recombine_clusters, intidx_fc=intidx_fc
        )

    t_counter = logtools.logtime(t_counter, "Clustering took {:.4f}s")
    logtools.log()  # add blank line

    # both following: the latter is True if bool and True, or if collection with at least one element
    force_all_spray_but_some_nospray = force_spray_reactors is True and force_non_spray_reactors
    force_all_nospray_but_some_spray = force_non_spray_reactors is True and force_spray_reactors
    idx_in_both = (
        not isinstance(force_spray_reactors, bool)
        and not isinstance(force_non_spray_reactors, bool)
        and set(force_spray_reactors).intersection(set(force_non_spray_reactors))
    )
    if force_all_spray_but_some_nospray or force_all_nospray_but_some_spray or idx_in_both:
        raise ValueError(
            "Cannot set both `force_spray_reactors` and `force_non_spray_reactors` to True for the same reactor(s)."
            f"Currently, {force_spray_reactors=}, {force_non_spray_reactors=}"
        )

    force_spray_per_reactor: defaultdict[int, bool | None] = defaultdict(lambda: None)
    # note that using defaultdict and then checking overwriting some parts may seem like
    # force_spray_(non_)reactors can be overriden by the other, but the above check ensures that this cannot happen
    # so it is safe to use defaultdict here
    # the only overwrite will happen for the inlet_params.h2_only or no inj spray cases, where we want it anyways
    if force_spray_reactors is True:
        force_spray_per_reactor = defaultdict(lambda: True)
    elif force_non_spray_reactors is True or inlet_params.h2_only or not inj_spray_idxs:
        force_spray_per_reactor = defaultdict(lambda: False)  # all reactors are non-spray by default

    if not isinstance(force_spray_reactors, bool):
        for idx in force_spray_reactors:
            force_spray_per_reactor[intidx_fc(idx)] = True
    if not isinstance(force_non_spray_reactors, bool):
        for idx in force_non_spray_reactors:
            force_spray_per_reactor[intidx_fc(idx)] = False

    pfr_components = {
        (intidx_fc(x) if isinstance(x, (int, str)) else intidx_fc(x[0])): (
            None if (isinstance(x, (int, str)) or x[1] is None) else x[1]
        )
        for x in pfrs
    }

    spray_reactor_cls = spray_reactor_map[tot_var_spray or config.DEFAULT_SPRAY_REACTOR_TYPE]
    reactors = tuple(
        _create_reactor_from_cluster(
            rg,
            solve_energy=solve_energy,
            pfr_or_psr=pfr_components.get(i, "PSR"),  # None if PSR
            force_spray=force_spray_per_reactor[i],
            liq_mass_threshold=liq_mass_threshold,
            spray_reactor_cls=spray_reactor_cls,
            N_spray_bins=N_spray_bins,
        )
        for i, rg in enumerate(cltd_regions)
    )

    layout_name = layout_name or crn_layout_name(HPS=inlet_params["HPS"], cfd_solver=cfddata.model)
    layout = CRN_layout(reactors, name=layout_name)

    t_counter = logtools.logtime(t_counter, "Layout created in {:.4f}s", level=2)
    logtools.log(level=2)

    # need the renames so type is narrowed properly
    sing_flow_pairs: bool | Collection[tuple[int, int]] | Literal["ifsame_dir"]
    if single_flow_pairs == "gas_pairs":
        logtools.warn(
            "Cannot set single flow pairs to gas pairs only when loading from CFD, "
            "as it is not yet known which clusters are gas-only. Setting all flow pairs to bi-directional."
        )
        sing_flow_pairs = False
    elif single_flow_pairs == "ifsame_dir":
        sing_flow_pairs = "ifsame_dir"
    else:
        sing_flow_pairs = (
            {(intidx_fc(i), intidx_fc(j)) for i, j in single_flow_pairs}
            if not isinstance(single_flow_pairs, bool)
            else single_flow_pairs
        )

    nof_pairs = {(intidx_fc(i), intidx_fc(j)) for i, j in no_flow_pairs}
    force_nsp_reacs = (
        {intidx_fc(i) for i in force_non_spray_reactors}
        if not isinstance(force_non_spray_reactors, bool)
        else force_non_spray_reactors
    )

    _set_conn_massflows(
        layout,
        cltd_regions,
        # RANS data is 60deg only
        mf_factor=mf_factor if mf_factor is not None else cfddata.mult_factor_to_full,
        single_flow_pairs=sing_flow_pairs,
        no_flow_pairs=nof_pairs,
        min_f_threshold=min_f_threshold,
        relative_threshold=relative_threshold,
        mf_conn_rgt_threshold=mf_conn_rgt_threshold,
    )

    t_counter = logtools.logtime(t_counter, "Flow rate calculation took {:.4f}s")

    layout = set_inlets_outlets(
        layout,
        inlet_params,
        inlet_idxs=inlet_idxs,
        inj_spray_idxs=inj_spray_idxs,
        outlet_idx=outlet_idx,
        force_non_spray_reactors=force_nsp_reacs,
        intidx_fc=intidx_fc,
    )

    if ensure_consistent_massflows:
        consistent_mass_flows(layout, inplace=True)

    return layout


_threshold_hot_flow = 1000  # arbitrary threshold, not too important as only for initial condition


def _create_reactor_from_cluster(
    clustered_region: clustering.ClusteredRegion,
    *,
    solve_energy: bool,
    pfr_or_psr: Literal["PSR"] | int | None,
    force_spray: bool | None,
    liq_mass_threshold: float,
    N_spray_bins: int | None,
    spray_reactor_cls: type[SprayReactorBase],
) -> ReactorParams:
    """
    Create a ReactorParams object from a clustered CFD region.

    Parameters
    ----------
    clustered_region : clustering.ClusteredRegion
        The clustered region from which to create the reactor.
    solve_energy : bool
        Whether to solve the energy equation in the reactor.
    pfr_or_psr : "PSR" or int or None
        Whether the reactor is a PSR or PFR, and if a PFR, how many components it has.
        Specify "PSR" for a PSR, an integer for a PFR with a known number of components,
        or None for a PFR with an unknown number of components (will be determined by config default later).
    force_spray : bool or None
        If True, the reactor will be a spray reactor regardless of the inlet parameters.
        If False, the reactor will be a non-spray reactor regardless of the inlet parameters.
        If None, the reactor type will be determined based on the inlet parameters and the liquid mass fraction.
    liq_mass_threshold : float
        The threshold for the minimum liquid mass fraction in a spray reactor.
        If `m_liquid / m_gas < liq_mass_threshold`, the reactor will be treated as a non-spray reactor
        (unless `force_spray` is True).
    N_spray_bins : int | None
        The number of bins to use for spray reactors. If None, the default from config will be used.
    spray_reactor_cls : type[SprayReactorBase]
        The class of the spray reactor to use if the reactor is determined to be a spray reactor.

    Returns
    -------
    ReactorParams
        The reactor parameters object.
    """
    P, T = clustered_region.cluster.flowsol_gasmass_avg("P"), clustered_region.cluster.flowsol_gasmass_avg("T")
    spray_init_params: tuple[float, float, float] | tuple[None, None, None] = (None, None, None)
    try:
        spray_init_params, is_spray_reactor = _get_liq_properties(
            clustered_region, liq_mass_threshold=liq_mass_threshold, force_spray=force_spray
        )
    except KeyError:  # can use spray reactors even for non-spray CFD, so KeyError is possible here
        # if forcing spray reactors, then is_spray_reactor is True
        # if not forcing, or forcing non-spray, then is_spray_reactor is False
        is_spray_reactor = bool(force_spray)
        spray_init_params = (None, None, None)

    # if e.g. RANS, only a 60deg slice is simulated in CFD => multiply to get full
    volume = clustered_region.cluster.volume * clustered_region.cfd_data.mult_factor_to_full

    return ReactorParams(
        volume,
        rtype="PSR" if pfr_or_psr == "PSR" else "PFR",
        N_components=pfr_or_psr if isinstance(pfr_or_psr, int) else None,
        P_init=P,
        T_init=T,
        name=clustered_region.name,
        solve_energy=solve_energy,
        cold_flow=(_threshold_hot_flow > T),
        is_spray_reactor=is_spray_reactor,
        spray_init_params=spray_init_params,
        N_spray_bins=N_spray_bins,
        polys=clustered_region.polys_for_plot,
        reactor_cls=spray_reactor_cls if is_spray_reactor else None,  # None sets it to default reactor class
    )


_weirdhighliqtemp_min = 1500  # ignore avg temperatures above this => they are nonsensical, due to numerical error


def _get_liq_properties(
    clustered_region: clustering.ClusteredRegion,
    *,
    liq_mass_threshold: float,
    force_spray: bool | None,
) -> tuple[tuple[float, float, float] | tuple[None, None, None], bool]:
    """
    Get the liquid properties of a clustered region.

    If this is called for a non-spray case (e.g. HPS=1.0), a KeyError may be raised.
    It is expected that the caller handles such an error.

    Parameters
    ----------
    clustered_region : ClusteredRegion
        The clustered region to get the liquid properties from.
    liq_mass_threshold : float
        The threshold for the minimum liquid mass fraction in a spray reactor.
        If `m_liquid / m_gas < liq_mass_threshold`, the reactor will be treated as a non-spray reactor.
    force_spray : bool or None
        If True, `is_spray_reactor` is always True.
        If False, `is_spray_reactor` is always False.
        If None, the reactor type will be determined based on the inlet parameters and the liquid mass fraction.

    Returns
    -------
    tuple of (3x) float or None
        The initial liquid properties of the reactor, in the form (T_liq, m_liq, r_droplet).
        If the reactor is not a spray reactor, all values will be None.
    is_spray_reactor : bool
        Whether the reactor is a spray reactor or not.
    """
    if force_spray is False:
        return (None, None, None), False

    Np_arr = clustered_region.cluster.flowsol_arr("N_particles")
    if not Np_arr.sum() > 0:  # no particles => non-spray, unless force_spray is True
        return (None, None, None), bool(force_spray)

    m_liq = clustered_region.cluster.flowsol_sum("liq_mass")

    m_gas = clustered_region.cluster.flowsol_sum("gas_mass")
    if m_liq / m_gas < liq_mass_threshold and force_spray is None:
        return (None, None, None), False  # not enough liquid mass (and not forcing spray) => non-spray

    # weighted avg of T_liq using W=liq_concentration*cell_volume=m_liq
    T_liq = clustered_region.cluster.flowsol_weighted_avg("T_liq", "liq_mass")

    # SMD value = sum(D_i^3 * n_i) / sum(D_i^2 * n_i)
    smd_arr = clustered_region.cluster.flowsol_arr("SMD")
    r_droplet: float = (smd_arr**3 * Np_arr).sum() / (2 * (smd_arr**2 * Np_arr).sum())

    m_liq_full = m_liq * clustered_region.cfd_data.mult_factor_to_full  # e.g. RANS is only 60 deg
    spray_init_params = (T_liq, m_liq_full, r_droplet)

    # The T>hightemp check is to deal with some cells that have weird clusters of super high temp, get rid
    if T_liq <= 0 or T_liq > _weirdhighliqtemp_min or any(math.isnan(s) for s in spray_init_params):
        return (None, None, None), bool(force_spray)  # invalid T_liq => non-spray, unless force_spray is True

    return spray_init_params, True


def _set_conn_massflows(
    layout: CRN_layout,
    cltd_regions: list[clustering.ClusteredRegion],
    *,
    mf_factor: float,
    single_flow_pairs: bool | Collection[tuple[int, int]] | Literal["ifsame_dir"],
    no_flow_pairs: Collection[tuple[int, int]],
    min_f_threshold: float,
    relative_threshold: float | None,
    mf_conn_rgt_threshold: float | None,
    reset_orig_conn_massflows: bool = True,
) -> CRN_layout:
    """
    Set the connection mass flows of the layout based on the clustered regions.

    Parameters
    ----------
    layout : CRN_layout
        The CRN layout object to modify.
    cltd_regions : list of ClusteredRegion
        The clustered regions from which to derive the connection mass flows.
    mf_factor : float
        The mass flow factor to multiply the mass flow rates by.
        This is to account for CFD data of only slices of the plane (e.g. RANS cases are usually 60deg only).

    single_flow_pairs : bool or collection of tuple of int or "ifsame_dir"
        Whether to only use one flow rate per connection (i.e. pos-neg).
        By default, reactors can have flows in both directions to account for recirculation.
        Single flow pairs can lead to faster convergence, but are only accurate if
        the clusters are chosen such that there is no bi-directional flow.
        Specific pairs of clusters can be specified to be single flow pairs by providing a
        collection of tuples of cluster index pairs.
        If "ifsame_dir", then all pairs of clusters with the same flow direction for both phases
        will be single flow pairs.
    no_flow_pairs : collection of tuple of int
        Pairs of clusters that should have no flow between them.
    min_f_threshold : float
        The threshold for the minimum mass flow rate between two clusters.
        If a flow rate is below this, it is clipped to 0.
    relative_threshold : float or None
        Ratio between the positive and negative flow rates beyond which the smaller is clipped to 0.
        Note that the remaining flow rate is set to the *total flow rate*, ensuring consistency.
        This is in addition to `min_f_threshold`, and only relevant it `single_flow_pairs` is False.
        If None, no threshold between pos and neg is applied

    Returns
    -------
    CRN_layout
        The CRN layout object with updated connection mass flows.
    """
    if reset_orig_conn_massflows:
        layout.conn_massflows = np.zeros_like(layout.conn_massflows)
        layout.mf_conn_rgt = np.ones_like(layout.mf_conn_rgt)

    t_loop = logtools.get_time()
    mf_conn_rgt_threshold = mf_conn_rgt_threshold or config.DEFAULT_MF_CONN_RGT_THRESHOLD
    for i in range(len(cltd_regions) - 1):
        for j in range(i + 1, len(cltd_regions)):
            if (i, j) in no_flow_pairs or (j, i) in no_flow_pairs:
                continue

            cluster_i, cluster_j = cltd_regions[i].cluster, cltd_regions[j].cluster
            cluster_flow_rates = clustering.get_flow_rate(cluster_i, cluster_j)

            # using min_f_threshold/2 on components -> if all components are below, then sum also will be
            if all(math.isclose(x, 0.0, abs_tol=min_f_threshold / 2) for x in cluster_flow_rates):
                continue  # no flow between clusters => leave default 0 value in layout.conn_massflows
            pos_gas, neg_gas, pos_liq, neg_liq = tuple(x * mf_factor for x in cluster_flow_rates)

            pos_f = pos_gas + pos_liq
            neg_f = neg_gas + neg_liq
            tot_f = pos_f + neg_f
            gas_tot = pos_gas + neg_gas
            liq_tot = pos_liq + neg_liq

            same_sign_per_phase = gas_tot * liq_tot >= 0  # True if both pos or both neg, False if one pos and one neg

            ratio = max(pos_f, -neg_f) / min(pos_f, -neg_f) if min(pos_f, -neg_f) > 0 else math.nan
            oneway_flow_preset = single_flow_pairs is True or (
                not isinstance(single_flow_pairs, (bool, str))
                and ((i, j) in single_flow_pairs or (j, i) in single_flow_pairs)
            )
            if single_flow_pairs == "ifsame_dir":
                oneway_flow_preset = same_sign_per_phase

            # if user requested, always use one-way flow
            # otherwise only if ratio below specified threshold and (net) flow has same sign for both phases
            if oneway_flow_preset or (
                relative_threshold is not None and ratio > relative_threshold and same_sign_per_phase
            ):
                if not same_sign_per_phase and oneway_flow_preset:
                    logtools.warn(
                        f"Flow between clusters {i} and {j} is set to be one-way, but the gas and liquid flows are in "
                        "opposite directions. This may lead to unexpected results."
                    )

                if tot_f > 0:
                    pos_f, neg_f = (tot_f, 0)
                    pos_gas, neg_gas = (gas_tot, 0)
                    pos_liq, neg_liq = (liq_tot, 0)
                else:  # neg_f will be set as -neg_f so keep negative
                    pos_f, neg_f = (0, tot_f)
                    pos_gas, neg_gas = (0, gas_tot)
                    pos_liq, neg_liq = (0, liq_tot)

            if pos_f > min_f_threshold:
                layout.conn_massflows[i, j] = pos_f
                _set_mfconnrgt(
                    layout=layout,
                    clusters=(cluster_i, cluster_j),
                    ij=(i, j),
                    flow_rates=(pos_gas, pos_liq, pos_f),
                    min_f_threshold=min_f_threshold,
                    mf_conn_rgt_threshold=mf_conn_rgt_threshold,
                )

            if -neg_f > min_f_threshold:
                layout.conn_massflows[j, i] = -neg_f
                _set_mfconnrgt(
                    layout=layout,
                    clusters=(cluster_j, cluster_i),  # j -> i
                    ij=(j, i),
                    flow_rates=(-neg_gas, -neg_liq, -neg_f),
                    min_f_threshold=min_f_threshold,
                    mf_conn_rgt_threshold=mf_conn_rgt_threshold,
                )

        t_loop = logtools.logtime(
            t_loop,
            f"Flow rates for {cltd_regions[i].name} in {{:.4f}}s",
            level=3,
            flush=True,
        )

    return layout


_isclose_for_rgt_atol = 1e-3


def _close_to_0(x: float) -> bool:
    return math.isclose(x, 0.0, abs_tol=_isclose_for_rgt_atol)


def _close_to_1(x: float) -> bool:
    return math.isclose(x, 1.0, abs_tol=_isclose_for_rgt_atol)


def _close_to_0or1(x: float) -> bool:
    return _close_to_0(x) or _close_to_1(x)


def _set_mfconnrgt(
    layout: CRN_layout,
    *,
    clusters: tuple[clustering.CellCluster, clustering.CellCluster],
    ij: tuple[int, int],
    flow_rates: tuple[float, float, float],
    min_f_threshold: float,
    mf_conn_rgt_threshold: float,
) -> None:
    gas_flow, _liq_flow, tot_flow = flow_rates
    try:
        masses = clusters[0].flowsol_sum("gas_mass"), clusters[0].flowsol_sum("liq_mass")  # upstream cluster
    except KeyError:  # no liquid in this cluster => non-spray case, so no need to set rgt/mgmt
        return

    mgmt = masses[0] / sum(masses)  # gas fraction in cluster i
    rgt = gas_flow / tot_flow if tot_flow != 0 else 1.0  # gas fraction in flow from i to j

    # mgmt should also be between 0 and 1, but outside those bounds is impossible if the CFD data is valid
    # negative or > 1 rgt_pos likely indicates that there is a single flow pair
    # despite liquid and gas going in opposite directio`ns => bad clustering
    rgt_within_threshold = (rgt < mf_conn_rgt_threshold) or (mgmt < mf_conn_rgt_threshold)
    if rgt < 0.0 or rgt > 1.0:
        logtools.warn(
            f"Invalid flow phase ratio for connection {ij[0]} ({clusters[0].name}) -> {ij[1]} ({clusters[1].name}): "
            f"{rgt:.4f} (gas/total). This may indicate an improper clustering."
        )

    # if mgmt is close to zero or 1, just leave a straight line (i.e. rgt/mgmt = (1.0, 1.0))
    # note that it is OK for rgt = 0 or 1 at mgmt not 0 or 1 (flow goes fully liq/gas before single phase in reactor)
    elif _close_to_0or1(mgmt):
        # if mgmt is close to 0/1, but not rgt, issue a warning
        only_mgmt_at_0 = _close_to_0(mgmt) and not _close_to_0(rgt)
        only_mgmt_at_1 = _close_to_1(mgmt) and not _close_to_1(rgt)
        # only warn if there is actually flow in that direction,
        # and if rgt or mgmt within threshold (if not, does not matter anyways, would not affect things)
        if (only_mgmt_at_0 or only_mgmt_at_1) and tot_flow > min_f_threshold and rgt_within_threshold:
            logtools.warn(
                f"Flow phase ratio for connection {ij[0]} ({clusters[0].name}) -> {ij[1]} ({clusters[1].name}): "
                f"{rgt:.4f} (gas/total) does not match the mass fraction of the source reactor: "
                f"{mgmt:.4f}. This may indicate an improper clustering."
            )
        # else do nothing, just ignore case

    elif rgt_within_threshold:  # if none of the above problems + within threshold => set rgt/mgmt for this connection
        logtools.log(
            f"Set known mg/mt -> fg/ft for connection {ij[0]} ({clusters[0].name}) -> {ij[1]} ({clusters[1].name}): ",
            (float(mgmt), float(rgt)),
            level=3,
        )
        layout.mf_conn_rgt[ij] = (mgmt, rgt)


# not the most efficient type checks, but this is unlikely to be called often
def _not_nested_seq(seq: Sequence[Sequence[int | str]] | Sequence[int | str]) -> TypeIs[Sequence[int | str]]:
    return isinstance(seq[0], (int, str))


def _is_seq_intstr(seq: object) -> TypeIs[Sequence[int | str]]:
    return isinstance(seq, Sequence) and all(isinstance(i, (int, str)) for i in seq)


def _is_mapping_str_seqintstr(obj: object) -> TypeIs[Mapping[str, Sequence[int | str]]]:
    return (
        isinstance(obj, Mapping)
        and all(isinstance(k, str) for k in obj)
        and all(_is_seq_intstr(v) for v in obj.values())
    )


def _convert_recombine_clusters_format(
    recombine_clusters: RecombineClustersType,
    new_name_fc: Callable[[int | str], str],
) -> Mapping[str, Sequence[int | str]]:
    if _is_mapping_str_seqintstr(recombine_clusters):
        recombine_as_dict = recombine_clusters
    else:
        recombine_as_dict = {}
        seq_of_combinations = [recombine_clusters] if _not_nested_seq(recombine_clusters) else recombine_clusters
        for combine_cluster_seq in seq_of_combinations:
            if len(combine_cluster_seq) == 0:
                continue
            recombine_as_dict[new_name_fc(combine_cluster_seq[0])] = combine_cluster_seq

    return recombine_as_dict


def _combine_clusters_from_list(
    cfddata: CFDData,
    cltd_regions: list[clustering.ClusteredRegion],
    recombine_clusters: RecombineClustersType,
    intidx_fc: Callable[[IntType | str], int] | None = None,
) -> tuple[list[clustering.ClusteredRegion], Callable[[IntType | str], int]]:

    if intidx_fc is None:
        intidx_fc = get_intidx_fc(cltd_regions)

    if len(recombine_clusters) == 0:
        return cltd_regions, intidx_fc

    orig_idxs = list(range(len(cltd_regions)))
    unchanged_idxs = set(orig_idxs)
    combined_regions: dict[int, clustering.ClusteredRegion] = {}
    new_regions: list[clustering.ClusteredRegion] = []
    changed_name_map: dict[str, str] = {}

    clts_idxs_to_combine = _convert_recombine_clusters_format(
        recombine_clusters, new_name_fc=lambda i: cltd_regions[intidx_fc(i)].name + "_recombined"
    )

    for name, idx_lst in clts_idxs_to_combine.items():
        regions_to_combine = [cltd_regions[intidx_fc(i)] for i in idx_lst]

        joined_clusters = itertools.accumulate((rg.cluster for rg in regions_to_combine), clustering.join_clusters)
        newcluster = list(joined_clusters)[-1]
        newcluster.name = name
        polys_for_plot = sum((rg.polys_for_plot for rg in regions_to_combine), start=())
        newreg = clustering.ClusteredRegion(cfddata, cluster=newcluster, name=name, polys_for_plot=polys_for_plot)

        combined_regions[intidx_fc(idx_lst[0])] = newreg

        for i in idx_lst:
            unchanged_idxs.remove(intidx_fc(i))
            changed_name_map[cltd_regions[intidx_fc(i)].name] = name  # old name to new name

    # ensure original order is (roughly) preserved
    for i in orig_idxs:
        if i in combined_regions:
            new_regions.append(combined_regions[i])
        elif i in unchanged_idxs:
            new_regions.append(cltd_regions[i])

    return new_regions, get_intidx_fc(new_regions, conv_regions=changed_name_map)
