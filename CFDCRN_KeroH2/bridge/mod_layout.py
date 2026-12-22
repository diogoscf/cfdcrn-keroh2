from __future__ import annotations

import inspect
import itertools
import math

import numpy as np

from CFDCRN_KeroH2.chem.liquid_fuel import jp5_props
from CFDCRN_KeroH2.CRN import CRN_HOPE, spray_reactors
from CFDCRN_KeroH2.CRN.layout import (
    AVAILABLE_GAS_INLETS,
    AVAILABLE_LIQ_INLETS,
    GAS_LIQ_INLET_MAP,
    ConnType,
    CRN_layout,
    InletReservoirNames,
    LiqInletNames,
)
from CFDCRN_KeroH2.util import config, logtools, number_types, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from typing import Concatenate, Literal, TypeIs

    from CFDCRN_KeroH2.CRN import CRN_inlet_params
    from CFDCRN_KeroH2.CRN.layout import ReactorParams
    from CFDCRN_KeroH2.util import types

    type InletIdxTypes = types.IntType | str | Collection[tuple[types.IntType | str, float]]


def set_inlets_outlets(
    layout: CRN_layout,
    inlet_params: CRN_inlet_params,
    *,
    inlet_idxs: Mapping[InletReservoirNames, InletIdxTypes] | None = None,
    inj_spray_idxs: Mapping[LiqInletNames, InletIdxTypes] | None = None,
    outlet_idx: InletIdxTypes | None = None,
    force_non_spray_reactors: bool | Collection[int] = False,
    intidx_fc: Callable[[types.IntType | str], int] | None = None,
) -> CRN_layout:
    """
    Set the inlets and outlets of the layout based on the inlet parameters.

    Parameters
    ----------
    layout : CRN_layout
        The CRN layout object to modify.
    inlet_params : CRN_inlet_params
        The inlet parameters for the CRN layout.

    inlet_idxs : dict[str, int | tuple[int, float]], optional
        A dictionary mapping inlet types to their corresponding reactor indices.
        The keys must be valid inlet reservoir names.
        The values can be either an integer (the reactor index) or a tuple of (reactor index, ratio).
        In the latter case, the inlet mass flow will be multiplied by the ratio before being assigned to the reactor.
        If None, the inlets will be left as is.
    inj_spray_idxs : dict[str, int | tuple[int, float]], optional
        A dictionary mapping spray injector types to their corresponding reactor indices.
        The keys must be valid liquid injector names.
        The values can be either an integer (the reactor index) or a tuple of (reactor index, ratio).
        In the latter case, the spray mass flow will be multiplied by the ratio before being assigned to the reactor.
        If None, the spray injectors will be left as is.
    outlet_idx : int | tuple[int, float], optional
        The index of the reactor connected to the outlet.
        The value can be either an integer (the reactor index) or a tuple of (reactor index, ratio).
        In the latter case, the outlet mass flow will be multiplied by the ratio before being assigned to the reactor.
        If None, the outlet will be left as is.

    force_non_spray_reactors : bool, default False
        If True, will force non-spray reactors to be used, and will not set any spray injectors.
        This also implies that any liquid inlets will be converted to their equivalent gas inlets (i.e. pre-vaporized).
        In order to avoid inconsistencies, it is an error to provide only one of `inlet_idxs` or `inj_spray_idxs`
        when `force_non_spray_reactors` is True.
    """
    if force_non_spray_reactors and (inlet_idxs is None) != (inj_spray_idxs is None):
        provided = "inlet_idxs" if inlet_idxs is not None else "inj_spray_idxs"
        not_provided = "inj_spray_idxs" if inlet_idxs is not None else "inlet_idxs"
        err_msg = (
            "When force_non_spray_reactors is provided, "
            "either both inlet_idxs and inj_spray_idxs must be provided or neither should be. "
            f"Currently, {provided} is provided but {not_provided} is None (not provided)."
        )
        raise ValueError(err_msg)

    if intidx_fc is not None:
        intidx = intidx_fc

    else:

        def intidx(idx: types.IntType | str) -> int:
            if isinstance(idx, str):
                return next(i for i, r in enumerate(layout.reactor_list) if r.name == idx)
            return int(idx)

    if inlet_idxs is not None:
        for inlet, val in inlet_idxs.items():
            if inlet not in AVAILABLE_GAS_INLETS:
                raise ValueError(
                    f"Inlet type '{inlet}' is not a valid gas inlet type. Must be one of {AVAILABLE_GAS_INLETS}"
                )
            stream = AVAILABLE_GAS_INLETS[inlet][0]
            mdot_stream = inlet_params[f"mdot_{stream}"]
            if TYPE_CHECKING:
                # type checker cannot be sure of return type (due to f-str) but we know it's a float
                assert isinstance(mdot_stream, float)

            idx_and_ratios = ((val, 1.0),) if isinstance(val, (number_types.Integers, str)) else val
            for idx, ratio in idx_and_ratios:
                layout.inlet_conn[inlet][intidx(idx)] = mdot_stream * ratio

    if outlet_idx is not None:
        idx_and_ratios = ((outlet_idx, 1.0),) if isinstance(outlet_idx, (number_types.Integers, str)) else outlet_idx
        mdot_total = inlet_params["mdot_overall"]
        for idx, ratio in idx_and_ratios:
            layout.outlet_massflow[intidx(idx)] = mdot_total * ratio

    if inj_spray_idxs is not None:
        for inj_spray, val in inj_spray_idxs.items():
            stream = AVAILABLE_LIQ_INLETS[inj_spray][0]
            # str type inferred from f-string so cannot be sure of the return type
            mf_inj = inlet_params[f"mdot_{stream}"]
            if TYPE_CHECKING:  # type checker cannot be sure of return type (due to f-str) but we know it's float
                assert isinstance(mf_inj, float)
            conn_arr_liq = layout.inj_conn[inj_spray]
            conn_arr_gas = layout.inlet_conn[GAS_LIQ_INLET_MAP[inj_spray]]

            idx_and_ratios = ((val, 1.0),) if isinstance(val, (number_types.Integers, str)) else val
            for idx, ratio in idx_and_ratios:
                mf = mf_inj * ratio
                if force_non_spray_reactors is False or (
                    not isinstance(force_non_spray_reactors, bool) and val not in force_non_spray_reactors
                ):
                    conn_arr_liq[intidx(idx)] = mf
                else:
                    conn_arr_gas[intidx(idx)] = mf

    return layout


def consistent_mass_flows(layout: CRN_layout, *, inplace: bool = True) -> types.Float2DArr:
    """
    Apply corrections to the mass flows in the layout to ensure that the mass balance is satisfied for each reactor.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors and their mass flows.
    inplace : bool, default True
        Whether to modify the layout in place or return a new layout with the corrected mass flows.

    Returns
    -------
    np.ndarray of float (2-D)
        The corrected mass flow array. If `inplace` is True, this will be the same array as `layout.conn_massflows`.
    """
    N_vars = np.count_nonzero(layout.conn_massflows)
    N_eq = layout.conn_massflows.shape[0]  # square matrix (N_reactor, N_reactor)
    A_mat = np.zeros((N_eq, N_vars))

    flocs = layout.conn_massflows.nonzero()  # faster than np.where()
    f0 = layout.conn_massflows[flocs]

    for i, (r, c) in enumerate(zip(*flocs, strict=True)):
        A_mat[r, i] = -1  # row r has the outflows from reactor r
        A_mat[c, i] = 1  # column c has the inflows to reactor c

    inflows = sum(layout.inlet_conn.values()) + sum(layout.inj_conn.values())
    b = (layout.outlet_massflow - inflows).reshape(-1, 1)

    infl: types.Float1DArr = inflows + np.sum(layout.conn_massflows, axis=0)
    outfl: types.Float1DArr = layout.outlet_massflow + np.sum(layout.conn_massflows, axis=1)

    abs_reldiff: types.Float1DArr = np.abs((infl - outfl) / infl)
    logtools.log("Errors:", level=4)
    logtools.log(
        ", ".join(f"{r.name}: {v:.2%}" for v, r in zip(abs_reldiff, layout.reactor_list, strict=True)), level=4
    )

    # A_mat @ (f) = b
    # let f = f0 + df = f0 + (g*f0)
    # (A_mat @ diag(f0)) @ g = b - A_mat @ f_init
    # numpy LSQ minimizes the norm of g that solves the equation
    # By using f = f0 + (g*f0), we get the smallest diff relative to each original flow rate
    g = np.linalg.lstsq(A_mat @ (np.diag(f0)), b - (A_mat @ f0.reshape(-1, 1)), rcond=None)[0].flatten()
    f_new = f0 + (g * f0)

    logtools.log("Consistent mass flows calculated", level=2)
    logtools.log("Change:", level=4)
    logtools.log(
        ", ".join(
            f"{layout.reactor_list[int(f0)].name} -> {layout.reactor_list[int(f1)].name}: {v:.2%}"
            for v, f0, f1 in zip(g, flocs[0], flocs[1], strict=True)
            if abs(v) * 100 > 1.0
        ),
        level=4,
    )

    if inplace:
        layout.conn_massflows[flocs] = f_new
        return layout.conn_massflows

    new_massflows = np.zeros_like(layout.conn_massflows)
    new_massflows[flocs] = f_new
    return new_massflows


def change_energy(layout: CRN_layout, *, solve_energy: bool | None = None) -> CRN_layout:
    """
    Change the energy solving option for all reactors in the layout.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    solve_energy : bool, optional
        The energy solving option for all reactors.
        If None, will get the current value (if all reactors have the same value) and set the opposite.
        Assumes the default value for a reactor is False if not set.

    Returns
    -------
    CRN_layout
        The modified layout.
    """

    if solve_energy is None:
        energy_values = {r.further_reactor_params.get("solve_energy", False) for r in layout.reactor_list}
        if False not in energy_values:  # all are True
            solve_energy = False  # switch to False
        elif True not in energy_values:  # all are False
            solve_energy = True  # switch to True
        else:
            err_msg = (
                "Cannot toggle energy solving option: reactors have mixed values. "
                "Please specify the desired value explicitly."
            )
            raise ValueError(err_msg)

    for r in layout.reactor_list:
        r.further_reactor_params["solve_energy"] = solve_energy

    return layout


def change_reactor_type(
    layout: CRN_layout,
    *,
    new_type_tuples: Iterable[tuple[int, Literal["PFR", "PSR"], int]],
    PFR_conn: tuple[ConnType, float] | None = None,
) -> CRN_layout:
    """
    Change the type of certain reactors in the layout from/to PFR or PSR.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    new_type_tuples : iterable of tuples (int, {'PFR', 'PSR'}, int)
        A list of tuples containing the reactor index, new type, and number of components.
        The number of components should be set to 1 for PSRs.
    PFR_conn : (ConnType, float), optional
        The connection type and value for PFR reactors.
        If None, will be mass flow connections later calculated by inlet/outlet of PFR.

    Returns
    -------
    CRN_layout
        The modified layout.
    """
    for idx, new_type, n_comp in new_type_tuples:
        if new_type == "PSR" and n_comp != 1:
            raise ValueError(f"PSR reactors must have n_comp=1, but got n_comp={n_comp} for reactor index {idx}.")
        layout.reactor_list[idx].rtype = new_type
        layout.reactor_list[idx].N_components = n_comp
        if PFR_conn is not None and new_type == "PFR":
            layout.reactor_list[idx].component_conn = PFR_conn[0]
            layout.reactor_list[idx].component_conn_val = PFR_conn[1]

    return layout


def change_reactor_class(
    layout: CRN_layout,
    *,
    new_class: Iterable[tuple[int, types.ReactorClassType | None]] | types.ReactorClassType | None,
) -> CRN_layout:
    """
    Change the class of certain reactors in the layout.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    new_class : ReactorClassType, None or iterable of tuples (int, ReactorClassType or None)
        The new class for all reactors, or a list of tuples containing the reactor index and new class.
        Setting to None will mean the reactor will use the default `SprayReactorMass` class if it's a spray reactor,
        or `IdealGasReactor` if not.

    Returns
    -------
    CRN_layout
        The modified layout.
    """
    if inspect.isclass(new_class) or new_class is None:
        if TYPE_CHECKING:
            # technically possible if someone passes a class which is also an iterable
            # but at that point I hate that user anyways and they can have fun debugging their nonsense
            assert not isinstance(new_class, Iterable)

        for reactor in layout.reactor_list:
            reactor.further_reactor_params["reactor_cls"] = new_class
        return layout

    for idx, reactor_cls in new_class:
        layout.reactor_list[idx].further_reactor_params["reactor_cls"] = reactor_cls
    return layout


def change_inlet_liqgas(layout: CRN_layout, *, prevap_liq: bool | None = None) -> CRN_layout:
    """
    Change the inlets of liquids to be pre-vaporized (i.e. turn them to gas inlets) or not.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    prevap_liq : bool, optional
        If True, all liquid inlets will be changed to gas inlets (pre-vaporized).
        If False, all liquid inlets will be changed to liquid inlets (not pre-vaporized).
        If None, will get the current value and set the opposite.
        To do so, it assumes that if there is ANY liquid inflow, the layout is not pre-vaporized,
        and if there is no liquid inflow, the layout is pre-vaporized.

    Returns
    -------
    CRN_layout
        The modified layout.
    """
    if prevap_liq is None:
        # if sum is 0 => currently pre-vaporized, so prevap_liq = False (bool(0)) to switch
        # if sum is not 0 => currently not pre-vaporized, so prevap_liq = True (bool(not 0)) to switch
        prevap_liq = bool(sum(v.sum() for v in layout.inj_conn.values()))

    if prevap_liq:
        for liq_name, liq_val in layout.inj_conn.items():
            equiv_gas_name = GAS_LIQ_INLET_MAP[liq_name]  # should always be an equivalent gas inlet per liquid inlet
            layout.inlet_conn[equiv_gas_name] += liq_val.copy()  # add former liquid inflow to gas inflow
            liq_val[:] = 0.0  # set liquid inflow to 0
    else:
        for gas_name, gas_val in layout.inlet_conn.items():
            equiv_liq_name = GAS_LIQ_INLET_MAP.get(gas_name, None)
            if equiv_liq_name is None:
                continue  # no equivalent liquid inlet, so nothing to do
            layout.inj_conn[equiv_liq_name] += gas_val.copy()  # add former gas inflow to liquid inflow
            gas_val[:] = 0.0  # set gas inflow to 0
    return layout


def change_inlets_outlet(
    layout: CRN_layout,
    inlet_params: CRN_inlet_params,
    *,
    inlet_idxs: Mapping[InletReservoirNames, InletIdxTypes] | None = None,
    inj_spray_idxs: Mapping[LiqInletNames, InletIdxTypes] | None = None,
    outlet_idx: InletIdxTypes | None = None,
    force_non_spray_reactors: bool | Collection[int] = False,
    allow_inconsistencies: bool = False,
) -> CRN_layout:
    """
    Change the inlets and outlet of the layout according to the given parameters.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    inlet_params : CRN_inlet_params
        The parameters for the inlets.

    inlet_idxs : dict[str, int], optional
        A dictionary mapping inlet types to their corresponding reactor indices.
        The keys must be valid inlet reservoir name.
    inj_spray_idxs : dict[str, int], optional
        A dictionary mapping spray injector types to their corresponding reactor indices.
        The keys must be valid liquid injector names.
    outlet_idx : int, optional
        The index of the reactor connected to the outlet.

    Returns
    -------
    CRN_layout
        The modified layout.

    Other Parameters
    ----------------
    force_non_spray_reactors : bool, default False
        If True, will force non-spray reactors to be used.
        This also implies that any liquid inlets will be converted to their equivalent gas inlets (i.e. pre-vaporized).
        In order to avoid inconsistencies, it is not allowed to provide only one of `inlet_idxs` or `inj_spray_idxs`
        when `force_non_spray_reactors` is True.
    allow_inconsistencies : bool, default False
        If True, will allow inconsistencies in the inlet and outlet connections.
    """

    # reset inlets and outlets set to be changed to zero
    layout.set_inlets_outlets_to_zero(
        override_initialised=True,
        reset_inlet_conn=(inlet_idxs is not None),
        reset_inj_conn=(inj_spray_idxs is not None),
        reset_outlet_conn=(outlet_idx is not None),
    )

    layout = set_inlets_outlets(
        layout,
        inlet_params,
        inlet_idxs=inlet_idxs,
        inj_spray_idxs=inj_spray_idxs,
        outlet_idx=outlet_idx,
        force_non_spray_reactors=force_non_spray_reactors,
    )

    if not allow_inconsistencies:
        layout.check_integrity(raise_error=True)  # check integrity after resetting inlets and outlets

    return layout


def _isdict_x_float[T](d: Mapping[T, object]) -> TypeIs[dict[T, float]]:
    """
    Check if an object is a dictionary and has all float values.

    This function serves mostly for the benefit of type checking.

    Parameters
    ----------
    d : dict (or other mapping, or even other arbitrary object)
        The dictionary to check.

    Returns
    -------
    bool
        True if it is a dictionary and all values are floats, False otherwise.
    """
    return isinstance(d, dict) and all(isinstance(v, float) for v in d.values())


def check_and_update_layoutinout_inletparams(
    layout: CRN_layout, inlet_params: CRN_inlet_params, *, force_non_spray_reactors: bool | Collection[int] = False
) -> CRN_layout:
    """
    Check if the layout and inlet parameters are consistent, and update the layout if necessary.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    inlet_params : CRN_inlet_params
        The inlet parameters to check against the layout.

    Returns
    -------
    CRN_layout
        The updated layout.

    Other Parameters
    ----------------
    force_non_spray_reactors : bool, default False
        See `change_inlets_outlet` for details.
    """
    layout_inlets = {k: vs for k, v in layout.inlet_conn.items() if (vs := v.sum()) > 0.0}
    layout_injectors = {k: vs for k, v in layout.inj_conn.items() if (vs := v.sum()) > 0.0}
    ip_inlets = {k: inlet_params[f"mdot_{k}"] for k in layout_inlets}
    ip_injectors = {k: inlet_params[f"mdot_{GAS_LIQ_INLET_MAP[k]}"] for k in layout_injectors}

    if TYPE_CHECKING:  # due to f-str, type checker cannot infer that the values are floats
        assert _isdict_x_float(ip_inlets)
        assert _isdict_x_float(ip_injectors)

    tot_flow_usinginlets = sum(ip_inlets.values()) + sum(ip_injectors.values())
    if not math.isclose(inlet_params["mdot_overall"], tot_flow_usinginlets):
        raise ValueError(
            "The inlets as defined in the layout are insufficient to account for the overall mass flow. "
            f"Total inlet flow: {ip_inlets}, injector flow: {ip_injectors}. "
            f"Total (expected) mass flow: {inlet_params['mdot_overall']}. "
            "The modifications likely entail that a new inlet is needed. This must be specified separately."
        )

    # strict equality check imperfect for floats,
    # but in any case we will just reset to the same values if they are almost equal
    # so only a small performance hit, not much to worry about
    if layout_inlets == ip_inlets and layout_injectors == ip_injectors:
        return layout  # if they match, no changes needed

    # the .flat is for type checking, as __getitem__ returns Any on a numpy array...
    # flatnonzero is a thing but it returns an array so unhelpful for typing + slower than this
    inlet_idxandratio = {
        k: [(i, v.flat[i] / vs) for i in v.nonzero()[0].flat]
        for k, v in layout.inlet_conn.items()
        if (vs := v.sum()) > 0.0
    }
    inj_idxandratio = {
        k: [(i, v.flat[i] / vs) for i in v.nonzero()[0].flat]
        for k, v in layout.inj_conn.items()
        if (vs := v.sum()) > 0.0
    }

    return change_inlets_outlet(
        layout,
        inlet_params,
        inlet_idxs=inlet_idxandratio,
        inj_spray_idxs=inj_idxandratio,
        force_non_spray_reactors=force_non_spray_reactors,
        allow_inconsistencies=True,  # this is an in-between step that may be inconsistent => check later
    )


_default_vof_if_unknown = 1e-4  # 0.01 %


def force_spray_or_non_spray(
    layout: CRN_layout,
    inlet_params: CRN_inlet_params,
    *,
    spray: bool | Collection[int | str] = False,
    non_spray: bool | Collection[int | str] = False,
    change_class: bool | types.ReactorClassType = True,
    change_inlets: bool = True,
) -> CRN_layout:
    """
    Change all reactors in the layout to spray reactors.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    spray : bool
        If True, all reactors will be set to spray reactors. If False, all reactors will be set to non-spray reactors.
    change_class : bool or ReactorClassType, default True
        If True, will change the reactor class to the default for spray/non-spray reactors.
        If False, will not change the reactor class.
        If a specific ReactorClassType is provided, will change the reactor class to that class.
    change_inlets: bool, default True
        If True, will change the inlets to match the `spray` parameter.
        That is, inlets that can be gaseous or liquid will be changed to gaseous if `spray` is False,
        and to liquid if `spray` is True.

    Returns
    -------
    CRN_layout
        The modified layout.
    """
    if not spray and not non_spray:
        logtools.warn(
            "Called force_spray_or_non_spray with both spray and non_spray set to False or empty."
            " No changes will be made."
        )
        return layout

    spray_idxs: set[types.IntType] = set()
    nonspray_idxs: set[types.IntType] = set()
    for i, reactor in enumerate(layout.reactor_list):
        if spray is True or (not isinstance(spray, bool) and (i in spray or reactor.name in spray)):
            reactor.further_reactor_params["is_spray_reactor"] = True
            spray_idxs.add(i)
            if reactor.further_reactor_params.get("spray_init_params", (None, None, None)) == (None, None, None):
                init_temp = config.DEFAULT_T_LIQUID
                init_radius = inlet_params.get("SMD_kero_inj", 0.0) / 2.0  # SMD is diameter, so radius is half
                init_mass = reactor.volume * _default_vof_if_unknown * jp5_props.rho_liq(init_temp)
                reactor.further_reactor_params["spray_init_params"] = (init_temp, init_mass, init_radius)  # T, m, r
        elif non_spray is True or (not isinstance(non_spray, bool) and (i in non_spray or reactor.name in non_spray)):
            reactor.further_reactor_params["is_spray_reactor"] = False
            nonspray_idxs.add(i)

    if change_class:
        # if change_class is just True, set to None, whch means it will be default for spray/non-spray
        # if change_class is a specific class, use that class
        new_class = None if change_class is True else change_class
        change_reactor_class(layout, new_class=new_class)

    if change_inlets:
        prevap_liq = False if spray is True else (True if non_spray is True else None)
        if prevap_liq is not None:  # only change inlets if we know what to change to
            change_inlet_liqgas(layout, prevap_liq=prevap_liq)
        else:
            curr_liqinl_idxs: set[types.IntType] = set()
            curr_gasinl_idxs: set[types.IntType] = set()
            for v in layout.inj_conn.values():
                curr_liqinl_idxs.update(v.nonzero()[0].flat)
            for k, v in layout.inlet_conn.items():
                if k in GAS_LIQ_INLET_MAP:  # only consider gas inlets that are equivalent to liquid inlets
                    curr_gasinl_idxs.update(v.nonzero()[0].flat)

            if curr_liqinl_idxs.intersection(nonspray_idxs) or curr_gasinl_idxs.intersection(spray_idxs):
                logtools.warn(
                    "Cannot change inlets to match spray/non-spray reactors. "
                    "The spray parameter(s) is/are a collection, and the current inlet connections do not match "
                    "the desired spray/non-spray configuration. Such modifications are not implemented. "
                    "Please modify the inlet connections manually if needed."
                )

    return layout


def _map_recombineclusters_rparams(l1: CRN_layout, l2: CRN_layout) -> dict[ReactorParams, tuple[ReactorParams, ...]]:
    """
    Map the reactor parameters of two CRN layouts that have different recombination clusters.

    Parameters
    ----------
    l1, l2 : CRN_layout
        The two layouts to map. They must have the same number of underlying clustering polygons,
        but can have different recombination clusters (and thus different number of reactor parameters).
        The mapping is done from `l1` to `l2`.

    Returns
    -------
    bool
        True if the two layouts can be mapped, False otherwise.
    dict ReactorParams -> tuple[ReactorParams, ...]
        The mapping of reactor parameters between the two layouts. Each key is a ReactorParams object from `l1`,
        and the corresponding value is a tuple of ReactorParams objects from `l2`.
        Note that it is possible for parameters from `l2` to appear in several `l1` keys.
    """
    all_polys1 = set(itertools.chain.from_iterable(r.polys for r in l1.reactor_list))
    all_polys2 = set(itertools.chain.from_iterable(r.polys for r in l2.reactor_list))
    if all_polys1 != all_polys2:
        raise ValueError("Cannot map two layouts that do not have the same underlying clustering polygons.")

    mapping = {}
    for r1 in l1.reactor_list:
        r1_polys = set(r1.polys)
        matching_r2s = [r2 for r2 in l2.reactor_list if r1_polys.intersection(r2.polys)]
        if not matching_r2s:
            raise ValueError("There are unmatched reactors between the two layouts.")
        mapping[r1] = tuple(matching_r2s)

    return mapping


def set_rparams_from_other_rparams(
    r_params: ReactorParams,
    prev_rps: Sequence[ReactorParams],
    *,
    inactive_spray_to_init: bool = True,
    match_pressure: bool = False,
) -> None:
    """
    Match the initial conditions of a reactor parameter object to the final conditions of
    a (sequence of) previous reactor parameter object(s).

    Parameters
    ----------
    r_params : ReactorParams
        The reactor parameter object to modify.
    prev_rps : Sequence[ReactorParams]
        The previous reactor parameter object(s) whose
        final conditions will be used to set the initial conditions of `r_params`.
    inactive_spray_to_init : bool, default True
        Defines how to handle inactive spray bins when matching initial conditions.
        If True, inactive spray bins will be set to the initial conditions of the previous reactor(s).
        If False, inactive spray bins will be set to remain inactive (i.e. value -1) in the new layout.
    match_pressure : bool, default False
        Whether to match the pressure of the new layout to the pressure of the previous layout.
        By default False

    Raises
    ------
    ValueError
        If the previous reactor parameter object(s) have no PSR list.
    """

    first_reactors = []
    for prev_rp in prev_rps:
        if prev_rp.PSR_lst is None:
            raise ValueError(f"Reactor {prev_rp} in solved CRN has no PSR list. Cannot match initial conditions.")
        first_reactors.append(prev_rp.PSR_lst[0].reactor)  # all sub-reactors (if PFR) should be similar anyways

    tot_gasmass = sum(r.mass for r in first_reactors)
    tot_moles = sum(r.volume * r.phase.density_mole for r in first_reactors)
    T_i = sum(r.phase.T * r.mass for r in first_reactors) / tot_gasmass
    P_i = sum(r.phase.P * r.mass for r in first_reactors) / tot_gasmass
    X_i: dict[str, float] = {}

    liq_temps: list[tuple[float, ...]] = []
    liq_masses: list[tuple[float, ...]] = []
    liq_radii: list[tuple[float, ...]] = []
    # TODO: if inactive_spray_to_init is False, and the mapping is not one to one, the spray parameters will be wrong
    for r in first_reactors:
        moles = r.volume * r.phase.density_mole
        for sp, X in r.phase.mole_fraction_dict().items():
            X_i[sp] = X_i.get(sp, 0.0) + (X * moles / tot_moles)
        if isinstance(r, spray_reactors.SprayReactorBase):
            spray_state = (
                r.spray.fullstate_as_Tmr(return_init_for_inactive=True)
                if inactive_spray_to_init
                else r.spray.fullstate_with_onoff()
            )
            liq_temps.append(spray_state[::3])
            liq_masses.append(spray_state[1::3])
            liq_radii.append(spray_state[2::3])

    spray_init_state = []
    if liq_temps:
        N_bins = len(liq_temps[0])  # should be the same for all !!
        N_mapped_reactors = len(liq_temps)
        # -1 implies the bin is off!! => total mass is only for bins that are ON
        liqmass_per_bin = [
            sum(liq_masses[j][i] for j in range(N_mapped_reactors) if liq_masses[j][i] != -1) for i in range(N_bins)
        ]
        for i in range(N_bins):
            if all(liq_masses[j][i] == -1 for j in range(N_mapped_reactors)) or liqmass_per_bin[i] == 0:
                # all reactors have this bin as off (explicitly off, or with zero spray) => set to off
                spray_init_state.extend([-1.0, -1.0, -1.0])
            else:
                # reactors with bins off are skipped at averaging
                # liqmass_per_bin[i] is guaranteed to be > 0 here
                init_temp = (
                    sum(liq_temps[j][i] * liq_masses[j][i] for j in range(N_mapped_reactors) if liq_masses[j][i] != -1)
                    / liqmass_per_bin[i]
                )
                init_radius = (
                    sum(liq_radii[j][i] * liq_masses[j][i] for j in range(N_mapped_reactors) if liq_masses[j][i] != -1)
                    / liqmass_per_bin[i]
                )
                spray_init_state.extend([init_temp, liqmass_per_bin[i], init_radius])

    r_params.further_reactor_params["T_init"] = T_i
    r_params.further_reactor_params["X_init"] = X_i
    if match_pressure:
        r_params.further_reactor_params["P_init"] = P_i

    if spray_init_state:
        r_params.further_reactor_params["spray_init_params"] = tuple(spray_init_state)


def match_init_to_end(
    layout: CRN_layout,
    solved_crn: CRN_HOPE | str | None = None,
    *,
    inactive_spray_to_init: bool = True,
    match_pressure: bool = False,
) -> CRN_layout:
    """
    Match the initial conditions of a CRN layout to the final conditions of a solved case.

    Parameters
    ----------
    layout : CRN_layout
        The layout to change initial conditions for.
    solved_crn : CRN_HOPE or str, optional
        The solved CRN object or the path to a serialized CRN_HOPE object.
        If None, will not change the initial conditions.
    inactive_spray_to_init : bool, default True
        Whether to keep inactive spray bins in the new layout.
        It should be noted that if set to True, tit will be more difficult to turn those bins back on.
    match_pressure : bool, default False
        Whether to match the pressure of the solved CRN in the new layout.
        In most cases, the pressure is not solved for but an imposed value, so it is not necessary to match it.
        In some cases (e.g. testing pressure changes), it is in fact necessary NOT to match the pressure,
        so by default it is not matched.

    Returns
    -------
    CRN_layout
        The modified layout.
        It should be noted that the layout is modified in place, so the returned layout
        is the same object as the input layout.

    Raises
    ------
    FileNotFoundError
        If the provided `solved_crn` is a string and the file cannot be found or loaded.
    TypeError
        If the provided `solved_crn` is a string and the loaded object is not a CRN_HOPE instance.
    ValueError
        If the provided `solved_crn` is not at steady state, or if any reactor in the solved CRN has no PSR list.
    """
    if solved_crn is None:
        return layout  # nothing to do if no solved CRN is provided

    if isinstance(solved_crn, str):
        s, crn_obj = serializing.load_crn(solved_crn, return_success=True)
        if not s:
            raise FileNotFoundError(f"Failed to load CRN object from file: {solved_crn}")
        if not isinstance(crn_obj, CRN_HOPE):
            raise TypeError(f"Loaded object is not a CRN_HOPE instance, but {type(crn_obj)}")
        solved_crn = crn_obj

    if not solved_crn.at_steady_state:
        raise ValueError("The provided CRN_HOPE object is not at steady state. Cannot match initial conditions.")

    torun_polys = set(itertools.chain.from_iterable(r.polys for r in layout.reactor_list))
    solver_polys = set(itertools.chain.from_iterable(r.polys for r in solved_crn.layout.reactor_list))
    if len(layout.reactor_list) != len(solved_crn.layout.reactor_list) and torun_polys != solver_polys:
        raise ValueError(
            "The provided CRN_HOPE object has different reactor polys than the layout. "
            "Matching initial conditions is only implemented for layouts with the same reactor polys."
        )

    # for r_params, solved_r_params in zip(layout.reactor_list, solved_crn.layout.reactor_list, strict=True):
    for r_params, solved_r_params in _map_recombineclusters_rparams(layout, solved_crn.layout).items():
        set_rparams_from_other_rparams(
            r_params, solved_r_params, inactive_spray_to_init=inactive_spray_to_init, match_pressure=match_pressure
        )
    return layout


def set_N_bins(layout: CRN_layout, N_bins: int) -> CRN_layout:
    """
    Set the number of bins for all spray reactors in the layout.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    N_bins : int
        The number of bins to set for all spray reactors.

    Returns
    -------
    CRN_layout
        The modified layout.
    """
    for r_params in layout.reactor_list:
        if r_params.further_reactor_params.get("is_spray_reactor", False):
            r_params.further_reactor_params["N_spray_bins"] = N_bins
    return layout


def set_single_flow(
    layout: CRN_layout,
    *,
    single_flow_pairs: bool | Collection[tuple[int | str, int | str]] | Literal["gas_pairs", "ifsame_dir"] = False,
) -> CRN_layout:
    """
    Set the single flow option for all reactors in the layout.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    single_flow_pairs : bool or iterable of tuples (int, int), default True
        If True, all reactors will be set to single flow.
        If False, all reactors will be set to multi-flow.
        If an iterable of tuples is provided, each tuple should contain the reactor index and the inlet index,
        and only those reactors will be set to single flow.

    Returns
    -------
    CRN_layout
        The modified layout.
    """
    if single_flow_pairs is False:
        return layout  # nothing to do if single_flow_pairs is False

    name_idx_map = {rg.name: i for i, rg in enumerate(layout.reactor_list)}

    def intidx(origidx: str | int) -> int:
        return origidx if isinstance(origidx, int) else name_idx_map[origidx]

    sing_flow_idx_pairs = (
        {(intidx(i), intidx(j)) for i, j in single_flow_pairs}
        if not isinstance(single_flow_pairs, (bool, str))
        else set()
    )

    if single_flow_pairs == "ifsame_dir":
        logtools.warn(
            "Single flow pairs set to those that have same direction of gas and liquid flow (`ifsame_dir`). "
            "This is only possible at layout generation time, not to modify the layout after it has been generated. "
            "No modifications will be made to the layout in terms of single flow pairs."
        )
        return layout

    Nr = len(layout.reactor_list)

    posf: float
    negf: float
    for i in range(Nr - 1):
        for j in range(i + 1, Nr):
            in_assigned_pairs = (i, j) in sing_flow_idx_pairs or (j, i) in sing_flow_idx_pairs
            gaspair_and_gaspairsingle = (
                single_flow_pairs == "gas_pairs"
                and not layout.reactor_list[i].further_reactor_params.get("is_spray_reactor")
                and not layout.reactor_list[j].further_reactor_params.get("is_spray_reactor")
            )
            if single_flow_pairs is True or in_assigned_pairs or gaspair_and_gaspairsingle:
                posf, negf = layout.conn_massflows[i, j], layout.conn_massflows[j, i]
                totf = posf - negf
                layout.conn_massflows[i, j] = totf if totf > 0 else 0.0
                layout.conn_massflows[j, i] = -totf if totf < 0 else 0.0

    return layout


def set_highpressure_temperature(
    layout: CRN_layout,
    inlet_params: CRN_inlet_params,
    *,
    P: float | None = None,
    T: float | None = None,
    scale_mdot_pressure: bool = False,
    update_SMD: bool = False,
) -> CRN_layout:
    """
    Set a higher pressure and/or temperature for the layout.
    Will also modify the inlet parameters to match the new pressure and/or temperature.

    Parameters
    ----------
    layout : CRN_layout
        The layout containing the reactors.
    inlet_params : CRN_inlet_params
        The inlet parameters for the layout.
    P : float, optional
        The new (higher) overall pressure.
        This is compared to the initial pressure in the inlet parameters,
        and the pressure in all reactors is increased by the same amount.
        This may not be entirely accurate, but as combustion happens quasi-isobarically,
        it is a reasonable approximation.
        If None, will not change the pressure.
    T : float, optional
        The new (higher) inlet temperature. This is assumed to be the temperature of *all* the gas inlets.
        The temperatures in the layout are clipped to be at least this value. Ensure the energy equation is solved
        to get any representative result with the higher inlet temperature.
        If None, will not change the temperature.
    scale_mdot_pressure : bool, default False
        If True, will scale the mass flow rates of the inlets according to the new pressure.
        Thus, the flow field should remain roughly equivalent.
    update_SMD : bool, default False
        If True, will update the SMD of the kerosene spray according to the new mass flows.
        Ignored if `scale_mdot_pressure` is False.

    Returns
    -------
    CRN_layout
        The modified layout.
    """
    P_orig = inlet_params["P"]
    delta_P = P - P_orig if P is not None else 0.0
    for r_params in layout.reactor_list:
        if P is not None:
            r_params.further_reactor_params["P_init"] = r_params.further_reactor_params.get("P_init", P_orig) + delta_P
        if T is not None:
            T_init = r_params.further_reactor_params.get("T_init") or inlet_params["T_gas"]
            r_params.further_reactor_params["T_init"] = max(T_init, T)

    overwrite_inlet_params: dict[str, float | None] = {}
    if P is not None:
        overwrite_inlet_params["P"] = P
        if scale_mdot_pressure:
            ratio = P / P_orig
            for k in (
                "mdot_air",
                "mdot_swirl_air",
                "mdot_axial_air",
                "mdot_H2",
                "mdot_kero",
                "mdot_premix",
                "mdot_gas",
                "mdot_fuel",
                "mdot_overall",
            ):
                overwrite_inlet_params[k] = inlet_params[k] * ratio
            overwrite_inlet_params["PW"] = inlet_params["PW"] * ratio  # power scales linearly with fuel flow rate
            if update_SMD:
                overwrite_inlet_params["SMD_kero_inj"] = None  # so it can be re-calculated
                overwrite_inlet_params["dP_kero_inj"] = None  # so it can be re-calculated
    if T is not None:
        # set temperature of inlets involving gas to None, so they can be re-calculated
        # (based on T_kero if applicable and new T_gas=T_air=T_H2)
        for T_key in ("T_premix", "T_overall", "T_fuel", "T_gas"):
            overwrite_inlet_params[T_key] = None

        # setting just T_gas and T_air is sufficient to let other inlets be calculated correctly
        overwrite_inlet_params["T_H2"] = T
        overwrite_inlet_params["T_air"] = T

    if overwrite_inlet_params:
        inlet_params.recalculate(overwrite_inlet_params)

    return layout


def wrap_layout_mod[R: CRN_layout | None, **P](
    layout_func: Callable[Concatenate[CRN_layout, P], R], *args: P.args, **kwargs: P.kwargs
) -> Callable[[CRN_layout], R]:
    """
    Wrap a layout modification function that takes a layout and additional arguments
    into a function that only takes a layout.

    Parameters
    ----------
    layout_func : (CRN_layout, ...) -> CRN_layout or None
        The layout modification function to wrap.
        It should take a CRN_layout as its first argument and return a modified CRN_layout or None.
    *args
        Additional positional arguments to pass to `layout_func`.
    **kwargs
        Additional keyword arguments to pass to `layout_func`.

    Returns
    -------
    (CRN_layout) -> CRN_layout or None
        A new function that takes a CRN_layout as its only argument and returns a modified CRN_layout or None.
        The return type is the same as that of `layout_func`.
    """

    def wrapper(layout: CRN_layout) -> R:
        return layout_func(layout, *args, **kwargs)

    return wrapper
