from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping  # need Iterable at runtime

from CFDCRN_KeroH2.bridge.cfd_to_crn import layout_from_cfd
from CFDCRN_KeroH2.bridge.mod_layout import (
    change_energy,
    change_inlets_outlet,
    check_and_update_layoutinout_inletparams,
    consistent_mass_flows,
    force_spray_or_non_spray,
    match_init_to_end,
    set_N_bins,
    set_single_flow,
)
from CFDCRN_KeroH2.bridge.util import cfdcrn_name, check_layout_inlet_consistency, crn_layout_name
from CFDCRN_KeroH2.CFD import CFDData
from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params, CRN_layout
from CFDCRN_KeroH2.util import logtools, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal, TypedDict, Unpack

    from CFDCRN_KeroH2.bridge.cfd_to_crn import LayoutFromCFD_Kwargs
    from CFDCRN_KeroH2.bridge.util import CfdCrnNameCallable
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels
    from CFDCRN_KeroH2.chem.liquid_fuel import LiquidFuelProperties
    from CFDCRN_KeroH2.util import types

    type LayoutModifierFunc = Callable[[CRN_layout], CRN_layout | None]  # if returns None, assumes modified in place

    class LoadOrGenLayoutKwargs(LayoutFromCFD_Kwargs, total=False):
        # solve_energy: bool  => use separate argument
        # fname: str | None  => use separate argument
        try_load_layout: bool
        error_on_failed_load: bool
        make_layout_consistent: bool
        update_layout_mass_flows: bool
        layout_mass_flows_ratio: float | None
        modify_layout_func: LayoutModifierFunc | Iterable[LayoutModifierFunc] | None
        modify_only_if_loaded: bool
        adjust_loaded_to_params: bool
        match_init_to_prev: str | CRN_HOPE | None
        save_layout_to_file: bool | None
        cfd_solver: AvailableCFDModels
        match_init_keep_sprayoff: bool
        # loglevel: int | None  => use separate argument

    class CRN_HOPE_Kwargs(TypedDict, total=False):
        liquid_fuel_props: LiquidFuelProperties
        sim_settings: dict[str, float]
        pressure_dependent_mfc: bool
        split_network_scc: bool
        # Other kwargs:
        # gas, kero, air, h2_only, and mechanism are ignored if inlet_params provided as CRN_inlet_params (as here)
        # loglevel and name are provided separately

    class SteadyStateSolveKwargs(TypedDict, total=False):
        max_steps: float
        try_solve_steady: bool
        use_preconditioner: bool
        handle_negative_error: bool
        return_residuals: bool
        fallback_to_integration: bool
        residual_threshold: float
        try_frozen_spray_first: bool | None
        prev_time: float
        # loglevel: int | None  => provided separately

    class DrawGraphKwargs(types.GVizRenderKwargs_NoFiles, TypedDict, total=False):
        override_name: str | None
        outformat: str
        species: bool | Iterable[str] | Literal["X", "Y"]
        species_units: Literal["percent", "ppm"]
        species_threshold: float
        show_scc_conn: bool
        render: bool


def load_or_gen_layout(
    inlet_params: CRN_inlet_params,
    *,
    solve_energy: bool = True,
    fname: str | Path | None = None,
    try_load_layout: bool = True,
    error_on_failed_load: bool = False,
    save_layout_to_file: bool | None = None,
    make_layout_consistent: bool = False,
    update_layout_mass_flows: bool = True,
    layout_mass_flows_ratio: float | None = None,
    modify_layout_func: LayoutModifierFunc | Iterable[LayoutModifierFunc] | None = None,
    modify_only_if_loaded: bool = False,
    adjust_loaded_to_params: bool = True,
    match_init_to_prev: str | CRN_HOPE | None = None,
    match_init_keep_sprayoff: bool = False,
    cfd_solver: AvailableCFDModels = "RANS",
    loglevel: int | None = None,
    **kwargs: Unpack[LayoutFromCFD_Kwargs],
) -> CRN_layout:
    """
    Load a CRN layout from file, or generate it from CFD data if the file does not exist.

    Parameters
    ----------
    inlet_params : CRN_inlet_params
        Inlet parameters for the CRN model.

    solve_energy : bool, default True
        Whether to solve the energy equation in the CRN model.
    fname : str, optional
        Name of the file to save the layout to/load from.
        If not provided, name will be generated based on the inlet parameters.

    try_load_layout : bool, default True
        Whether to load the CRN layout from a file instead of generating it from CFD data.
    error_on_failed_load : bool, default False
        Whether to raise an error if the layout cannot be loaded from the file.
        If False, a new layout will be generated from CFD data instead.
    save_layout_to_file : bool, optional
        Whether to save the generated CRN layout to a file (with name `fname`).
        This will also save any loaded layout to file, with modified mass flows if `make_layout_consistent` is True.
        By default, will only save if the layout was generated (not loaded),
        and if the generation was not expressly requested (i.e. if `try_load_layout` is True).

    cfd_solver : {"RANS", "SBES"}, default "RANS"
        The CFD solver to use for generating the CRN layout.
        Only relevant if generating a new layout.

    make_layout_consistent : bool, default False
        Recalculate the mass flows for a (loaded) layout to ensure consistency, using `consistent_mass_flows`.
        Note that the interactions between this and `update_layout_mass_flows` or `adjust_loaded_to_params`
        can be complex, so use with care.

    modify_layout_func : (CRN_layout) -> (CRN_layout or None) or iterable thereof, optional
        If provided, this function will be called with the generated/loaded layout as input.
        If the function returns a layout, it will be used as the layout for the CRN model.
        If the function returns None, the original layout will be used,
        with the assumption that it was modified in place.
        If an iterable of such functions is provided, they will be called in order with the logic above

    **kwargs
        Additional keyword arguments to pass to the `layout_from_cfd` function.

    Returns
    -------
    CRN_layout
        The CRN layout.

    Other Parameters
    ----------------
    update_layout_mass_flows : bool, default True
        If True, the mass flows in the layout will be updated by a ratio.
        If provided, this ratio is `layout_mass_flows_ratio`.
        If not provided (default), the ratio will be calculated from the inlet params and the original layout outflow.
    layout_mass_flows_ratio : float, optional
        If provided (and `update_layout_mass_flows` is True), the mass flows in the layout will be scaled by this ratio.

    loglevel : int, optional
        The level of logging to use for the CFDData object.
        By default, uses the global log level set by `logtools.LOGLEVEL`.

    modify_only_if_loaded : bool, default False
        If True, the `modify_layout_func` function(s) will only be called if the layout was loaded from file.
    adjust_loaded_to_params : bool, default True
        If True, will adjust the (loaded) layout to match the provided parameters for `layout_from_cfd`.
        This includes keyword arguments and the `inlet_params` object.

    match_init_to_prev : str or CRN_HOPE, optional
        If provided, will modify the layout to match its initial conditions to the final conditions
        of the provided CRN model.
    match_init_keep_sprayoff : bool, default False
        If True, will keep any inactive spray reactors in the layout as inactive when matching to a previous CRN model.
        Otherwise, will reset them to their initial conditions (which may be active).
    """

    layout: CRN_layout | None = None
    layout_loaded: bool = False

    fname = fname if fname is not None else crn_layout_name(HPS=inlet_params["HPS"], cfd_solver=cfd_solver) + ".pkl"
    if try_load_layout:
        load_success, loaded = serializing.load_from_file("CRN_layout", fname)

        if (not load_success) and error_on_failed_load:  # layout is None if file not found
            raise FileNotFoundError(f"Could not load layout from file: {fname}")

        if not isinstance(loaded, CRN_layout):
            if load_success:
                raise ValueError(f"Loaded layout from file is not a CRN_layout: {type(loaded)}")
            layout = None  # failed to load, but error_on_failed_load is False, so generate a new layout
        else:
            layout = loaded
            layout_loaded = True

    if layout is None:
        with CFDData(cfd_solver, inlet_params["HPS"], loglevel=loglevel) as cfddata:
            layout = layout_from_cfd(cfddata, inlet_params, solve_energy=solve_energy, **kwargs)

    if modify_layout_func is not None and (layout_loaded or not modify_only_if_loaded):
        modify_layout_funcs: Iterable[LayoutModifierFunc] = (
            modify_layout_func if isinstance(modify_layout_func, Iterable) else [modify_layout_func]
        )
        for mod_func in modify_layout_funcs:
            # if the function returns None, we assume it modified the layout in place
            layout = mod_func(layout) or layout

    update_massflows_inlet = True  # by default also update the inlets in the massflow * ratio calculation
    if layout_loaded and adjust_loaded_to_params:
        if force_spray := kwargs.get("force_spray_reactors"):
            layout = force_spray_or_non_spray(
                layout, inlet_params, spray=force_spray, change_class=True, change_inlets=True
            )
        if force_non_spray := kwargs.get("force_non_spray_reactors"):
            layout = force_spray_or_non_spray(
                layout, inlet_params, non_spray=force_non_spray, change_class=True, change_inlets=True
            )
        if {r.further_reactor_params.get("solve_energy", None) for r in layout.reactor_list} != {solve_energy}:
            layout = change_energy(layout, solve_energy=solve_energy)
        if (NB := kwargs.get("N_spray_bins")) is not None:
            layout = set_N_bins(layout, NB)
        if (single_flow_pairs := kwargs.get("single_flow_pairs")) is not None:
            layout = set_single_flow(layout, single_flow_pairs=single_flow_pairs)

        layout = check_and_update_layoutinout_inletparams(layout, inlet_params)  # make layout match inlet params
        update_massflows_inlet = False  # we already updated the inlets, so don't update them again later

        inlet_idxs, inj_spray_idxs = kwargs.get("inlet_idxs"), kwargs.get("inj_spray_idxs")
        outlet_idx = kwargs.get("outlet_idx")

        if any(v is not None for v in (inlet_idxs, inj_spray_idxs, outlet_idx)):
            # If any of the inlet/outlet idxs are provided, we will update the layout accordingly
            # the non-provided parameters are set to None, which means they will not be changed
            layout = change_inlets_outlet(
                layout,
                inlet_params,
                inlet_idxs=inlet_idxs,
                inj_spray_idxs=inj_spray_idxs,
                outlet_idx=outlet_idx,
                allow_inconsistencies=True,  # will check consistency later
            )

        # if recombine_clusters is a dict, it includes the names of the new clusters
        # in that case, do not warn if all new names are in the layout
        # can do that because that means the loaded layout already has the recombined clusters (most likely)
        rparams_map = layout.rparams_mapping
        if (torecombine := kwargs.get("recombine_clusters")) is not None and (
            not isinstance(torecombine, Mapping) or any(name not in rparams_map for name in torecombine)
        ):
            logtools.warn(
                "It is not possible to recombine clusters in a loaded layout, as initial clusters are not known. "
                "The recombine_clusters keyword argument will be ignored. "
                "If you wish to recombine clusters, please generate a new layout from CFD data."
            )

    if layout_loaded and make_layout_consistent:
        consistent_mass_flows(layout, inplace=True)

    # default: save only if generated because no layout available
    # i.e. do not save if loaded, or if it was generated because expressly requested
    if save_layout_to_file or (save_layout_to_file is None and not layout_loaded and try_load_layout):
        serializing.save_to_file(layout, "CRN_layout", fname)

    if update_layout_mass_flows:
        ratio = (
            layout_mass_flows_ratio
            if layout_mass_flows_ratio is not None
            else inlet_params["mdot_overall"] / layout.outlet_massflow.sum()
        )

        layout.update_mass_flows(ratio, update_inlets=update_massflows_inlet, check_integrity_after=False)
        if not layout.check_integrity(raise_error=False, log_error=False):
            logtools.log(
                "Inconsistent mass flows after updating layout mass flows. Recalculating to ensure consistency...",
                level=3,
            )
            consistent_mass_flows(layout, inplace=True)  # necessary if e.g. mech change means two inlets change ratio

    if match_init_to_prev is not None:
        layout = match_init_to_end(
            layout, solved_crn=match_init_to_prev, inactive_spray_to_init=not match_init_keep_sprayoff
        )

    if layout_loaded:
        # do the consistency check after all updates
        # note: this may not be accurate if force_non_spray_reactors is a collection of idxs
        # that includes one or more reactors with a spray injector
        is_consistent, consistency_msgs = check_layout_inlet_consistency(
            layout, inlet_params, assume_prevap=(kwargs.get("force_non_spray_reactors", False) is True)
        )
        if not is_consistent:
            logtools.warn("Mass flows in loaded layout differ from inlet parameters.")
            for msg in consistency_msgs:
                logtools.warn(f"  - {msg}")

    # reinit PSRs after any updates (if this was a saved layout)
    # if the reactors are not yet initialised, let them be init'd when needed
    layout.reinit_reactors(init_if_none=False)

    return layout


def gen_and_solve_crn(
    inlet_params: CRN_inlet_params,
    layout: CRN_layout,
    *,
    name: str = "",
    loglevel: int | None = None,
    draw_graph: bool = True,
    orig_start_time: float | None = None,
    save_output: bool = True,
    ss_kwargs: SteadyStateSolveKwargs | None = None,
    draw_graph_kwargs: DrawGraphKwargs | None = None,
    **crn_kwargs: Unpack[CRN_HOPE_Kwargs],
) -> CRN_HOPE:

    crnmodel = CRN_HOPE(
        inlet_params,
        layout,
        name=name,
        loglevel=loglevel,
        **crn_kwargs,
    )

    if orig_start_time is not None:
        t = logtools.logtime(orig_start_time, "Time to generate CRN: {:.4f}s.", level=3)
    else:
        t = logtools.get_time()

    crnmodel.steady_state(loglevel=loglevel, **(ss_kwargs if ss_kwargs is not None else {}))

    if crnmodel.at_steady_state:
        crnmodel.get_solution_array()
        if save_output:
            crnmodel.save_output_state()
            crnmodel.pickle()
        if draw_graph:
            full_kwargs: DrawGraphKwargs = {"view": True}
            if draw_graph_kwargs is not None:
                full_kwargs.update(draw_graph_kwargs)
            crnmodel.draw_graph(**full_kwargs)

        logtools.logtime(t, "Time to solve and save CRN: {:.4f}s.", level=4)
    else:
        logtools.logtime(t, "CRN model failed to reach steady state after {:.4f}s.", logtype="error")

    return crnmodel


def run_stack(
    inlet_params: CRN_inlet_params | dict[str, float],
    *,
    solve_energy: bool = True,
    mechanism: str | None = None,
    name: str | None = None,
    name_callable: CfdCrnNameCallable | None = None,
    layout_fname: str | Path | None = None,
    known_layout: CRN_layout | None = None,
    loglevel: int | None = None,
    draw_graph: bool = True,
    save_output: bool = True,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    ss_kwargs: SteadyStateSolveKwargs | None = None,
    draw_graph_kwargs: DrawGraphKwargs | None = None,
    **kwargs: Unpack[CRN_HOPE_Kwargs],
) -> CRN_HOPE:
    """
    Run the full stack of CFD -> CRN -> solve CRN

    Parameters
    ----------
    inlet_params : CRN_inlet_params or dict
        Inlet parameters for the CRN model.
        If a dict is provided, a mechanism must also be provided.
    solve_energy : bool, default True
        Whether to solve the energy equation in the CRN model.

    name : str, optional
        Name of the CRN model.
    mechanism : str, optional
        Mechanism to use for the CRN model. Required if inlet_params is a dict.

    layout_fname : str, optional
        Name of the file to save the layout to/load from.
        If not provided, name will be generated based on the inlet parameters.

    loglevel : int, optional
        Log level to use.

    draw_graph : bool, default True
        Whether to draw the CRN graph after solving.
    save_output : bool, default True
        Whether to save the CRN output state to a file.
        This saves both a pickle file of the CRN model, and a csv file with the resulting state.

    layout_kwargs : dict, optional
        Additional keyword arguments to pass to the `load_or_gen_layout` function (inc. to `layout_from_cfd`).
    ss_kwargs : dict, optional
        Additional keyword arguments to pass to the `CRN_HOPE.steady_state` function.
    draw_graph_kwargs : dict, optional
        Additional keyword arguments to pass to the `CRN_HOPE.draw_graph` function.
        Only relevant if `draw_graph` is True.
    **kwargs
        Additional keyword arguments to pass to the `CRN_HOPE` constructor (via `gen_and_solve_crn`).

    Returns
    -------
    crnmodel : CRN_HOPE
        The CRN model.
    """

    if isinstance(inlet_params, dict):
        if mechanism is None:
            raise ValueError("If inlet_params is a dict, mechanism must be provided.")
        inlet_params = CRN_inlet_params.init_from_mechanism(inlet_params, mechanism)
    elif mechanism is not None:
        logtools.warn("run_stack: inlet_params is already a CRN_inlet_params object, mechanism ignored.")

    s = logtools.get_time()

    if loglevel is not None:
        logtools.LOGLEVEL = loglevel

    mech_name = mechanism if mechanism is not None else inlet_params.mechanism
    if name is None:
        name_callable = name_callable or cfdcrn_name
        name = name_callable(
            mechanism=mech_name,
            HPS=inlet_params["HPS"],
            solve_energy=solve_energy,
            spray_layout_kwargs=layout_kwargs,
        )

    if known_layout is not None:
        layout = known_layout
        if layout_kwargs is not None:
            logtools.warn(
                f"run_stack: known_layout provided, provided layout_kwargs will be ignored. ({layout_kwargs})"
            )
    else:
        layout = load_or_gen_layout(
            inlet_params=inlet_params,
            fname=layout_fname,
            solve_energy=solve_energy,
            loglevel=loglevel,
            **(layout_kwargs if layout_kwargs is not None else {}),
        )

    crnmodel = gen_and_solve_crn(
        inlet_params=inlet_params,
        layout=layout,
        name=name,
        loglevel=loglevel,
        draw_graph=draw_graph,
        orig_start_time=s,
        save_output=save_output,
        ss_kwargs=(ss_kwargs if ss_kwargs is not None else {}),
        draw_graph_kwargs=(draw_graph_kwargs if draw_graph_kwargs is not None else {}),
        **kwargs,
    )

    logtools.logtime(s, f"Total time to load/generate layout and solve CRN {name}: {{:.4f}}s.", level=2)

    return crnmodel
