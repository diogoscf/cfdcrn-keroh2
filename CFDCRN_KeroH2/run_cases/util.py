from __future__ import annotations

import math
from typing import overload

from CFDCRN_KeroH2.bridge import run_stack
from CFDCRN_KeroH2.chem import init_gas, mechanisms
from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params
from CFDCRN_KeroH2.util import logtools, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal, TypedDict, Unpack

    from CFDCRN_KeroH2.bridge.cfd_to_crn import RecombineClustersType
    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs, SteadyStateSolveKwargs
    from CFDCRN_KeroH2.bridge.util import CfdCrnNameCallable
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels

    class RunStackCommonArgsKwargs(TypedDict, total=False):
        name_fc: CfdCrnNameCallable | None
        cfd_solver: AvailableCFDModels | None
        layout_fname: str | Path | None
        recombine_clusters: RecombineClustersType | None
        force_recombine_if_nolayout: bool
        draw_graph: bool
        ss_kwargs: SteadyStateSolveKwargs | None


def run_stack_common_args(
    inlet_params: CRN_inlet_params,
    *,
    name_fc: CfdCrnNameCallable | None = None,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    N_bins: int | None = None,
    prev: str | CRN_HOPE | None = None,
    solve_energy: bool = False,
    cfd_solver: AvailableCFDModels | None = None,
    layout_fname: str | Path | None = None,
    solve_steady: bool | None = None,
    prerun_frozenspray: bool | None = None,
    recombine_clusters: RecombineClustersType | None = None,
    force_recombine_if_nolayout: bool = False,
    draw_graph: bool = False,
    ss_kwargs: SteadyStateSolveKwargs | None = None,
) -> CRN_HOPE:
    default_kwargs: LoadOrGenLayoutKwargs = (
        {"try_load_layout": layout_fname is not None} if force_recombine_if_nolayout else {}
    )
    layout_kwargs = default_kwargs | (layout_kwargs or {})
    if prev is not None:
        layout_kwargs |= {"match_init_to_prev": prev}
    if N_bins is not None:
        layout_kwargs |= {"N_spray_bins": N_bins}
    if recombine_clusters is not None:
        layout_kwargs |= {"recombine_clusters": recombine_clusters}
    if cfd_solver is not None:
        layout_kwargs |= {"cfd_solver": cfd_solver}

    if solve_steady is None:
        # usually solve steady is better
        # except for HPS=1.0, non-H2 specific mechanism (i.e. kero mech that includes H2), solving energy
        solve_steady = not (
            math.isclose(inlet_params["HPS"], 1.0)
            and inlet_params.mechanism in mechanisms.MECH_KERO_MAP
            and solve_energy
        )

    return run_stack(
        inlet_params,
        layout_kwargs=layout_kwargs,
        layout_fname=layout_fname,
        solve_energy=solve_energy,
        name_callable=name_fc,
        save_output=True,
        draw_graph=draw_graph,
        ss_kwargs={"try_solve_steady": solve_steady, "try_frozen_spray_first": prerun_frozenspray} | (ss_kwargs or {}),
    )


def _postprocess_run(*, crn: CRN_HOPE, print_emissions: bool, error_on_no_steady: bool) -> None:
    if error_on_no_steady and not crn.at_steady_state:
        logtools.error("CRN did not reach steady state.")
        raise RuntimeError("CRN did not reach steady state.")

    if print_emissions:
        if crn.at_steady_state:
            logtools.log(crn.species_emissions())
            logtools.log("NO ppm:", crn.species_emissions("NO", unit_out="ppm", dry=True, O2_adj=True))
            logtools.log("CO ppm:", crn.species_emissions("CO", unit_out="ppm", dry=True, O2_adj=True))
        else:
            logtools.warn("CRN did not reach steady state, so emissions are not available.")

    logtools.flush_all_logfiles()


def _determine_preruns(
    *,
    inlet_params: CRN_inlet_params,
    run_pv_first: bool | None,
    run_1bin_first: bool | None,
    run_noenergy_first: bool | None,
    run_hychem_no_nox_first: bool | None,
    solve_energy: bool,
    prev: str | CRN_HOPE | None,
    N_bins: int,
    mechanism: str | None,
    layout_kwargs: LoadOrGenLayoutKwargs,
) -> tuple[bool, bool, bool, bool]:
    is_prevap_case = layout_kwargs.get("force_non_spray_reactors") is True or inlet_params.h2_only
    if is_prevap_case:
        if run_pv_first:
            logtools.warn(
                "Ignoring run_pv_first=True because force_non_spray_reactors is True in layout_kwargs "
                "(already pre-vap) or H2-only case (no spray)."
            )
        run_pv_first = False

    if N_bins == 1:
        if run_1bin_first:
            logtools.warn("Ignoring run_1bin_first=True because N_bins is 1 (already 1 bin).")
        run_1bin_first = False

    if not solve_energy:
        if run_noenergy_first:
            logtools.warn("Ignoring run_noenergy_first=True because solve_energy is False (already no energy).")
        run_noenergy_first = False

    # if known mech that is not hychem nox, ignore run_hychem_no_nox_first, default to False
    if mechanism is not None and mechanism != mechanisms.hychem_nox_skeletal:
        if run_hychem_no_nox_first:
            logtools.warn("Ignoring run_hychem_no_nox_first because mechanism is not hychem_nox_skeletal.")
        run_hychem_no_nox_first = False

    if prev is not None:  # if there is a prev, determine which pre-runs are needed based on the prev run's properties
        prev_crn = serializing.load_crn(prev) if isinstance(prev, str) else prev
        if not isinstance(prev_crn, CRN_HOPE):
            logtools.warn(
                "Cannot determine pre-run status from prev run because loading it did not result in a CRN_HOPE object "
                f"(type: {type(prev_crn)}, [isinstance={isinstance(prev_crn, CRN_HOPE)}], "
                f"loaded from {prev} with type: {type(prev)}). "
                "Defaulting to not running any pre-runs unless explicitly specified."
            )
            run_pv_first = run_pv_first if run_pv_first is not None else False
            run_noenergy_first = run_noenergy_first if run_noenergy_first is not None else False
            run_1bin_first = run_1bin_first if run_1bin_first is not None else False
            run_hychem_no_nox_first = run_hychem_no_nox_first if run_hychem_no_nox_first is not None else False
        else:
            # pre-vap is the most basic case possible, so any prev means it does not need to be run
            run_pv_first = run_pv_first if run_pv_first is not None else False

            # should run 1-bin case if prev is pre-vap (then run 1-bin case)
            # Note that it also should only run if main case has more than 1 bin, but that is already checked above
            run_1bin_first = run_1bin_first if run_1bin_first is not None else (not prev_crn.is_spray_case())

            # should run no-energy case if prev has no energy AND has 0 or 1 bins
            # (then also pre-run spray/multibin w/o energy)
            # Note that it also should only run if main case solves energy, but that is already checked above
            prev_pv_or_1bin = (not prev_crn.is_spray_case()) or prev_crn.get_N_bins() == 1
            run_noenergy_first = (
                run_noenergy_first
                if run_noenergy_first is not None
                else (not prev_crn.is_energy_on() and prev_pv_or_1bin)
            )

            # if prev has the same params as new (except for mech)
            # => then it is the no nox case already, no need to re-run
            prev_same_params = (
                (solve_energy == prev_crn.is_energy_on())
                and (N_bins == prev_crn.get_N_bins())
                and (is_prevap_case == (not prev_crn.is_spray_case()))
                and prev_crn.inlet_params == inlet_params
            )
            # pre-run hychem no-nox if prev is not hychem nox AND main case is hychem nox AND prev is not same w/o NOx
            # if mechanism is unknown, default to not running hychem no-nox pre-run (unless explicitly set by user)
            run_hychem_no_nox_first = (
                run_hychem_no_nox_first
                if run_hychem_no_nox_first is not None
                else (
                    prev_crn.inlet_params.mechanism != mechanisms.hychem_nox_skeletal
                    and mechanism == mechanisms.hychem_nox_skeletal
                    and not prev_same_params
                )
            )
    else:  # if no prev => default to all pre-runs (if not explicitly set by user or above logic)
        run_pv_first = run_pv_first if run_pv_first is not None else True
        run_noenergy_first = run_noenergy_first if run_noenergy_first is not None else True
        run_1bin_first = run_1bin_first if run_1bin_first is not None else True

        # pre-run hychem no-nox ONLY if main case is hychem nox (if mech is unknown, then also default to False)
        # note that above logic already warns and sets to False if mech is known and not hychem nox despite user setting
        run_hychem_no_nox_first = (
            run_hychem_no_nox_first
            if run_hychem_no_nox_first is not None
            else (mechanism == mechanisms.hychem_nox_skeletal)
        )

    if prev is not None and any((run_pv_first, run_noenergy_first, run_1bin_first, run_hychem_no_nox_first)):
        logtools.log(
            "run_pv_first / run_noenergy_first / run_1bin_first / run_hychem_no_nox_first set to True, "
            "along with prev run. Interpreting prev run as before the pre-run(s)..."
        )

    return run_pv_first, run_noenergy_first, run_1bin_first, run_hychem_no_nox_first


def _handle_end_prerun(
    crn: CRN_HOPE,
    *,
    pre_runs: dict[str, CRN_HOPE],
    return_prevruns: bool,
    prerun_name: str,
    prev: str | CRN_HOPE | None,
) -> str | CRN_HOPE | None:
    if not crn.at_steady_state:
        logtools.error(
            f"Pre-run '{prerun_name}' did not reach steady state. Attempting to continue without matching this run..."
        )
    else:
        logtools.log(f"Pre-run '{prerun_name}' reached steady state.")
        prev = crn
        if return_prevruns:  # no point saving and wasting memory if not returning pre-runs
            pre_runs[prerun_name] = crn

    return prev  # same prev if not converged, updated if converged


@overload
def runcase_with_preruns(
    *,
    inlet_params: CRN_inlet_params | None = ...,
    HPS: float | None = ...,
    mechanism: str | None = ...,
    solve_energy: bool = ...,
    run_pv_first: bool | None = ...,
    run_noenergy_first: bool | None = ...,
    run_1bin_first: bool | None = ...,
    run_hychem_no_nox_first: bool | None = ...,
    N_bins: int = 1,
    layout_kwargs: LoadOrGenLayoutKwargs | None = ...,
    solve_steady: bool | None = ...,
    preruns_solvesteady: bool | None = ...,
    print_emissions: bool = ...,
    error_on_no_steady: bool = ...,
    prev: str | CRN_HOPE | None = ...,
    return_prevruns: Literal[True] = ...,
    prerun_frozenspray: bool | None = ...,
    **kwargs: Unpack[RunStackCommonArgsKwargs],
) -> tuple[CRN_HOPE, dict[str, CRN_HOPE]]: ...
@overload
def runcase_with_preruns(
    *,
    inlet_params: CRN_inlet_params | None = ...,
    HPS: float | None = ...,
    mechanism: str | None = ...,
    solve_energy: bool = ...,
    run_pv_first: bool | None = ...,
    run_noenergy_first: bool | None = ...,
    run_1bin_first: bool | None = ...,
    run_hychem_no_nox_first: bool | None = ...,
    N_bins: int = 1,
    layout_kwargs: LoadOrGenLayoutKwargs | None = ...,
    solve_steady: bool | None = ...,
    preruns_solvesteady: bool | None = ...,
    print_emissions: bool = ...,
    error_on_no_steady: bool = ...,
    prev: str | CRN_HOPE | None = ...,
    return_prevruns: Literal[False] = ...,
    prerun_frozenspray: bool | None = ...,
    **kwargs: Unpack[RunStackCommonArgsKwargs],
) -> CRN_HOPE: ...
def runcase_with_preruns(
    *,
    inlet_params: CRN_inlet_params | None = None,
    HPS: float | None = None,
    mechanism: str | None = None,
    solve_energy: bool = False,
    run_pv_first: bool | None = None,
    run_noenergy_first: bool | None = None,
    run_1bin_first: bool | None = None,
    run_hychem_no_nox_first: bool | None = None,
    N_bins: int = 1,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    solve_steady: bool | None = None,
    preruns_solvesteady: bool | None = None,
    print_emissions: bool = True,
    error_on_no_steady: bool = False,
    prev: str | CRN_HOPE | None = None,
    return_prevruns: bool = True,
    prerun_frozenspray: bool | None = None,
    **kwargs: Unpack[RunStackCommonArgsKwargs],
) -> CRN_HOPE | tuple[CRN_HOPE, dict[str, CRN_HOPE]]:
    if inlet_params is None:
        if HPS is None or mechanism is None:
            raise ValueError("Either inlet_params or both HPS and mechanism must be provided.")
        inlet_params = CRN_inlet_params.init_from_default(HPS, mechanism)
    else:
        mechanism = inlet_params.mechanism

    layout_kwargs = layout_kwargs or {}
    run_pv_first, run_noenergy_first, run_1bin_first, run_hychem_no_nox_first = _determine_preruns(
        inlet_params=inlet_params,
        run_pv_first=run_pv_first,
        run_noenergy_first=run_noenergy_first,
        run_1bin_first=run_1bin_first,
        run_hychem_no_nox_first=run_hychem_no_nox_first,
        solve_energy=solve_energy,
        prev=prev,
        N_bins=N_bins,
        mechanism=mechanism,
        layout_kwargs=layout_kwargs,
    )

    # run this before any of the pre-runs as all pre-runs should use the simpler mechanism too
    orig_gas = inlet_params.gas
    if run_hychem_no_nox_first:
        # the gas object is the only actual difference as the composition etc. do not depend on with or w/o NOx
        inlet_params.gas = init_gas(mechanisms.hychem_skeletal)
        inlet_params.mechanism = mechanisms.hychem_skeletal

    preruns_solvesteady = preruns_solvesteady if preruns_solvesteady is not None else solve_steady
    solve_energy_pv_first = solve_energy if not (run_pv_first and run_noenergy_first) else False
    solve_energy_1bin_first = solve_energy if not (run_1bin_first and run_noenergy_first) else False

    pre_runs: dict[str, CRN_HOPE] = {}

    prev_relevant_time = 0.0  # for hychem cases, time to steady should include both no nox and full nox times

    if run_pv_first:
        logtools.log(f"Running PV (energy {'on' if solve_energy_pv_first else 'off'}) first...")
        crn_pv = run_stack_common_args(
            inlet_params,
            solve_energy=solve_energy_pv_first,
            solve_steady=preruns_solvesteady,
            prev=prev,
            layout_kwargs=layout_kwargs | {"force_non_spray_reactors": True, "force_spray_reactors": False},
            **kwargs,
        )
        prev = _handle_end_prerun(
            crn=crn_pv, pre_runs=pre_runs, return_prevruns=return_prevruns, prerun_name="pv", prev=prev
        )
        del crn_pv  # free memory if possible

    if run_1bin_first:
        logtools.log("Running 1-bin first...")
        crn_1bin = run_stack_common_args(
            inlet_params,
            solve_energy=solve_energy_1bin_first,
            prev=prev,
            N_bins=1,
            solve_steady=preruns_solvesteady,
            layout_kwargs=layout_kwargs,
            prerun_frozenspray=prerun_frozenspray,
            **kwargs,
        )
        prev = _handle_end_prerun(
            crn=crn_1bin, pre_runs=pre_runs, return_prevruns=return_prevruns, prerun_name="1bin", prev=prev
        )
        del crn_1bin  # free memory if possible

    if run_noenergy_first:
        logtools.log("Running no-energy first...")

        crn_noenergy = run_stack_common_args(
            inlet_params,
            solve_energy=False,
            N_bins=N_bins,
            prev=prev,
            solve_steady=preruns_solvesteady,
            layout_kwargs=layout_kwargs,
            prerun_frozenspray=prerun_frozenspray,
            **kwargs,
        )
        prev = _handle_end_prerun(
            crn=crn_noenergy, pre_runs=pre_runs, return_prevruns=return_prevruns, prerun_name="noenergy", prev=prev
        )
        del crn_noenergy  # free memory if possible

    if run_hychem_no_nox_first:
        logtools.log("Running hychem_nox_skeletal with no NOx first...")
        # all parameters should be the same as the main run except for the mechanism at inlet_params
        # but this is already set
        crn_hychem_no_nox = run_stack_common_args(
            inlet_params,
            solve_energy=solve_energy,
            N_bins=N_bins,
            prev=prev,
            solve_steady=solve_steady,
            layout_kwargs=layout_kwargs,
            # by default, only run frozen first if solving the energy equation
            prerun_frozenspray=prerun_frozenspray,
            **kwargs,
        )
        # also need to change layout_kwargs if converged here, so not using _handle_end_prerun
        if not crn_hychem_no_nox.at_steady_state:
            logtools.error(
                "hychem_skeletal (with no NOx) did not reach steady state. "
                "Attempting to continue without matching hychem_no_nox run..."
            )
        else:
            logtools.log("hychem_nox_skeletal with no NOx reached steady state.")
            prev = crn_hychem_no_nox
            # as hychem with and w/o nox are very similar, we can assume the same bins are active
            # therefore we can keep those that are off in nonox also in nox,
            # which will help the main run converge MUCH faster
            layout_kwargs["match_init_keep_sprayoff"] = True

            prev_relevant_time += crn_hychem_no_nox.time_to_steady

            if return_prevruns:  # no point saving and wasting memory if not returning pre-runs
                pre_runs["hychem_no_nox"] = crn_hychem_no_nox
        del crn_hychem_no_nox  # free memory if possible

        # now reset gas and mechanism to the original for the main run
        inlet_params.gas = orig_gas
        inlet_params.mechanism = mechanism

    if prev_relevant_time > 0.0:
        ss_kwargs = kwargs.get("ss_kwargs") or {}
        # add to user prev_time if provided
        ss_kwargs["prev_time"] = prev_relevant_time + ss_kwargs.get("prev_time", 0.0)
        kwargs["ss_kwargs"] = ss_kwargs

    crn = run_stack_common_args(
        inlet_params,
        solve_energy=solve_energy,
        N_bins=N_bins,
        prev=prev,
        solve_steady=solve_steady,
        layout_kwargs=layout_kwargs,
        prerun_frozenspray=prerun_frozenspray,
        **kwargs,
    )

    _postprocess_run(crn=crn, print_emissions=print_emissions, error_on_no_steady=error_on_no_steady)

    if return_prevruns:
        return crn, pre_runs

    return crn
