from __future__ import annotations

import math

import numpy as np

from CFDCRN_KeroH2.bridge.util import append_to_cfdcrn_name_fc
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params
from CFDCRN_KeroH2.run_cases.util import runcase_with_preruns
from CFDCRN_KeroH2.util import config, firstmatch_bidir, logtools, parallel, proxy

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path
    from typing import Literal

    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels


def phi_compare_runmodels(
    *,
    ip_orig: CRN_inlet_params,
    HPS: float = 0.0,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    phi_range: Sequence[float] | None = None,
    const_param: Literal["PW", "mdot_air"] = "PW",
    const_SMD: bool = False,
    prevap: bool = False,
    prev: str | CRN_HOPE | None = None,
    solve_steady: bool | None = None,
    preruns_solvesteady: bool | None = None,
    run_parallel: bool | None = None,
    cfd_solver: AvailableCFDModels | None = None,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
) -> tuple[list[CRN_HOPE | None], dict[int, list[CRN_HOPE | None]], Sequence[float]]:
    constant_params: tuple[str, ...] = ("HPS", "AAI", const_param)
    if const_SMD:
        constant_params += ("SMD_kero_inj",)

    const_params_dict = {k: ip_orig[k] for k in constant_params}
    phi_orig = ip_orig["phi"]
    if phi_range is None:
        phi_range = (
            *np.linspace(0.1, 0.4, 4).tolist(),
            phi_orig,
            *np.linspace(0.5, 0.8, 4).tolist(),
            *np.linspace(0.85, 1.2, 8).tolist(),
            *np.linspace(1.3, 2.0, 8).tolist(),
        )

    # combined inlets if needed
    layout_fname = f"layout_manualcluster_{HPS:.2f}_{cfd_solver}{'_CI' if not math.isclose(HPS, 1.0) else ''}.pkl"

    models_1bin: list[CRN_HOPE | None] = [None] * len(phi_range)  # preallocate list for 1-bin models
    models_multibin: dict[int, list[CRN_HOPE | None]] = {k: [None] * len(phi_range) for k in multibins}

    default_layout_kwargs: LoadOrGenLayoutKwargs = (
        {"force_non_spray_reactors": True, "force_spray_reactors": False} if prevap else {}
    )
    layout_kwargs = (layout_kwargs or {}) | default_layout_kwargs

    # if None, use solve_steady value
    preruns_solvesteady = preruns_solvesteady if preruns_solvesteady is not None else solve_steady

    ph = parallel.ParallelHandler(run_parallel=run_parallel)
    for i, phi in enumerate(phi_range):
        # kwargs to bind loop variables
        logtools.log()  # Blank line for convenience
        logtools.log(f"Solving {phi=:.2f}")
        inlet_p = CRN_inlet_params.init_from_mechanism(const_params_dict | {"phi": phi}, mechanism)

        def callback_fn(crn: CRN_HOPE, i: int = i, phi: float = phi) -> None:
            if not crn.at_steady_state:
                logtools.warn(f"CRN {crn.fullname} did not reach steady state for {phi=:.2f}")
                return
            models_1bin[i] = crn
            logtools.log(f"Finished single bin case for {phi=:.2f}")
            logtools.log(
                f"1 bin: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                level=0,
            )

        # get the closest previous succesfully finished run (1-bin or noenergy) to use as initial guess
        def get_best_1bin_prev(i: int = i) -> str | CRN_HOPE | None:
            # set max_dist to 5 as a prev run that is too far is worse than no prev run, too different to be good guess
            return prev or (
                firstmatch_bidir(models_1bin, lambda run: run is not None, init=i, default=None, max_dist=5)
            )

        ph.run(
            ph.with_params(
                runcase_with_preruns,
                inlet_params=inlet_p,
                layout_kwargs=layout_kwargs,
                N_bins=1,
                # if there is a prev, always use it, otherwise use the last successful run at start time
                prev=proxy(get_best_1bin_prev),
                solve_energy=True,
                solve_steady=solve_steady,
                cfd_solver=cfd_solver,
                layout_fname=layout_fname,
                name_fc=append_to_cfdcrn_name_fc(f"phi_{phi:.2f}"),
                return_prevruns=False,
            ),
            callback=callback_fn,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
            name=f"1bin_phi_{phi:.2f}",
        )

        for N_bins, NB_runs in models_multibin.items():

            def callback_fn_mb(
                crn: CRN_HOPE,
                i: int = i,
                N_bins: int = N_bins,
                NB_runs: list[CRN_HOPE | None] = NB_runs,
                phi: float = phi,
            ) -> None:
                if not crn.at_steady_state:
                    logtools.warn(f"CRN {crn.fullname} ({N_bins} bins) did not reach steady state for {phi=:.2f}")
                    return
                NB_runs[i] = crn
                logtools.log(f"Finished {N_bins}-bin case for {phi=:.2f}")
                logtools.log(
                    f"{N_bins} bins: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                    level=0,
                )

            def get_best_mb_prev(NB_runs: list[CRN_HOPE | None] = NB_runs, i: int = i) -> str | CRN_HOPE | None:
                # set max_dist to 5 as prev run that is too far is worse than no prev, too different to be good guess
                return (
                    prev
                    or firstmatch_bidir(NB_runs, lambda run: run is not None, init=i, default=None, max_dist=5)
                    or get_best_1bin_prev(i)
                )

            ph.run(
                ph.with_params(
                    runcase_with_preruns,
                    inlet_params=inlet_p,
                    layout_kwargs=layout_kwargs,
                    N_bins=N_bins,
                    prev=proxy(get_best_mb_prev),  # use proxy to only evaluate at start, when prev runs might be done
                    solve_energy=True,
                    solve_steady=solve_steady,
                    cfd_solver=cfd_solver,
                    layout_fname=layout_fname,
                    name_fc=append_to_cfdcrn_name_fc(f"phi_{phi:.2f}"),
                    return_prevruns=False,
                ),
                callback=callback_fn_mb,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
                name=f"{N_bins}bins_phi_{phi:.2f}",
            )

        logtools.log(f"Started all for phi={phi:.2f}")
        logtools.log(level=0)  # Blank line for convenience

    success, _ = ph.await_all()
    ph.closejoin()
    if not success:
        logtools.error("Some parallel processes failed!")
        raise RuntimeError("Some parallel processes failed! See logs for details.")

    return models_1bin, models_multibin, phi_range


@logtools.logcompletion(message="Finished phi comparison in {:.4f} s.", level=0)
def run_phi_compare(
    *,
    HPS: float = 0.0,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    log_to_stdout: bool = True,
    const_param: Literal["PW", "mdot_air"] = "PW",
    cfd_solver: AvailableCFDModels = "RANS",
    const_SMD: bool = True,
    curr_logfolder: str | Path | None = None,
    prevap: bool = False,
    run_parallel: bool | None = None,
    preruns_solvesteady: bool | None = None,
    solve_steady: bool | None = None,
    phi_range: Sequence[float] | None = None,
    prev: str | CRN_HOPE | None = None,
    logfile_name: str = "phi_compare",
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
) -> None:
    logtools.init_logtofile(
        logfile_name,
        dup_to_stdout=log_to_stdout,
        rel_to_curr_dir=(curr_logfolder if curr_logfolder is not None else False),
    )

    ip_orig = CRN_inlet_params.init_from_default(HPS, mechanism)  # init from default
    SMD_part = f"{'constant' if const_SMD else 'adjusted'} SMD"
    logtools.log(
        f"Phi comparison at const {const_param}, {mechanism}, {SMD_part}, {cfd_solver}",
        level=0,
        flush=True,
    )
    logtools.log_configchanges()

    models_1bin, models_multibin, phi_range = phi_compare_runmodels(
        ip_orig=ip_orig,
        HPS=HPS,
        multibins=multibins,
        mechanism=mechanism,
        const_param=const_param,
        const_SMD=const_SMD,
        run_parallel=run_parallel,
        cfd_solver=cfd_solver,
        prevap=prevap,
        preruns_solvesteady=preruns_solvesteady,
        solve_steady=solve_steady,
        phi_range=phi_range,
        prev=prev,
        layout_kwargs=layout_kwargs,
    )

    logtools.log(level=0)
    logtools.log("phi range:", list(phi_range), level=0)
    logtools.log("1 bin CRNs at:", [m.fullname if m is not None else "[failed]" for m in models_1bin], level=0)
    logtools.log(
        "Multibin CRNs at:",
        {NB: [m.fullname if m is not None else "[failed]" for m in models] for NB, models in models_multibin.items()},
        level=0,
    )
    logtools.log()
    logtools.flush_all_logfiles()


if __name__ == "__main__":
    config.SOLVER_RTOL = 1e-5
    config.SOLVER_ATOL = 1e-7
    config.RUN_PARALLEL = True

    run_phi_compare(mechanism=mechanisms.z79)
