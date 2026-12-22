from __future__ import annotations

import math

import numpy as np

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.bridge.util import append_to_cfdcrn_name_fc
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params
from CFDCRN_KeroH2.run_cases.hps1_sprayreactors import SPRAY_REACTORS_HPS1CASES
from CFDCRN_KeroH2.run_cases.util import runcase_with_preruns
from CFDCRN_KeroH2.util import config, logtools, parallel

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels


def HPS_compare_runmodels(
    *,
    ip_orig: CRN_inlet_params,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    HPS_range: Sequence[float] | None = None,
    const_SMD: bool = True,
    prevap: bool = False,
    prev: str | CRN_HOPE | None = None,
    run_parallel: bool | None = None,
    cfd_solver: AvailableCFDModels = "RANS",
    solve_steady: bool | None = None,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
) -> tuple[list[str | None], dict[int, list[str | None]], Sequence[float]]:
    constant_params: tuple[str, ...] = ("PW", "AAI", "mdot_air")
    if const_SMD:
        constant_params += ("SMD_kero_inj",)

    const_params_dict = {k: ip_orig[k] for k in constant_params}
    HPS_orig = ip_orig["HPS"]
    layout_fname = (
        f"layout_manualcluster_{HPS_orig:.2f}_{cfd_solver}{'_CI' if not math.isclose(HPS_orig, 1.0) else ''}.pkl"
    )

    if HPS_range is None:
        # using set to remove HPS_orig if already within set
        # need the round to remove tiny floating point errors (otherwise set is sort of useless)
        HPS_range = sorted({HPS_orig, *np.round(np.linspace(0.0, 1.0, 11), 8).tolist()})
        if not prevap:
            HPS_range = HPS_range[:-1]  # remove 1.0 if not prevap (nonsense to run 1.0 with spray)

    models_1bin: list[str | None] = [None] * len(HPS_range)  # preallocate list for 1-bin models
    models_multibin: dict[int, list[str | None]] = {k: [None] * len(HPS_range) for k in multibins}

    default_layout_kwargs: LoadOrGenLayoutKwargs = (
        {"force_non_spray_reactors": True, "force_spray_reactors": False} if prevap else {}
    )
    if not prevap and math.isclose(HPS_orig, 1.0) and cfd_solver in SPRAY_REACTORS_HPS1CASES:
        default_layout_kwargs = {
            "force_spray_reactors": SPRAY_REACTORS_HPS1CASES[cfd_solver],
        }

    layout_kwargs = default_layout_kwargs | (layout_kwargs or {})  # merge with user kwargs

    ph = parallel.ParallelHandler(run_parallel=run_parallel)
    for i, HPS in enumerate(HPS_range):
        # kwargs to bind loop variables
        logtools.log()  # Blank line for convenience
        logtools.log(f"Solving {HPS=:.2f}")
        inlet_p = CRN_inlet_params.init_from_mechanism(const_params_dict | {"HPS": HPS}, mechanism)

        def callback_fn(crn: CRN_HOPE, i: int = i, HPS: float = HPS) -> None:
            if not crn.at_steady_state:
                logtools.warn(f"CRN {crn.fullname} did not reach steady state for {HPS=:.2f}")
                return
            models_1bin[i] = crn.fullname
            logtools.log(f"Finished single bin case for {HPS=:.2f}")
            logtools.log(
                f"1 bin: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                level=0,
            )

        ph.run(
            ph.with_params(
                runcase_with_preruns,
                inlet_params=inlet_p,
                layout_kwargs=layout_kwargs,
                N_bins=1,
                solve_energy=True,
                cfd_solver=cfd_solver,
                layout_fname=layout_fname,
                name_fc=append_to_cfdcrn_name_fc(f"hps_{HPS:.2f}"),
                return_prevruns=False,
                prev=prev,
                solve_steady=solve_steady,
            ),
            callback=callback_fn,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
            name=f"1bin_hps_{HPS:.2f}",
        )

        for N_bins, NB_runs in models_multibin.items():

            def callback_fn_mb(
                crn: CRN_HOPE,
                i: int = i,
                N_bins: int = N_bins,
                NB_runs: list[str | None] = NB_runs,
                HPS: float = HPS,
            ) -> None:
                if not crn.at_steady_state:
                    logtools.warn(f"CRN {crn.fullname} ({N_bins} bins) did not reach steady state for {HPS=:.2f}")
                    return
                NB_runs[i] = crn.fullname
                logtools.log(f"Finished {N_bins}-bin case for {HPS=:.2f}")
                logtools.log(
                    f"{N_bins} bins: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                    level=0,
                )

            ph.run(
                ph.with_params(
                    runcase_with_preruns,
                    inlet_params=inlet_p,
                    layout_kwargs=layout_kwargs,
                    N_bins=N_bins,
                    solve_energy=True,
                    cfd_solver=cfd_solver,
                    layout_fname=layout_fname,
                    name_fc=append_to_cfdcrn_name_fc(f"hps_{HPS:.2f}"),
                    return_prevruns=False,
                    prev=prev,
                    solve_steady=solve_steady,
                ),
                callback=callback_fn_mb,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
                name=f"{N_bins}bins_hps_{HPS:.2f}",
            )

        logtools.log(f"Started all for HPS={HPS:.2f}")
        logtools.log(level=0)  # Blank line for convenience

    success, _ = ph.await_all()
    ph.closejoin()
    if not success:
        logtools.error("Some parallel processes failed!")
        raise RuntimeError("Some parallel processes failed! See logs for details.")

    return models_1bin, models_multibin, HPS_range


@logtools.logcompletion(message="Finished HPS comparison in {:.4f} s.", level=0)
def run_hps_compare(
    *,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    log_to_stdout: bool = True,
    const_SMD: bool = False,
    prevap: bool = False,
    HPS_init: float = 0.0,
    HPS_range: Sequence[float] | None = None,
    run_parallel: bool | None = None,
    curr_logfolder: str | Path | None = None,
    cfd_solver: AvailableCFDModels = "RANS",
    logfile_name: str = "hps_compare",
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    prev: str | CRN_HOPE | None = None,
    solve_steady: bool | None = None,
) -> None:
    logtools.init_logtofile(
        logfile_name,
        dup_to_stdout=log_to_stdout,
        rel_to_curr_dir=(curr_logfolder if curr_logfolder is not None else False),
    )

    ip_orig = CRN_inlet_params.init_from_default(HPS_init, mechanism)  # init from default
    SMD_part = f"{'constant' if const_SMD else 'adjusted'} SMD" if not prevap else "pre-vapourised"
    logtools.log(
        f"HPS comparison from HPS={HPS_init}, {mechanism}, {SMD_part}, {cfd_solver}",
        level=0,
        flush=True,
    )
    logtools.log_configchanges()

    models_1bin, models_multibin, hps_range = HPS_compare_runmodels(
        ip_orig=ip_orig,
        multibins=multibins,
        mechanism=mechanism,
        const_SMD=const_SMD,
        run_parallel=run_parallel,
        cfd_solver=cfd_solver,
        prevap=prevap,
        HPS_range=HPS_range,
        layout_kwargs=layout_kwargs,
        prev=prev,
        solve_steady=solve_steady,
    )

    logtools.log(level=0)
    logtools.log("HPS range:", list(hps_range), level=0)
    logtools.log("1 bin CRNs at:", [m if m is not None else "[failed]" for m in models_1bin], level=0)
    logtools.log(
        "Multibin CRNs at:",
        {NB: [m if m is not None else "[failed]" for m in models] for NB, models in models_multibin.items()},
        level=0,
    )
    logtools.log()
    logtools.flush_all_logfiles()


if __name__ == "__main__":
    config.SOLVER_RTOL = 1e-5
    config.SOLVER_ATOL = 1e-7
    config.RUN_PARALLEL = True

    plotting.toggle_latex("on")

    run_hps_compare(mechanism=mechanisms.z79)

    plotting.showall()
