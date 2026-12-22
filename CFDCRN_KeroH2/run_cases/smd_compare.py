from __future__ import annotations

import numpy as np

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.bridge.util import append_to_cfdcrn_name_fc
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params
from CFDCRN_KeroH2.run_cases.util import runcase_with_preruns
from CFDCRN_KeroH2.util import config, firstmatch_bidir, logtools, parallel, proxy

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels


def smd_compare_runmodels(
    *,
    HPS: float = 0.0,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    solve_energy: bool = False,
    smd_range: Sequence[float] | None = None,
    cfd_solver: AvailableCFDModels | None = None,
    prev: str | CRN_HOPE | None = None,
    solve_steady: bool | None = None,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
) -> tuple[CRN_HOPE | None, list[str | None], dict[int, list[str | None]], Sequence[float]]:
    ip_orig = CRN_inlet_params.init_from_default(HPS, mechanism)  # init from default
    constant_params = ("HPS", "AAI", "mdot_air", "PW")

    const_params_dict = {k: ip_orig[k] for k in constant_params}
    smd_init = ip_orig["SMD_kero_inj"]
    if smd_range is None:
        smd_range = (
            5.0e-6,
            7.5e-6,
            10e-6,
            smd_init,  # ~12/13 μm for HPS=0.0, ~27/28 μm for HPS=0.6
            *np.linspace(15.0e-6, 40.0e-6, 6).tolist(),
            *np.linspace(50.0e-6, 120.0e-6, 8).tolist(),
        )

    models_1bin: list[str | None] = [None] * len(smd_range)  # preallocate list for 1-bin models
    models_multibin: dict[int, list[str | None]] = {k: [None] * len(smd_range) for k in multibins}

    prerun: str | CRN_HOPE
    if prev is None:
        crnmodel_nospray, preruns = runcase_with_preruns(
            inlet_params=ip_orig,
            layout_kwargs={"force_non_spray_reactors": True} | (layout_kwargs or {}),
            solve_energy=solve_energy,
            cfd_solver=cfd_solver,
            solve_steady=solve_steady,
        )

        logtools.log(
            "Finished pre-vapourised case. Emissions: "
            f"{crnmodel_nospray.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}"
        )

        prerun = preruns.get("noenergy", crnmodel_nospray)
    else:
        crnmodel_nospray = None
        prerun = prev

    # for the first few 1-bin case, use the pre-vapourised case (no energy) as initial guess
    # it is not available if solve_energy is False, then we can just use crnmodel_nospray as it has no energy
    ph = parallel.ParallelHandler()
    for i, smd in enumerate(smd_range):
        logtools.log()  # Blank line for convenience
        logtools.log(f"Solving SMD={smd * 1e6:.2f} μm")
        inlet_p = CRN_inlet_params.init_from_mechanism(const_params_dict | {"SMD_kero_inj": smd}, mechanism)
        namefc = append_to_cfdcrn_name_fc(f"SMD_{smd * 1e6:.1f}")

        def callback_fn(crn: CRN_HOPE, /, i: int = i, smd: float = smd) -> None:
            if not crn.at_steady_state:
                logtools.warn(f"CRN {crn.fullname} did not reach steady state for SMD={smd * 1e6:.2f} μm")
                return
            models_1bin[i] = crn.fullname

            logtools.log(f"Finished single bin case for SMD={smd * 1e6:.2f} μm")
            logtools.log(
                f"1 bin: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                level=0,
            )

        # get the closest previous succesfully finished run to use as initial guess
        def closest_1bin_run(i: int = i) -> str | CRN_HOPE:
            # set max_dist to 5 as a prev run that is too far is worse than no prev run, too different to be good guess
            match = firstmatch_bidir(models_1bin, lambda run: run is not None, init=i, default=None, max_dist=5)
            return match or prerun

        ph.run(
            ph.with_params(
                runcase_with_preruns,
                inlet_params=inlet_p,
                cfd_solver=cfd_solver,
                N_bins=1,
                prev=proxy(closest_1bin_run),  # proxy to only evaluate at start, when other runs might be done
                solve_energy=solve_energy,
                name_fc=namefc,
                return_prevruns=False,
                layout_kwargs=layout_kwargs,
                solve_steady=solve_steady,
            ),
            callback=callback_fn,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
            name=f"1bin_SMD_{smd * 1e6:.1f}",
        )

        for N_bins, NB_runs in models_multibin.items():
            namefc = append_to_cfdcrn_name_fc(f"SMD_{smd * 1e6:.1f}")

            def callback_fn_mb(
                crn: CRN_HOPE,
                /,
                i: int = i,
                smd: float = smd,
                N_bins: int = N_bins,
                NB_runs: list[str | None] = NB_runs,
            ) -> None:
                if not crn.at_steady_state:
                    logtools.warn(
                        f"CRN {crn.fullname} ({N_bins} bins) did not reach steady state for SMD={smd * 1e6:.2f} μm"
                    )
                    return
                NB_runs[i] = crn.fullname
                logtools.log(f"Finished {N_bins}-bin case for SMD={smd * 1e6:.2f} μm")
                logtools.log(
                    f"{N_bins} bins: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                    level=0,
                )

            def get_closestrun(NB_runs: list[str | None] = NB_runs, i: int = i) -> str | CRN_HOPE:
                # set max_dist to 5 as prev run that is too far is worse than no prev, too different to be good guess
                match = firstmatch_bidir(NB_runs, lambda run: run is not None, init=i, default=None, max_dist=5)
                return match or closest_1bin_run(i)

            # for the first multibin case, use the 1-bin case as initial guess
            #   => single bin spray_init is interpreted as same parameters for each bin (using RR dist for rdroplet)
            ph.run(
                ph.with_params(
                    runcase_with_preruns,
                    inlet_params=inlet_p,
                    N_bins=N_bins,
                    cfd_solver=cfd_solver,
                    prev=proxy(get_closestrun),  # use proxy to only evaluate at start, when prev runs might be done
                    solve_energy=solve_energy,
                    name_fc=namefc,
                    return_prevruns=False,
                    layout_kwargs=layout_kwargs,
                    solve_steady=solve_steady,
                ),
                callback=callback_fn_mb,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
                name=f"{N_bins}bins_SMD_{smd * 1e6:.1f}",
            )

        logtools.log(f"Started all for SMD={smd * 1e6:.2f} μm")
        logtools.log(level=0)  # Blank line for convenience

    success, _ = ph.await_all()
    ph.closejoin()
    if not success:
        logtools.error("Some parallel processes failed!")
        raise RuntimeError("Some parallel processes failed! See logs for details.")

    return crnmodel_nospray, models_1bin, models_multibin, smd_range


@logtools.logcompletion(message="Finished SMD comparison in {:.4f} s.", level=0)
def run_smd_compare(
    *,
    HPS: float = 0.0,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    solve_energy: bool = False,
    solve_steady: bool | None = None,
    log_to_stdout: bool = True,
    curr_logfolder: str | Path | None = None,
    smd_range: Sequence[float] | None = None,
    cfd_solver: AvailableCFDModels = "RANS",
    prev: str | CRN_HOPE | None = None,
    logfile_name: str = "smd_compare",
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
) -> None:
    logtools.init_logtofile(
        logfile_name,
        dup_to_stdout=log_to_stdout,
        rel_to_curr_dir=(curr_logfolder if curr_logfolder is not None else False),
    )
    logtools.log(
        f"SMD comparison with energy {'on' if solve_energy else 'off'}, {mechanism}, {cfd_solver}", level=0, flush=True
    )
    logtools.log_configchanges()

    crnmodel_nospray, models_1bin, models_multibin, smd_range = smd_compare_runmodels(
        HPS=HPS,
        multibins=multibins,
        mechanism=mechanism,
        solve_steady=solve_steady,
        solve_energy=solve_energy,
        smd_range=smd_range,
        cfd_solver=cfd_solver,
        prev=prev,
        layout_kwargs=layout_kwargs,
    )

    logtools.log(level=0)
    logtools.log("SMD range:", [smd * 1e6 for smd in smd_range], level=0)
    if crnmodel_nospray is not None:  # is None if a prev is provided by user
        logtools.log("CRN pre-vap at:", crnmodel_nospray.fullname, level=0)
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

    run_smd_compare(mechanism=mechanisms.z79, solve_energy=False)

    plotting.showall()
