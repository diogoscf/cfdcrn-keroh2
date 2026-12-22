from __future__ import annotations

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.bridge.mod_layout import set_highpressure_temperature, wrap_layout_mod
from CFDCRN_KeroH2.bridge.util import append_to_cfdcrn_name_fc
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params
from CFDCRN_KeroH2.run_cases.default_highpT import default_high_pT
from CFDCRN_KeroH2.run_cases.util import runcase_with_preruns
from CFDCRN_KeroH2.util import config, constants, logtools, parallel, proxy

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels


def high_pT_runmodels(
    *,
    ip_orig: CRN_inlet_params,
    multibins: Iterable[int] = (),
    pT_pairs: Sequence[tuple[float, float]] | None = None,  # as atm, K
    prevap: bool = False,
    prev: str | CRN_HOPE | None = None,
    run_parallel: bool | None = None,
    adj_mdot: bool = False,
    adj_SMD: bool = False,
    cfd_solver: AvailableCFDModels = "RANS",
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    solve_steady: bool | None = None,
) -> tuple[list[str | None], dict[int, list[str | None]], Sequence[tuple[float, float]]]:

    if pT_pairs is None:
        pT_pairs = default_high_pT

    names_1bin: list[str | None] = [None] * len(pT_pairs)  # preallocate list for 1-bin models
    names_multibin: dict[int, list[str | None]] = {k: [None] * len(pT_pairs) for k in multibins}

    # store solved models for reuse by next starting models (both single bin and multibin)
    prev_solved: dict[int, dict[tuple[float, float], str]] = {1: {}, **{k: {} for k in multibins}}

    # modify_layout_func
    pv_kwargs: LoadOrGenLayoutKwargs = (
        {"force_non_spray_reactors": True, "force_spray_reactors": False} if prevap else {}
    )
    layout_kwargs = pv_kwargs | (layout_kwargs or {})  # merge with user kwargs

    ph = parallel.ParallelHandler(run_parallel=run_parallel)

    def get_best_prev_fc(Nbins: int, P: float, T: float) -> Callable[[], str | CRN_HOPE | None]:
        """Get the best previous model for the given N_bins, P, and T."""

        def _get_best_prev() -> str | CRN_HOPE | None:
            if Nbins not in prev_solved:
                return prev
            prev_dict = prev_solved[Nbins]
            if not prev_dict:
                return prev

            # get closest solved pressure => among those get closest solved temperature
            def _key(k: tuple[float, float]) -> tuple[float, float]:
                return (abs(k[0] - P), abs(k[1] - T))

            return prev_dict.get(min(prev_dict, key=_key))

        return _get_best_prev

    for i, (p_atm, T) in enumerate(pT_pairs):
        P = p_atm * constants.P_0  # convert to Pa
        # kwargs to bind loop variables
        logtools.log()  # Blank line for convenience
        logtools.log(f"Solving p={P / 1e5:.2f} bar and {T=:.2f} K")

        def callback_fn(crn: CRN_HOPE, i: int = i, P: float = P, T: float = T) -> None:
            if not crn.at_steady_state:
                logtools.warn(f"CRN {crn.fullname} did not reach steady state for {P / 1e5:.2f} bar and {T:.2f} K")
                return
            prev_solved[1][P, T] = crn.fullname
            names_1bin[i] = crn.fullname
            logtools.log(f"Finished single bin case for {P / 1e5:.2f} bar and {T:.2f} K")
            logtools.log(
                f"1 bin: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                level=0,
            )

        ip_loc = ip_orig.copy()
        mod_layout_fc = wrap_layout_mod(
            set_highpressure_temperature, ip_loc, P=P, T=T, scale_mdot_pressure=adj_mdot, update_SMD=adj_SMD
        )
        name = f"p{P / 1e5:.2f}bar_T{T:.1f}K"
        if adj_mdot:
            name = "adjmdot_" + ("adjSMD_" if adj_SMD and not prevap else "") + name
        ph.run(
            ph.with_params(
                runcase_with_preruns,
                inlet_params=ip_loc,
                layout_kwargs=layout_kwargs | {"modify_layout_func": mod_layout_fc},
                N_bins=1,
                solve_energy=True,
                cfd_solver=cfd_solver,
                name_fc=append_to_cfdcrn_name_fc(name),
                return_prevruns=False,
                prev=proxy(get_best_prev_fc(1, P, T)),
                solve_steady=solve_steady,
            ),
            callback=callback_fn,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
            name="1bin_" + name,
        )

        for N_bins, NB_runs in names_multibin.items():

            def callback_fn_mb(
                crn: CRN_HOPE,
                *,
                i: int = i,
                N_bins: int = N_bins,
                NB_runs: list[str | None] = NB_runs,
                P: float = P,
                T: float = T,
            ) -> None:
                if not crn.at_steady_state:
                    logtools.warn(
                        f"CRN {crn.fullname} ({N_bins} bins) did not reach steady state for"
                        f" {P / 1e5:.2f} bar and {T:.2f} K"
                    )
                    return
                prev_solved[N_bins][P, T] = crn.fullname
                NB_runs[i] = crn.fullname
                logtools.log(f"Finished {N_bins}-bin case for {P / 1e5:.2f} bar and {T:.2f} K")
                logtools.log(
                    f"{N_bins} bins: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                    level=0,
                )

            ip_loc = ip_orig.copy()
            mod_layout_fc = wrap_layout_mod(
                set_highpressure_temperature, ip_loc, P=P, T=T, scale_mdot_pressure=adj_mdot, update_SMD=adj_SMD
            )
            name = f"p{P / 1e5:.2f}bar_T{T:.1f}K"
            ph.run(
                ph.with_params(
                    runcase_with_preruns,
                    inlet_params=ip_loc,
                    layout_kwargs=layout_kwargs | {"modify_layout_func": mod_layout_fc},
                    N_bins=N_bins,
                    solve_energy=True,
                    cfd_solver=cfd_solver,
                    name_fc=append_to_cfdcrn_name_fc(name),
                    return_prevruns=False,
                    prev=proxy(get_best_prev_fc(N_bins, P, T)),
                    solve_steady=solve_steady,
                ),
                callback=callback_fn_mb,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
                name=f"{N_bins}bins_" + name,
            )

        logtools.log(f"Started all for p={P / 1e5:.2f} bar and {T=:.2f} K")
        logtools.log(level=0)  # Blank line for convenience

    success, _ = ph.await_all()
    ph.closejoin()
    if not success:
        logtools.error("Some parallel processes failed!")
        raise RuntimeError("Some parallel processes failed! See logs for details.")

    return names_1bin, names_multibin, pT_pairs


@logtools.logcompletion(message="Finished high pressure and temperature cases in {:.4f} s.", level=0)
def run_high_pT(
    *,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    log_to_stdout: bool = True,
    prevap: bool = False,
    HPS_init: float = 0.0,
    pT_pairs: Sequence[tuple[float, float]] | None = None,  # as atm, K
    run_parallel: bool | None = None,
    curr_logfolder: str | Path | None = None,
    cfd_solver: AvailableCFDModels = "RANS",
    logfile_name: str = "high_pT",
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    prev: str | CRN_HOPE | None = None,
    solve_steady: bool | None = None,
    adj_mdot: bool = False,
    adj_SMD: bool = False,
) -> None:
    logtools.init_logtofile(
        logfile_name,
        dup_to_stdout=log_to_stdout,
        rel_to_curr_dir=(curr_logfolder if curr_logfolder is not None else False),
    )

    ip_orig = CRN_inlet_params.init_from_default(HPS_init, mechanism)  # init from default
    logtools.log(
        f"High pressure and temperature, using HPS={HPS_init}, {mechanism}, {cfd_solver}",
        level=0,
        flush=True,
    )
    logtools.log_configchanges()

    names_1bin, names_multibin, pT_pairs = high_pT_runmodels(
        ip_orig=ip_orig,
        multibins=multibins,
        run_parallel=run_parallel,
        cfd_solver=cfd_solver,
        pT_pairs=pT_pairs,
        prevap=prevap,
        layout_kwargs=layout_kwargs,
        prev=prev,
        adj_mdot=adj_mdot,
        adj_SMD=adj_SMD,
        solve_steady=solve_steady,
    )

    logtools.log(level=0)
    logtools.log("p & T pairs:", list(pT_pairs), level=0)
    logtools.log("1 bin CRNs at:", [m if m is not None else "[failed]" for m in names_1bin], level=0)
    logtools.log(
        "Multibin CRNs at:",
        {NB: [m if m is not None else "[failed]" for m in models] for NB, models in names_multibin.items()},
        level=0,
    )
    logtools.log()
    logtools.flush_all_logfiles()


if __name__ == "__main__":
    config.SOLVER_RTOL = 1e-5
    config.SOLVER_ATOL = 1e-7
    config.RUN_PARALLEL = True

    plotting.toggle_latex("on")

    run_high_pT(mechanism=mechanisms.z79)

    plotting.showall()
