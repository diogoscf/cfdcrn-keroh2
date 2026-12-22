from CFDCRN_KeroH2.run_cases.util import runcase_with_preruns
from CFDCRN_KeroH2.util import config, logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path
    from typing import Unpack

    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params
    from CFDCRN_KeroH2.run_cases.util import RunStackCommonArgsKwargs


def _init_logging_run(
    *,
    logfile_name: str,
    log_to_stdout: bool,
    layout_kwargs: LoadOrGenLayoutKwargs | None,
    curr_logfolder: str | Path | None,
    solve_energy: bool,
    mechanism: str | None,
    cfd_solver: str,
) -> None:
    logtools.init_logtofile(
        logfile_name,
        dup_to_stdout=log_to_stdout,
        rel_to_curr_dir=(curr_logfolder if curr_logfolder is not None else False),
    )
    mechanism = mechanism or "[unknown mech]"
    logtools.log(
        f"Running case with energy {'on' if solve_energy else 'off'}, {mechanism}, {cfd_solver}",
        flush=True,
    )
    logtools.log_configchanges()
    if layout_kwargs:
        logtools.log(f"Pre-set layout kwargs: {layout_kwargs}")


def run_main(
    *,
    inlet_params: CRN_inlet_params | None = None,
    HPS: float | None = None,
    mechanism: str | None = None,
    solve_energy: bool = False,
    log_to_stdout: bool = True,
    run_pv_first: bool | None = None,
    run_noenergy_first: bool | None = None,
    run_1bin_first: bool | None = None,
    run_hychem_no_nox_first: bool | None = None,
    curr_logfolder: str | Path | None = None,
    logfile_name: str = "main",
    N_bins: int = 1,
    prevap: bool = False,
    solve_steady: bool | None = None,
    preruns_solvesteady: bool | None = None,
    print_emissions: bool = True,
    error_on_no_steady: bool = False,
    prev: str | CRN_HOPE | None = None,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    prerun_frozenspray: bool | None = None,
    **kwargs: Unpack[RunStackCommonArgsKwargs],
) -> tuple[CRN_HOPE, dict[str, CRN_HOPE]]:
    _init_logging_run(
        logfile_name=logfile_name,
        log_to_stdout=log_to_stdout,
        layout_kwargs=layout_kwargs,
        curr_logfolder=curr_logfolder,
        solve_energy=solve_energy,
        mechanism=mechanism,
        cfd_solver=kwargs.get("cfd_solver") or "[unknown solver]",
    )

    default_layout_kwargs: LoadOrGenLayoutKwargs = (
        {"force_non_spray_reactors": True, "force_spray_reactors": False} if prevap else {}
    )
    layout_kwargs = default_layout_kwargs | (layout_kwargs or {})

    return runcase_with_preruns(
        inlet_params=inlet_params,
        HPS=HPS,
        mechanism=mechanism,
        solve_energy=solve_energy,
        run_pv_first=run_pv_first,
        run_noenergy_first=run_noenergy_first,
        run_1bin_first=run_1bin_first,
        run_hychem_no_nox_first=run_hychem_no_nox_first,
        N_bins=N_bins,
        solve_steady=solve_steady,
        preruns_solvesteady=preruns_solvesteady,
        print_emissions=print_emissions,
        error_on_no_steady=error_on_no_steady,
        prev=prev,
        prerun_frozenspray=prerun_frozenspray,
        layout_kwargs=layout_kwargs,
        **kwargs,
    )


if __name__ == "__main__":
    config.SOLVER_ATOL = 1e-8
    config.SOLVER_RTOL = 1e-6
    logtools.LOGLEVEL = 5
    runcase_with_preruns(
        HPS=1.0,
        draw_graph=False,
        solve_energy=False,
        run_pv_first=False,
        run_noenergy_first=False,
        run_1bin_first=False,
        cfd_solver="RANS",
        N_bins=1,
    )
