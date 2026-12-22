"""
Run several cases in parallel.
Esepcially useful on HPC clusters, with logging to file and parallelising, but can also be used on a local machine.

Run `python run.py --help` for more information on the command line arguments.
"""

from __future__ import annotations

import argparse
import itertools
import math
import pathlib
import sys
import traceback

from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.run_cases.cluster_compare import run_cluster_compare
from CFDCRN_KeroH2.run_cases.high_pT import run_high_pT
from CFDCRN_KeroH2.run_cases.hps_compare import run_hps_compare
from CFDCRN_KeroH2.run_cases.main import run_main
from CFDCRN_KeroH2.run_cases.phi_compare import run_phi_compare
from CFDCRN_KeroH2.run_cases.smd_compare import run_smd_compare
from CFDCRN_KeroH2.util import config, logtools, parallel

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final, Literal

    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CRN import CRN_layout

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "name",
        help="A name for the run, to be used in log folders.",
        nargs="?",
        type=str,
        default="run",
    )
    parser.add_argument(
        "--max-procs",
        help="Maximum number of processes to use. Default: number of CPU cores",
        type=int,
        default=config.MAX_PROCESSES,
    )
    parser.add_argument(
        "--hps",
        help="Hydrogen power share (for the CFD case). Default: 0.0",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--case",
        help="Case to run. Default: main",
        choices=("main", "high_pT", "cluster_compare", "hps_compare", "phi_compare", "smd_compare", "tols"),
        default="main",
    )
    parser.add_argument(
        "--solver",
        help="CFD solver to use. Default: RANS",
        choices=("RANS", "SBES"),
        default="RANS",
    )
    parser.add_argument(
        "--mechanism",
        help="Chemical mechanism to use. Default: z79",
        choices=("z79", "hychem_nox_skeletal", "hychem_skeletal", "wen"),
        default="z79",
    )
    parser.add_argument(
        "--logroot",
        help="Root folder for logs. Default: current working directory",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--Nbins",
        type=int,
        help="Number of bins for the spray reactor (only where relevant). Default: 1",
        default=1,
    )
    parser.add_argument(
        "--multibins",
        nargs="+",
        type=int,
        help="Range of number of bins for the spray reactor (only where relevant). "
        "Default: none if Nbins is 1, otherwise [Nbins]",
        default=None,
    )
    parser.add_argument(
        "--param-range",
        nargs="+",
        type=float,
        help="Range of cases to run "
        "(for cases where applicable, e.g. range of phi for phi_compare or HPS for hps_compare). "
        "Note that for high_pT, the values are packed into pairs of (P, T) in atm and K respectively. "
        "Defaults to full range (e.g. 0.0 to 1.0 for hps_compare).",
        default=None,
    )
    parser.add_argument(
        "--energy",
        action=argparse.BooleanOptionalAction,
        help="Whether to solve energy equation (only affects cases where this is not preset). Default: True",
        default=True,
    )
    parser.add_argument(
        "--spray",
        action=argparse.BooleanOptionalAction,
        help="Whether to use spray reactors (only affects cases where this is not preset). Default: True",
        default=True,
    )
    parser.add_argument(
        "--adtss",
        action=argparse.BooleanOptionalAction,
        help="Whether to use advance_to_steady_state instead of solve_steady. Default: None (use default)",
        default=None,
    )
    parser.add_argument(
        "--prev",
        type=str,
        help="Path to previous case (pickle file) to use for initial conditions. Default: None",
        default=None,
    )
    parser.add_argument(
        "--prev-spray-off",
        action="store_true",  # => default is False
        help="Keep spray bins off if they are off in prev. Default: False",
    )
    parser.add_argument(
        "--hpt-adj-mdot",
        action="store_true",  # => default is False
        help="Adjust mass flow rates for high pressure cases. Only for high_pT. Default: False",
    )
    parser.add_argument(
        "--hpt-adj-smd",
        action="store_true",  # => default is False
        help="Adjust SMD for high pressure cases. Only for high_pT, if --hpt-adj-mdot is used. Default: False",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        help="Interval at which to print heartbeat messages, in seconds. "
        "If 0 or negative, no heartbeat messages are printed. Default: 300.0",
        default=300.0,
    )
    parser.add_argument(
        "--atol",
        type=float,
        help="Absolute tolerance for the solver. Default: 1e-8",
        default=1e-8,
    )
    parser.add_argument(
        "--rtol",
        type=float,
        help="Relative tolerance for the solver. Default: 1e-5",
        default=1e-5,
    )

    args = parser.parse_args()

    args_logroot: str | None = args.logroot
    args_atol: float = args.atol
    args_rtol: float = args.rtol

    config.RUN_PARALLEL = True  # in HPC, run parallel
    config.MAX_PROCESSES = args.max_procs  # set max processes from command line argument
    config.SOLVER_ATOL = args_atol
    config.SOLVER_RTOL = args_rtol

    logtools.LOGLEVEL = 5  # logging to file so ok to have relatively high log level

    mech_name: str = args.mechanism
    mech: str = getattr(mechanisms, mech_name)  # z79 or hychem_nox_skeletal or hychem_skeletal
    logtools.LogClass.default_dup_to_stdout = True

    cfd_solver: Literal["RANS", "SBES"] = args.solver  # RANS, SBES
    HPS_init: Final[float] = args.hps  # HPS to determine CFD case (0.0, 0.6 or 1.0)
    solve_energy: bool = args.energy
    prev: str | None = args.prev
    prev_spray_off: bool = args.prev_spray_off
    use_spray: bool = args.spray
    hptadj_mdot: bool = args.hpt_adj_mdot
    hptadj_SMD: bool = args.hpt_adj_smd

    adtss_arg: bool | None = args.adtss
    solve_steady: bool | None = None if adtss_arg is None else not adtss_arg

    param_range: list[float] | None = args.param_range

    N_bins: int = args.Nbins

    args_multibins: list[int] | None = args.multibins
    default_multibin = [N_bins] if N_bins > 1 else []
    multibins: list[int] = args_multibins if args_multibins is not None else default_multibin

    case_to_run: Literal["main", "high_pT", "cluster_compare", "hps_compare", "phi_compare", "smd_compare", "tols"] = (
        args.case
    )
    title: str = args.name
    heartbeat_interval: float = args.heartbeat_interval

    logtools.init_logtofile(
        title, dup_to_stdout=True, rel_to_curr_dir=pathlib.Path(args_logroot) if args_logroot is not None else False
    )
    logtools.log(
        f"Running: {title} (case: {case_to_run}, mechanism: {mech}, solver: {cfd_solver}, HPS: {HPS_init})",
        level=0,
        flush=True,
    )
    arg_d: dict[str, object] = vars(args)
    logtools.log(f"Args: {arg_d}", level=0, flush=True)
    logtools.log_configchanges()

    # 0 or negative means no heartbeat in this function
    logtools.heartbeat_message(interval=heartbeat_interval, msg=f"{title} alive...")

    # by default, will NOT stay off
    layout_kwargs: LoadOrGenLayoutKwargs | None = {"match_init_keep_sprayoff": True} if prev_spray_off else None

    ph = parallel.ParallelHandler()

    if case_to_run == "main":
        ph.run(
            ph.with_params(
                run_main,
                HPS=HPS_init,
                draw_graph=False,
                solve_energy=solve_energy,
                prevap=not use_spray,
                mechanism=mech,
                log_to_stdout=True,
                cfd_solver=cfd_solver,
                curr_logfolder=logtools.LOGFOLDER,
                prev=prev,
                N_bins=N_bins,
                layout_kwargs=layout_kwargs,
                solve_steady=solve_steady,
            ),
            name=title,
        )

    if case_to_run == "smd_compare":
        ph.run(
            ph.with_params(
                run_smd_compare,
                cfd_solver=cfd_solver,
                HPS=HPS_init,
                multibins=multibins,
                mechanism=mech,
                solve_energy=solve_energy,
                log_to_stdout=True,
                curr_logfolder=logtools.LOGFOLDER,
                smd_range=param_range,
                prev=prev,
                layout_kwargs=layout_kwargs,
                solve_steady=solve_steady,
            ),
            name=title,
        )

    if case_to_run == "cluster_compare":
        clusters_to_combine = [int(p) for p in param_range] if param_range is not None else None
        ph.run(
            ph.with_params(
                run_cluster_compare,
                multibins=multibins,
                mechanism=mech,
                solve_energy=solve_energy,
                prevap=not use_spray,
                log_to_stdout=True,
                clusters_to_combine=clusters_to_combine,
                cfd_solver=cfd_solver,
                HPS_init=HPS_init,
                prev=prev,
                curr_logfolder=logtools.LOGFOLDER,
                layout_kwargs=layout_kwargs,
                solve_steady=solve_steady,
            ),
            name=title,
        )

    if case_to_run == "high_pT":
        if param_range is not None and len(param_range) % 2 != 0:
            raise ValueError("param_range for high_pT must be a list of pairs of (P, T) values.")
        pT_pairs = tuple(itertools.batched(param_range, n=2, strict=True)) if param_range is not None else None
        ph.run(
            ph.with_params(
                run_high_pT,
                multibins=multibins,
                mechanism=mech,
                log_to_stdout=True,
                pT_pairs=pT_pairs,
                prevap=not use_spray,
                HPS_init=HPS_init,
                cfd_solver=cfd_solver,
                curr_logfolder=logtools.LOGFOLDER,
                prev=prev,
                layout_kwargs=layout_kwargs,
                adj_mdot=hptadj_mdot,
                adj_SMD=hptadj_SMD,
                solve_steady=solve_steady,
            ),
            name=title,
        )

    def add_keroinlet(layout: CRN_layout) -> CRN_layout:
        layout.inj_conn["kero_liquid"][0] = 1.0  # arbitrary value that will be set to correct value
        return layout

    if case_to_run == "hps_compare":
        if math.isclose(HPS_init, 1.0):
            layout_kwargs = (layout_kwargs or {}) | {"modify_layout_func": add_keroinlet}
        ph.run(
            ph.with_params(
                run_hps_compare,
                multibins=multibins,
                mechanism=mech,
                log_to_stdout=True,
                const_SMD=False,
                prevap=not use_spray,
                HPS_init=HPS_init,
                cfd_solver=cfd_solver,
                curr_logfolder=logtools.LOGFOLDER,
                layout_kwargs=layout_kwargs,
                HPS_range=param_range,
                prev=prev,
                solve_steady=solve_steady,
            ),
            name=title,
        )

    if case_to_run == "phi_compare":
        ph.run(
            ph.with_params(
                run_phi_compare,
                multibins=multibins,
                mechanism=mech,
                log_to_stdout=True,
                const_SMD=False,
                prevap=not use_spray,
                HPS=HPS_init,
                cfd_solver=cfd_solver,
                const_param="PW",
                curr_logfolder=logtools.LOGFOLDER,
                phi_range=param_range,
                prev=prev,
                layout_kwargs=layout_kwargs,
                solve_steady=solve_steady,
            ),
            name=title,
        )

    if case_to_run == "tols":
        # test tolerances
        for atol in (1e-7, 1e-8, 1e-10):
            for rtol in (1e-5, 1e-6, 1e-8, 1e-10):
                config.SOLVER_ATOL = atol
                config.SOLVER_RTOL = rtol
                shortname = {
                    mechanisms.z79: "z79",
                    mechanisms.hychem_nox_skeletal: "hyc",
                    mechanisms.hychem_skeletal: "hycNN",
                    mechanisms.wen: "wen",
                }
                name_pfix = shortname.get(mech, mech) + ("e" if solve_energy else "ne") + ("" if use_spray else "_pv")
                ph.run(
                    ph.with_params(
                        run_main,
                        HPS=HPS_init,
                        draw_graph=False,
                        solve_energy=solve_energy,
                        prevap=not use_spray,
                        mechanism=mech,
                        log_to_stdout=True,
                        cfd_solver=cfd_solver,
                        curr_logfolder=logtools.LOGFOLDER,
                        logfile_name=f"{name_pfix}_{atol}_{rtol}",
                        N_bins=N_bins,
                        prev=prev,
                        layout_kwargs=layout_kwargs,
                        solve_steady=solve_steady,
                    ),
                    name=f"{name_pfix}_{atol}_{rtol}",
                )

    logtools.flush_all_logfiles()  # files aren't always flushed properly => force that here

    success, errors = ph.await_all(raise_errors=False)
    ph.closejoin()  # make sure all has finished as expected

    logtools.flush_all_logfiles()  # files aren't always flushed properly => force that after await all

    if not success:
        logtools.error("Some parallel processes failed!")
        for i, e in errors:
            logtools.error(f"Error in process {i}", blank_line_after=False)
            logtools.error(*traceback.format_exception(e), blank_line_before=False)

        logtools.logtime(
            start=None,
            message="Finished with errors. Total runtime: {:.2f}s",
            colour="yellow",
            flush=True,
            msgtype="DONE",
            level=-1,
        )
        logtools.flush_all_logfiles()  # files aren't always flushed properly => force before sys exit

        sys.exit(1)  # exit status 1 to indicate failure
    else:
        logtools.log()  # blank line
        logtools.logtime(
            start=None, message="All done! Total runtime: {:.2f}s", colour="green", flush=True, msgtype="DONE", level=-1
        )

    logtools.flush_all_logfiles()  # files aren't always flushed properly => force that here
