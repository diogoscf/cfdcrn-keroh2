from __future__ import annotations

from collections.abc import Mapping  # isinstance check for Mapping

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.bridge.util import append_to_cfdcrn_name_fc
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.CRN import CRN_HOPE, CRN_inlet_params
from CFDCRN_KeroH2.run_cases.cluster_combinations import COMBINATIONS_MAP, combinedcluster_layoutfname
from CFDCRN_KeroH2.run_cases.util import runcase_with_preruns
from CFDCRN_KeroH2.util import config, logtools, parallel

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Sequence
    from pathlib import Path

    from CFDCRN_KeroH2.bridge.cfd_to_crn import RecombineClustersType
    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels


def clustering_compare_runmodels(
    *,
    inlet_params: CRN_inlet_params,
    clusters_to_combine_map: Mapping[int, RecombineClustersType],
    cfd_solver: AvailableCFDModels,
    multibins: Iterable[int] = (),
    prevap: bool = False,
    solve_energy: bool = True,
    run_parallel: bool | None = None,
    prev: str | CRN_HOPE | None = None,
    solve_steady: bool | None = None,
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
) -> tuple[list[CRN_HOPE | None], list[CRN_HOPE | None], dict[int, list[CRN_HOPE | None]]]:

    models_prevap: list[CRN_HOPE | None] = [None] * len(clusters_to_combine_map)  # preallocate list for pre-vapourised
    models_noenergy: list[CRN_HOPE | None] = [None] * len(clusters_to_combine_map)  # preallocate list for no energy
    models_1bin: list[CRN_HOPE | None] = [None] * len(clusters_to_combine_map)  # preallocate list for 1-bin models
    models_multibin: dict[int, list[CRN_HOPE | None]] = {k: [None] * len(clusters_to_combine_map) for k in multibins}

    default_layout_kwargs: LoadOrGenLayoutKwargs = (
        {"force_non_spray_reactors": True, "force_spray_reactors": False} if prevap else {}
    )
    layout_kwargs = default_layout_kwargs | (layout_kwargs or {})  # merge with user kwargs

    ph = parallel.ParallelHandler(run_parallel=run_parallel)
    for i, (n_clusters, combined_clusters) in enumerate(clusters_to_combine_map.items()):
        layout_fname = combinedcluster_layoutfname(inlet_params["HPS"], cfd_solver, N_clusters=n_clusters)
        # kwargs to bind loop variables
        logtools.log()
        logtools.log(f"Running cases for {n_clusters}")
        logtools.log(f"Recombining clusters: {combined_clusters}", level=3)
        name = f"N{n_clusters}"

        def callback_fn(crns: tuple[CRN_HOPE, dict[str, CRN_HOPE]], i: int = i, name: Hashable = name) -> None:
            if (crn_pv := crns[1].get("pv")) is not None:
                models_noenergy[i] = crn_pv
                logtools.log(
                    f"Finished pre-vapourised case for {name}. Emissions: "
                    f"{crn_pv.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}"
                )

            if (crn_noe := crns[1].get("noenergy")) is not None:
                models_noenergy[i] = crn_noe
                logtools.log(
                    f"Finished no energy case for {name}. Emissions: "
                    f"{crn_noe.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}"
                )

            crn = crns[0]
            if not crn.at_steady_state:
                logtools.warn(f"CRN {crn.fullname} did not reach steady state for {name}")
                return

            models_1bin[i] = crn
            logtools.log(f"Finished single bin case for {name}")
            logtools.log(
                f"1 bin: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                level=0,
            )

        ph.run(
            ph.with_params(
                runcase_with_preruns,
                inlet_params=inlet_params,
                N_bins=1,
                solve_energy=solve_energy,
                cfd_solver=cfd_solver,
                recombine_clusters=combined_clusters,
                layout_fname=layout_fname,
                layout_kwargs=layout_kwargs,
                prev=prev,
                name_fc=append_to_cfdcrn_name_fc(name),
                solve_steady=solve_steady,
            ),
            callback=callback_fn,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
            name=f"1bin_{name}",
        )

        for N_bins, NB_runs in models_multibin.items():

            def callback_fn_mb(
                crn: CRN_HOPE,
                i: int = i,
                name: Hashable = name,
                N_bins: int = N_bins,
                NB_runs: list[CRN_HOPE | None] = NB_runs,
            ) -> None:
                if not crn.at_steady_state:
                    logtools.warn(f"CRN {crn.fullname} ({N_bins} bins) did not reach steady state for {name}")
                    return
                NB_runs[i] = crn
                logtools.log(f"Finished {N_bins}-bin case for {name}")
                logtools.log(
                    f"{N_bins} bins: {crn.species_emissions(('NO', 'CO'), unit_out='ppm', dry=True, O2_adj=True)}",
                    level=0,
                )

            ph.run(
                ph.with_params(
                    runcase_with_preruns,
                    inlet_params=inlet_params,
                    N_bins=N_bins,
                    solve_energy=solve_energy,
                    cfd_solver=cfd_solver,
                    recombine_clusters=combined_clusters,
                    layout_fname=layout_fname,
                    layout_kwargs=layout_kwargs,
                    prev=prev,
                    name_fc=append_to_cfdcrn_name_fc(name),
                    return_prevruns=False,  # prevruns will be very similar to 1-bin case
                    solve_steady=solve_steady,
                ),
                callback=callback_fn_mb,  # ty: ignore[invalid-argument-type] (see https://github.com/astral-sh/ty/issues/4539)
                name=f"{N_bins}bins_{name}",
            )

        logtools.log(f"Started all for {n_clusters} clusters")
        logtools.log(level=0)  # Blank line for convenience

    success, _ = ph.await_all()
    ph.closejoin()
    if not success:
        logtools.error("Some parallel processes failed!")
        raise RuntimeError("Some parallel processes failed! See logs for details.")

    return models_prevap, models_1bin, models_multibin


@logtools.logcompletion(message="Finished cluster comparison in {:.4f} s.", level=0)
def run_cluster_compare(
    *,
    multibins: Iterable[int] = (),
    mechanism: str = mechanisms.z79,
    log_to_stdout: bool = True,
    HPS_init: float = 0.0,
    run_parallel: bool | None = None,
    prevap: bool = False,
    cfd_solver: AvailableCFDModels = "RANS",
    solve_energy: bool = False,
    clusters_to_combine: Mapping[int, RecombineClustersType] | Sequence[int] | None = None,
    prev: str | CRN_HOPE | None = None,
    curr_logfolder: str | Path | None = None,
    logfile_name: str = "cluster_compare",
    layout_kwargs: LoadOrGenLayoutKwargs | None = None,
    solve_steady: bool | None = None,
) -> None:
    logtools.init_logtofile(
        logfile_name,
        dup_to_stdout=log_to_stdout,
        rel_to_curr_dir=(curr_logfolder if curr_logfolder is not None else False),
    )
    logtools.log(
        f"Clustering comparison (HPS={HPS_init:.2f}) with energy {'on' if solve_energy else 'off'},"
        f" {mechanism}, {cfd_solver}",
        level=0,
        flush=True,
    )
    logtools.log_configchanges()

    ip_orig = CRN_inlet_params.init_from_default(HPS_init, mechanism)  # init from default

    default_combine_map = COMBINATIONS_MAP[cfd_solver][f"{HPS_init:.2f}"]
    if clusters_to_combine is None:
        clusters_to_combine = default_combine_map
    elif not isinstance(clusters_to_combine, Mapping):
        clusters_to_combine = {N: default_combine_map[N] for N in clusters_to_combine}

    models_nospray, models_1bin, models_multibin = clustering_compare_runmodels(
        inlet_params=ip_orig,
        clusters_to_combine_map=clusters_to_combine,
        multibins=multibins,
        solve_energy=solve_energy,
        cfd_solver=cfd_solver,
        run_parallel=run_parallel,
        prevap=prevap,
        prev=prev,
        layout_kwargs=layout_kwargs,
        solve_steady=solve_steady,
    )

    logtools.log(level=0)
    logtools.log("Clusters:", list(clusters_to_combine), level=0)
    logtools.log("CRN pre-vap at:", [m.fullname if m is not None else "[N/A]" for m in models_nospray], level=0)
    logtools.log("1 bin CRNs at:", [m.fullname if m is not None else "[N/A]" for m in models_1bin], level=0)
    logtools.log(
        "Multibin CRNs at:",
        {NB: [m.fullname if m is not None else "[N/A]" for m in models] for NB, models in models_multibin.items()},
        level=0,
    )
    logtools.log()
    logtools.flush_all_logfiles()


if __name__ == "__main__":
    config.SOLVER_RTOL = 1e-5
    config.SOLVER_ATOL = 1e-7
    config.RUN_PARALLEL = True

    plotting.toggle_latex("on")

    run_cluster_compare(mechanism=mechanisms.z79)

    plotting.showall()
