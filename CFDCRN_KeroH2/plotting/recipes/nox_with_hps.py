from CFDCRN_KeroH2 import plotting, postprocessing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable

    from CFDCRN_KeroH2.CRN.layout import CRN_PSR

# all SBES, 0.0 for 0.0-0.4, 0.6 for 0.5-0.8, 1.0 for 0.9-1.0
crns = postprocessing.crn_loader("""
    CRN_HOPEv2-20261124-161824-7f9d-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_phi_0.51
    CRN_HOPEv2-20261127-112303-db24-SBES_HyChem_A2NOx_skeletal_0.10_spray_solveenergy_1bin_hps_0.1
    CRN_HOPEv2-20261124-120030-f1af-SBES_HyChem_A2NOx_skeletal_0.20_spray_solveenergy_1bin_hps_0.2
    CRN_HOPEv2-20261124-120031-75e0-SBES_HyChem_A2NOx_skeletal_0.30_spray_solveenergy_1bin_hps_0.3
    CRN_HOPEv2-20261130-120101-3a8f-SBES_HyChem_A2NOx_skeletal_0.40_spray_solveenergy_1bin_hps_0.4
    CRN_HOPEv2-20261124-161847-d780-SBES_HyChem_A2NOx_skeletal_0.50_spray_solveenergy_1bin_hps_0.5
    CRN_HOPEv2-20261124-161848-c5eb-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_hps_0.6
    CRN_HOPEv2-20261124-161850-8a29-SBES_HyChem_A2NOx_skeletal_0.70_spray_solveenergy_1bin_hps_0.7
    CRN_HOPEv2-20261124-160855-3fe5-SBES_HyChem_A2NOx_skeletal_0.80_spray_solveenergy_1bin_hps_0.8
    CRN_HOPEv2-20261125-191924-dc25-SBES_HyChem_A2NOx_skeletal_0.90_spray_solveenergy_1bin_hps_0.9
    CRN_HOPEv2-20261202-013905-0218-SBES_HyChem_A2NOx_skeletal_0.95_spray_solveenergy_1bin_hps_0.95
    CRN_HOPE-20261026-133559-bfdc-SBES_HyChem_A2NOx_skeletal_1.00_solveenergy
    """)


crns_pv = postprocessing.crn_loader("""
    CRN_HOPE-20261029-121419-0b74-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0
    CRN_HOPE-20261029-150005-848c-SBES_HyChem_A2NOx_skeletal_0.10_nospray_solveenergy_1bin_hps_0.1
    CRN_HOPE-20261029-134602-faef-SBES_HyChem_A2NOx_skeletal_0.20_nospray_solveenergy_1bin_hps_0.2
    CRN_HOPE-20261029-142135-f641-SBES_HyChem_A2NOx_skeletal_0.30_nospray_solveenergy_1bin_hps_0.3
    CRN_HOPE-20261029-181952-2c1b-SBES_HyChem_A2NOx_skeletal_0.40_nospray_solveenergy_1bin_hps_0.4
    CRN_HOPE-20261029-153122-767f-SBES_HyChem_A2NOx_skeletal_0.50_nospray_solveenergy_1bin_hps_0.5
    CRN_HOPE-20261029-182657-c627-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_hps_0.6
    CRN_HOPE-20261029-163725-07f3-SBES_HyChem_A2NOx_skeletal_0.70_nospray_solveenergy_1bin_hps_0.7
    CRN_HOPE-20261029-164713-1d23-SBES_HyChem_A2NOx_skeletal_0.80_nospray_solveenergy_1bin_hps_0.8
    CRN_HOPE-20261028-183025-c71b-SBES_HyChem_A2NOx_skeletal_0.90_nospray_solveenergy_1bin_hps_0.9
    CRN_HOPEv2-20261202-013905-fef6-SBES_HyChem_A2NOx_skeletal_0.95_nospray_solveenergy_1bin_hps_0.95
    CRN_HOPE-20261026-133559-bfdc-SBES_HyChem_A2NOx_skeletal_1.00_solveenergy
    """)


def _filter_reactor_below_phi(phi: float | None) -> Callable[[CRN_PSR], bool] | None:
    """
    Returns a filter function that checks if the reactor's equivalence ratio is below the specified value.

    Parameters
    ----------
    phi : float
        The equivalence ratio threshold.

    Returns
    -------
    (CRN_PSR) -> bool
        A function that takes a CRN_PSR object and returns True if its equivalence ratio is below the specified value.
    """
    if phi is None:
        return None  # phi None => no filter, take all reactors
    return lambda psr: psr.reactor.phase.equivalence_ratio() <= phi


if __name__ == "__main__":
    USE_LATEX = True
    SHOW_PREVAP = True
    LEGEND = False
    FILTER_PHI_ABOVE: float | None = 0.9

    if USE_LATEX:
        plotting.toggle_latex("on")

    fig, ax = plotting.figax()

    # TODO: use some form of normalised unit? => somehow calculated EI or whatever?

    props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=2, ms=16, mew=2.0, ls="-", zorder=3)
    total_kw = props_cycler.next_kwargs(ms=16)  # first colour is black and will be used for total

    # done separately so user can run in -i mode and have the data without needing to re-load all CRNs
    path_to_lines, x_range, noxpath_order, residence_times = plotting.plot_nox.get_noxpaths_lines(
        crns,
        x_values="HPS",
        filter_method=_filter_reactor_below_phi(FILTER_PHI_ABOVE),
    )
    plotting.plot_nox_compare(
        ax=ax,
        path_to_lines=path_to_lines,
        x_values=x_range,
        noxpath_order=noxpath_order,
        residence_times=residence_times,
        plot_kwargs=props_cycler,
        plot_total=total_kw,
    )

    if SHOW_PREVAP:
        props_cycler.reset()  # start from beginning
        props_cycler.kwargs.update(
            {
                "ls": ":",
                "lw": 1.5,
                "ms": 12,
                "mew": 1.5,
                "zorder": 2,  # prevap behind spray series
            }
        )
        total_kw = props_cycler.next_kwargs()  # first colour is black and will be used for total

        path_to_lines_pv, x_range_pv, noxpath_order_pv, residence_times_pv = plotting.plot_nox.get_noxpaths_lines(
            crns_pv, x_values="HPS"
        )
        plotting.plot_nox_compare(
            ax=ax,
            path_to_lines=path_to_lines_pv,
            x_values=x_range_pv,
            noxpath_order=noxpath_order_pv,
            residence_times=residence_times_pv,
            plot_kwargs=props_cycler,
            plot_total=total_kw,
        )

    ax_formatter = plotting.AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="HPS [-]",
        ylabel="\\ce{N2} consumption [mol/s]",
        legend={"framealpha": 1.0, "loc": "best"} if LEGEND else False,
        ax=ax,
        xlim=(-0.02, 1.02),
        ylim=(-1.5e-7, 10e-7) if FILTER_PHI_ABOVE is None else (-2e-8, 2.5e-7),
    )

    if USE_LATEX:
        fig.save("nox_with_hps.pdf", dpi=300, width_inches=16, height_inches=12)
    else:
        plotting.showall(blocking=True, fullscreen=True)
