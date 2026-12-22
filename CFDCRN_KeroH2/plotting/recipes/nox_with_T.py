import math

from CFDCRN_KeroH2 import plotting, postprocessing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable

    from CFDCRN_KeroH2.CRN.layout import CRN_PSR


CASES = {
    "SBES HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261203-111102-edc7-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin
            CRN_HOPEv2-20261126-185437-7897-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPEv2-20261129-151014-f2bd-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPEv2-20261203-165605-71f0-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPEv2-20261203-194509-c5b2-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPEv2-20261203-165605-dc47-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPEv2-20261204-010942-8877-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPEv2-20261204-043235-c67b-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPEv2-20261204-064747-d42e-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261107-220307-bbe9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261107-235024-4623-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261108-005906-f259-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261108-225846-4ab2-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261109-004606-b1bb-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261108-051657-e942-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261109-040419-9872-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261109-054236-f9fa-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPE-20261109-055653-9d56-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
    ),
    "SBES HPS=0.6": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-195342-4c4e-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPEv2-20261124-195355-7c7f-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPEv2-20261124-195404-ce0e-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPEv2-20261124-195405-3cce-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPEv2-20261124-195412-1071-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPEv2-20261124-195413-4047-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPEv2-20261124-195419-566c-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPEv2-20261124-195646-884c-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPEv2-20261124-195955-01d8-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261107-220406-b473-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261107-232521-7622-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261108-003737-8b51-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261108-230058-8a95-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261108-025851-6df9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261109-015609-72c9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261109-014631-a10c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261109-052409-83e5-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPEv2-20261202-151050-3f38-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
    ),
    "SBES HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPE-20261107-215201-0898-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261107-222425-82f2-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261108-184404-f6f3-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261107-231527-cb90-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261108-191550-0200-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261108-192752-b6c1-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261108-192918-bd46-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261108-194806-fc0e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPE-20261108-194928-314e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
        postprocessing.crn_loader(""),  # all is prevap at HPS=1.0
    ),
    "RANS HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-113708-7c70-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin
            CRN_HOPEv2-20261124-165637-cf28-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPEv2-20261125-145430-5c44-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPEv2-20261124-165939-e520-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPEv2-20261126-185432-6cd4-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_p1.01bar_T600.0K




            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261107-222627-4d3c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261108-005449-2381-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261108-221956-3485-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261108-234541-1778-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261109-010311-be4e-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261109-025911-baae-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261109-033630-ea40-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261109-051244-2d45-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPE-20261109-052702-05bf-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
    ),
    "RANS HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPE-20261106-164852-7f4b-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261106-170505-8b7e-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261106-171440-c931-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261106-172552-4538-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261106-173425-19ec-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261108-180427-5386-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261108-180448-3f0f-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261107-230944-78aa-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPE-20261108-180907-296d-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
        postprocessing.crn_loader(""),  # all is prevap at HPS=1.0
    ),
}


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
    SOLVER = "SBES"  # SBES or RANS
    HPS = 1.0  # 0.0, 0.6
    USE_LATEX = True
    SHOW_PREVAP = True
    LEGEND = False
    FILTER_PHI_ABOVE: float | None = None

    if USE_LATEX:
        plotting.toggle_latex("on")

    fig, ax = plotting.figax()

    crns = CASES[f"{SOLVER} HPS={HPS}"][0]
    crns_pv = CASES[f"{SOLVER} HPS={HPS}"][1]

    props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=2, ms=16, mew=2.0, ls="-", zorder=3)
    total_kw = props_cycler.next_kwargs(ms=16)  # first colour is black and will be used for total

    # done separately so user can run in -i mode and have the data without needing to re-load all CRNs
    path_to_lines, x_range, noxpath_order, residence_times = plotting.plot_nox.get_noxpaths_lines(
        crns,
        x_values="T_gas",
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

    if SHOW_PREVAP and not math.isclose(HPS, 1.0):  # no prevap at HPS=1.0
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
            crns_pv, x_values="T_gas"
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
        xlabel="Inlet Gas Temperature [K]",
        ylabel="\\ce{N2} consumption [mol/s]",
        legend={"framealpha": 1.0, "loc": "best"} if LEGEND else False,
        ax=ax,
        xlim=(200, 1015),
        ylim=(-1.5e-7, 10e-7) if FILTER_PHI_ABOVE is None else (-2e-8, 2.5e-7),
    )

    if USE_LATEX:
        fig.save("nox_with_T.pdf", dpi=300, width_inches=16, height_inches=12)
    else:
        plotting.showall(blocking=True, fullscreen=True)
