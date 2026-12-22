from __future__ import annotations

from CFDCRN_KeroH2 import postprocessing
from CFDCRN_KeroH2.chem import chemtools
from CFDCRN_KeroH2.plotting.plot_comparison import plot_compare
from CFDCRN_KeroH2.plotting.util import AxFormatter, ColourMarkerCycler, figax, showall, toggle_latex
from CFDCRN_KeroH2.postprocessing import flame_length
from CFDCRN_KeroH2.util import logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable

    import cantera as ct

    from CFDCRN_KeroH2.CRN import CRN_HOPE


def reactor_emissions(reactor: ct.Reactor, species: str) -> float:
    d = chemtools.concentration_units(reactor.phase.mole_fraction_dict(), unit_out="ppm", dry=True, O2_adj=True)
    return d.get(species, 0.0)


def CRN_emissions_function(axval: float, species: str) -> Callable[[CRN_HOPE], float]:
    def _reactor_em_fc(r: ct.Reactor) -> float:
        return reactor_emissions(r, species)

    return lambda crn: postprocessing.data_at_axval(crn, _reactor_em_fc, ax=axval, filter_method="mainpath_only")


_flamelengths = {
    "RANS HPS=0.0": 0.051,
    "SBES HPS=0.0": 0.079,
    "SBES HPS=0.6": 0.066,
    "SBES HPS=1.0": 0.058,
    "RANS HPS=1.0": 0.040,
}


# PREVAP ONLY = due to issues with spray at higher pressure

# note: not including HPS=1.0 cases for Z79 as kinda useless => no CO bc 1.0, no NO bc Z79, what to plot?
Z79_CASES = {
    "SBES HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261105-194102-7da6-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261105-194111-cceb-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261105-194216-9cb9-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261105-194132-8b29-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261105-194108-f775-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261105-193957-de88-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261105-193950-1f82-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261105-193951-b538-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261105-194002-7e8d-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261105-194013-8bd1-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261105-193957-116b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261105-194007-901e-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261105-194010-bb8b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261106-115638-2aa4-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261106-115623-6739-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261106-115656-c9ae-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261106-120416-1278-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261106-120412-4d3d-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261106-121103-2aba-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261106-122111-6d4c-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261106-121923-f819-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261106-122730-9d9e-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261106-123316-413a-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261106-123544-2695-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261106-124114-b091-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261106-125004-eb88-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261105-180733-4c03-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261105-180601-48c2-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261105-180635-0412-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261105-180638-9fba-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261105-180540-b617-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261105-180504-3efe-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261105-180459-563e-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261105-180502-4f93-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261105-180500-f40c-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261105-180500-8431-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261105-180459-be5f-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261105-180503-ab53-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261105-180505-3b2d-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
}

HYC_CASES = {
    "SBES HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220307-bbe9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-221144-7936-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-220956-fe45-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-221747-06ae-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-221537-4621-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-221225-015a-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-223840-9b2b-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-230118-a2bd-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261107-225457-06f4-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261107-225959-b7b8-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261107-231113-89bf-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261107-230715-f9b7-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261107-233609-0e9f-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220406-b473-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-221336-02bd-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-214753-7ff0-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-215102-667d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-215233-4460-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-215612-4fdd-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-221957-7e5b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-222025-6b96-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261107-225648-9fb7-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261107-225502-ddd9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261107-230442-810e-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261107-230206-8926-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261107-232945-831f-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "SBES HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-215201-0898-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-214932-fd7e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-214744-6c4b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-215041-c767-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-215851-9e6c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-220118-a8d8-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-220237-0b4c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-220156-0a6f-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261107-221123-e016-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261107-221209-0001-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261107-221230-839f-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261107-221426-2b16-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261107-222245-048c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-222627-4d3c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-221543-d8a8-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-223037-1f40-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-222828-4073-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-231154-faea-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-234238-351c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-232649-ca22-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-233055-8693-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261108-000045-be95-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261108-000842-2ebb-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261108-001003-e9bc-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261108-004530-5cc5-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261108-010341-3205-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "RANS HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261106-164852-7f4b-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261106-164840-31a0-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261106-165004-df09-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261106-164939-3377-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261106-165245-3bbc-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261106-165418-c9c2-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261106-165448-1930-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261106-165552-dbc3-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261106-165933-306f-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261106-170139-caba-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261106-170119-973a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261106-170053-c240-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261106-170553-563c-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
}


if __name__ == "__main__":
    SPECIES = "NO"
    USE_LATEX = True
    MECHANISM = "HYC"
    INCLUDE_RANS = False  # if False, only plot SBES series

    if USE_LATEX:
        toggle_latex("on")

    # NAME: ([spray series...], [prevap series...])
    crn_series = Z79_CASES if MECHANISM == "Z79" else HYC_CASES

    # outlet ax: ~0.5
    AXVAL = 1.5 if SPECIES == "CO" else 0.5  # w.r.t flame length if ABS_AXVAL=False, else absolute value in m
    ABS_AXVAL = SPECIES == "NO"  # abs val for NO => outlet, relative to flame for CO
    FLAMELENGTH_FROM_CFD = True  # if True, use flame lengths from CFD, else calculate from CRN based on HRR
    MINHRR_FOR_FLAME = 1e6  # W/m3

    props_cycler = ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")
    fig, ax = figax()

    next(props_cycler)  # skip first colour, which would usually be for experimental data

    zorders = [10, 9, 8, 7, 6, 5]  # first series should be on top, last series on bottom

    for (series_name, crn_loader), zorder in zip(crn_series.items(), zorders, strict=False):
        if "HPS=1.0" in series_name and SPECIES == "CO":
            next(props_cycler)  # move on to next colour to keep things consistent between plots
            logtools.log(f"Skipping {series_name} as no CO for HPS=1.0")
            continue
        if "RANS" in series_name and not INCLUDE_RANS:
            next(props_cycler)  # move on to next colour to keep things consistent between plots
            logtools.log(f"Skipping {series_name} as RANS series not included")
            continue
        logtools.log(f"{series_name} at {AXVAL}")

        emissions = []
        pressures = []
        for crn in crn_loader():
            fl = _flamelengths[series_name] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
            act_axval = AXVAL if ABS_AXVAL else AXVAL * fl
            em_func = CRN_emissions_function(act_axval, SPECIES)
            pressures.append(crn.inlet_params["P"] / 1e5)  # convert to bar
            emissions.append(em_func(crn))

        curr_properties = props_cycler.next_kwargs()
        plot_compare(
            y_values=emissions,
            x_values=pressures,
            ax=ax,
            **(curr_properties | {"label": series_name, "zorder": zorder}),
        )

        logtools.log(f"Finished plotting {series_name} series. Emissions: {emissions}")

    xlim = (0.0, 10.5)
    ylim = (0.01, 100.0) if SPECIES == "CO" else (0.1, 10.0)
    ax_formatter = AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="Pressure [bar]",
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        yscale="log",
        ylim=ylim,
        xlim=xlim,
        aspect=9 / 16,
        xmajformatter="${x:.1f}$",
        spine={"lw": 1.5},
    )
    ax_formatter(ax)
    if (legend := ax.get_legend()) is not None:
        legend.get_frame().set_alpha(1.0)

    if USE_LATEX:
        fig.save("emissions_vs_Pin.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
