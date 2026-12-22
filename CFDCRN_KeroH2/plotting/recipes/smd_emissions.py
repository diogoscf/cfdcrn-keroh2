from __future__ import annotations

from CFDCRN_KeroH2 import postprocessing
from CFDCRN_KeroH2.chem import chemtools
from CFDCRN_KeroH2.plotting.plot_comparison import plot_compare
from CFDCRN_KeroH2.plotting.util import AxFormatter, ColourMarkerCycler, figax, showall, toggle_latex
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
        CRN_HOPE-20261118-120227-9d5d-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin
        CRN_HOPEv2-20261124-141649-aef3-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_10.0
        CRN_HOPEv2-20261124-142345-9bfc-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_13.0

        CRN_HOPEv2-20261124-142354-a733-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_20.0
        CRN_HOPEv2-20261127-123230-c7b9-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_25.0
        CRN_HOPEv2-20261127-123232-5681-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_30.0
        CRN_HOPEv2-20261124-144827-d04f-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_35.0

        CRN_HOPEv2-20261124-145553-257b-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_50.0
        CRN_HOPEv2-20261124-145702-940d-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_60.0
        CRN_HOPEv2-20261124-150327-b0e1-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_70.0
        CRN_HOPEv2-20261124-151103-b677-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_80.0
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261118-120227-0acf-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin
        CRN_HOPEv2-20261124-161908-8041-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_20.0
        CRN_HOPEv2-20261124-161908-fb7b-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_25.0
        CRN_HOPEv2-20261124-161909-4a4b-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_28.0
        CRN_HOPEv2-20261124-161912-d967-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_30.0
        CRN_HOPEv2-20261130-114830-ca84-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_35.0
        CRN_HOPEv2-20261124-161913-dbad-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_40.0
        CRN_HOPEv2-20261124-161915-81d1-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_50.0
        CRN_HOPEv2-20261124-161916-cab5-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_60.0
        CRN_HOPEv2-20261124-161918-7137-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_70.0
        CRN_HOPEv2-20261124-161919-f203-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_SMD_80.0
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261118-120229-9b9e-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin
        CRN_HOPEv2-20261124-113753-4eea-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_13.0
        CRN_HOPEv2-20261127-123142-e6a0-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_15.0
        CRN_HOPEv2-20261124-114535-5a74-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_20.0
        CRN_HOPEv2-20261124-114535-6648-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_25.0
        CRN_HOPEv2-20261124-114532-78f5-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_30.0
        CRN_HOPEv2-20261124-114535-f31f-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_35.0
        CRN_HOPEv2-20261124-114535-3d05-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_40.0
        CRN_HOPEv2-20261124-114532-f2da-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_50.0
        CRN_HOPEv2-20261124-114532-2eb7-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_60.0
        CRN_HOPEv2-20261124-114535-0709-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_70.0
        CRN_HOPEv2-20261124-114535-8287-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_SMD_80.0
        """),
}

HYC_CASES = {
    "SBES HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261118-120246-e27e-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin
        CRN_HOPEv2-20261203-111102-edc7-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin
        CRN_HOPEv2-20261124-152302-ceaf-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_15.0
        CRN_HOPEv2-20261124-152549-a957-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_20.0
        CRN_HOPEv2-20261124-152932-56e8-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_25.0
        CRN_HOPEv2-20261124-153525-799f-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_30.0
        CRN_HOPEv2-20261124-153541-6260-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_35.0
        CRN_HOPEv2-20261124-154140-c6f9-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_40.0
        CRN_HOPEv2-20261124-154628-ca31-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_50.0
        CRN_HOPEv2-20261124-161805-b2a5-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_60.0
        CRN_HOPEv2-20261124-161809-afd2-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_70.0
        CRN_HOPEv2-20261124-161809-2ae0-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_80.0
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261118-120248-ebe5-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin
        CRN_HOPEv2-20261126-202739-a900-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_15.0
        CRN_HOPEv2-20261124-161939-42cf-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_20.0
        CRN_HOPEv2-20261124-161938-9fdb-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_25.0
        CRN_HOPEv2-20261124-161942-0081-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_28.0
        CRN_HOPEv2-20261124-161945-dee6-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_30.0
        CRN_HOPEv2-20261124-161945-182f-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_35.0
        CRN_HOPEv2-20261124-161946-0605-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_40.0
        CRN_HOPEv2-20261124-161944-ab55-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_50.0
        CRN_HOPEv2-20261124-161946-36bb-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_60.0
        CRN_HOPEv2-20261124-161948-5873-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_70.0
        CRN_HOPEv2-20261124-161947-6ff9-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_SMD_80.0
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261029-160256-383b-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0
        CRN_HOPEv2-20261124-113708-7c70-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin
        CRN_HOPEv2-20261124-114544-255e-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_15.0
        CRN_HOPEv2-20261124-114544-1794-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_20.0
        CRN_HOPEv2-20261124-114545-8b29-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_25.0
        CRN_HOPEv2-20261124-114544-67b0-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_30.0
        CRN_HOPEv2-20261124-114545-bab9-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_35.0
        CRN_HOPEv2-20261124-114544-4666-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_40.0
        CRN_HOPEv2-20261124-114625-3816-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_SMD_50.0
        """),
}


def abs_dist(xy: tuple[float, float], xy_ref: tuple[float, float] = (0, 0)) -> float:
    dist: float = ((xy[0] - xy_ref[0]) ** 2 + (xy[1] - xy_ref[1]) ** 2) ** 0.5
    return dist


if __name__ == "__main__":
    USE_LATEX = True
    MECHANISM = "HYC"
    SPECIES = "NO"
    INCLUDE_RANS = False  # if False, only plot SBES series
    MINHRR_FOR_FLAME = 1e7  # W/m3
    DASH_PV = False  # if True, connect the pre-vap point (SMD = 0.0) to the first spray point with a dashed line

    # outlet ax: ~0.5
    AXVAL = 1.5 if SPECIES == "CO" else 0.5  # w.r.t flame length if ABS_AXVAL=False, else absolute value in m
    ABS_AXVAL = SPECIES == "NO"  # abs val for NO => outlet, relative to flame for CO
    FLAMELENGTH_FROM_CFD = True  # if True, use flame lengths from CFD, else calculate from CRN based on HRR

    if USE_LATEX:
        toggle_latex("on")

    # NAME: ([spray series...], [prevap series...])
    crn_series = Z79_CASES if MECHANISM == "Z79" else HYC_CASES

    props_cycler = ColourMarkerCycler(
        colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"], mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-"
    )
    fig, ax = figax()

    zorders = [10, 9, 8, 7, 6, 5]  # first series should be on top, last series on bottom

    for (series_name, crn_loader), zorder in zip(crn_series.items(), zorders, strict=False):
        if "RANS" in series_name and not INCLUDE_RANS:
            next(props_cycler)  # move on to next colour to keep things consistent between plots
            logtools.log(f"Skipping {series_name} as RANS series not included")
            continue
        logtools.log(f"{series_name} series: plotting emissions ({SPECIES}) vs SMD")

        fl_cfd = _flamelengths[series_name]

        emissions = []
        smds = []

        for i, crn in enumerate(crn_loader()):
            smd = crn.inlet_params["SMD_kero_inj"] * 1e6 if i != 0 else 0.0  # convert to microns, first one is prevap
            fl_crn = postprocessing.flame_length(crn, MINHRR_FOR_FLAME)
            abs_axval = AXVAL if ABS_AXVAL else (fl_cfd if FLAMELENGTH_FROM_CFD else fl_crn) * AXVAL
            em = CRN_emissions_function(abs_axval, SPECIES)(crn)

            logtools.log(f"{series_name} series: SMD={smd:.1f} microns, emissions={em:.1f}")
            smds.append(smd)
            emissions.append(em)

        plot_kw = props_cycler.next_kwargs(label=series_name, zorder=zorder)
        plot_compare(
            y_values=emissions[1:],
            x_values=smds[1:],
            ax=ax,
            **plot_kw,
        )

        if DASH_PV:
            plot_kw |= {"ls": "--", "lw": 2}  # dashed line
        ax.plot(
            smds[0:2],
            emissions[0:2],
            **plot_kw,
        )

        logtools.log(f"Finished plotting {series_name} series. Emissions: {emissions}")

    ylim = (1.0, 1000.0) if SPECIES == "CO" else (0.01, 100.0)
    ax_formatter = AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="SMD [\\si{\\upmicro\\meter}]",
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]",
        legend=False,
        ylim=ylim,
        yscale="log",
        xlim=(-2, 82),
    )
    ax_formatter(ax)
    if USE_LATEX:
        fig.save("SMD_emissions.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
