from __future__ import annotations

from CFDCRN_KeroH2 import postprocessing
from CFDCRN_KeroH2.chem import chemtools
from CFDCRN_KeroH2.plotting.plot_comparison import plot_compare
from CFDCRN_KeroH2.plotting.util import TICK_LOG_BLANK, AxFormatter, ColourMarkerCycler, figax, showall, toggle_latex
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
        CRN_HOPEv2-20261201-193539-7f75-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-193547-554e-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-193555-3d0a-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-193604-4d1e-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-193612-791b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-193810-68a9-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-193818-555f-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-193825-59c3-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-193832-a870-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-194001-d15a-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-194008-beb8-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-194015-3e03-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261106-115638-2aa4-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-190524-329f-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-201608-1a39-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-201626-3109-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-201656-fbdb-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-201713-97e0-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-201736-0083-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-201736-d8e6-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-201755-aeb6-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-201810-16bf-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-201830-092f-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-201844-fe9a-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-201901-34a0-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261105-180733-4c03-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-193538-b48c-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-193544-03e2-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-193551-679b-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-193557-5bc4-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-193603-5891-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-193610-63e4-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-193731-395e-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-193737-4a59-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-193744-5ae5-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-193750-59e9-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-193756-1752-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-193802-aa3a-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
}

HYC_CASES = {
    "SBES HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220307-bbe9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-191812-469e-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-191813-6e91-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-191813-f660-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-234217-eea6-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261202-083720-9c6b-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261202-163740-5767-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261202-221512-1dbc-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261203-005015-820f-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261203-031905-fc2c-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261203-041019-7644-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261203-051419-7f47-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261203-071133-b135-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220406-b473-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-191812-e24c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-204338-0b9e-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261202-024309-76fa-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-191813-c2d4-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261202-153638-c3bd-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261203-034852-2ed8-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261203-091522-a7b0-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261203-130923-0e28-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261204-084753-44ae-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261203-013433-7f81-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261203-175152-c353-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261203-191414-a63d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "SBES HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-215201-0898-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-192502-fa42-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-192502-bf51-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-192503-7484-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-192502-85e5-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-192502-3ba3-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-192502-ce41-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-192502-ae2b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-192503-11c5-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-192502-91c6-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-192502-9d7b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-192502-37e7-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-192502-f34d-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-222627-4d3c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-204333-e974-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-204333-ec4f-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-204333-f860-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-204333-4082-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-204333-b95c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-204333-ba61-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-204334-65a4-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-204334-d878-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-204334-c89f-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-212239-bf57-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-214912-c3c8-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-224331-923f-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "RANS HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261106-164852-7f4b-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-193548-d630-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-193701-18fe-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-193548-f634-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-193904-b80d-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-193548-455a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-193548-f708-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-201957-99a4-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-193548-9d76-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-193548-8b16-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-193549-f10a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-193549-584b-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-204333-4d3a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
}


if __name__ == "__main__":
    SPECIES = "NO"
    USE_LATEX = True
    MECHANISM = "HYC"
    INCLUDE_RANS = False  # if False, only plot SBES series
    SHOW_YLABEL = False  # if False, don't show y-label (for subplots)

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
    # 16:9 aspect ratio
    ax_formatter = AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="Pressure [bar]",
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]" if SHOW_YLABEL else "",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        yscale="log",
        ylim=ylim,
        xlim=xlim,  # 0.0 or 0.8
        aspect=9 / 16,
        xmajformatter="${x:.1f}$",
        ymajformatter=None if SHOW_YLABEL else TICK_LOG_BLANK,
        spine={"lw": 1.5},
    )
    ax_formatter(ax)
    if (legend := ax.get_legend()) is not None:
        legend.get_frame().set_alpha(1.0)

    if USE_LATEX:
        fig.save("emissions_vs_Pin_adjmdot.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
