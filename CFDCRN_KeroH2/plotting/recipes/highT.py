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
    from CFDCRN_KeroH2.util import types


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


# first spray, then pre-vap

# note: not including HPS=1.0 cases for Z79 as kinda useless => no CO bc 1.0, no NO bc Z79, what to plot?
Z79_CASES = {
    "SBES HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-170137-37cf-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPEv2-20261124-173545-992f-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPEv2-20261127-134435-4c96-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPEv2-20261124-173935-6f7b-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T500.0K

            CRN_HOPEv2-20261127-134447-8bbc-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPEv2-20261127-134452-c085-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPEv2-20261124-180055-44c0-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T900.0K

            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261105-194102-7da6-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261105-194215-cce0-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261105-195214-aa70-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261105-195520-f6ff-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261105-200114-e263-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261105-200555-0e56-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261105-200634-031c-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261105-202348-d30c-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPE-20261105-202738-e206-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
    ),
    "SBES HPS=0.6": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-182255-631f-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_p1.01bar_T293.1K

            CRN_HOPEv2-20261127-145831-d846-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPEv2-20261124-190629-78d6-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_p1.01bar_T500.0K

            CRN_HOPEv2-20261127-172247-b37f-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPEv2-20261124-194706-3d6d-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPEv2-20261124-195317-7301-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPEv2-20261124-195321-5d5e-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261106-115638-2aa4-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261106-125120-35fc-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261106-133417-20da-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261106-141640-8b03-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261106-161905-6306-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261108-053357-cce0-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261108-060911-d80c-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261108-194111-3228-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPE-20261108-194024-f67f-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
    ),
    "RANS HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-164153-1099-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPEv2-20261125-145404-3e5c-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPEv2-20261124-165026-f5ad-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPEv2-20261124-165236-14c6-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPEv2-20261124-165240-03a3-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPEv2-20261124-165311-2e6a-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPEv2-20261124-165331-6ba3-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_p1.01bar_T800.0K


            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261105-180733-4c03-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
            CRN_HOPE-20261105-180803-8f23-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
            CRN_HOPE-20261105-182030-e89c-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
            CRN_HOPE-20261105-182517-9e31-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
            CRN_HOPE-20261105-182949-0c0e-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
            CRN_HOPE-20261105-183016-73c8-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
            CRN_HOPE-20261105-183620-3c63-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
            CRN_HOPE-20261105-184616-91c5-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
            CRN_HOPE-20261105-184643-f222-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
            """),
    ),
}

HYC_CASES = {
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


if __name__ == "__main__":
    SPECIES = "CO"
    PLOT_PREVAP = True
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

    for (series_name, (spray_loader, pv_loader)), zorder in zip(crn_series.items(), zorders, strict=False):
        if "HPS=1.0" in series_name and SPECIES == "CO":
            next(props_cycler)  # move on to next colour to keep things consistent between plots
            logtools.log(f"Skipping {series_name} as no CO for HPS=1.0")
            continue
        if "RANS" in series_name and not INCLUDE_RANS:
            next(props_cycler)  # move on to next colour to keep things consistent between plots
            logtools.log(f"Skipping {series_name} as RANS series not included")
            continue
        logtools.log(f"{series_name} at {AXVAL}")

        emissions_spray = []
        T_spray = []
        for crn in spray_loader():
            fl = _flamelengths[series_name] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
            act_axval = AXVAL if ABS_AXVAL else AXVAL * fl
            em_func = CRN_emissions_function(act_axval, SPECIES)
            T_spray.append(crn.inlet_params["T_gas"])
            emissions_spray.append(em_func(crn))

        curr_properties = props_cycler.next_kwargs()
        plot_compare(
            y_values=emissions_spray,
            x_values=T_spray,
            ax=ax,
            **(curr_properties | {"label": f"{series_name}, Spray", "zorder": zorder}),
        )

        logtools.log(f"Finished plotting {series_name} spray series. Emissions: {emissions_spray}")

        if PLOT_PREVAP:
            emissions_prevap = []
            T_prevap = []
            for crn in pv_loader():
                fl = _flamelengths[series_name] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
                act_axval = AXVAL if ABS_AXVAL else AXVAL * fl
                em_func = CRN_emissions_function(act_axval, SPECIES)
                T_prevap.append(crn.inlet_params["T_gas"])
                emissions_prevap.append(em_func(crn))

            default_properties: types.AxPlotKwargs = {
                "label": f"{series_name}, Prevaporised",
                "ls": ":",
                "lw": 1.5,
                "ms": 12,
                "mew": 1.5,
                "zorder": -1,  # prevap behind spray series
            }
            plot_compare(
                y_values=emissions_prevap,
                x_values=T_prevap,
                ax=ax,
                **(curr_properties | default_properties),
            )

            logtools.log(f"Finished plotting {series_name} pre-vap series. Emissions: {emissions_prevap}")

    ylim = (0.1, 1000.0)  # ok for both CO and NO!
    ax_formatter = AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="Inlet Gas Temperature [K]",
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        yscale="log",
        ylim=ylim,
        xlim=(200, 1015),
        spine={"lw": 1.5},
    )
    ax_formatter(ax)
    if (legend := ax.get_legend()) is not None:
        legend.get_frame().set_alpha(1.0)

    if USE_LATEX:
        fig.save("emissions_vs_Tin.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
