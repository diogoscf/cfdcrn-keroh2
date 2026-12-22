from __future__ import annotations

from CFDCRN_KeroH2 import postprocessing
from CFDCRN_KeroH2.chem import chemtools
from CFDCRN_KeroH2.plotting.plot_comparison import plot_compare
from CFDCRN_KeroH2.plotting.util import TICK_BLANK, AxFormatter, ColourMarkerCycler, figax, showall, toggle_latex
from CFDCRN_KeroH2.util import logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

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


# first spray, then pre-vap

# note: not including HPS=1.0 cases for Z79 as kinda useless => no CO bc 1.0, no NO bc Z79, what to plot?
Z79_CASES = {
    "SBES HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-121625-36f1-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N78
            CRN_HOPEv2-20261127-123156-5e78-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N77
            CRN_HOPEv2-20261127-123202-712c-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N76
            CRN_HOPEv2-20261127-123209-cfd8-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N75
            CRN_HOPEv2-20261130-112301-af3e-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N74
            CRN_HOPEv2-20261124-130656-70e5-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N72
            CRN_HOPEv2-20261130-112302-708c-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N70
            CRN_HOPEv2-20261124-130912-bc7c-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N65
            CRN_HOPEv2-20261124-131019-954d-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N60
            CRN_HOPEv2-20261130-112301-7be7-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N55
            CRN_HOPEv2-20261124-131100-2ed8-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N50

            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261108-021149-3c59-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N78
            CRN_HOPE-20261108-020940-2d55-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N77
            CRN_HOPE-20261108-020826-ddb4-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N76
            CRN_HOPE-20261108-020805-87e8-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N75
            CRN_HOPE-20261108-020619-d55f-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N74
            CRN_HOPE-20261108-020337-79b8-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N72
            CRN_HOPE-20261108-020330-b565-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N70
            CRN_HOPE-20261108-020317-124d-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N65
            CRN_HOPE-20261108-020240-d83f-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N60
            CRN_HOPE-20261108-020236-faa2-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N55
            CRN_HOPE-20261108-020232-8098-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N50
            CRN_HOPE-20261108-020228-d83b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_N45
            """),
    ),
    "SBES HPS=0.6": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-161842-258d-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N85

            CRN_HOPEv2-20261130-112302-9390-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N83
            CRN_HOPEv2-20261124-161843-fc7a-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N82

            CRN_HOPEv2-20261127-123302-4a06-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N80
            CRN_HOPEv2-20261130-112301-0fec-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N75
            CRN_HOPEv2-20261124-161847-4c8c-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N70
            CRN_HOPEv2-20261124-161849-1125-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N65
            CRN_HOPEv2-20261127-123313-4477-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N60
            CRN_HOPEv2-20261124-161851-5bbc-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N55
            CRN_HOPEv2-20261124-161852-6840-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N51
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261108-021915-b6e4-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N85
            CRN_HOPE-20261108-021738-1b5a-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N84
            CRN_HOPE-20261108-021636-d618-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N83
            CRN_HOPE-20261108-021324-6560-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N82
            CRN_HOPE-20261108-020940-bfca-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N81
            CRN_HOPE-20261108-020809-04cf-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N80
            CRN_HOPE-20261108-020723-3c7c-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N75
            CRN_HOPE-20261108-020623-eec5-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N70
            CRN_HOPE-20261108-020317-d35e-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N65
            CRN_HOPE-20261108-020315-0c60-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N60
            CRN_HOPE-20261108-020300-594f-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N55
            CRN_HOPE-20261108-020301-84bd-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_N51
            """),
    ),
    "SBES HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPE-20261108-021324-6bdb-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N61
            CRN_HOPE-20261108-021236-06f3-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N60
            CRN_HOPE-20261108-021006-a2dc-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N59
            CRN_HOPE-20261108-020539-0581-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N58
            CRN_HOPE-20261108-020412-77c5-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N57
            CRN_HOPE-20261108-020240-17d4-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N55
            CRN_HOPE-20261108-015907-bbe6-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N50
            CRN_HOPE-20261108-015755-ed04-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N45
            CRN_HOPE-20261108-015708-d5a3-SBES_Z79_JetA_1.00_nospray_solveenergy_1bin_N41
            """),
        postprocessing.crn_loader(""""""),  # HPS=1.0 => no spray
    ),
    "RANS HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-113706-dedc-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N70
            CRN_HOPEv2-20261124-113706-30c1-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N69
            CRN_HOPEv2-20261124-113706-227f-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N68
            CRN_HOPEv2-20261124-113706-9c05-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N67
            CRN_HOPEv2-20261127-123138-4453-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N66
            CRN_HOPEv2-20261124-113705-dbb4-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N65
            CRN_HOPEv2-20261125-145121-d3bc-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N60
            CRN_HOPEv2-20261124-113705-badc-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N55
            CRN_HOPEv2-20261125-145121-8a6b-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N50
            CRN_HOPEv2-20261124-113748-7ee9-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N45
            CRN_HOPEv2-20261124-113748-2992-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_N41
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261030-211736-53dd-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N70
            CRN_HOPE-20261030-211601-1380-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N69
            CRN_HOPE-20261030-211555-619b-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N68
            CRN_HOPE-20261030-211547-f8b4-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N67
            CRN_HOPE-20261030-211533-6afb-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N66
            CRN_HOPE-20261030-211443-edda-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N65
            CRN_HOPE-20261030-211428-7141-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N60
            CRN_HOPE-20261030-211435-6194-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N55
            CRN_HOPE-20261030-211413-bcbb-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N50
            CRN_HOPE-20261030-211402-ece4-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N45
            CRN_HOPE-20261030-211402-e5b9-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_N41
            """),
    ),
    "RANS HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPE-20261108-020150-097b-RANS_Z79_JetA_1.00_nospray_solveenergy_1bin_N47
            CRN_HOPE-20261108-015934-8543-RANS_Z79_JetA_1.00_nospray_solveenergy_1bin_N46
            CRN_HOPE-20261108-015915-8cfb-RANS_Z79_JetA_1.00_nospray_solveenergy_1bin_N44
            CRN_HOPE-20261108-015826-e30b-RANS_Z79_JetA_1.00_nospray_solveenergy_1bin_N42
            CRN_HOPE-20261108-015631-2f89-RANS_Z79_JetA_1.00_nospray_solveenergy_1bin_N40
            CRN_HOPE-20261108-015636-e540-RANS_Z79_JetA_1.00_nospray_solveenergy_1bin_N37
            CRN_HOPE-20261108-015600-96ba-RANS_Z79_JetA_1.00_nospray_solveenergy_1bin_N34
            """),
        postprocessing.crn_loader(""),  # HPS=1.0 => no spray
    ),
}

HYC_CASES = {
    "SBES HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261203-111102-edc7-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin
            CRN_HOPEv2-20261203-165605-2108-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N77
            CRN_HOPEv2-20261203-165605-c579-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N76
            CRN_HOPEv2-20261203-165605-f2b1-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N75
            CRN_HOPEv2-20261203-165605-f221-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N74
            CRN_HOPEv2-20261203-165605-c4b5-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N72
            CRN_HOPEv2-20261203-165605-2c1c-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N70
            CRN_HOPEv2-20261124-131514-de99-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N65
            CRN_HOPEv2-20261124-132110-0eca-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N60
            CRN_HOPEv2-20261124-133735-fb84-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N55
            CRN_HOPEv2-20261124-140526-39fb-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N50
            CRN_HOPEv2-20261124-140646-850d-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N45
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261108-024642-6708-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N78
            CRN_HOPE-20261108-024543-1b9a-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N77
            CRN_HOPE-20261108-023912-fcc6-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N76
            CRN_HOPE-20261108-023242-0656-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N75
            CRN_HOPE-20261108-023004-dcd1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N74
            CRN_HOPE-20261108-022759-0cda-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N72
            CRN_HOPE-20261108-022530-8dbe-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N70
            CRN_HOPE-20261108-021239-1fb9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N65
            CRN_HOPE-20261108-021313-3e50-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N60
            CRN_HOPE-20261108-020709-ffc6-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N55
            CRN_HOPE-20261108-020548-e7c3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N50
            CRN_HOPE-20261108-020340-3e11-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_N45
            """),
    ),
    "SBES HPS=0.6": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-160931-f774-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N85
            CRN_HOPEv2-20261124-161909-9115-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N84
            CRN_HOPEv2-20261124-161910-8748-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N83
            CRN_HOPEv2-20261126-184733-362c-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N82
            CRN_HOPEv2-20261124-161909-1038-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N81
            CRN_HOPEv2-20261124-161912-f68f-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N80
            CRN_HOPEv2-20261124-161913-6fee-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N75
            CRN_HOPEv2-20261124-161914-9543-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N70
            CRN_HOPEv2-20261124-161016-50d5-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N65
            CRN_HOPEv2-20261124-161916-62d7-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N60
            CRN_HOPEv2-20261126-184730-ead5-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N55
            CRN_HOPEv2-20261124-161919-c65f-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_N51
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261108-025111-f063-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N85
            CRN_HOPE-20261108-024144-3ae0-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N84
            CRN_HOPE-20261108-023536-3188-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N83
            CRN_HOPE-20261108-022751-6ee2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N82
            CRN_HOPE-20261108-022825-0798-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N81
            CRN_HOPE-20261108-022731-3e56-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N80
            CRN_HOPE-20261108-022116-575c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N75
            CRN_HOPE-20261108-021229-2f81-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N70
            CRN_HOPE-20261108-020510-fb08-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N65
            CRN_HOPE-20261108-020447-09a0-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N60
            CRN_HOPE-20261108-020516-dcc8-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N55
            CRN_HOPE-20261108-020424-2fe5-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_N51
            """),
    ),
    "SBES HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPE-20261108-021631-cf65-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N61
            CRN_HOPE-20261108-021318-76d7-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N60
            CRN_HOPE-20261108-021042-bfdd-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N59
            CRN_HOPE-20261108-020659-97dd-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N58
            CRN_HOPE-20261108-020606-6ec8-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N57
            CRN_HOPE-20261108-020144-1924-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N55
            CRN_HOPE-20261108-015749-0c12-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N50
            CRN_HOPE-20261108-015702-9c8b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N45
            CRN_HOPE-20261108-015633-81e5-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_N41
            """),
        postprocessing.crn_loader(""),  # all is prevap at HPS=1.0
    ),
    "RANS HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-113708-7c70-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin
            CRN_HOPEv2-20261126-184727-a208-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N69
            CRN_HOPEv2-20261126-184727-3c19-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N68
            CRN_HOPEv2-20261127-041512-177f-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N67
            CRN_HOPEv2-20261124-113757-8712-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N66
            CRN_HOPEv2-20261124-113801-3d25-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N65
            CRN_HOPEv2-20261127-112259-3cc6-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N60
            CRN_HOPEv2-20261124-113801-aada-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N55
            CRN_HOPEv2-20261124-113800-39ee-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N50
            CRN_HOPEv2-20261124-113801-509d-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N45
            CRN_HOPEv2-20261124-113800-44ce-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_N41
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261030-214235-8ccd-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_70'
            CRN_HOPE-20261030-213852-116e-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_69'
            CRN_HOPE-20261030-213533-9538-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_68'
            CRN_HOPE-20261030-213540-bc0d-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_67'
            CRN_HOPE-20261030-213515-4538-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_66'
            CRN_HOPE-20261030-213518-2c66-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_65'
            CRN_HOPE-20261030-212830-585e-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_60'
            CRN_HOPE-20261030-212438-150a-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_55'
            CRN_HOPE-20261030-212013-049d-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_50'
            CRN_HOPE-20261030-211756-3072-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_45'
            CRN_HOPE-20261030-211143-2f02-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_'prevcrns_41'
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


class ParamPlotter:
    def __init__(
        self,
        name: str,
        crn_fc: Callable[[CRN_HOPE], float],
        mode: Literal["relative_value", "abs_error"] = "relative_value",
    ):
        self.name = name
        self.crn_fc = crn_fc
        self.mode = mode
        self.reference_value: float | None = None

        self.series: list[float] = []

    def newval(self, crn: CRN_HOPE) -> float:
        val = self.crn_fc(crn)
        if self.reference_value is None:
            self.reference_value = val
        rel = val / self.reference_value
        if self.mode == "abs_error":
            rel = abs(rel - 1.0)
        self.series.append(rel)
        return rel


if __name__ == "__main__":
    USE_LATEX = True
    USE_PREVAP = False
    SOLVER = "SBES"
    HPS = 1.0
    MECHANISM = "HYC"
    SHOW_YLABEL = False  # if False, don't show y label (or tick numbers) (for e.g. subplots)

    if USE_LATEX:
        toggle_latex("on")

    series_name = f"{SOLVER} HPS={HPS:.1f}"
    all_series = Z79_CASES if MECHANISM == "Z79" else HYC_CASES
    series = all_series[series_name]
    crn_loader = series[1] if USE_PREVAP and "HPS=1.0" not in series_name else series[0]

    fl = _flamelengths[series_name]

    params_to_plot = (
        ParamPlotter("Flame Length", lambda crn: postprocessing.flame_length(crn, 1e6)),
        ParamPlotter("Peak HRR", lambda crn: max(r.reactor.phase.heat_release_rate for r in crn.reactors)),
        ParamPlotter("NO emissions", CRN_emissions_function(0.5, "NO")) if MECHANISM == "HYC" else None,
        # CO at 150% flame length
        ParamPlotter("CO emissions", CRN_emissions_function(1.5 * fl, "CO")) if "HPS=1.0" not in series_name else None,
    )
    N_clusters = []

    for crn in crn_loader():
        Nc = len(crn.layout.reactor_list)
        N_clusters.append(Nc)
        for param_plotter in params_to_plot:
            if param_plotter is not None:
                param_plotter.newval(crn)
        logtools.log(f"Done with CRN with {Nc} reactors")

    props_cycler = ColourMarkerCycler(
        colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"], mfc_alpha=0.2, lw=3, ms=18, mew=2, ls="--"
    )
    fig, ax = figax()
    ax.axhline(1.0, color="k", lw=2)
    for param_plotter in params_to_plot:
        if param_plotter is None:
            next(props_cycler)  # skip this one => but keep colour order consistent
            continue
        plot_compare(
            y_values=param_plotter.series,
            x_values=N_clusters,
            ax=ax,
            **props_cycler.next_kwargs(label=param_plotter.name),
        )

    min_N, max_N = min(N_clusters), max(N_clusters)
    xmin = min_N - 1

    ax_formatter = AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="Reactor Count [-]",
        ylabel="Relative Value [-]" if SHOW_YLABEL else "",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        ylim=(0, 2.0),
        aspect=3 / 4,
        xlim=((min_N // 5) * 5 - 1, ((max_N + 1) // 5 + 1) * 5),
        ymajformatter=None if SHOW_YLABEL else TICK_BLANK,
        spine={"lw": 1.5},
    )
    ax_formatter(ax)
    if (legend := ax.get_legend()) is not None:
        legend.get_frame().set_alpha(1.0)

    if USE_LATEX:
        fig.save("cluster_sensitivity.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
