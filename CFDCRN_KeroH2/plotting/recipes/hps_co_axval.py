from __future__ import annotations

import math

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
            CRN_HOPEv2-20261124-115913-77ab-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_hps_0.0
            CRN_HOPEv2-20261124-115927-2842-SBES_Z79_JetA_0.10_spray_solveenergy_1bin_hps_0.1
            CRN_HOPEv2-20261124-161821-7873-SBES_Z79_JetA_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-115940-b96a-SBES_Z79_JetA_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261124-115939-cfdc-SBES_Z79_JetA_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261124-115944-b04c-SBES_Z79_JetA_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261124-115944-ada5-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261124-115958-d670-SBES_Z79_JetA_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261124-102621-463c-SBES_Z79_JetA_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261124-102622-b812-SBES_Z79_JetA_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125039-cb46-SBES_Z79_JetA_0.95_spray_solveenergy_1bin_hps_0.95
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261029-111102-f53f-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261029-111005-4d40-SBES_Z79_JetA_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261029-111034-e72d-SBES_Z79_JetA_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261029-111107-1ffd-SBES_Z79_JetA_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261029-111213-3f09-SBES_Z79_JetA_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261029-111146-1ad5-SBES_Z79_JetA_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261029-111227-34ab-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261029-111359-27ca-SBES_Z79_JetA_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261029-111247-3a72-SBES_Z79_JetA_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261029-111306-2153-SBES_Z79_JetA_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125039-4b6f-SBES_Z79_JetA_0.95_nospray_solveenergy_1bin_hps_0.95
            """),
    ),
    "SBES HPS=0.6": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-161819-a086-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_hps_0.0
            CRN_HOPEv2-20261124-161819-aca3-SBES_Z79_JetA_0.10_spray_solveenergy_1bin_hps_0.1
            CRN_HOPEv2-20261124-161821-7873-SBES_Z79_JetA_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-161822-9aae-SBES_Z79_JetA_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261127-112250-eaaa-SBES_Z79_JetA_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261127-123252-03b5-SBES_Z79_JetA_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261124-161825-7f96-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261124-161826-c68d-SBES_Z79_JetA_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261124-161828-9288-SBES_Z79_JetA_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261124-160827-272b-SBES_Z79_JetA_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125039-4609-SBES_Z79_JetA_0.95_spray_solveenergy_1bin_hps_0.95
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261029-111518-5abf-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261029-111827-26d8-SBES_Z79_JetA_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261029-111607-b721-SBES_Z79_JetA_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261029-111533-7784-SBES_Z79_JetA_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261029-111554-f583-SBES_Z79_JetA_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261029-111639-4a29-SBES_Z79_JetA_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261029-111819-51a8-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261029-111922-b10d-SBES_Z79_JetA_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261029-111903-844d-SBES_Z79_JetA_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261029-112112-8a23-SBES_Z79_JetA_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125039-267e-SBES_Z79_JetA_0.95_nospray_solveenergy_1bin_hps_0.95
            """),
    ),
    "SBES HPS=1.0": (
        postprocessing.crn_loader("""






            CRN_HOPEv2-20261125-173847-e63f-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261125-150514-eced-SBES_Z79_JetA_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261125-150357-b42c-SBES_Z79_JetA_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261125-173848-4829-SBES_Z79_JetA_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-151641-f454-SBES_Z79_JetA_0.95_spray_solveenergy_1bin_hps_0.95
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261028-171036-c01b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261028-171033-1140-SBES_Z79_JetA_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261028-171028-ae33-SBES_Z79_JetA_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261028-171028-fbf4-SBES_Z79_JetA_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261028-171024-964e-SBES_Z79_JetA_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261028-171051-d220-SBES_Z79_JetA_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261028-171105-08df-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261028-171211-d878-SBES_Z79_JetA_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261028-171235-daf7-SBES_Z79_JetA_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261028-171255-4fc9-SBES_Z79_JetA_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125038-0231-SBES_Z79_JetA_0.95_nospray_solveenergy_1bin_hps_0.95
            """),
    ),
    "RANS HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-113706-0490-RANS_Z79_JetA_0.00_spray_solveenergy_1bin_hps_0.0
            CRN_HOPEv2-20261124-113706-5306-RANS_Z79_JetA_0.10_spray_solveenergy_1bin_hps_0.1
            CRN_HOPEv2-20261124-113706-60c2-RANS_Z79_JetA_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-113706-fe41-RANS_Z79_JetA_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261124-113706-b1d7-RANS_Z79_JetA_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261124-113708-738f-RANS_Z79_JetA_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261124-113706-4697-RANS_Z79_JetA_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261124-102235-d694-RANS_Z79_JetA_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261124-102236-0a08-RANS_Z79_JetA_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261124-102237-c1fd-RANS_Z79_JetA_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125038-63b4-RANS_Z79_JetA_0.95_spray_solveenergy_1bin_hps_0.95
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261015-183532-8c85-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261015-183427-0b1b-RANS_Z79_JetA_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261015-183735-ef26-RANS_Z79_JetA_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261015-183535-5d54-RANS_Z79_JetA_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261015-183510-e81e-RANS_Z79_JetA_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261015-183338-8662-RANS_Z79_JetA_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261015-183506-e47c-RANS_Z79_JetA_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261015-183549-61f2-RANS_Z79_JetA_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261015-183723-2da7-RANS_Z79_JetA_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261015-183610-c21b-RANS_Z79_JetA_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125038-4cdd-RANS_Z79_JetA_0.95_nospray_solveenergy_1bin_hps_0.95
            """),
    ),
    "RANS HPS=1.0": (
        postprocessing.crn_loader("""


            CRN_HOPEv2-20261124-163501-fba0-RANS_Z79_JetA_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-163504-8869-RANS_Z79_JetA_0.30_spray_solveenergy_1bin_hps_0.3





            CRN_HOPEv2-20261125-145400-c1ba-RANS_Z79_JetA_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125038-54a7-RANS_Z79_JetA_0.95_spray_solveenergy_1bin_hps_0.95
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261028-170840-7dea-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261028-170855-a2d2-RANS_Z79_JetA_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261028-170901-18e2-RANS_Z79_JetA_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261028-170901-76bc-RANS_Z79_JetA_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261028-170913-7bbb-RANS_Z79_JetA_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261028-170907-6d8a-RANS_Z79_JetA_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261028-170928-f895-RANS_Z79_JetA_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261028-170929-b45e-RANS_Z79_JetA_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261028-170928-0246-RANS_Z79_JetA_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261028-170930-1d0a-RANS_Z79_JetA_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125038-7250-RANS_Z79_JetA_0.95_nospray_solveenergy_1bin_hps_0.95
            """),
    ),
}

HYC_CASES = {
    "SBES HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-161824-7f9d-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_phi_0.51
            CRN_HOPEv2-20261127-112303-db24-SBES_HyChem_A2NOx_skeletal_0.10_spray_solveenergy_1bin_hps_0.1
            CRN_HOPEv2-20261124-120030-f1af-SBES_HyChem_A2NOx_skeletal_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-120031-75e0-SBES_HyChem_A2NOx_skeletal_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261130-120101-3a8f-SBES_HyChem_A2NOx_skeletal_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261124-120209-1002-SBES_HyChem_A2NOx_skeletal_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261124-120458-d590-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261124-102644-fba4-SBES_HyChem_A2NOx_skeletal_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261124-102646-c362-SBES_HyChem_A2NOx_skeletal_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261124-102647-242a-SBES_HyChem_A2NOx_skeletal_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-013907-fb1a-SBES_HyChem_A2NOx_skeletal_0.95_spray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261030-194349-fb42-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_hps_1.0
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261029-121419-0b74-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261029-150005-848c-SBES_HyChem_A2NOx_skeletal_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261029-134602-faef-SBES_HyChem_A2NOx_skeletal_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261029-142135-f641-SBES_HyChem_A2NOx_skeletal_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261029-181952-2c1b-SBES_HyChem_A2NOx_skeletal_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261029-154922-df80-SBES_HyChem_A2NOx_skeletal_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261029-180656-63b2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261029-162045-4c3c-SBES_HyChem_A2NOx_skeletal_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261029-150601-f1eb-SBES_HyChem_A2NOx_skeletal_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261029-151833-52bb-SBES_HyChem_A2NOx_skeletal_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-013907-5356-SBES_HyChem_A2NOx_skeletal_0.95_nospray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261030-194349-fb42-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_hps_1.0
            """),
    ),
    "SBES HPS=0.6": (
        postprocessing.crn_loader("""


            CRN_HOPEv2-20261124-161842-6ac3-SBES_HyChem_A2NOx_skeletal_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-161841-f2db-SBES_HyChem_A2NOx_skeletal_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261124-161848-4439-SBES_HyChem_A2NOx_skeletal_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261124-161847-d780-SBES_HyChem_A2NOx_skeletal_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261124-161848-c5eb-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261124-161850-8a29-SBES_HyChem_A2NOx_skeletal_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261124-160855-3fe5-SBES_HyChem_A2NOx_skeletal_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261124-160858-3d3f-SBES_HyChem_A2NOx_skeletal_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-013908-c624-SBES_HyChem_A2NOx_skeletal_0.95_spray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261030-211423-2f7e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_hps_1.0
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261029-143340-3451-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261030-021309-b78e-SBES_HyChem_A2NOx_skeletal_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261030-003738-eb9f-SBES_HyChem_A2NOx_skeletal_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261029-223101-9b4f-SBES_HyChem_A2NOx_skeletal_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261029-202716-2532-SBES_HyChem_A2NOx_skeletal_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261029-153122-767f-SBES_HyChem_A2NOx_skeletal_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261029-182657-c627-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261029-163725-07f3-SBES_HyChem_A2NOx_skeletal_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261029-164713-1d23-SBES_HyChem_A2NOx_skeletal_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261029-163052-95ed-SBES_HyChem_A2NOx_skeletal_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-013908-2a2b-SBES_HyChem_A2NOx_skeletal_0.95_nospray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261030-211423-2f7e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_hps_1.0
            """),
    ),
    "SBES HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261125-210715-2bb3-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_hps_0.0
            CRN_HOPEv2-20261125-215711-cf4b-SBES_HyChem_A2NOx_skeletal_0.10_spray_solveenergy_1bin_hps_0.1
            CRN_HOPEv2-20261125-210008-e656-SBES_HyChem_A2NOx_skeletal_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261126-181157-4f57-SBES_HyChem_A2NOx_skeletal_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261126-202734-cb38-SBES_HyChem_A2NOx_skeletal_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261125-203900-8804-SBES_HyChem_A2NOx_skeletal_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261125-225037-b910-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261125-192349-995b-SBES_HyChem_A2NOx_skeletal_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261125-191955-6813-SBES_HyChem_A2NOx_skeletal_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261125-191924-dc25-SBES_HyChem_A2NOx_skeletal_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-013905-0218-SBES_HyChem_A2NOx_skeletal_0.95_spray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261026-133559-bfdc-SBES_HyChem_A2NOx_skeletal_1.00_solveenergy
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261028-202202-a69e-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261028-193821-4ea2-SBES_HyChem_A2NOx_skeletal_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261028-194305-0f00-SBES_HyChem_A2NOx_skeletal_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261028-192933-1574-SBES_HyChem_A2NOx_skeletal_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261028-193648-8b34-SBES_HyChem_A2NOx_skeletal_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261028-194025-c78f-SBES_HyChem_A2NOx_skeletal_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261028-194043-4d07-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261028-191731-333f-SBES_HyChem_A2NOx_skeletal_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261028-182007-f47d-SBES_HyChem_A2NOx_skeletal_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261028-183025-c71b-SBES_HyChem_A2NOx_skeletal_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-013905-fef6-SBES_HyChem_A2NOx_skeletal_0.95_nospray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261026-133559-bfdc-SBES_HyChem_A2NOx_skeletal_1.00_solveenergy
            """),
    ),
    "RANS HPS=0.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-195303-732f-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_hps_0.0
            CRN_HOPEv2-20261124-195303-47c1-RANS_HyChem_A2NOx_skeletal_0.10_spray_solveenergy_1bin_hps_0.1
            CRN_HOPEv2-20261126-202732-8679-RANS_HyChem_A2NOx_skeletal_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-195303-512b-RANS_HyChem_A2NOx_skeletal_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261124-195303-253c-RANS_HyChem_A2NOx_skeletal_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261124-195307-53b0-RANS_HyChem_A2NOx_skeletal_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261124-195311-0445-RANS_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261124-195318-1bdb-RANS_HyChem_A2NOx_skeletal_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261124-195323-90cd-RANS_HyChem_A2NOx_skeletal_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261124-194046-8728-RANS_HyChem_A2NOx_skeletal_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125048-4ff4-RANS_HyChem_A2NOx_skeletal_0.95_spray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261109-134112-ce02-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_hps_1.0
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261029-160256-383b-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261029-144622-7e4d-RANS_HyChem_A2NOx_skeletal_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261029-153935-4ce6-RANS_HyChem_A2NOx_skeletal_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261029-143918-ee56-RANS_HyChem_A2NOx_skeletal_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261029-150922-abac-RANS_HyChem_A2NOx_skeletal_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261029-142346-4d14-RANS_HyChem_A2NOx_skeletal_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261029-140552-35bf-RANS_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261029-134310-8eb3-RANS_HyChem_A2NOx_skeletal_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261029-131226-c67f-RANS_HyChem_A2NOx_skeletal_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261029-131041-8d30-RANS_HyChem_A2NOx_skeletal_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125048-9e82-RANS_HyChem_A2NOx_skeletal_0.95_nospray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261109-134112-ce02-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_hps_1.0
            """),
    ),
    "RANS HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-163835-aa01-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin_hps_0.0
            CRN_HOPEv2-20261124-163935-63d0-RANS_HyChem_A2NOx_skeletal_0.10_spray_solveenergy_1bin_hps_0.1
            CRN_HOPEv2-20261124-164010-b52d-RANS_HyChem_A2NOx_skeletal_0.20_spray_solveenergy_1bin_hps_0.2
            CRN_HOPEv2-20261124-164019-8c16-RANS_HyChem_A2NOx_skeletal_0.30_spray_solveenergy_1bin_hps_0.3
            CRN_HOPEv2-20261124-164036-ff1c-RANS_HyChem_A2NOx_skeletal_0.40_spray_solveenergy_1bin_hps_0.4
            CRN_HOPEv2-20261124-164108-bbf4-RANS_HyChem_A2NOx_skeletal_0.50_spray_solveenergy_1bin_hps_0.5
            CRN_HOPEv2-20261124-164128-2b69-RANS_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_hps_0.6
            CRN_HOPEv2-20261124-164142-c2eb-RANS_HyChem_A2NOx_skeletal_0.70_spray_solveenergy_1bin_hps_0.7
            CRN_HOPEv2-20261124-164150-f232-RANS_HyChem_A2NOx_skeletal_0.80_spray_solveenergy_1bin_hps_0.8
            CRN_HOPEv2-20261124-164200-2392-RANS_HyChem_A2NOx_skeletal_0.90_spray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125049-b848-RANS_HyChem_A2NOx_skeletal_0.95_spray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261022-194914-2bc0-RANS_HyChem_A2NOx_skeletal_1.00_solveenergy
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261028-183549-1dfb-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0
            CRN_HOPE-20261028-173937-e33a-RANS_HyChem_A2NOx_skeletal_0.10_nospray_solveenergy_1bin_hps_0.1
            CRN_HOPE-20261028-173737-49df-RANS_HyChem_A2NOx_skeletal_0.20_nospray_solveenergy_1bin_hps_0.2
            CRN_HOPE-20261028-173737-17ad-RANS_HyChem_A2NOx_skeletal_0.30_nospray_solveenergy_1bin_hps_0.3
            CRN_HOPE-20261028-173902-c85a-RANS_HyChem_A2NOx_skeletal_0.40_nospray_solveenergy_1bin_hps_0.4
            CRN_HOPE-20261028-173624-2814-RANS_HyChem_A2NOx_skeletal_0.50_nospray_solveenergy_1bin_hps_0.5
            CRN_HOPE-20261028-174138-4822-RANS_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_hps_0.6
            CRN_HOPE-20261028-174318-866e-RANS_HyChem_A2NOx_skeletal_0.70_nospray_solveenergy_1bin_hps_0.7
            CRN_HOPE-20261028-173510-3805-RANS_HyChem_A2NOx_skeletal_0.80_nospray_solveenergy_1bin_hps_0.8
            CRN_HOPE-20261028-174251-281d-RANS_HyChem_A2NOx_skeletal_0.90_nospray_solveenergy_1bin_hps_0.9
            CRN_HOPEv2-20261202-125048-4a2e-RANS_HyChem_A2NOx_skeletal_0.95_nospray_solveenergy_1bin_hps_0.95
            CRN_HOPE-20261022-194914-2bc0-RANS_HyChem_A2NOx_skeletal_1.00_solveenergy
            """),
    ),
}


if __name__ == "__main__":
    PLOT_PREVAP = True
    USE_LATEX = True
    MECHANISM = "HYC"
    CASE = "SBES HPS=1.0"
    SPECIES = "CO"

    if USE_LATEX:
        toggle_latex("on")

    # NAME: ([spray series...], [prevap series...])
    crn_series = Z79_CASES if MECHANISM == "Z79" else HYC_CASES

    # outlet ax: ~0.5
    OUTLET_AXVAL: float | None = 0.5
    AXVALS = [1.0, 1.5, 2.0, 3.0]
    FLAMELENGTH_FROM_CFD = True  # if True, use flame lengths from CFD, else calculate from CRN based on HRR
    MINHRR_FOR_FLAME = 1e6  # W/m3

    HPS_exp: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0)
    NO_exp = (5.5, 6.0, 6.5, 6.0, 5.0, 5.0, 3.0, 2.5, 1.0, 5.5, 50, 38, 32, 15, 1.0)
    CO_exp = (45, 20, 15, 10, 18, 10, 20, 40, 35, 150, 450, 330, 370, 200)

    spray_loader, pv_loader = crn_series[CASE]
    props_cycler = ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")

    exp_emissions = NO_exp if SPECIES == "NO" else CO_exp
    HPS_exp = HPS_exp[: len(exp_emissions)]  # CO data ignores HPS=1.0 as that is 0 and would break log plot

    fig, ax = figax()

    plot_compare(
        x_values=HPS_exp,
        y_values=exp_emissions,
        ax=ax,
        **props_cycler.next_kwargs(label="Experimental", ls="--", lw=1.5, ms=16),
    )

    zorders = [10, 9, 8, 7, 6, 5]  # first series should be on top, last series on bottom

    emissions_spray: dict[float | str, list[float]] = {}
    hps_spray = []
    for crn in spray_loader():
        fl = _flamelengths[CASE] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
        hps = crn.inlet_params["HPS"]
        # skip CO cases at HPS=1.0 as they are all 0 and would break log plot
        if SPECIES == "CO" and math.isclose(hps, 1.0):
            continue

        for axv in AXVALS:
            act_axval = axv * fl
            emissions_spray[axv] = [*emissions_spray.get(axv, []), CRN_emissions_function(act_axval, SPECIES)(crn)]
        if OUTLET_AXVAL is not None:
            emissions_spray["outlet"] = [
                *emissions_spray.get("outlet", []),
                CRN_emissions_function(OUTLET_AXVAL, SPECIES)(crn),
            ]

        hps_spray.append(hps)

    for axval, emissions in emissions_spray.items():
        plot_compare(
            y_values=emissions,
            x_values=hps_spray,
            ax=ax,
            **props_cycler.next_kwargs(zorder=4, label=f"Spray series, ax={axval}"),
        )

    logtools.log(f"Finished plotting spray series. Emissions: {emissions_spray}")

    props_cycler.reset()  # reset so new series starts with same colour as previous series
    next(props_cycler)  # skip first colour as that is used for experimental data
    if PLOT_PREVAP:
        emissions_pv: dict[float | str, list[float]] = {}
        hps_pv = []
        for crn in pv_loader():
            fl = _flamelengths[CASE] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
            hps = crn.inlet_params["HPS"]
            # skip CO cases at HPS=1.0 as they are all 0 and would break log plot
            if SPECIES == "CO" and math.isclose(hps, 1.0):
                continue

            for axv in AXVALS:
                act_axval = axv * fl
                emissions_pv[axv] = [*emissions_pv.get(axv, []), CRN_emissions_function(act_axval, SPECIES)(crn)]
            if OUTLET_AXVAL is not None:
                emissions_pv["outlet"] = [
                    *emissions_pv.get("outlet", []),
                    CRN_emissions_function(OUTLET_AXVAL, SPECIES)(crn),
                ]

            hps_pv.append(hps)

        pv_plot: types.AxPlotKwargs = {
            "ls": ":",
            "lw": 1.5,
            "ms": 12,
            "mew": 1.5,
            "zorder": 3,  # prevap behind spray series
        }
        for axval, emissions in emissions_pv.items():
            plot_compare(
                y_values=emissions,
                x_values=hps_pv,
                ax=ax,
                **(props_cycler.next_kwargs(label=f"Prevap series, ax={axval}") | pv_plot),
            )

        logtools.log(f"Finished plotting pre-vap series. Emissions: {emissions_pv}")

    ax_formatter = AxFormatter(
        ax=ax,
        grid=True,
        minor_grid=True,
        xlabel="HPS [-]",
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        yscale="log",
        ylim=(0.1, 1000.0),
        xlim=(-0.02, 1.02),
        aspect=12 / 16,
    )

    if USE_LATEX:
        fig.save("co_v_hps_axval.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
