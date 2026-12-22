# just some code to extract the data for the high pressure and temperature (simultaneously) plots
# there is a LOT of cases here, so it's good to avoid re-calculating every time
from __future__ import annotations

import json

from CFDCRN_KeroH2 import postprocessing
from CFDCRN_KeroH2.chem import chemtools
from CFDCRN_KeroH2.postprocessing import flame_length
from CFDCRN_KeroH2.util import config, logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import cantera as ct

    from CFDCRN_KeroH2.CRN import CRN_HOPE


def reactor_emissions(reactor: ct.Reactor, species: str) -> float:
    d = chemtools.concentration_units(reactor.phase.mole_fraction_dict(), unit_out="ppm", dry=True, O2_adj=True)
    return d.get(species, 0.0)


def _reactor_CO_fc(r: ct.Reactor) -> float:
    d = chemtools.concentration_units(r.phase.mole_fraction_dict(), unit_out="ppm", dry=True, O2_adj=True)
    return d.get("CO", 0.0)


def _reactor_NO_fc(r: ct.Reactor) -> float:
    d = chemtools.concentration_units(r.phase.mole_fraction_dict(), unit_out="ppm", dry=True, O2_adj=True)
    return d.get("NO", 0.0)


def CONO_fc(axval_CO: float, axval_NO: float) -> Callable[[CRN_HOPE], tuple[float, float]]:
    return lambda crn: (
        postprocessing.data_at_axval(crn, _reactor_CO_fc, ax=axval_CO, filter_method="mainpath_only"),
        postprocessing.data_at_axval(crn, _reactor_NO_fc, ax=axval_NO, filter_method="mainpath_only"),
    )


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
        CRN_HOPE-20261105-194215-cce0-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261105-194123-1605-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261105-194118-f419-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261105-194147-daab-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261105-194125-1e5f-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261105-193946-1c86-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261105-193954-d993-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261105-194707-fb5e-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261105-195214-aa70-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261105-195127-cd49-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261105-195159-2901-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261105-195231-84f5-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261105-195222-e21b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261105-195051-3ad9-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261105-195059-2e84-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261105-195208-5bdf-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261105-195520-f6ff-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261105-195347-7ca2-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261105-195439-4bf0-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261105-195543-6e2b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261105-195728-0e40-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261105-195838-9f39-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261105-200114-e263-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261105-200302-e33b-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261105-200347-53ee-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261105-200339-e5e5-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261105-200417-a897-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261105-200506-21a3-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261105-200555-0e56-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261105-200634-031c-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261105-201423-34f1-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261105-201655-eb1e-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261105-201842-be5e-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261105-201942-87d9-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261113-172922-d94f-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261105-202348-d30c-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPE-20261105-202738-e206-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPE-20261105-202906-4c93-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPE-20261105-203052-ec27-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPE-20261113-172922-5870-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_1bin_p5.07bar_T1000.0K
        CRN_HOPE-20261113-172922-453d-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_1bin_p7.60bar_T1000.0K
        CRN_HOPE-20261113-172922-6116-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin_1bin_p10.13bar_T1000.0K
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
        CRN_HOPE-20261106-125120-35fc-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261106-125730-afc2-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261106-130314-680c-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261106-130757-c3ac-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261106-131127-a598-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261106-131917-ef75-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261106-132326-a3cd-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261106-132735-1109-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261106-133417-20da-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261106-134231-499a-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261106-134728-d87e-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261106-135151-7b6d-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261106-135608-b468-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261106-140110-dc9e-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261106-140701-784f-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261106-141100-bf98-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261106-141640-8b03-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261106-142635-f8dd-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261106-142928-835a-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261106-144415-e5d2-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261106-144342-544d-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261108-000012-0b36-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261106-161905-6306-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261106-164109-3c1d-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261106-175718-1b2e-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261108-023641-e1e5-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261108-025627-2742-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261108-194247-0bc9-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261108-053357-cce0-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261108-060911-d80c-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261108-194135-1f57-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261108-194139-489c-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261108-194332-651a-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261108-194144-c0c0-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261108-194342-a4c4-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261108-194111-3228-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPE-20261108-194024-f67f-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPE-20261108-194153-eb62-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPE-20261108-194242-c20e-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPE-20261108-194131-4ed3-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p5.07bar_T1000.0K
        CRN_HOPE-20261108-194209-535b-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p7.60bar_T1000.0K
        CRN_HOPE-20261108-194419-84a9-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin_p10.13bar_T1000.0K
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
        CRN_HOPE-20261105-180803-8f23-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261105-180611-117b-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261105-180625-8fd3-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261105-180614-0f17-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261105-180526-fc36-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261105-180504-b410-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261105-180458-f38b-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261105-181613-de83-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261105-182030-e89c-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261105-181832-365d-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261105-181850-3640-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261105-181929-caf2-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261105-181907-fc13-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261105-181847-0105-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261105-181924-99fa-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261105-182230-527d-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261105-182517-9e31-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261105-182530-5950-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261105-182503-3ca2-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261105-182526-76e2-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261105-182541-0509-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261105-182612-5d47-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261105-182949-0c0e-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261105-182919-0b67-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261105-182829-81ea-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261105-182857-39d1-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261105-182911-ce74-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261105-182928-8724-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261105-183016-73c8-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261105-183620-3c63-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261105-183725-f536-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261105-184011-6122-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261105-184055-0d11-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261105-184250-74a6-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261105-184331-afc5-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261105-184616-91c5-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPE-20261105-184643-f222-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPE-20261105-184934-ea58-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPE-20261105-184949-6f6a-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPE-20261105-185050-1095-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p5.07bar_T1000.0K
        CRN_HOPE-20261105-185124-90b3-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p7.60bar_T1000.0K
        CRN_HOPE-20261105-185140-0035-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin_p10.13bar_T1000.0K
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
        CRN_HOPE-20261107-235024-4623-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261107-235803-31c5-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261107-235015-066b-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261108-001205-8b20-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261108-001809-d3b3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261108-002613-765a-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261108-005433-a597-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261108-004136-dd3d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261108-005906-f259-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261108-010017-8565-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261108-010212-8ab1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261108-221501-e04f-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261108-222300-d879-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261108-225759-59f7-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261108-222905-9ad7-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261108-231141-7b86-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261108-225846-4ab2-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261108-023608-db0d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261108-031721-122c-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261109-005907-1d1a-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261109-004309-9ce9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261109-010728-391d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261109-004606-b1bb-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261109-014338-62fc-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261109-023340-7a65-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261109-022937-d29c-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261109-025243-84a4-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261109-031116-427e-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261108-051657-e942-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261109-040419-9872-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261109-041858-ca60-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261108-062736-bcb1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261109-045948-9425-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261109-052514-24c2-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261109-061929-a127-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261109-054236-f9fa-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPE-20261109-055653-9d56-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPE-20261109-062004-26d9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPE-20261109-070426-6622-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPE-20261109-112225-300d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T1000.0K
        CRN_HOPE-20261109-204936-9368-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T1000.0K
        CRN_HOPE-20261113-172935-e286-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_1bin_p10.13bar_T1000.0K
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
        CRN_HOPE-20261107-232521-7622-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261107-235844-4990-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261108-000624-41da-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261108-001934-5f73-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261108-002852-5c76-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261108-004646-7dd3-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261108-004929-3231-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261108-004544-1fd1-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261108-003737-8b51-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261108-010423-a72c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261108-011522-792c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261108-222251-dbdb-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261108-223044-cf5a-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261108-223749-dca2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261108-224418-a874-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261108-225006-7a2e-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261108-230058-8a95-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261108-232044-de6f-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261108-233617-431c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261108-234350-cec6-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261109-004344-2c4d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261109-004131-39cd-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261108-025851-6df9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261109-003834-1ba4-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261109-005418-c56d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261109-014113-6e78-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261109-023158-efc9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261109-025543-e312-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261109-015609-72c9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261109-014631-a10c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261109-031315-4aba-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261109-041442-7b75-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261109-072531-d0d6-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261109-141225-a7ae-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261113-172936-682e-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261109-052409-83e5-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPEv2-20261202-151050-3f38-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPEv2-20261202-151051-7300-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPEv2-20261202-151051-e020-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPEv2-20261202-151050-3cb0-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T1000.0K
        CRN_HOPEv2-20261202-151051-0f2e-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T1000.0K
        CRN_HOPEv2-20261202-151050-c4e8-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p10.13bar_T1000.0K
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
        CRN_HOPE-20261107-222425-82f2-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261107-222336-279f-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261107-222748-87f4-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261107-222628-7781-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261108-183125-3209-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261108-183908-86aa-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261108-183805-9d19-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261108-184353-6e0c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261108-184404-f6f3-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261108-184555-6e3e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261108-185331-87be-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261108-185117-a31d-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261108-185309-b988-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261108-185525-df47-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261108-185436-d865-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261108-185951-9613-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261107-231527-cb90-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261108-190421-7742-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261108-190618-a855-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261108-190513-2b5c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261108-191134-1bf4-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261108-191459-8e8a-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261108-191550-0200-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261108-191623-ba6e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261108-191705-de9e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261108-192258-164d-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261108-192649-8e52-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261108-192711-a953-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261108-192752-b6c1-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261108-192918-bd46-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261108-193632-d17b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261108-193830-9577-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261108-194214-2093-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261108-194132-8293-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261108-194325-889c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261108-194806-fc0e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPE-20261108-194928-314e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPE-20261108-195244-ccae-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPE-20261108-203612-fd7c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPE-20261108-195811-bdad-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T1000.0K
        CRN_HOPE-20261108-200246-aaca-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T1000.0K
        CRN_HOPE-20261108-200539-376b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T1000.0K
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
        CRN_HOPE-20261108-005449-2381-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261108-012047-ceb8-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261108-205646-61b5-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261108-214210-1684-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261108-021424-19be-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261108-021835-d79a-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261108-220025-c433-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261108-214817-f208-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261108-221956-3485-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261108-224639-0e62-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261108-041719-5c15-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261108-050808-ed75-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261108-231445-eb2c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261108-234536-1a4a-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261108-234139-ddf6-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261109-001322-7d4d-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261108-234541-1778-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261109-002042-cb1a-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261109-010217-41b7-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261109-010400-127b-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261109-010736-843d-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261109-015110-bc1c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261109-010311-be4e-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261109-020700-6a2d-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261109-023129-e7fe-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261109-023630-ceb6-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261109-030250-0b27-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261109-032716-0c4a-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261109-025911-baae-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261109-033630-ea40-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261109-040846-8c03-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261109-043231-bdb4-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261109-043900-3135-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261109-051012-c0b2-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261109-053115-5405-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261109-051244-2d45-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPE-20261109-052702-05bf-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPE-20261109-054211-f425-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPE-20261109-062153-29a2-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPE-20261109-065215-2b35-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T1000.0K
        CRN_HOPE-20261109-072610-c13c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T1000.0K
        CRN_HOPE-20261109-075208-d38c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T1000.0K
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
        CRN_HOPE-20261106-170505-8b7e-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T350.0K
        CRN_HOPE-20261106-170542-16ee-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T350.0K
        CRN_HOPE-20261106-170543-d6a8-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T350.0K
        CRN_HOPE-20261106-170952-0bd2-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T350.0K
        CRN_HOPE-20261106-171105-7b63-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T350.0K
        CRN_HOPE-20261106-171159-2db3-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T350.0K
        CRN_HOPE-20261106-171246-9a9e-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T350.0K
        CRN_HOPE-20261106-171152-fbe9-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T350.0K
        CRN_HOPE-20261106-171440-c931-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T400.0K
        CRN_HOPE-20261106-171619-f1f0-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T400.0K
        CRN_HOPE-20261106-171650-8146-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T400.0K
        CRN_HOPE-20261106-171748-4214-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T400.0K
        CRN_HOPE-20261106-171938-0f6a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T400.0K
        CRN_HOPE-20261106-172157-1e04-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T400.0K
        CRN_HOPE-20261106-172252-cdf6-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T400.0K
        CRN_HOPE-20261106-172330-14ad-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T400.0K
        CRN_HOPE-20261106-172552-4538-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T500.0K
        CRN_HOPE-20261106-172805-fdc7-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T500.0K
        CRN_HOPE-20261106-172822-a958-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T500.0K
        CRN_HOPE-20261106-172956-ce2e-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T500.0K
        CRN_HOPE-20261107-222633-d84f-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T500.0K
        CRN_HOPE-20261107-222544-b28f-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T500.0K
        CRN_HOPE-20261106-173425-19ec-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T600.0K
        CRN_HOPE-20261107-223251-bc4e-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T600.0K
        CRN_HOPE-20261107-223421-8f35-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T600.0K
        CRN_HOPE-20261107-223259-91c3-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T600.0K
        CRN_HOPE-20261108-180504-3940-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T600.0K
        CRN_HOPE-20261108-180448-01b4-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T600.0K
        CRN_HOPE-20261108-180427-5386-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T700.0K
        CRN_HOPE-20261108-180448-3f0f-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T800.0K
        CRN_HOPE-20261108-180642-2553-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T800.0K
        CRN_HOPE-20261108-180715-f5e0-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T800.0K
        CRN_HOPE-20261108-180837-a2d7-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T800.0K
        CRN_HOPE-20261108-180826-ff0e-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T800.0K
        CRN_HOPE-20261108-181217-f24d-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T800.0K
        CRN_HOPE-20261107-230944-78aa-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T900.0K
        CRN_HOPE-20261108-180907-296d-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T1000.0K
        CRN_HOPE-20261108-181002-21a7-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T1000.0K
        CRN_HOPE-20261108-181127-24f1-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T1000.0K
        CRN_HOPE-20261108-181418-25ac-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T1000.0K
        CRN_HOPE-20261108-181555-e332-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T1000.0K
        CRN_HOPE-20261108-181536-baea-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T1000.0K
        """),
}


def _str_keys[KT, VT](d: Mapping[KT, VT]) -> dict[str, VT]:
    """Convert all keys in a dictionary to strings."""
    return {str(k): v for k, v in d.items()}


if __name__ == "__main__":
    MECHANISM = "HYC"
    INCLUDE_RANS = False  # if False, only extract SBES series

    # NAME: ([spray series...], [prevap series...])
    crn_series = Z79_CASES if MECHANISM == "Z79" else HYC_CASES

    FLAMELENGTH_FROM_CFD = True  # if True, use flame lengths from CFD, else calculate from CRN based on HRR
    MINHRR_FOR_FLAME = 1e6  # W/m3
    NO_axval = 0.5  # m, for NO only
    CO_rel_axval = 1.5  # m, for CO only

    for series_name, crn_loader in crn_series.items():
        if "RANS" in series_name and not INCLUDE_RANS:
            logtools.log(f"Skipping {series_name} as RANS series not included")
            continue
        logtools.log(f"Calculating for {series_name}")

        pT_to_em: dict[tuple[float, float], tuple[float, float]] = {}
        for crn in crn_loader():
            fl = _flamelengths[series_name] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
            CO_axval = CO_rel_axval * fl
            # convert P to bar, round to one decimal, round T to 2 decimals (due to 293.15)
            pT = round(crn.inlet_params["P"] / 101325, 1), round(crn.inlet_params["T_gas"], 2)
            CO_NO = CONO_fc(CO_axval, NO_axval)(crn)
            pT_to_em[pT] = CO_NO  # CO, NO
            logtools.log(
                f"Calculated {series_name} for P={pT[0]} bar, T={pT[1]} K: CO={CO_NO[0]:.3e}, NO={CO_NO[1]:.3e}"
            )

        logtools.log(f"Finished calculating {series_name} series.")

        fn = f"{MECHANISM}_{series_name.replace(' ', '_')}.json"
        fp = config.PROJECT_ROOT / "output_data" / "hpT_emissions" / fn
        with fp.open("w", encoding="utf-8") as f:
            strk_data = _str_keys(pT_to_em)
            json.dump(strk_data, f, indent=4)
        logtools.log(f"Saved data to {fn}")
        logtools.log()  # blank line
        logtools.log("---------------------")
