from CFDCRN_KeroH2.bridge import layout_from_cfd
from CFDCRN_KeroH2.bridge.util import crn_layout_name
from CFDCRN_KeroH2.CFD import CFDData
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.CRN import CRN_inlet_params
from CFDCRN_KeroH2.util import logtools, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final

# mostly as functions so cluster_compare can find layout name and load from file
if __name__ == "__main__":
    logtools.LOGLEVEL = 4

    solver: Final = "RANS"
    HPS = 0.0

    ip = CRN_inlet_params.init_from_default(HPS, mechanisms.z79)  # should not really matter which mechanism is used
    cfddata = CFDData(solver, HPS)
    lname = crn_layout_name(HPS=HPS, cfd_solver=solver)
    layout = layout_from_cfd(cfddata, ip, layout_name=lname)
    serializing.save_to_file(layout, "CRN_layout", lname + ".pkl")
