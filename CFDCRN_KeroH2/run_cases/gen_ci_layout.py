TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final, Literal

    from CFDCRN_KeroH2.bridge.cfd_to_crn import RecombineClustersType
    from CFDCRN_KeroH2.bridge.mod_layout import InletIdxTypes
    from CFDCRN_KeroH2.CRN.layout import InletReservoirNames

COMBINED_INLETS_MAP: Final[dict[str, dict[str, RecombineClustersType]]] = {
    "RANS": {
        "0.00": {"region_02": ("region_00", "region_2")},  # combine inlets for HPS=0.0
    },
    "SBES": {
        "0.00": {"region_0(1+2)": ("region_1", "region_2")},
        "0.60": {"region_0(1+2)": ("region_1", "region_2")},
    },
}

if __name__ == "__main__":
    import math

    from CFDCRN_KeroH2.bridge import layout_from_cfd
    from CFDCRN_KeroH2.bridge.util import crn_layout_name
    from CFDCRN_KeroH2.CFD import CFDData, manual_cluster
    from CFDCRN_KeroH2.chem import mechanisms
    from CFDCRN_KeroH2.CRN import CRN_inlet_params
    from CFDCRN_KeroH2.util import logtools, serializing

    logtools.LOGLEVEL = 4

    solver: Literal["SBES", "RANS"] = "RANS"
    HPS = 0.0

    recombine_map = COMBINED_INLETS_MAP[solver][f"{HPS:.2f}"]
    ip = CRN_inlet_params.init_from_default(HPS, mechanisms.z79)
    cfddata = CFDData(solver, HPS)
    lname = crn_layout_name(HPS=HPS, cfd_solver=solver) + "_CI"

    # RANS HPS=0.0 has a special case for combined inlets
    HPS_str = f"{HPS:.2f}"
    inlet_idxs: dict[InletReservoirNames, InletIdxTypes] | None = None  # just use default as for without CI
    if math.isclose(HPS, 0.0) and solver == "RANS":  # special case as slightly different cluster than non-CI
        inlet_idxs = {"gas": "region_00"}
        HPS_str += "_CI"

    cfd_polys = manual_cluster.get_manual_polys(solver, HPS_str, error_unavailable=True).values()

    layout = layout_from_cfd(
        cfddata,
        ip,
        solve_energy=False,
        recombine_clusters=recombine_map,
        layout_name=lname,
        polys=cfd_polys,
        inlet_idxs=inlet_idxs,
    )
    serializing.save_to_file(layout, "CRN_layout", lname + ".pkl")
