from __future__ import annotations

from typing import Literal, overload

from CFDCRN_KeroH2.CFD.manual_cluster.manual_lines_RANS_HPS00 import MANUAL_POLY_RANS_HPS00
from CFDCRN_KeroH2.CFD.manual_cluster.manual_lines_RANS_HPS00_CI import MANUAL_POLY_RANS_HPS00_CI
from CFDCRN_KeroH2.CFD.manual_cluster.manual_lines_RANS_HPS10 import MANUAL_POLY_RANS_HPS10
from CFDCRN_KeroH2.CFD.manual_cluster.manual_lines_SBES_HPS00 import MANUAL_POLY_SBES_HPS00
from CFDCRN_KeroH2.CFD.manual_cluster.manual_lines_SBES_HPS06 import MANUAL_POLY_SBES_HPS06
from CFDCRN_KeroH2.CFD.manual_cluster.manual_lines_SBES_HPS10 import MANUAL_POLY_SBES_HPS10

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.CFD.data_intake import CFDData
    from CFDCRN_KeroH2.util import geometry

MANUAL_POLYS: dict[str, dict[str, dict[str, geometry.MonotoneXPoly]]] = {
    "RANS": {
        "0.00": MANUAL_POLY_RANS_HPS00,
        "0.00_CI": MANUAL_POLY_RANS_HPS00_CI,  # combined inlets
        "1.00": MANUAL_POLY_RANS_HPS10,
    },
    "SBES": {
        "0.00": MANUAL_POLY_SBES_HPS00,
        "0.60": MANUAL_POLY_SBES_HPS06,
        "1.00": MANUAL_POLY_SBES_HPS10,
    },
}


@overload
def get_manual_polys(
    cfd_solver: str, HPS: str | float, *, error_unavailable: Literal[True] = ...
) -> dict[str, geometry.MonotoneXPoly]: ...
@overload
def get_manual_polys(
    cfd_solver: str, HPS: str | float, *, error_unavailable: bool = ...
) -> dict[str, geometry.MonotoneXPoly] | None: ...
def get_manual_polys(
    cfd_solver: str, HPS: str | float, *, error_unavailable: bool = False
) -> dict[str, geometry.MonotoneXPoly] | None:
    HPS_str = HPS if isinstance(HPS, str) else f"{HPS:.2f}"
    polys = MANUAL_POLYS.get(cfd_solver, {}).get(HPS_str)
    if polys is None and error_unavailable:
        raise ValueError(f"No manual polygons available for solver {cfd_solver} and HPS {HPS_str}")
    return polys


@overload
def polys_for_cfd(cfddata: CFDData, *, error_unavailable: Literal[True] = ...) -> dict[str, geometry.MonotoneXPoly]: ...
@overload
def polys_for_cfd(cfddata: CFDData, *, error_unavailable: bool = ...) -> dict[str, geometry.MonotoneXPoly] | None: ...
def polys_for_cfd(cfddata: CFDData, *, error_unavailable: bool = False) -> dict[str, geometry.MonotoneXPoly] | None:
    return get_manual_polys(cfddata.model, cfddata.hps, error_unavailable=error_unavailable)
