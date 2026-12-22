from __future__ import annotations

from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_mass import SprayReactorMass
from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_ndroplets import SprayReactorNDroplets

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_base import SprayReactorBase
    from CFDCRN_KeroH2.util.types import AvailableSprayReactors

# the reason this is done here and not in spray_reactor_base is to avoid circular imports
spray_reactor_map: dict[AvailableSprayReactors, type[SprayReactorBase]] = {
    "N_droplets": SprayReactorNDroplets,
    "m_liquid": SprayReactorMass,
}
