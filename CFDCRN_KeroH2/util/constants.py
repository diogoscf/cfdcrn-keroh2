"""
Useful constants for calculations and conversions in the CFDCRN_KeroH2 project.

These are not intended for modification by other code, and are often evaluated by functions at import time,
so such modifications would only have partial and unpredictable effects.
"""

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final

G_0: Final = 9.80665  # m/s^2, standard gravity
P_0: Final = 101325  # Pa, standard sea level pressure
T_0: Final = 288.15  # K, standard sea level temperature
