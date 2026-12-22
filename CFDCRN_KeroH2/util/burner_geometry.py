"""Geometry data for the HOPE burner."""

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final

# Data about the burner
# Note that "L" refers to length in the sense of length in the axial direction
# Similarly, "W" refers to width in the sense of width in the radial direction
# AXC and RADC refer to axial and radial coordinates

# Based on CFD geometry [in m]
L_WIDE_ZONE: Final = 0.414
W_WIDE_ZONE: Final = 0.052
L_NARROW_ZONE: Final = 0.1
W_NARROW_ZONE: Final = 0.02
CENTER_MIN_AXC: Final = -0.01

W_INLET: Final = 0.01

RADC_MAX_SWIRL_INLET: Final = 0.04  # before longer part representing the injector
AXC_FWD_SWIRL_INLET: Final = -0.0225
L_SWIRL_INLET: Final = 0.0045

W_SWIRL_INJ: Final = 0.008
L_SWIRL_INJ: Final = 0.0285
AXC_FWD_SWIRL_INJ: Final = -0.0205

CUTOFF_SWIRL_RADC: Final = 0.03  # point between H2 and swirl injectors, just to mark the difference

INLET_AXC_BURNER: Final = CENTER_MIN_AXC  # where the part of the burner to be simulated starts
OUTLET_AXC_BURNER: Final = L_WIDE_ZONE + L_NARROW_ZONE  # where the part of the burner to be simulated ends

# clockwise, full burner shape
OUTLINE: Final = [
    (CENTER_MIN_AXC, 0),
    (CENTER_MIN_AXC, 0.00320133),
    (-0.0103506, 0.00388979),
    (-0.0106399, 0.00436199),
    (-0.010978, 0.00483496),
    (-0.0113567, 0.0052899),
    (-0.0117717, 0.00571847),
    (-0.0122206, 0.00611706),
    (-0.0126995, 0.00648122),
    (-0.0132047, 0.00680804),
    (-0.0137333, 0.00709561),
    (-0.0142824, 0.00734226),
    (-0.0148488, 0.00754655),
    (-0.0154293, 0.00770729),
    (-0.0160219, 0.00782373),
    (-0.0166167, 0.00789426),
    (-0.0169255, 0.00791869),
    (-0.0170024, 0.00801229),
    (-0.0234213, 0.00801229),
    (-0.0234825, 0.00794081),
    (-0.024, 0.00794081),
    (-0.024, 0.0088),
    (AXC_FWD_SWIRL_INLET - L_SWIRL_INLET, 0.0088),  # bottom of back of swirl inlet
    (AXC_FWD_SWIRL_INLET - L_SWIRL_INLET, RADC_MAX_SWIRL_INLET),
    (AXC_FWD_SWIRL_INJ - L_SWIRL_INJ, RADC_MAX_SWIRL_INLET),
    (AXC_FWD_SWIRL_INJ - L_SWIRL_INJ, W_SWIRL_INJ + RADC_MAX_SWIRL_INLET),
    (AXC_FWD_SWIRL_INJ, W_SWIRL_INJ + RADC_MAX_SWIRL_INLET),
    (AXC_FWD_SWIRL_INJ, RADC_MAX_SWIRL_INLET),
    (AXC_FWD_SWIRL_INLET, RADC_MAX_SWIRL_INLET),
    (AXC_FWD_SWIRL_INLET, 0.0174539),  # from here, 'turn' from vertical inlet bit to horizontal
    (-0.0224437, 0.0171428),
    (-0.0222614, 0.0165932),
    (-0.0219473, 0.0161298),
    (-0.0210739, 0.0155541),  # turn ends here
    (CENTER_MIN_AXC, 0.01195142312239672),  # interpolated so it shows on cut off plot
    (-0.00457068, 0.0101851),  # small turn towards flat inlet bit
    (-0.00401667, 0.0100482),
    (-0.00345139, W_INLET),  # end turn
    (-0.00174924, W_INLET),  # from here,'turn' from inlet to main zone
    (-0.0012149, 0.0100031),
    (-0.00072498, 0.0100745),
    (-0.000315682, 0.0103181),
    (-7.2083e-05, 0.0107288),
    (0, 0.011),  # turn ends here
    (0, W_WIDE_ZONE),
    (L_WIDE_ZONE, W_WIDE_ZONE),
    (L_WIDE_ZONE, W_NARROW_ZONE),
    (L_NARROW_ZONE + L_WIDE_ZONE, W_NARROW_ZONE),
    (L_NARROW_ZONE + L_WIDE_ZONE, 0),
]
