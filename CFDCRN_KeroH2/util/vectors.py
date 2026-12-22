import math

import numpy as np

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util.types import Float1DArr


def unit_vector(vector: Float1DArr) -> Float1DArr:
    # this is equivalent (but faster) than vector / np.linalg.norm(vector)
    hypot = math.hypot(*vector)
    if hypot == 0:
        return vector  # return the zero vector as is
    uv: Float1DArr = vector / hypot
    return uv


def angle_between(v1: Float1DArr, v2: Float1DArr) -> float:
    # clip is due to floating point errors that can cause the dot product to be slightly outside the range [-1, 1]
    return math.acos(np.clip(np.dot(unit_vector(v1), unit_vector(v2)), -1.0, 1.0))


def angle_between_deg(v1: Float1DArr, v2: Float1DArr) -> float:
    return math.degrees(angle_between(v1, v2))


_2D_dims = 2


def angle_between_signed(v1: Float1DArr, v2: Float1DArr) -> float:
    """Returns the signed angle between two (2D) vectors in radians, in the range [-pi, pi]."""
    if len(v1) != _2D_dims or len(v2) != _2D_dims:
        raise ValueError("v1 and v2 must be 2D vectors.")
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    # this typing mess is needed because numpy says using getitem with an int returns any...
    v1_u_x: float = v1_u[0]
    v1_u_y: float = v1_u[1]
    v2_u_x: float = v2_u[0]
    v2_u_y: float = v2_u[1]
    angle = math.atan2(v1_u_x * v2_u_y - v1_u_y * v2_u_x, np.dot(v1_u, v2_u))
    if angle == math.pi:  # would get wrapped to -pi with logic below
        return angle
    return (angle + math.pi) % (2 * math.pi) - math.pi  # wrap to (-pi, pi]
