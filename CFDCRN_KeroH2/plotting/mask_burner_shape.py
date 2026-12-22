from __future__ import annotations

import numpy as np
from matplotlib import tri

from CFDCRN_KeroH2.util import burner_geometry

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util.types import Bool1DArr, Float1DArr, Float2DArr, Int2DArr


def mask_burner_shape(
    x: Float1DArr,
    y: Float1DArr,
    *,
    rotate: bool = False,
    alpha_swirl: float = 3e-3,
    alpha_rest: float = 5e-4,
) -> tri.Triangulation:
    """ "
    Triangulate points and mask based on alpha value

    Parameters
    ----------
    x: 1-D array of float
        axial coordinates of points
    y: 1-D array of float
        radial coordinates of points
    rotate: bool
        Whether to rotate the coordinates (by 90 degrees) to plot the burner in the vertical orientation
    plot_mirror: bool
        Whether to mirror the burner shape (i.e., flip the radial coordinates)
    alpha_swirl: float
        Threshold value for swirl injector region
    alpha_rest: float
        Threshold value for rest of injector region

    Returns
    -------
    triang: matplotlib.tri.Triangulation
        Triangulation object
    """
    triang = tri.Triangulation(x, y) if not rotate else tri.Triangulation(-y, x)
    triangles: Int2DArr = triang.triangles

    # mask based on end of burner
    xtri: Float2DArr = x[triangles]  # maps to argument x NOT triang.x (which is rotated if rotate=True)
    ytri: Float2DArr = y[triangles]  # maps to argument y NOT triang.y (which is rotated if rotate=True)
    xc: Float1DArr = xtri.mean(axis=1)
    yc: Float1DArr = abs(ytri.mean(axis=1))  # use abs to avoid issues with mirrored burner

    # mask triangles beyond end of wide zone (not in narrow zone)
    cond_corner: Bool1DArr = (xc > burner_geometry.L_WIDE_ZONE) & (yc > burner_geometry.W_NARROW_ZONE)

    # mask based on max side length
    xl_tri: Float2DArr = xtri - np.roll(xtri, 1, axis=1)
    yl_tri: Float2DArr = ytri - np.roll(ytri, 1, axis=1)
    max_l: Float1DArr = np.max(np.sqrt(xl_tri**2 + yl_tri**2), axis=1)

    # set alpha values to do away with triangles outside burner within pre-main area region
    # that is, region with inlets/swirler/etc.
    cond_length = ((max_l > alpha_swirl) | ((yc < burner_geometry.CUTOFF_SWIRL_RADC) & (max_l > alpha_rest))) & (xc < 0)
    mask = cond_corner | cond_length

    # checking for areas too small that cause problems with the triangulation
    xyz = np.dstack((xtri, ytri, np.zeros_like(xtri)))
    twice_area = np.linalg.norm(np.cross(xyz[:, 1, :] - xyz[:, 0, :], xyz[:, 2, :] - xyz[:, 0, :]), axis=1)
    small_area = twice_area < (1e-4 * np.mean(twice_area))
    if small_area.any():
        mask |= small_area

    triang.set_mask(mask)

    return triang
