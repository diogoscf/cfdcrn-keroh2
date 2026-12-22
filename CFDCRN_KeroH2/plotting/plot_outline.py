from __future__ import annotations

import matplotlib.patches as mpl_patches
import matplotlib.path as mpl_path

from CFDCRN_KeroH2.plotting.util import figax
from CFDCRN_KeroH2.util import burner_geometry

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Unpack

    import matplotlib.artist as mpl_artist
    import matplotlib.axes as mpl_axes

    from CFDCRN_KeroH2.util import types


def plot_burner_outline(
    ax: mpl_axes.Axes | None = None,
    *,
    hide_mixarea: bool = True,
    plot_mirror: bool = False,
    plot_symaxis: bool = True,
    rotate: bool = False,
    **kwargs: Unpack[types.AxPlotKwargs],
) -> tuple[mpl_axes.Axes, Sequence[mpl_artist.Artist]]:
    if ax is None:
        _, ax = figax()
    sign_y = -1.0 if plot_mirror else 1.0

    pts = burner_geometry.OUTLINE
    if hide_mixarea:
        pts = [p for p in pts if p[0] >= burner_geometry.INLET_AXC_BURNER]
    if plot_symaxis:
        pts.append(pts[0])
    zipobj: zip[tuple[float, ...]] = zip(*pts, strict=True)  # concat first to end to close the polygon
    x_vals, y_vals = zipobj
    if not rotate:
        artists = ax.plot(x_vals, [sign_y * y for y in y_vals], **kwargs)
    else:
        artists = ax.plot([-sign_y * y for y in y_vals], x_vals, **kwargs)
    ax.set_aspect("equal")

    return ax, artists


def _interp(x1: float, y1: float, x2: float, y2: float, x: float) -> float:
    """Interpolate to find the y value at a given x between two points (x1, y1) and (x2, y2)."""
    if x1 == x2:
        raise ValueError("Cannot interpolate with identical x values.")
    slope = (y2 - y1) / (x2 - x1)
    return y1 + slope * (x - x1)


def clip_to_burner(
    ax: mpl_axes.Axes,
    *,
    include_mixarea: bool = False,
    rotate: bool = False,
    both_sides: bool = False,
    plot_mirror: bool = False,
    maxax: float | None = None,
) -> mpl_patches.PathPatch:
    pts = burner_geometry.OUTLINE
    if not include_mixarea:
        # this is ok because there are points at this x for both paths, otherwise would need to interp
        pts = [p for p in pts if p[0] >= burner_geometry.INLET_AXC_BURNER]
    if plot_mirror:
        pts = [(x, -y) for x, y in pts]  # reverse side
    if both_sides:
        pts += [(x, -y) for x, y in pts[::-1]]  # add the mirror side to the polygon

    # close the polygon by adding the first point to the end => do before interp thing
    pts.append(pts[0])
    if maxax is not None:
        new_pts = [pts[0]]
        prev_x, prev_y = pts[0]
        for x, y in pts[1:]:
            if x <= maxax:
                if prev_x > maxax:  # previous point is beyond maxax => add the intersection point first
                    new_pts.append((maxax, _interp(prev_x, prev_y, x, y, maxax)))
                new_pts.append((x, y))
            elif prev_x <= maxax:  # current point is beyond maxax but previous point is not => add interp point
                new_pts.append((maxax, _interp(prev_x, prev_y, x, y, maxax)))
            prev_x, prev_y = x, y  # update previous point for next iteration
        pts = new_pts
    if rotate:
        pts = [(-y, x) for x, y in pts]

    poly_codes = [mpl_path.Path.MOVETO] + (len(pts) - 2) * [mpl_path.Path.LINETO] + [mpl_path.Path.CLOSEPOLY]

    # create a Path from the polygon vertices
    path = mpl_path.Path(pts, poly_codes)

    # create a Patch from the path
    patch = mpl_patches.PathPatch(path, visible=False, transform=ax.transData)
    for artist in ax.get_children():
        artist.set_clip_path(patch)
    return patch
