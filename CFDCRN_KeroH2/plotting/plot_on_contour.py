from __future__ import annotations

import numpy as np
from matplotlib import tri

from CFDCRN_KeroH2.plotting.util import figax

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol, TypedDict, TypeIs

    import matplotlib.axes as mpl_axes
    import matplotlib.collections as mpl_collections
    import matplotlib.streamplot as mpl_streamplot

    from CFDCRN_KeroH2.util.types import (
        Float1DArr,
        Float2DArr,
        FloatNDArr,
        Int2DArr,
        ScatterKwargs,
        StreamplotKwargs,
        TriContourKwargs,
    )

    class TriAndMaskKwargs(TypedDict, total=False):
        alpha: float

    class TriMaskCallable(Protocol):
        def __call__(self, x: Float1DArr, y: Float1DArr, alpha: float) -> tri.Triangulation: ...


# Based on https://stackoverflow.com/a/42440053/7729429
def triangulate_and_mask(x: Float1DArr, y: Float1DArr, alpha: float = 0.4) -> tri.Triangulation:
    """ "
    Triangulate points and mask based on alpha value

    Parameters
    ----------
    x: 1-D array of float
        x coordinates of points
    y: 1-D array of float
        y coordinates of points
    alpha: float
        threshold value for mask

    Returns
    -------
    triang: matplotlib.tri.Triangulation
        Triangulation object
    """
    triang = tri.Triangulation(x, y)

    triangles: Int2DArr = triang.triangles
    xtri: Float2DArr = x[triangles]
    ytri: Float2DArr = y[triangles]

    xtri_l: Float2DArr = xtri - np.roll(xtri, 1, axis=1)
    ytri_l: Float2DArr = ytri - np.roll(ytri, 1, axis=1)
    max_l: Float1DArr = np.max(np.sqrt(xtri_l**2 + ytri_l**2), axis=1)

    triang.set_mask(max_l > alpha)

    return triang


def plot_concave_contour(
    z: Float1DArr,
    triangulation: tri.Triangulation | None = None,
    *,
    x: Float1DArr | None = None,
    y: Float1DArr | None = None,
    tri_mask_func: TriMaskCallable = triangulate_and_mask,
    ax: mpl_axes.Axes | None = None,
    scatter: bool = False,
    filled_contours: bool = True,
    contour_kwargs: TriContourKwargs | None = None,
    tri_mask_kwargs: TriAndMaskKwargs | None = None,
    scatter_kwargs: ScatterKwargs | None = None,
) -> tuple[mpl_axes.Axes, tri.TriContourSet, mpl_collections.PathCollection | None]:
    """
    Plot concave contour

    Parameters
    ---------
    z: 1-D array of float
        Values to use in contour
    triangulation: tri.Triangulation, optional
        Triangulation object. If not provided, will be generated from x and y.
    x: 1-D array of float, optional
        x coordinates of points. Required if triangulation is not provided.
    y: 1-D array of float, optional
        y coordinates of points. Required if triangulation is not provided.
    tri_mask_func: Callable, default triangulate_and_mask
        Function to use to triangulate and mask points. Only used if triangulation is not provided.

    ax: matplotlib.axes.Axes, optional
        Axis to plot on
    scatter: bool
        Whether to show scattered points
    filled_contours: bool, default True
        Whether to fill contours (i.e. use `tricontour` or `tricontourf`)

    contour_kwargs: dict
        Keyword arguments to pass to tricontour(f) plot
    tri_mask_kwargs: dict
        Keyword arguments to pass to tri_mask_func (if used)
    scatter_kwargs: dict
        Keyword arguments to pass to scatter plot (if `scatter` is True)

    Returns
    -------
    matplotlib.axes.Axes, matplotlib.contour.QuadContourSet, matplotlib.collections.PathCollection
        Axis, contour object, scatter object
    """

    if triangulation is not None:
        triang = triangulation
    else:
        if x is None or y is None:
            raise ValueError("x and y must be provided if triangulation is not provided")
        triang = tri_mask_func(x, y, **(tri_mask_kwargs if tri_mask_kwargs is not None else {}))

    if ax is None:
        _, ax = figax(figsize=(6, 3))  # fig, ax

    contour_kwargs = contour_kwargs if contour_kwargs is not None else {}
    im1 = ax.tricontourf(triang, z, **contour_kwargs) if filled_contours else ax.tricontour(triang, z, **contour_kwargs)

    im2 = None
    if scatter:
        if x is None:
            x = triang.x
        if y is None:
            y = triang.y

        im2 = ax.scatter(x, y, **(scatter_kwargs if scatter_kwargs is not None else {}))

    # The following is nice and can always be reset later
    ax.set(xmargin=0.1, ymargin=0.1, aspect="equal")

    return ax, im1, im2


def _check1D_arr(arr: FloatNDArr) -> TypeIs[Float1DArr]:
    return (arr.ndim == 1) and (arr.shape[0] > 0)


def plot_streamlines(
    u: Float1DArr,
    v: Float1DArr,
    x: Float1DArr | Float2DArr | None = None,
    y: Float1DArr | Float2DArr | None = None,
    *,
    is_grid: bool = False,
    N_grid: int | tuple[int, int] = 100,
    triangulation: tri.Triangulation | None = None,
    ax: mpl_axes.Axes | None = None,
    streamplot_kwargs: StreamplotKwargs | None = None,
    tri_mask_func: TriMaskCallable = triangulate_and_mask,
    tri_mask_kwargs: TriAndMaskKwargs | None = None,
    tri_interp_func: Callable[
        [tri.Triangulation, Float1DArr], Callable[[Float1DArr | Float2DArr, Float1DArr | Float2DArr], Float1DArr]
    ] = tri.LinearTriInterpolator,
) -> tuple[mpl_axes.Axes, mpl_streamplot.StreamplotSet]:
    """
    Plot streamlines

    Parameters
    ---------
    u: 1-D array of float
        u-velocity at points
    v: 1-D array of float
        v coordinates at points
    x: 1- or 2-D array of float, optional
        x coordinates of points. Not required if triangulation is provided and `is_grid` is False.
        If 2-D, should be the same shape as u and v, and as if generated by np.meshgrid.
    y: 1- or 2-D array of float, optional
        y coordinates of points. Not required if triangulation is provided and `is_grid` is False.
        If 2-D, should be the same shape as u and v, and as if generated by np.meshgrid.
    is_grid: bool, default True
        Whether points are on a grid.
    N_grid: int or (int, int), default 100
        Number of grid points to compute (if `is_grid` is False). Can be separately specified for x and y.
    triangulation: tri.Triangulation, optional
        Triangulation object. Will be calculated from x,y if not provided and `is_grid` is False
    ax: matplotlib.axes.Axes, optional
        Axis to plot on
    streamplot_kwargs: dict
        Keyword arguments to pass to ax.streamplot
    tri_mask_func: Callable
        Function to use to mask points. Not used if triangulation is provided.
    tri_mask_kwargs: dict
        Keyword arguments to pass to tri_mask_func
    tri_interp_func: Callable
        Function to use to interpolate points. Not used if `is_grid` is True.

    Returns
    -------
    matplotlib.axes.Axes, matplotlib.streamplot.StreamplotSet
        Axis and streamline set
    """

    if not is_grid:
        if triangulation is not None:
            triang = triangulation
        else:
            if x is None or y is None:
                raise ValueError("x and y must be provided if triangulation is not provided")
            if not _check1D_arr(x) or not _check1D_arr(y):
                raise ValueError("x and y must be 1-D if triangulation is not provided and is_grid is False")
            triang = tri_mask_func(x, y, **(tri_mask_kwargs if tri_mask_kwargs is not None else {}))

        u_interp = tri_interp_func(triang, u)
        v_interp = tri_interp_func(triang, v)

        N_grid = (N_grid, N_grid) if isinstance(N_grid, int) else N_grid

        xtri: Float1DArr = triang.x
        ytri: Float1DArr = triang.y
        minx, maxx, miny, maxy = np.min(xtri), np.max(xtri), np.min(ytri), np.max(ytri)

        grid_x, grid_y = np.meshgrid(np.linspace(minx, maxx, N_grid[0]), np.linspace(miny, maxy, N_grid[1]))
        grid_u, grid_v = u_interp(grid_x, grid_y), v_interp(grid_x, grid_y)
    else:
        if x is None or y is None:
            raise ValueError("x and y must be provided if is_grid is True")
        if _check1D_arr(x) and _check1D_arr(y):
            grid_x, grid_y = np.meshgrid(x, y)
        elif _check1D_arr(x) or _check1D_arr(y):
            raise ValueError("x and y must both be 1-D or both be 2-D if is_grid is True")
        else:
            grid_x, grid_y = x, y

        grid_u, grid_v = u, v

    if ax is None:
        _, ax = figax(figsize=(6, 3))  # fig, ax
        ax.set_aspect("equal")

    streamlines = ax.streamplot(
        grid_x, grid_y, grid_u, grid_v, **(streamplot_kwargs if streamplot_kwargs is not None else {})
    )
    ax.set(xmargin=0.1, ymargin=0.1, aspect="equal")

    return ax, streamlines
