import math

import numpy as np

from CFDCRN_KeroH2.CFD import CFDData, manual_cluster
from CFDCRN_KeroH2.plotting.mask_burner_shape import mask_burner_shape
from CFDCRN_KeroH2.plotting.plot_on_contour import plot_streamlines
from CFDCRN_KeroH2.plotting.plot_outline import clip_to_burner, plot_burner_outline
from CFDCRN_KeroH2.plotting.util import figax
from CFDCRN_KeroH2.util import burner_geometry

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Literal, Unpack

    import matplotlib.axes as mpl_axes
    import matplotlib.collections as mpl_collections

    from CFDCRN_KeroH2.util import types


def plot_clusters(
    cfdmodel: str,
    HPS: float,
    *,
    ax: mpl_axes.Axes | None = None,
    hatch_regions: Iterable[int | str] = (),
    plot_mirror: bool = False,
    rotate: bool = False,
    **kwargs: Unpack[types.AxPlotKwargs],
) -> mpl_axes.Axes:
    if ax is None:
        _, ax = figax()
    ax.set_aspect("equal")  # otherwise looks weird

    def _xy(x: types.Float1DArr, y: types.Float1DArr) -> tuple[types.Float1DArr, types.Float1DArr]:
        if plot_mirror:
            y = -y
        if rotate:
            return -y, x
        return x, y

    cluster_poly = manual_cluster.MANUAL_POLYS[cfdmodel][f"{HPS:.2f}"]
    all_edges = set()
    kwargs = {"color": "black", "lw": 1.2, "ls": "-"} | kwargs  # let defaults be overwritten by user
    for p in cluster_poly.values():
        all_edges.update(p.edges)  # some edges are duplicates => use set
    for e in all_edges:
        ax.plot(*_xy(e.array[:, 0], e.array[:, 1]), **kwargs)

    patterns = ("//", "\\\\")
    for i, region in enumerate(hatch_regions):
        r = str(region)  # convert to string for dict lookup
        if r not in cluster_poly:
            raise ValueError(f"Region {region} not found in cluster_poly for {cfdmodel} at HPS={HPS:.2f}")
        p = cluster_poly[r]
        pattern = patterns[i % len(patterns)]
        ax.fill(
            *_xy(p.vtx_arr[:, 0], p.vtx_arr[:, 1]), color="none", hatch=pattern, hatchcolor="black", hatch_linewidth=0.7
        )
    return ax


def plot_clusters_on_heatmap(
    cfdmodel: Literal["RANS", "SBES"] | None = None,
    HPS: float | None = None,
    datakey: str = "hrr_vol",
    *,
    cfddata: CFDData | None = None,
    minax: float = burner_geometry.INLET_AXC_BURNER,
    maxax: float = burner_geometry.OUTLET_AXC_BURNER,
    ax: mpl_axes.Axes | None = None,
    showcolorbar: bool = True,
    show_streamlines: bool = False,
    vmin: float | None = 0.0,
    vmax: float | None = 1e8,
    cmap: str = "OrRd",
    hatch_regions: Iterable[int | str] = (),
    streamline_density: float | tuple[float, float] = (3.0, 2.0),
    streamline_lw: float | tuple[float, float] = 0.7,
    streamline_colors: str | tuple[str, str] = ("blue", "limegreen"),
    broken_streamlines: bool | tuple[bool, bool] = (True, False),
    rotate: bool = False,
    plot_mirror: bool = False,
    tripcolor_kwargs: types.TripColorKwargs | None = None,
    burner_outline_kwargs: types.AxPlotKwargs | None = None,
    **kwargs: Unpack[types.AxPlotKwargs],
) -> tuple[mpl_axes.Axes, mpl_collections.PolyCollection | mpl_collections.TriMesh]:
    if ax is None:
        _, ax = figax()
    ax.set_aspect("equal")

    if cfddata is None:
        if cfdmodel is None or HPS is None:
            raise ValueError("cfdmodel and HPS must be provided if cfddata is not provided")
        cfddata = CFDData(cfdmodel, HPS)

    ax_coord = cfddata.flowsol("ax_coord")
    rad_coord = cfddata.flowsol("rad_coord")
    idxs = (ax_coord > minax) & (ax_coord < (maxax * 1.2))  # add 20% to maxax so streamlines don't end short of end

    if plot_mirror:
        # using rad coord directly as y => mirror by flipping sign (even if neg rad coord is nonsense)
        rad_coord = -rad_coord
    triangulation = mask_burner_shape(ax_coord[idxs], rad_coord[idxs], rotate=rotate)

    # for some reason type checkers completely break down with the option shading=gouraud, so ignore type check here
    im: mpl_collections.PolyCollection | mpl_collections.TriMesh = ax.tripcolor(
        triangulation,
        cfddata.flowsol(datakey)[idxs],
        **{"cmap": cmap, "vmin": vmin, "vmax": vmax} | (tripcolor_kwargs or {}),
    )  # type: ignore[call-overload]  # ty: ignore[no-matching-overload]

    stl_d = streamline_density if isinstance(streamline_density, tuple) else (streamline_density, streamline_density)
    stl_lw = streamline_lw if isinstance(streamline_lw, tuple) else (streamline_lw, streamline_lw)
    stl_c = streamline_colors if isinstance(streamline_colors, tuple) else (streamline_colors, streamline_colors)
    bk_stl = broken_streamlines if isinstance(broken_streamlines, tuple) else (broken_streamlines, broken_streamlines)
    if show_streamlines:
        plot_streamlines(
            cfddata.flowsol("V_ax")[idxs],
            cfddata.flowsol("V_rad")[idxs],
            ax=ax,
            triangulation=triangulation,
            streamplot_kwargs={
                "color": stl_c[0],
                "density": stl_d[0],
                "linewidth": stl_lw[0],
                "broken_streamlines": bk_stl[0],
                "arrowsize": 0,
            },
        )

        if not math.isclose(cfddata.hps, 1.0):
            V_ax_liq = cfddata.flowsol("liq_y_vel")  # y-axis is axial direction
            x, z = cfddata.flowsol("x"), cfddata.flowsol("z")
            V_x_liq = cfddata.flowsol("liq_x_vel")
            V_z_liq = cfddata.flowsol("liq_z_vel")
            # radial vector is vector pointing from centerline radially, i.e. (0, y, 0) -> (x,y,z)
            # this is not valid for x = z = 0, but there are no points where that is exactly the case
            V_rad_liq = (V_x_liq * x + V_z_liq * z) / np.sqrt(x**2 + z**2)

            plot_streamlines(
                V_ax_liq[idxs],
                V_rad_liq[idxs],
                ax=ax,
                triangulation=triangulation,
                streamplot_kwargs={
                    "color": stl_c[1],
                    "density": stl_d[1],
                    "linewidth": stl_lw[1],
                    "broken_streamlines": bk_stl[1],
                    "arrowsize": 0,
                },
            )

    if showcolorbar:
        ax.figure.colorbar(im, ax=ax)

    # unless user specifies otherwise, burner has same kwargs as clusters
    plot_burner_outline(ax=ax, plot_mirror=plot_mirror, rotate=rotate, **(kwargs | (burner_outline_kwargs or {})))
    plot_clusters(
        cfddata.model, cfddata.hps, ax=ax, hatch_regions=hatch_regions, plot_mirror=plot_mirror, rotate=rotate, **kwargs
    )
    clip_to_burner(ax, rotate=rotate, both_sides=False, plot_mirror=plot_mirror, maxax=maxax)

    return ax, im
