from __future__ import annotations

import matplotlib.colorizer as mpl_colorizer
import matplotlib.colors as mpl_colors
import numpy as np

from CFDCRN_KeroH2.plotting.plot_outline import plot_burner_outline
from CFDCRN_KeroH2.plotting.util import figax, rotate_xy
from CFDCRN_KeroH2.postprocessing import data_per_region
from CFDCRN_KeroH2.util import logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import TypedDict, Unpack

    import cantera as ct
    import matplotlib.artist as mpl_artist
    import matplotlib.axes as mpl_axes

    from CFDCRN_KeroH2.CRN import CRN_HOPE
    from CFDCRN_KeroH2.CRN.layout import CRN_PFR, CRN_PSR
    from CFDCRN_KeroH2.postprocessing.postprocessing import KnownPFRMethod, PFR_data_callable
    from CFDCRN_KeroH2.util import geometry, types

    class PlotPerPoly_Kwargs(TypedDict, total=False):
        cmap: str
        ax: mpl_axes.Axes | None
        format_valtxt: str | Callable[[float], str] | None
        title_as_txt: str | None
        plot_burner: bool
        norm: mpl_colors.Normalize | None
        vmin: float | None
        vmax: float | None
        draw_colorbar: bool
        colorbar_txt: str | None
        plot_as_mirror: bool
        plot_burner_symaxis: bool
        rotate: bool
        edgecolor: str


def plot_per_poly(
    name_to_val_and_polys: Mapping[str, tuple[float, Sequence[geometry.Polygon] | None]],
    *,
    cmap: str = "OrRd",
    ax: mpl_axes.Axes | None = None,
    format_valtxt: str | Callable[[float], str] | None = None,
    title_as_txt: str | None = None,
    plot_burner: bool = True,
    norm: mpl_colors.Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    draw_colorbar: bool = True,
    colorbar_txt: str | None = None,
    plot_as_mirror: bool = False,
    plot_burner_symaxis: bool = True,
    rotate: bool = False,
    edgecolor: str = "k",
) -> tuple[mpl_axes.Axes, list[mpl_artist.Artist]]:
    if ax is None:
        _, ax = figax()

    sign_y = -1.0 if plot_as_mirror else 1.0

    if norm is None:
        norm = mpl_colors.Normalize(
            vmin=vmin if vmin is not None else min(t[0] for t in name_to_val_and_polys.values()),
            vmax=vmax if vmax is not None else max(t[0] for t in name_to_val_and_polys.values()),
        )
    cr = mpl_colorizer.Colorizer(cmap=cmap, norm=norm)
    artists: list[mpl_artist.Artist] = []
    perregion_txts = []
    minx, maxx = float("inf"), float("-inf")

    x: float
    y: float
    xy: tuple[types.Float1DArr, types.Float1DArr]
    for rname, (value, polys) in name_to_val_and_polys.items():
        if polys is None:
            logtools.warn(f"Reactor {rname} has no polygon, skipping plotting")
            continue
        allpts = np.vstack([p.vtx_arr for p in polys])
        minx = min(minx, allpts[:, 0].min())
        maxx = max(maxx, allpts[:, 0].max())
        for p in polys:
            xy = rotate_xy(p.vtx_arr[:, 0], sign_y * p.vtx_arr[:, 1], rotate=rotate)
            # cr.to_rgba would also work but typed weirdly
            artists.extend(ax.fill(*xy, color=cr.cmap(norm(value)), ec=None))

        edgesets = [set(p.edges) for p in polys]
        alledges = set.union(*edgesets)
        for e in alledges:
            xy = rotate_xy(e.array[:, 0], sign_y * e.array[:, 1], rotate=rotate)
            # dashed if common edge (represents division between polys clustered together)
            artists.extend(ax.plot(*xy, color=edgecolor, lw=0.5, ls="--" if sum(e in s for s in edgesets) > 1 else "-"))

        if format_valtxt is not None:
            txt = rname[7:] + ": "
            txt += format_valtxt.format(value) if isinstance(format_valtxt, str) else format_valtxt(value)
            perregion_txts.append((allpts[:, 0].mean(), sign_y * allpts[:, 1].mean(), txt))

    if plot_burner:
        _, burner_artists = plot_burner_outline(
            ax=ax, color=edgecolor, plot_mirror=plot_as_mirror, plot_symaxis=plot_burner_symaxis, rotate=rotate
        )
        artists.extend(burner_artists)

    for x, y, txt in perregion_txts:  # plot after so they are on top of the filled polygons
        # note: y already adjusted to sign, no need to multiply by sign_y again
        artists.append(
            ax.text(*rotate_xy(x, y, rotate=rotate), txt, fontsize=12, ha="center", va="center", clip_on=True)
        )

    if not rotate:
        ax.set_xlim(minx - 0.05 * (maxx - minx), maxx + 0.05 * (maxx - minx))
    else:
        ax.set_ylim(minx - 0.05 * (maxx - minx), maxx + 0.05 * (maxx - minx))

    if title_as_txt is not None:
        if rotate:
            x, y = 0.05 if not plot_as_mirror else 0.95, 0.05
            ha, va = "left" if not plot_as_mirror else "right", "bottom"
        else:
            x, y = 0.05, 0.95 if not plot_as_mirror else 0.05
            ha, va = "left", "top" if not plot_as_mirror else "bottom"
        axtitle = ax.text(
            x,
            y,
            title_as_txt,
            ha=ha,
            va=va,
            color="black",
            transform=ax.transAxes,
            fontsize=30,
            backgroundcolor="white",
        )
        artists.append(axtitle)

    if draw_colorbar:
        cbar = ax.figure.colorbar(mpl_colorizer.ColorizingArtist(cr), ax=ax)
        if colorbar_txt is not None:
            cbar.set_label(colorbar_txt, fontsize=20)

    return ax, artists


def plot_crndata_per_poly(
    crnmodel: CRN_HOPE,
    data_callable: Callable[[ct.Reactor], float],
    pfr_method: KnownPFRMethod | PFR_data_callable = "sum",
    filter_method: Callable[[CRN_PSR | CRN_PFR], bool] | None = None,
    **kwargs: Unpack[PlotPerPoly_Kwargs],
) -> tuple[mpl_axes.Axes, list[mpl_artist.Artist]]:
    perregion_data = data_per_region(crnmodel, data_callable, pfr_method=pfr_method, filter_method=filter_method)
    name_to_val_and_poly = {rname: (val, rparams.polys) for rname, (rparams, _, val) in perregion_data.items()}

    return plot_per_poly(name_to_val_and_poly, **kwargs)


def compare_crns_mirror(
    crn1: CRN_HOPE,
    crn2: CRN_HOPE,
    data_callable: Callable[[ct.Reactor], float],
    pfr_method: KnownPFRMethod | PFR_data_callable = "sum",
    filter_method: Callable[[CRN_PSR | CRN_PFR], bool] | None = None,
    *,
    title1: str | None = None,
    title2: str | None = None,
    draw_divline: bool = True,
    divline_kwargs: types.Line2DKwargs | None = None,
    **kwargs: Unpack[PlotPerPoly_Kwargs],
) -> tuple[mpl_axes.Axes, list[mpl_artist.Artist]]:
    """
    Compare two CRN_HOPE models by plotting their data side by side with mirrored axes.

    Parameters
    ----------
    crn1 : CRN_HOPE
        The first CRN_HOPE model.
    crn2 : CRN_HOPE
        The second CRN_HOPE model.
    data_callable : Callable[[ct.Reactor], float]
        A callable that takes a Cantera Reactor and returns a float value to be plotted.
    **kwargs : Unpack[PlotPerPoly_Kwargs]
        Additional keyword arguments for the plot_per_poly function.

    Returns
    -------
    tuple[mpl_axes.Axes, list[mpl_artist.Artist]]
        The matplotlib Axes object and a list of Artists created during plotting.
    """
    max1, min1 = (
        max(data_callable(r.reactor) for r in crn1.reactors),
        min(data_callable(r.reactor) for r in crn1.reactors),
    )
    max2, min2 = (
        max(data_callable(r.reactor) for r in crn2.reactors),
        min(data_callable(r.reactor) for r in crn2.reactors),
    )
    maxtotal, mintotal = max(max1, max2), min(min1, min2)

    common_kwargs = {"vmax": maxtotal, "vmin": mintotal, "plot_burner_symaxis": False} | kwargs

    kwargs1 = {"plot_as_mirror": False, "title_as_txt": title1} | common_kwargs
    ax, artists1 = plot_crndata_per_poly(
        crn1, data_callable, pfr_method=pfr_method, filter_method=filter_method, **kwargs1
    )

    kwargs2 = {"plot_as_mirror": True, "ax": ax, "draw_colorbar": False, "title_as_txt": title2} | common_kwargs
    _, artists2 = plot_crndata_per_poly(
        crn2, data_callable, pfr_method=pfr_method, filter_method=filter_method, **kwargs2
    )

    artists = artists1 + artists2
    if draw_divline:
        kw = {"color": "k", "ls": "-", "lw": 2.0} | (divline_kwargs or {})
        divline = ax.axhline(0.0, **kw) if not kwargs.get("rotate") else ax.axvline(0.0, **kw)
        artists.append(divline)

    return ax, artists
