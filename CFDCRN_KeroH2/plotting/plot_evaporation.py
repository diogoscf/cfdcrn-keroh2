from __future__ import annotations

from matplotlib import animation

from CFDCRN_KeroH2 import postprocessing
from CFDCRN_KeroH2.plotting.plot_on_polys import plot_per_poly
from CFDCRN_KeroH2.plotting.util import figax

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Literal

    import matplotlib.artist as mpl_artist
    import matplotlib.axes as mpl_axes
    import matplotlib.figure as mpl_figure

    from CFDCRN_KeroH2.CRN import CRN_HOPE


def plot_evap_rates(
    crnmodel: CRN_HOPE,
    *,
    cmap: str = "YlOrRd",
    ax: mpl_axes.Axes | None = None,
    basis: Literal["percentage", "absolute", "volumetric"] = "percentage",
    plot_SMD_text: bool = True,
    show_txt_per_region: bool = True,
) -> tuple[mpl_axes.Axes, list[mpl_artist.Artist]]:
    txt_format: str | Callable[[float], str]
    if basis == "percentage":
        asratio, volumetric = True, False
        txt_format = "{:.3%}"
    elif basis == "absolute":
        asratio, volumetric = False, False

        def txt_format(ev: float) -> str:
            return f"{ev * 1e3:.3f} g/s"
    elif basis == "volumetric":
        asratio, volumetric = False, True
        txt_format = "{:.3f} kg/m³/s"
    else:
        raise ValueError(f"Invalid basis '{basis}', must be one of 'percentage', 'absolute', or 'volumetric'")

    evap_rates_map = postprocessing.get_evap_rates(
        crnmodel, asratio=asratio, include_per_bin=False, volumetric=volumetric
    )

    name_to_evap_and_poly = {rname: (evap, rparams.polys) for (rname, (rparams, _r, evap)) in evap_rates_map.items()}
    txt = f"SMD: {crnmodel.inlet_params['SMD_kero_inj'] * 1e6:.3f} μm" if plot_SMD_text else None
    return plot_per_poly(
        name_to_evap_and_poly,
        cmap=cmap,
        ax=ax,
        format_valtxt=txt_format if show_txt_per_region else None,
        title_as_txt=txt,
        draw_colorbar=False,
    )


def evap_rates_animation(
    crnmodels: Iterable[CRN_HOPE],
    *,
    cmap: str = "YlOrRd",
    ax: mpl_axes.Axes | None = None,
    interval: int = 400,
    basis: Literal["percentage", "absolute", "volumetric"] = "percentage",
    show_txt_per_region: bool = True,
) -> tuple[mpl_figure.Figure, animation.ArtistAnimation]:
    fig: mpl_figure.Figure
    if ax is None:
        fig, ax = figax()
    else:
        fig = ax.figure.get_figure(root=True)
    artists: list[list[mpl_artist.Artist]] = []

    for crnmodel in crnmodels:
        _, artists_for_model = plot_evap_rates(
            crnmodel, cmap=cmap, ax=ax, basis=basis, show_txt_per_region=show_txt_per_region
        )
        artists.append(artists_for_model)

    return fig, animation.ArtistAnimation(fig=fig, artists=artists, interval=interval, blit=True)
