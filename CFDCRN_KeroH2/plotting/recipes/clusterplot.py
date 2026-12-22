from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.util import burner_geometry

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Literal


pfr_regions: dict[str, dict[str, tuple[int | str, ...]]] = {
    "RANS": {
        "0.00": (25, 26, 28),
        "1.00": (23, 24, 25, 27),
    },
    "SBES": {
        "0.00": (39, 40, 41, 42, 44),
        "0.60": (43, 44, 45, 46, 48),
        "1.00": (31, 32, 33, 35),
    },
}

if __name__ == "__main__":
    USE_LATEX = True
    CFDMODEL: Literal["RANS", "SBES"] = "RANS"
    HPS = 1.0
    ZOOMLEFT = False
    STREAMLINES = True
    LEFT_MAXAX = 0.1

    if USE_LATEX:
        plotting.toggle_latex("on")

    fig, ax = plotting.figax()
    ax.set_axis_off()

    maxax = burner_geometry.OUTLET_AXC_BURNER if not ZOOMLEFT else LEFT_MAXAX

    streamline_lw: float | tuple[float, float]
    hatch_regions: tuple[int | str, ...]
    if ZOOMLEFT:
        datakey = "hrr_vol"
        vmin, vmax = 0, (5e7 if CFDMODEL == "RANS" else 2e7)
        cmap = "OrRd"
        streamline_density = (2.0, 1.0)
        streamline_lw = 0.4
        broken_streamlines = (True, False)
        hatch_regions = ()
    else:
        datakey = "T"
        vmin, vmax = 250, 1800  # max temp of any CFD model is 1754 K (SBES 1.0) => round to 1800
        cmap = "rainbow"
        streamline_density = (0.6, 1.0)
        streamline_lw = (0.4, 0.5)
        broken_streamlines = (False, False)
        hatch_regions = pfr_regions[CFDMODEL].get(f"{HPS:.2f}", ())

    # add 20% to maxax so stramlines don't end short of end of image
    plotting.plot_clusters_on_heatmap(
        CFDMODEL,
        HPS,
        datakey=datakey,
        ax=ax,
        maxax=maxax,
        vmin=vmin,
        vmax=vmax,
        showcolorbar=False,
        show_streamlines=STREAMLINES,
        cmap=cmap,
        hatch_regions=hatch_regions,
        streamline_density=streamline_density,
        streamline_lw=streamline_lw,
        broken_streamlines=broken_streamlines,
        tripcolor_kwargs={"rasterized": True},  # no need to make the pcolormesh vectorized
    )

    ax_formatter = plotting.AxFormatter(
        grid=False,
        xlim=(burner_geometry.INLET_AXC_BURNER, maxax),
        ax=ax,
    )

    if USE_LATEX:
        fig.save("clusterplot.svg", dpi=200)
    else:
        plotting.showall(blocking=True, fullscreen=False)
