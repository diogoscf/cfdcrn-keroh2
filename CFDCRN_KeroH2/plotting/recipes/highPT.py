from __future__ import annotations

import json
import operator

import matplotlib.ticker as mpl_ticker

from CFDCRN_KeroH2.plotting.plot_comparison import plot_compare
from CFDCRN_KeroH2.plotting.util import TICK_LOG_BLANK, AxFormatter, ColourMarkerCycler, figax, showall, toggle_latex
from CFDCRN_KeroH2.util import config

TYPE_CHECKING = False


class EmissionsLoader:
    def __init__(self, series_name: str, mech: str):
        self.series_name = series_name
        self.mech = mech
        self.fn = f"{mech}_{self.series_name.replace(' ', '_')}.json"

    def __call__(self) -> dict[tuple[float, float], tuple[float, float]]:
        fp = config.PROJECT_ROOT / "output_data" / "hpT_emissions" / self.fn
        if not fp.exists():
            raise FileNotFoundError(f"File {fp} does not exist. Run hpt_extractor.py to generate it.")
        with fp.open("r", encoding="utf-8") as f:
            strk_data: dict[str, list[float]] = json.load(f)
        pT_to_em = {}
        for k, v in strk_data.items():
            key = tuple(map(float, k[1:-1].split(",")))  # remove brackets (idx 0 and -1)
            value = tuple(v)
            if TYPE_CHECKING:
                assert len(key) == 2  # noqa: PLR2004
                assert len(value) == 2  # noqa: PLR2004
            pT_to_em[key] = value
        return pT_to_em


# PREVAP ONLY = due to issues with spray at higher pressure
# directly NO and CO emissions as it takes forever to calculate all, cf. hpt_extractor.py to get values
# not including HPS=1.0 cases for Z79 as kinda useless => no CO bc 1.0, no NO bc Z79, what to plot?
Z79_CASES = {sn: EmissionsLoader(sn, "Z79") for sn in ("SBES HPS=0.0", "SBES HPS=0.6", "RANS HPS=0.0")}
HYC_CASES = {
    sn: EmissionsLoader(sn, "HYC")
    for sn in ("SBES HPS=0.0", "SBES HPS=0.6", "SBES HPS=1.0", "RANS HPS=0.0", "RANS HPS=1.0")
}


if __name__ == "__main__":
    USE_LATEX = True
    SPECIES = "CO"
    SOLVER = "SBES"
    HPS = 0.6
    MECHANISM = "HYC"
    FILTER_SMALLER = 4  # filter out series smaller than X elements (i.e. no short series with e.g. two T values)
    LINES_PER_CONST = "T"  # P or T, lines will be series of the other at const of this
    SHOW_YLABEL = False  # if False, don't show y label (or tick numbers) (for e.g. subplots)

    if USE_LATEX:
        toggle_latex("on")

    # NAME: ([spray series...], [prevap series...])
    emissions_series = Z79_CASES if MECHANISM == "Z79" else HYC_CASES
    series_name = f"{SOLVER} HPS={HPS:.1f}"
    pT_to_em = emissions_series[series_name]()

    const_idx, var_idx = (0, 1) if LINES_PER_CONST == "P" else (1, 0)
    unique_const_val = {pT[const_idx] for pT in pT_to_em}
    const_val_series: dict[float, list[tuple[float, tuple[float, float]]]] = {
        const_val: [] for const_val in unique_const_val
    }
    for pT, em in pT_to_em.items():
        const_val_series[pT[const_idx]].append((pT[var_idx], em))

    # sort series and filter out any series that are too small (i.e. not enough points to plot)
    const_val_series = {
        k: sorted(v, key=operator.itemgetter(0)) for k, v in const_val_series.items() if len(v) >= FILTER_SMALLER
    }
    ordered_keys = sorted(const_val_series.keys())

    props_cycler = ColourMarkerCycler(
        colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"], mfc_alpha=0.2, lw=3, ms=12, mew=1.0, ls="-"
    )
    fig, ax = figax()

    zorders = [10, 9, 8, 7, 6, 5]  # first series should be on top, last series on bottom

    xval_mult = 1.01325 if LINES_PER_CONST == "T" else 1.0  # convert atm to bar for P series [const T]
    emissions_idx = 0 if SPECIES == "CO" else 1  # CO is first in tuple, NO is second
    zorders = [10, 9, 8, 7, 6, 5, 4]  # first series should be on top, last series on bottom
    for const_val, zorder in zip(ordered_keys, zorders, strict=False):  # go in order
        series = const_val_series[const_val]
        x_values = [item[0] * xval_mult for item in series]
        y_values = [item[1][emissions_idx] for item in series]
        curr_properties = props_cycler.next_kwargs(label=f"Constant {LINES_PER_CONST} = {const_val:.1f}", zorder=zorder)
        plot_compare(y_values=y_values, x_values=x_values, ax=ax, **curr_properties)

    xlabel = "Pressure [bar]" if LINES_PER_CONST == "T" else "Inlet Temperature [K]"

    ylim = (0.01, 1000.0) if SPECIES == "CO" else (0.1, 10000.0)
    xlim = (200, 1015) if LINES_PER_CONST == "P" else (0.0, 10.5)

    ax_formatter = AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel=xlabel,
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]" if SHOW_YLABEL else "",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        yscale="log",
        ylim=ylim,
        xlim=xlim,
        aspect=3 / 4,
        xmajformatter="${x:.1f}$",
        ymajticks=mpl_ticker.LogLocator(subs=(1.0,), numticks=9),
        ymajformatter=None if SHOW_YLABEL else TICK_LOG_BLANK,
        spine={"lw": 1.5},
        ax=ax,
    )
    if (legend := ax.get_legend()) is not None:
        legend.get_frame().set_alpha(1.0)

    if USE_LATEX:
        fig.save("emissions_hpT.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
