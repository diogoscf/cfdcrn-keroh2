"""Useful plotting functions for CFDCRN_KeroH2."""

from CFDCRN_KeroH2.plotting.legends import CustomLegend, custom_lines_legend, gen_colorbar
from CFDCRN_KeroH2.plotting.mask_burner_shape import mask_burner_shape
from CFDCRN_KeroH2.plotting.plot_clusters import plot_clusters, plot_clusters_on_heatmap
from CFDCRN_KeroH2.plotting.plot_comparison import plot_compare
from CFDCRN_KeroH2.plotting.plot_evaporation import evap_rates_animation, plot_evap_rates
from CFDCRN_KeroH2.plotting.plot_nox import plot_nox_compare
from CFDCRN_KeroH2.plotting.plot_on_contour import plot_concave_contour, plot_streamlines, triangulate_and_mask
from CFDCRN_KeroH2.plotting.plot_on_polys import compare_crns_mirror, plot_crndata_per_poly, plot_per_poly
from CFDCRN_KeroH2.plotting.plot_outline import clip_to_burner, plot_burner_outline
from CFDCRN_KeroH2.plotting.util import (
    TICK_LOG_BLANK,
    AxFormatter,
    BetterFigure,
    ColourMarkerCycler,
    colour_rgba,
    figax,
    figax_3d,
    init_setup,
    latexify,
    save,
    set_fontsizes,
    showall,
    toggle_latex,
)

# such that when plotting is imported, the settings are already applied
init_setup()  # noqa: RUF067

__all__ = [
    "TICK_LOG_BLANK",
    "AxFormatter",
    "BetterFigure",
    "ColourMarkerCycler",
    "CustomLegend",
    "clip_to_burner",
    "colour_rgba",
    "compare_crns_mirror",
    "custom_lines_legend",
    "evap_rates_animation",
    "figax",
    "figax_3d",
    "gen_colorbar",
    "latexify",
    "mask_burner_shape",
    "plot_burner_outline",
    "plot_clusters",
    "plot_clusters_on_heatmap",
    "plot_compare",
    "plot_concave_contour",
    "plot_crndata_per_poly",
    "plot_evap_rates",
    "plot_nox_compare",
    "plot_per_poly",
    "plot_streamlines",
    "save",
    "set_fontsizes",
    "showall",
    "toggle_latex",
    "triangulate_and_mask",
]
