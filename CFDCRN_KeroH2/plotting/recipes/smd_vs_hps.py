import numpy as np

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.CRN import CRN_inlet_params

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util import types

if __name__ == "__main__":
    USE_LATEX = True
    MECH = mechanisms.hychem_nox_skeletal
    SMOOTH_PROGRESSION = False  # lines look funny if True so avoid

    if USE_LATEX:
        plotting.toggle_latex("on")

    fig, ax = plotting.figax()

    hps_range = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    hps_smooth: types.Float1DArr = np.arange(0.0, 0.99, 0.01)
    smd_range = []
    smd_smooth = []
    for hps in hps_range:
        ip = CRN_inlet_params.init_from_default(hps, MECH)
        smd_range.append(ip["SMD_kero_inj"] * 1e6)

    plot_kw = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=2.5, ms=18, mew=2.5, ls="-", colours=["r"]).next_kwargs()
    if SMOOTH_PROGRESSION:  # no need to calculate otherwise
        for hps in hps_smooth:
            ip = CRN_inlet_params.init_from_default(hps, MECH)
            smd_smooth.append(ip["SMD_kero_inj"] * 1e6)

        ax.plot(hps_smooth, smd_smooth, **(plot_kw | {"marker": "none"}))
        plot_kw |= {"ls": "none"}  # for the one with markers

    ax.plot(hps_range, smd_range, **plot_kw)

    ax.axvline(0, color="k", lw=2, zorder=1)
    ax.axhline(0, color="k", lw=2, zorder=1)
    plotting.AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="HPS [-]",
        ylabel="SMD [\\si{{\\upmicro\\meter}}]",
        legend=False,
        ax=ax,
        xlim=(-0.01, 1.0),
        ylim=(-1, 100),
        aspect=7 / 16,
    )

    if USE_LATEX:
        fig.save("smd_vs_hps.pdf", dpi=300)
    else:
        plotting.showall(blocking=True, fullscreen=True)
