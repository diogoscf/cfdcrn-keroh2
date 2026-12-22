from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.CRN import CRN_layout
from CFDCRN_KeroH2.util import serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util import types

if __name__ == "__main__":
    USE_LATEX = True
    PLOT_EXAMPLE_LINEAR = True
    lf = "layout_manualcluster_0.00_SBES.pkl"  # might need the RANS one as others are kinda lame
    example_value = (0.96248382, 0.63148823)

    if USE_LATEX:
        plotting.toggle_latex("on")

    s, layout = serializing.load_from_file("CRN_layout", lf)
    if not s:
        raise FileNotFoundError("Layout file not found. Run the layout generation script first.")
    if not isinstance(layout, CRN_layout):
        raise TypeError(f"Expected CRN_layout, got {type(layout)}")

    cs = layout.mf_conn_rgt.reshape(-1, 2)
    not1: types.Bool2DArr = cs != 1
    to_plot: types.Float2DArr = cs[not1.all(axis=1)]  # where they're nto just both 1 and thus useless

    fig, ax = plotting.figax()
    ax.scatter(to_plot[:, 0], to_plot[:, 1], c="b", s=144, zorder=5)

    if PLOT_EXAMPLE_LINEAR:
        ax.plot(*example_value, "wo", ms=25, mec="g", mew=4, zorder=4)
        ax.plot([0, example_value[0], 1], [0, example_value[1], 1], "g--", lw=4)

    ax.axhline(0, color="k", lw=2)
    ax.axhline(1, color="k", lw=2)
    ax.axvline(0, color="k", lw=2)
    ax.axvline(1, color="k", lw=2)
    ax.plot([0, 1], [0, 1], "ko:", ms=12, lw=3)
    ax_formatter = plotting.AxFormatter(
        grid={"alpha": 0.3},
        xlabel="$m_g^i/m_{tot}^i$",
        ylabel="$f^{i\\veryshortrightarrow j}_g/f^{i\\veryshortrightarrow j}_{tot}$",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        spine={"lw": 1.5},
        ax=ax,
        xmajticks=0.2,
        ymajticks=0.2,
    )

    if USE_LATEX:
        fig.save("rgt_corr.pdf", dpi=500)
    else:
        plotting.showall(blocking=True, fullscreen=True)
