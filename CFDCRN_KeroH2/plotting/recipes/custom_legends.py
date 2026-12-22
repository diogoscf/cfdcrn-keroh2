import matplotlib.colors as mpl_colors
import numpy as np

from CFDCRN_KeroH2 import plotting


def cb_stuff() -> float:
    if LESSWIDE_CB == "superwide":
        plotting.set_fontsizes(title=80, ticks=65, legend=80)
        cbh = 0.15  # though referred to as width, this is actually the height of the colorbar
    elif LESSWIDE_CB:
        plotting.set_fontsizes(title=50, ticks=45, legend=50)
        cbh = 0.1  # though referred to as width, this is actually the height of the colorbar
    else:
        plotting.set_fontsizes(title=28, ticks=24, legend=28)
        cbh = 0.05  # though referred to as width, this is actually the height of the colorbar

    return cbh


if __name__ == "__main__":
    USE_LATEX = True
    CHOICE = "liq_conc"
    LESSWIDE_CB: bool | str = False  # bool or "superwide"
    MENTION_PV_DOTTED = False  # if True, write (if relevant to case) that dotted lines mean pre-vap sims
    INCLUDE_STREAMLINES = False  # if True, add streamlines to legend (if relevant to case)
    SPECIES = "CO"  # only relevant for "locemissions"

    if USE_LATEX:
        plotting.toggle_latex("on")

    fig = plotting.BetterFigure.gen_new()  # type: ignore[misc]

    if CHOICE == "cb_temp":
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            250,
            1800,
            cmap="rainbow",
            ticks=[*np.arange(250, 1501, 250).tolist(), 1800.0],
            orientation="horizontal",
            width=cbh,  # width is actually height...
            fig=fig,
            title="Temperature \\left[\\si{K}\\right]",
        )
        if INCLUDE_STREAMLINES:
            pos = cb.ax.get_position()
            cb.ax.set_position((pos.x0, pos.y0 + 0.1, pos.width, pos.height))  # move cbar a bit up
            plotting.custom_lines_legend(
                [
                    {"color": "blue", "lw": 3.0, "label": "Gaseous Streamlines"},
                    {"color": "limegreen", "lw": 3.0, "label": "Liquid Streamlines"},
                ],
                fig=fig,
                loc="lower center",
                ncols=2,
                frameon=False,
                bbox_to_anchor=(0.5, 0.0),
            )

    elif CHOICE == "cluster_hrr":
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            0,
            2e7,
            cmap="OrRd",
            ticks=[0.0, 5e6, 1e7, 1.5e7, 2e7],
            orientation="horizontal",
            width=cbh,  # width is actually height...
            fig=fig,
            format="$\\num{{{x:.1e}}}$",
            title="Heat Release Rate \\left[\\si{W/m^3}\\right]",
        )
        if INCLUDE_STREAMLINES:
            pos = cb.ax.get_position()
            cb.ax.set_position((pos.x0, pos.y0 + 0.1, pos.width, pos.height))  # move cbar a bit up
            plotting.custom_lines_legend(
                [
                    {"color": "blue", "lw": 3.0, "label": "Gaseous Streamlines"},
                    {"color": "limegreen", "lw": 3.0, "label": "Liquid Streamlines"},
                ],
                fig=fig,
                loc="lower center",
                ncols=2,
                frameon=False,
                bbox_to_anchor=(0.5, 0.0),
            )

    elif CHOICE == "phi":
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            0,
            1.5,
            cmap="plasma",
            ticks=[0.0, 0.5, 1.0, 1.5],
            orientation="horizontal",
            width=cbh,  # width is actually height...
            fig=fig,
            title="$\\phi$ [-]",
            extend="neither",
        )
        if INCLUDE_STREAMLINES:
            pos = cb.ax.get_position()
            cb.ax.set_position((pos.x0, pos.y0 + 0.1, pos.width, pos.height))  # move cbar a bit up
            plotting.custom_lines_legend(
                [
                    {"color": "blue", "lw": 3.0, "label": "Gaseous Streamlines"},
                    {"color": "limegreen", "lw": 3.0, "label": "Liquid Streamlines"},
                ],
                fig=fig,
                loc="lower center",
                ncols=2,
                frameon=False,
                bbox_to_anchor=(0.5, 0.0),
            )

    elif CHOICE == "allcases":
        props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")

        # props cycler needs specific order, but want different one in legend => get all first, then set order
        exp = props_cycler.next_kwargs(label="Experimental", ls="--", lw=1.5, ms=16)
        s0 = props_cycler.next_kwargs(label="SBES, HPS=0.0")
        s6 = props_cycler.next_kwargs(label="SBES, HPS=0.6")
        s1 = props_cycler.next_kwargs(label="SBES, HPS=1.0")
        # phantom character p due to p in Experimental increasing height of first row
        r0 = props_cycler.next_kwargs(label="RANS, HPS=0.0\\vphantom{p}")
        r1 = props_cycler.next_kwargs(label="RANS, HPS=1.0\\vphantom{p}")
        plotting.custom_lines_legend(
            [exp, s0, r0, s6, r1, s1],
            fig=fig,
            loc="lower center",
            ncols=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )
        if MENTION_PV_DOTTED:
            fig.text(
                0.5,
                0.05,
                "$\\mathit{Dotted\\ lines\\ represent\\ equivalent\\ pre}$-$\\mathit{vaporised\\ simulations}$",
                fontsize=32,
                ha="center",
                va="top",
            )

    elif CHOICE == "allcases_norans":
        props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")

        # props cycler needs specific order, but want different one in legend => get all first, then set order
        exp = props_cycler.next_kwargs(label="Experimental", ls="--", lw=1.5, ms=16)
        s0 = props_cycler.next_kwargs(label="HPS=0.0")
        s6 = props_cycler.next_kwargs(label="HPS=0.6")
        s1 = props_cycler.next_kwargs(label="HPS=1.0")
        plotting.custom_lines_legend(
            [exp, s0, s6, s1],
            fig=fig,
            loc="lower center",
            ncols=4,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )
        if MENTION_PV_DOTTED:
            fig.text(
                0.5,
                0.05,
                "$\\mathit{Dotted\\ lines\\ represent\\ equivalent\\ pre}$-$\\mathit{vaporised\\ simulations}$",
                fontsize=32,
                ha="center",
                va="top",
            )

    elif CHOICE == "allcases_norans_noexp":
        props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")

        # props cycler needs specific order, but want different one in legend => get all first, then set order
        next(props_cycler)  # skip experimental
        s0 = props_cycler.next_kwargs(label="HPS=0.0")
        s6 = props_cycler.next_kwargs(label="HPS=0.6")
        s1 = props_cycler.next_kwargs(label="HPS=1.0")
        plotting.custom_lines_legend(
            [s0, s6, s1],
            fig=fig,
            loc="lower center",
            ncols=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )
        if MENTION_PV_DOTTED:
            fig.text(
                0.5,
                0.05,
                "$\\mathit{Dotted\\ lines\\ represent\\ equivalent\\ pre}$-$\\mathit{vaporised\\ simulations}$",
                fontsize=32,
                ha="center",
                va="top",
            )

    elif CHOICE == "s0s6_noexp":
        props_cycler = plotting.ColourMarkerCycler(
            colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"],
            mfc_alpha=0.2,
            lw=3,
            ms=20,
            mew=2.0,
            ls="-",
        )
        s0 = props_cycler.next_kwargs(label="HPS=0.0")
        s6 = props_cycler.next_kwargs(label="HPS=0.6")
        plotting.custom_lines_legend(
            [s0, s6],
            fig=fig,
            loc="lower center",
            ncols=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )
        if MENTION_PV_DOTTED:
            fig.text(
                0.5,
                0.05,
                "$\\mathit{Dotted\\ lines\\ represent\\ equivalent\\ pre}$-$\\mathit{vaporised\\ simulations}$",
                fontsize=32,
                ha="center",
                va="top",
            )

    elif CHOICE == "co_axval":
        props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")
        exp = props_cycler.next_kwargs(label="Experimental", ls="--", lw=1.5, ms=16)
        lf10 = props_cycler.next_kwargs(label="1.0 \\cdot $l_f$")
        lf15 = props_cycler.next_kwargs(label="1.5 \\cdot $l_f$")
        lf20 = props_cycler.next_kwargs(label="2.0 \\cdot $l_f$")
        lf30 = props_cycler.next_kwargs(label="3.0 \\cdot $l_f$")
        out = props_cycler.next_kwargs(label="Outlet")
        l1 = plotting.custom_lines_legend(
            [exp, out],
            fig=fig,
            loc="lower center",
            ncols=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.13),
            handletextpad=0.4,
            columnspacing=1.0,
        )
        l1.parent.add_artist(l1)  # add legend such that it is not overwritten by below
        plotting.custom_lines_legend(
            [lf10, lf15, lf20, lf30],
            fig=fig,
            loc="lower center",
            ncols=4,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )
        if MENTION_PV_DOTTED:
            fig.text(
                0.5,
                0.05,
                "$\\mathit{Dotted\\ lines\\ represent\\ equivalent\\ pre}$-$\\mathit{vaporised\\ simulations}$",
                fontsize=32,
                ha="center",
                va="top",
            )

    elif CHOICE == "nox_paths":
        props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")
        total_kw = props_cycler.next_kwargs(label="Total", ms=16)
        lines = [
            props_cycler.next_kwargs(label="Thermal Path"),
            props_cycler.next_kwargs(label="Prompt Path"),
            props_cycler.next_kwargs(label="\\ce{N2O} Path"),
            props_cycler.next_kwargs(label="Others"),
            total_kw,  # put total last
        ]
        plotting.custom_lines_legend(
            lines,
            fig=fig,
            loc="lower center",
            ncols=5,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )
        if MENTION_PV_DOTTED:
            fig.text(
                0.5,
                0.05,
                "$\\mathit{Dotted\\ lines\\ represent\\ equivalent\\ pre}$-$\\mathit{vaporised\\ simulations}$",
                fontsize=32,
                ha="center",
                va="top",
            )

    elif CHOICE == "pvvsp_T":
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            250,
            1750,
            cmap="rainbow",
            ticks=np.arange(250, 1751, 250).tolist(),
            orientation="horizontal",
            width=cbh,
            fig=fig,
            title="Temperature \\left[\\si{K}\\right]",
            extend="neither",  # need max for HPS=0.0 cases
        )

    elif CHOICE == "pvvsp_hrr":
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            cmap="OrRd",
            norm=mpl_colors.LogNorm(vmin=1e3, vmax=1e9, clip=True),
            ticks=np.logspace(3, 9, 4).tolist(),
            orientation="horizontal",
            width=cbh,
            fig=fig,
            format="$\\num{{{x:.1e}}}$",
            title="Heat Release Rate \\left[\\si{W/m^3}\\right]",
            extend="both",
        )

    elif CHOICE == "liq_conc":
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            cmap="YlGn",
            norm=mpl_colors.LogNorm(vmin=1e-4, vmax=1, clip=True),
            ticks=np.logspace(-4, 0, 5).tolist(),
            orientation="horizontal",
            width=cbh,
            fig=fig,
            format="$\\num{{{x:.1e}}}$",
            title="Liquid Concentration \\left[\\si{kg/m^3}\\right]",
            extend="min",
        )

    elif CHOICE == "hpT_isobar":
        props_cycler = plotting.ColourMarkerCycler(
            colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"],
            mfc_alpha=0.2,
            lw=3,
            ms=12,
            mew=1.0,
            ls="-",
        )
        p1_0 = props_cycler.next_kwargs(label="$p=\\SI{1}{atm}$")
        p2_0 = props_cycler.next_kwargs(label="$p=\\SI{2}{atm}$")
        p3_0 = props_cycler.next_kwargs(label="$p=\\SI{3}{atm}$")
        p5_0 = props_cycler.next_kwargs(label="$p=\\SI{5}{atm}$")
        p7_5 = props_cycler.next_kwargs(label="$p=\\SI{7.5}{atm}$")
        p10_0 = props_cycler.next_kwargs(label="$p=\\SI{10}{atm}$")
        plotting.custom_lines_legend(
            [p1_0, p5_0, p2_0, p7_5, p3_0, p10_0],
            fig=fig,
            loc="lower center",
            ncols=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )

    elif CHOICE == "hpT_isotemp":
        props_cycler = plotting.ColourMarkerCycler(
            colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"],
            mfc_alpha=0.2,
            lw=3,
            ms=12,
            mew=1.0,
            ls="-",
        )
        T293 = props_cycler.next_kwargs(label="$T=\\SI{293.15}{K}$")
        T350 = props_cycler.next_kwargs(label="$T=\\SI{350}{K}$")
        T400 = props_cycler.next_kwargs(label="$T=\\SI{400}{K}$")
        T500 = props_cycler.next_kwargs(label="$T=\\SI{500}{K}$")
        T600 = props_cycler.next_kwargs(label="$T=\\SI{600}{K}$")
        T800 = props_cycler.next_kwargs(label="$T=\\SI{800}{K}$")
        T1000 = props_cycler.next_kwargs(label="$T=\\SI{1000}{K}$")
        plotting.custom_lines_legend(
            [
                T293,
                T600,
                T350,
                T800,
                T400,
                T1000,
                T500,
            ],
            fig=fig,
            loc="lower center",
            ncols=4,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )

    elif CHOICE == "cluster_sensitivity":
        plotting.set_fontsizes(legend=32)
        props_cycler = plotting.ColourMarkerCycler(
            colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"],
            mfc_alpha=0.2,
            lw=2,
            ms=12,
            mew=2,
            ls=":",
        )
        plotting.custom_lines_legend(
            [
                props_cycler.next_kwargs(label="Flame Length"),
                props_cycler.next_kwargs(label="Peak HRR"),
                props_cycler.next_kwargs(label="NO emissions"),
                props_cycler.next_kwargs(label="CO emissions"),
            ],
            fig=fig,
            loc="lower center",
            ncols=4,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )

    elif CHOICE == "locemissions":
        vmax = 1e2 if SPECIES == "CO" else 1e0
        nticks = 3 if LESSWIDE_CB else 5  # ty: ignore[redundant-condition,unused-ignore-comment,unused-ignore-comment]
        pos_ticks = np.logspace(np.log10(vmax * 1e-4), np.log10(vmax), nticks).tolist()
        ticks = [-t for t in reversed(pos_ticks)] + [0.0] + pos_ticks
        norm = mpl_colors.SymLogNorm(linthresh=vmax * 1e-4, vmin=-vmax, vmax=vmax, clip=True)
        minticks_pos = [
            float(t)
            for x in np.logspace(np.log10(vmax * 1e-4), np.log10(vmax), 5).tolist()
            for t in np.linspace(x / 10, x, 11)
        ]
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            cmap="coolwarm",
            norm=norm,
            ticks=ticks,
            orientation="horizontal",
            width=cbh,
            fig=fig,
            minorticks=[-t for t in reversed(minticks_pos)] + [0.0] + minticks_pos,
            title=f"{SPECIES} Production Rate \\left[\\si{{mol/m^3/s}}\\right]",
            extend="neither",
        )

    elif CHOICE == "loc_noxpaths":
        vmax = 1e-2
        pos_ticks = np.logspace(np.log10(vmax * 1e-2), np.log10(vmax), 3).tolist()
        ticks = [-t for t in reversed(pos_ticks)] + [0.0] + pos_ticks
        norm = mpl_colors.SymLogNorm(linthresh=vmax * 1e-2, vmin=-vmax, vmax=vmax, clip=True)
        minticks_pos = [
            float(t)
            for x in np.logspace(np.log10(vmax * 1e-2), np.log10(vmax), 3).tolist()
            for t in np.linspace(x / 10, x, 11)
        ]
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            cmap="coolwarm",
            norm=norm,
            ticks=ticks,
            orientation="horizontal",
            width=cbh,
            fig=fig,
            minorticks=[-t for t in reversed(minticks_pos)] + [0.0] + minticks_pos,
            title="\\ce{N2} Consumption Rate \\left[\\si{mol/m^3/s}\\right]",
            extend="neither",
        )

    elif CHOICE == "smd":
        cbh = cb_stuff()
        _, cb = plotting.gen_colorbar(
            0,
            15,
            cmap="PuRd",
            orientation="horizontal",
            width=cbh,  # width is actually height...
            fig=fig,
            title="SMD \\left[\\si{\\upmicro\\meter}\\right]",
            extend="max",
        )

    elif CHOICE == "mechs":
        props_cycler = plotting.ColourMarkerCycler(
            colours=["r", "b", "g", "y", "c", "m", "orange", "purple", "pink"],
            mfc_alpha=0.2,
            lw=3,
            ms=20,
            mew=2.0,
            ls="-",
        )
        plotting.custom_lines_legend(
            [props_cycler.next_kwargs(label="Z79"), props_cycler.next_kwargs(label="HyChem")],
            fig=fig,
            loc="lower center",
            ncols=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.03),
            handletextpad=0.4,
            columnspacing=1.0,
        )

    else:
        raise ValueError(f"Invalid choice {CHOICE}")

    # saving
    if USE_LATEX:
        fig.save("legend.pdf", dpi=200, play_sound=None)
    else:
        plotting.showall(blocking=True, fullscreen=False)
