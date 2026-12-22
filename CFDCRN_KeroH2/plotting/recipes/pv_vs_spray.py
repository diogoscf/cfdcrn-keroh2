import matplotlib.colors as mpl_colors

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.util import burner_geometry, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    import cantera as ct
    import matplotlib.axes as mpl_axes

    from CFDCRN_KeroH2.CRN import CRN_HOPE

Z79_CASES = {
    "SBES HPS=0.0": {
        "pv-noe": "CRN_HOPE-20261017-235203-32e7-SBES_Z79_JetA_0.00_nospray_noenergy",
        "pv-e": "CRN_HOPE-20261118-120227-9d5d-SBES_Z79_JetA_0.00_nospray_solveenergy_1bin",
        "sp-noe": "CRN_HOPE-20261017-235449-c69e-SBES_Z79_JetA_0.00_spray_noenergy",
        "sp-e": "CRN_HOPEv2-20261124-121625-36f1-SBES_Z79_JetA_0.00_spray_solveenergy_1bin_N78",  # Tmax=1925
    },
    "SBES HPS=0.6": {
        "pv-noe": "CRN_HOPE-20261019-212635-a017-SBES_Z79_JetA_0.60_nospray_noenergy",
        "pv-e": "CRN_HOPE-20261118-120227-0acf-SBES_Z79_JetA_0.60_nospray_solveenergy_1bin",
        "sp-noe": "CRN_HOPE-20261019-213804-7ff9-SBES_Z79_JetA_0.60_spray_noenergy",
        "sp-e": "CRN_HOPEv2-20261124-161842-258d-SBES_Z79_JetA_0.60_spray_solveenergy_1bin_N85",  # Tmax=1486
    },
    "RANS HPS=0.0": {
        "pv-noe": "CRN_HOPE-20261014-202658-ffe9-RANS_Z79_JetA_0.00_nospray_noenergy",
        "pv-e": "CRN_HOPE-20261118-120229-9b9e-RANS_Z79_JetA_0.00_nospray_solveenergy_1bin",
        "sp-noe": "CRN_HOPE-20261014-203040-b13c-RANS_Z79_JetA_0.00_spray_noenergy",
        "sp-e": "CRN_HOPEv2-20261124-113659-2a19-RANS_Z79_JetA_0.00_spray_solveenergy_1bin",  # Tmax=1500
    },
}

HYC_CASES = {
    "SBES HPS=0.0": {
        "pv-noe": "CRN_HOPE-20261017-235204-8a2c-SBES_HyChem_A2NOx_skeletal_0.00_nospray_noenergy",
        "pv-e": "CRN_HOPE-20261118-120246-e27e-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin",
        "sp-noe": "CRN_HOPE-20261018-011800-cf7d-SBES_HyChem_A2NOx_skeletal_0.00_spray_noenergy",
        "sp-e": "CRN_HOPEv2-20261203-111102-edc7-SBES_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin",
        # Tmax=1945 K
    },
    "SBES HPS=0.6": {
        "pv-noe": "CRN_HOPE-20261019-212636-ec1d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_noenergy",
        "pv-e": "CRN_HOPE-20261118-120248-ebe5-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin",
        "sp-noe": "CRN_HOPE-20261020-055722-519a-SBES_HyChem_A2NOx_skeletal_0.60_spray_noenergy",
        "sp-e": "CRN_HOPEv2-20261124-160818-e680-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin",  # Tmax=1486
    },
    "RANS HPS=0.0": {
        "pv-noe": "CRN_HOPE-20261014-211237-ac07-RANS_HyChem_A2NOx_skeletal_0.00_nospray_noenergy",
        "pv-e": "CRN_HOPE-20261029-160256-383b-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_hps_0.0",
        "sp-noe": "CRN_HOPE-20261014-230209-6c88-RANS_HyChem_A2NOx_skeletal_0.00_spray_noenergy",
        "sp-e": "CRN_HOPEv2-20261124-113708-7c70-RANS_HyChem_A2NOx_skeletal_0.00_spray_solveenergy_1bin",  # Tmax=1491
    },
}

if __name__ == "__main__":
    USE_LATEX = True
    MECH = "HYC"  # Z79 or HYC
    SOLVER: Literal["SBES", "RANS"] = "SBES"
    HPS = 0.6
    ENERGY = True
    MAXAX = 0.06  # standard is 0.06, 0.1 for creation rates
    VARIABLE = "T"
    SPECIES = "NO"  # only if VARIABLE is "Y" or "creation_rate"
    ONE_SIDED = False  # relevant for consumption_rate / creation_rate => only plot positive
    SHOW_CFD: Literal["left", "right", False] = False  # "left" or "right" or False
    PV_PATH: str | None = None
    SP_PATH: str | None = None

    # 28 good if SHOW_CFD is on or if maxax is 0.1, otherwise 40
    fs = 40

    if USE_LATEX:
        plotting.toggle_latex("on")

    crns = (Z79_CASES if MECH == "Z79" else HYC_CASES)[f"{SOLVER} HPS={HPS:.1f}"]
    pvkey = "pv-e" if ENERGY else "pv-noe"
    spkey = "sp-e" if ENERGY else "sp-noe"
    pv_path = PV_PATH if PV_PATH is not None else crns[pvkey]
    sp_path = SP_PATH if SP_PATH is not None else crns[spkey]

    crn_pv = serializing.load_crn(pv_path)
    crn_sp = serializing.load_crn(sp_path)

    if TYPE_CHECKING:
        assert isinstance(crn_pv, CRN_HOPE)
        assert isinstance(crn_sp, CRN_HOPE)

    fc: Callable[[ct.Reactor], float]
    norm: mpl_colors.Normalize | None = None
    if VARIABLE == "T":
        vmin, vmax = 250.0, 1750.0
        cmap = "rainbow"
        datakey = "T"

        def fc(r: ct.Reactor) -> float:
            return r.phase.T
    elif VARIABLE == "hrr":
        vmin, vmax = 0, 2e7
        cmap = "OrRd"
        norm = mpl_colors.LogNorm(vmin=1e3, vmax=1e9, clip=True)
        datakey = "hrr_vol"

        def fc(r: ct.Reactor) -> float:
            return r.phase.heat_release_rate
    elif VARIABLE in {"creation_rate", "consumption_rate"}:
        datakey = "NOCFD"
        vmin = 1e-3  # only relevant if one sided
        vmax = 1e2 if SPECIES == "CO" else 1e0
        cmap = "coolwarm" if not ONE_SIDED else "PuRd"
        norm = (
            mpl_colors.SymLogNorm(linthresh=vmax * 1e-4, vmin=-vmax, vmax=vmax, clip=True)
            if not ONE_SIDED
            else mpl_colors.LogNorm(vmin=vmin, vmax=vmax, clip=True)
        )

        sign = 1.0 if VARIABLE == "creation_rate" else -1.0
        spidx = crn_pv.gas.species_index(SPECIES)  # both pv and sp have the same idxs

        def fc(r: ct.Reactor) -> float:
            return sign * r.phase.net_production_rates.flat[spidx] * 1e3  # *1000 for mol/m3/s rather than kmol
    else:
        raise ValueError(f"Variable {VARIABLE} not supported")

    if SHOW_CFD:  # ty: ignore[redundant-condition,unused-ignore-comment]
        wr = [1, 2] if SHOW_CFD == "left" else [2, 1]  # CFD plot is half as wide as CRN plot
        fig, axes = plotting.figax(nrows=1, ncols=2, sharey="row", gridspec_kw={"width_ratios": wr})
        crn_ax: mpl_axes.Axes = axes[1] if SHOW_CFD == "left" else axes[0]  # type: ignore[misc]
        cfd_ax: mpl_axes.Axes | None = axes[0] if SHOW_CFD == "left" else axes[1]  # type: ignore[misc]
        if cfd_ax:  # not really necessary, but type checking...
            cfd_ax.set_axis_off()
    else:
        fig, crn_ax = plotting.figax()
        cfd_ax = None

    crn_ax.set_axis_off()

    plotting.compare_crns_mirror(
        crn_pv,
        crn_sp,
        fc,
        ax=crn_ax,
        pfr_method="gasmass_avg",  # not showing any PFRs anyways, but correct is usually this
        vmin=vmin,
        vmax=vmax,
        rotate=True,
        cmap=cmap,
        edgecolor="w",
        draw_divline=True,
        divline_kwargs={"ls": "-", "lw": 3.0},
        norm=norm,
        draw_colorbar=False,
    )
    plotting.clip_to_burner(crn_ax, include_mixarea=False, rotate=True, both_sides=True, maxax=MAXAX)

    y_txt = 0.05 * (0.06 / MAXAX)

    ax_formatter = plotting.AxFormatter(
        grid=False,
        xlim=(-burner_geometry.W_WIDE_ZONE, burner_geometry.W_WIDE_ZONE),
        ylim=(burner_geometry.INLET_AXC_BURNER, MAXAX),
        ax=crn_ax,
    )
    ltx: Callable[[str], str] = plotting.latexify if USE_LATEX else lambda x: x
    crn_ax.text(
        0.2, y_txt, ltx("Pre%%-%%Vaporised"), ha="center", va="baseline", transform=crn_ax.transAxes, fontsize=fs
    )
    crn_ax.text(0.8, y_txt, ltx("With Spray"), ha="center", va="baseline", transform=crn_ax.transAxes, fontsize=fs)

    if cfd_ax:  # ty: ignore[redundant-condition,unused-ignore-comment,unused-ignore-comment]
        if datakey == "NOCFD":
            raise ValueError(f"Cannot plot CFD for variable {VARIABLE} because it is not available in CFD data")
        mirror = SHOW_CFD == "right"  # mirror if to the right
        plotting.plot_clusters_on_heatmap(
            SOLVER,
            HPS,
            datakey=datakey,
            ax=cfd_ax,
            maxax=MAXAX,
            vmin=vmin if norm is None else None,  # cannot provide vmin if norm provided
            vmax=vmax if norm is None else None,  # cannot provide vmax if norm provided
            plot_mirror=mirror,
            rotate=True,
            showcolorbar=False,
            show_streamlines=False,
            cmap=cmap,
            tripcolor_kwargs={"rasterized": True, "norm": norm},  # no need to make the pcolormesh vectorized
            color="w",  # cluster edge colour
        )
        cfd_ax.text(
            0.6 if mirror else 0.4,
            y_txt,
            ltx("CFD"),
            ha="center",
            va="baseline",
            transform=cfd_ax.transAxes,
            fontsize=fs,
        )
        xlim = (0, burner_geometry.W_WIDE_ZONE) if mirror else (-burner_geometry.W_WIDE_ZONE, 0)
        ax_formatter = plotting.AxFormatter(
            grid=False,
            xlim=xlim,
            ylim=(burner_geometry.INLET_AXC_BURNER, MAXAX),
            ax=cfd_ax,
        )

    crn_ax.set_clip_on(False)

    fig.subplots_adjust(wspace=0.05)

    if USE_LATEX:
        fig.save("pv_vs_spray.pdf", dpi=250, layout_pad=0, pad_inches=0, tight_layout=False)
    else:
        plotting.showall(blocking=True, fullscreen=True)
