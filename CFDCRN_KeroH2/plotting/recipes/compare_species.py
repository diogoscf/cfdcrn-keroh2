import matplotlib.colors as mpl_colors

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.util import burner_geometry, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    import cantera as ct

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
    # sp and pv are the same for HPS=1.0 cases
    "SBES HPS=1.0": {
        "pv-noe": "CRN_HOPE-20261022-104419-f916-SBES_Z79_JetA_1.00_noenergy",
        "pv-e": "CRN_HOPE-20261022-105124-a505-SBES_Z79_JetA_1.00_solveenergy",
        "sp-noe": "CRN_HOPE-20261022-104419-f916-SBES_Z79_JetA_1.00_noenergy",
        "sp-e": "CRN_HOPE-20261022-105124-a505-SBES_Z79_JetA_1.00_solveenergy",
        # Tmax=1945 K
    },
    "RANS HPS=1.0": {
        "pv-noe": "CRN_HOPE-20261022-190051-09de-RANS_Z79_JetA_1.00_noenergy",
        "pv-e": "CRN_HOPE-20261022-190549-437b-RANS_Z79_JetA_1.00_solveenergy",
        "sp-noe": "CRN_HOPE-20261022-190051-09de-RANS_Z79_JetA_1.00_noenergy",
        "sp-e": "CRN_HOPE-20261022-190549-437b-RANS_Z79_JetA_1.00_solveenergy",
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
    # sp and pv are the same for HPS=1.0 cases
    "SBES HPS=1.0": {
        "pv-noe": "CRN_HOPE-20261022-104419-e62c-SBES_HyChem_A2NOx_skeletal_1.00_noenergy",
        "pv-e": "CRN_HOPE-20261026-133559-bfdc-SBES_HyChem_A2NOx_skeletal_1.00_solveenergy",
        "sp-noe": "CRN_HOPE-20261022-104419-e62c-SBES_HyChem_A2NOx_skeletal_1.00_noenergy",
        "sp-e": "CRN_HOPE-20261026-133559-bfdc-SBES_HyChem_A2NOx_skeletal_1.00_solveenergy",
        # Tmax=1945 K
    },
    "RANS HPS=1.0": {
        "pv-noe": "CRN_HOPE-20261022-190052-e1fe-RANS_HyChem_A2NOx_skeletal_1.00_noenergy",
        "pv-e": "CRN_HOPE-20261022-194914-2bc0-RANS_HyChem_A2NOx_skeletal_1.00_solveenergy",
        "sp-noe": "CRN_HOPE-20261022-190052-e1fe-RANS_HyChem_A2NOx_skeletal_1.00_noenergy",
        "sp-e": "CRN_HOPE-20261022-194914-2bc0-RANS_HyChem_A2NOx_skeletal_1.00_solveenergy",
    },
}

if __name__ == "__main__":
    USE_LATEX = False
    MECH = "HYC"  # Z79 or HYC
    SOLVER: Literal["SBES", "RANS"] = "SBES"
    HPS = 0.6
    ENERGY = True
    MAXAX = 0.06
    VARIABLE = "creation_rate"
    SPECIES_A = "CO"  # only if VARIABLE is "Y"
    SPECIES_B = "NO"  # only if VARIABLE is "Y"
    ONE_SIDED = False  # relevant for consumption_rate / creation_rate => only plot positive

    if USE_LATEX:
        plotting.toggle_latex("on")

    crns = (Z79_CASES if MECH == "Z79" else HYC_CASES)[f"{SOLVER} HPS={HPS:.1f}"]
    crn = serializing.load_crn(crns["sp-e"]) if ENERGY else serializing.load_crn(crns["sp-noe"])
    if TYPE_CHECKING:
        assert isinstance(crn, CRN_HOPE)

    fc: Callable[[ct.Reactor], float]
    norm: mpl_colors.Normalize | None = None
    if VARIABLE == "Y":
        vmin, vmax = 0.0, 0.5
        cmap = "PuRd"

        def fc_A(r: ct.Reactor) -> float:
            return r.phase.mass_fraction_dict().get(SPECIES_A, 0.0)

        def fc_B(r: ct.Reactor) -> float:
            return r.phase.mass_fraction_dict().get(SPECIES_B, 0.0)
    elif VARIABLE in {"creation_rate", "consumption_rate"}:
        vmin, vmax = 0, 2e7
        cmap = "coolwarm" if not ONE_SIDED else "PuRd"
        norm = (
            mpl_colors.SymLogNorm(linthresh=1e-3, vmin=-1e3, vmax=1e3, clip=True)
            if not ONE_SIDED
            else mpl_colors.LogNorm(vmin=1e-3, vmax=1e4, clip=True)
        )

        sign = 1.0 if VARIABLE == "creation_rate" else -1.0
        spidx_A = crn.gas.species_index(SPECIES_A)
        spidx_B = crn.gas.species_index(SPECIES_B)

        def fc_A(r: ct.Reactor) -> float:
            return sign * r.phase.net_production_rates.flat[spidx_A] * 1e3  # *1000 for mol/m3/s rather than kmol

        def fc_B(r: ct.Reactor) -> float:
            return sign * r.phase.net_production_rates.flat[spidx_B] * 1e3  # *1000 for mol/m3/s rather than kmol
    else:
        raise ValueError(f"Variable {VARIABLE} not supported")

    fig, ax = plotting.figax()
    fs = 40
    ax.set_axis_off()
    plotting.plot_crndata_per_poly(
        crn,
        fc_A,
        ax=ax,
        pfr_method="gasmass_avg",  # not showing any PFRs anyways, but correct is this
        vmin=vmin,
        vmax=vmax,
        rotate=True,
        cmap=cmap,
        edgecolor="w",
        norm=norm,
        draw_colorbar=False,
        plot_as_mirror=False,
        plot_burner_symaxis=False,
    )
    plotting.plot_crndata_per_poly(
        crn,
        fc_B,
        ax=ax,
        pfr_method="gasmass_avg",  # not showing any PFRs anyways, but correct is this
        vmin=vmin,
        vmax=vmax,
        rotate=True,
        cmap=cmap,
        edgecolor="w",
        norm=norm,
        draw_colorbar=False,
        plot_as_mirror=True,
        plot_burner_symaxis=False,
    )
    ax.axvline(0.0, color="k", ls="-", lw=3.0)
    plotting.clip_to_burner(ax, include_mixarea=False, rotate=True, both_sides=True, maxax=MAXAX)

    ax_formatter = plotting.AxFormatter(
        grid=False,
        xlim=(-burner_geometry.W_WIDE_ZONE, burner_geometry.W_WIDE_ZONE),
        ylim=(burner_geometry.INLET_AXC_BURNER, MAXAX),
        ax=ax,
    )
    ltx: Callable[[str], str] = plotting.latexify if USE_LATEX else lambda x: x
    ax.text(
        0.2,
        0.05,
        ltx(f"\\ce{{{SPECIES_A}}}" if SPECIES_A not in {"POSF10325", "C11H22"} else "Kerosene"),
        ha="center",
        va="baseline",
        transform=ax.transAxes,
        fontsize=fs,
    )
    ax.text(
        0.8,
        0.05,
        ltx(f"\\ce{{{SPECIES_B}}}" if SPECIES_B not in {"POSF10325", "C11H22"} else "Kerosene"),
        ha="center",
        va="baseline",
        transform=ax.transAxes,
        fontsize=fs,
    )

    ax.set_clip_on(False)

    if USE_LATEX:
        fig.save("crn_compare_species.pdf", dpi=250, layout_pad=0, pad_inches=0, tight_layout=False)
    else:
        plotting.showall(blocking=True, fullscreen=True)
