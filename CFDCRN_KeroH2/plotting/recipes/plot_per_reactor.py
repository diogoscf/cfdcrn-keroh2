import matplotlib.colors as mpl_colors

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.CRN.spray_reactors import SprayReactorBase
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
    USE_LATEX = True
    MECH = "HYC"  # Z79 or HYC
    SOLVER: Literal["SBES", "RANS"] = "SBES"
    HPS = 0.6
    ENERGY = True
    PREVAP = False
    MAXAX = 0.06
    VARIABLE = "liq_conc"
    SPECIES = "NO"  # only if VARIABLE is "Y" or "creation_rate" or "consumption_rate"
    ONE_SIDED = False  # relevant for consumption_rate / creation_rate => only plot positive
    PLOT_MIRROR = True
    FNAME: str | None = None

    if USE_LATEX:
        plotting.toggle_latex("on")

    if FNAME is None:
        crns = (Z79_CASES if MECH == "Z79" else HYC_CASES)[f"{SOLVER} HPS={HPS:.1f}"]
        key = ("pv" if PREVAP else "sp") + "-" + ("e" if ENERGY else "noe")
        crn = serializing.load_crn(crns[key])
    else:
        crn = serializing.load_crn(FNAME)
    if TYPE_CHECKING:
        assert isinstance(crn, CRN_HOPE)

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
    elif VARIABLE == "phi":
        vmin, vmax = 0.0, 1.5
        cmap = "plasma"
        datakey = "phi"

        def fc(r: ct.Reactor) -> float:
            return r.phase.equivalence_ratio()
    elif VARIABLE == "liq_conc":
        vmin, vmax = 0.0, 0.25
        cmap = "YlGn"
        norm = mpl_colors.LogNorm(vmin=1e-4, vmax=1, clip=True)
        datakey = "liq_conc"

        def fc(r: ct.Reactor) -> float:
            return (r.spray.mliq_tot / r.volume) if isinstance(r, SprayReactorBase) else 0.0
    elif VARIABLE == "Y":
        vmin, vmax = 0.0, 0.5
        cmap = "PuRd"
        datakey = f"{SPECIES}"

        def fc(r: ct.Reactor) -> float:
            return r.phase.mass_fraction_dict().get(SPECIES, 0.0)
    elif VARIABLE in {"creation_rate", "consumption_rate"}:
        vmin = 1e-3  # only relevant if one sided
        vmax = 1e2 if SPECIES == "CO" else 1e0
        cmap = "coolwarm" if not ONE_SIDED else "PuRd"
        norm = (
            mpl_colors.SymLogNorm(linthresh=vmax * 1e-4, vmin=-vmax, vmax=vmax, clip=True)
            if not ONE_SIDED
            else mpl_colors.LogNorm(vmin=vmin, vmax=vmax, clip=True)
        )

        sign = 1.0 if VARIABLE == "creation_rate" else -1.0
        spidx = crn.gas.species_index(SPECIES)

        def fc(r: ct.Reactor) -> float:
            return sign * r.phase.net_production_rates.flat[spidx] * 1e3  # *1000 for mol/m3/s rather than kmol
    else:
        raise ValueError(f"Variable {VARIABLE} not supported")

    fig, ax = plotting.figax()
    fs = 40
    ax.set_axis_off()
    plotting.plot_crndata_per_poly(
        crn,
        fc,
        ax=ax,
        pfr_method="gasmass_avg",  # not showing any PFRs anyways, but correct is this
        vmin=vmin,
        vmax=vmax,
        rotate=True,
        cmap=cmap,
        edgecolor="w",
        norm=norm,
        draw_colorbar=False,
        plot_as_mirror=PLOT_MIRROR,
        plot_burner_symaxis=False,
    )
    plotting.clip_to_burner(ax, include_mixarea=False, rotate=True, both_sides=True, maxax=MAXAX)

    xlim = (-burner_geometry.W_WIDE_ZONE, 0.0) if not PLOT_MIRROR else (0.0, burner_geometry.W_WIDE_ZONE)
    ax_formatter = plotting.AxFormatter(
        grid=False,
        xlim=xlim,
        ylim=(burner_geometry.INLET_AXC_BURNER, MAXAX),
        ax=ax,
    )
    ax.set_clip_on(False)

    if USE_LATEX:
        fig.save("crn_reactor_plot.pdf", dpi=250, layout_pad=0, pad_inches=0, tight_layout=False)
    else:
        plotting.showall(blocking=True, fullscreen=True)
