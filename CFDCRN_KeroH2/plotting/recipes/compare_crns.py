import matplotlib.colors as mpl_colors

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.CRN.spray_reactors import SprayReactorBase
from CFDCRN_KeroH2.util import burner_geometry, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable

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
    MAXAX = 0.1
    VARIABLE = "creation_rate"
    SPECIES = "CO"  # only if VARIABLE is "Y" or "creation_rate"

    PATH_A: str | None = "CRN_HOPE-20261019-213804-7ff9-SBES_Z79_JetA_0.60_spray_noenergy"
    PATH_B: str | None = "CRN_HOPE-20261019-224024-3cd8-SBES_Z79_JetA_0.60_spray_noenergy"
    NAME_A = "1 bin"
    NAME_B = "5 bins"

    if USE_LATEX:
        plotting.toggle_latex("on")

    crnA = serializing.load_crn(PATH_A or HYC_CASES["SBES HPS=0.0"]["sp-e"])
    crnB = serializing.load_crn(PATH_B or HYC_CASES["SBES HPS=0.6"]["sp-e"])

    if TYPE_CHECKING:
        assert isinstance(crnA, CRN_HOPE)
        assert isinstance(crnB, CRN_HOPE)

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
        vmin, vmax = 0, 2e7
        cmap = "coolwarm"
        norm = mpl_colors.SymLogNorm(linthresh=1e-3, vmin=-1e3, vmax=1e3, clip=True)
        datakey = ""  # CFD not available

        sign = 1.0 if VARIABLE == "creation_rate" else -1.0
        spidx = crnA.gas.species_index(SPECIES)

        def fc(r: ct.Reactor) -> float:
            return sign * r.phase.net_production_rates.flat[spidx] * 1e3  # *1000 for mol/m3/s rather than kmol
    elif VARIABLE == "Y":
        vmin, vmax = 0.0, 0.5
        cmap = "PuRd"
        datakey = f"{SPECIES}"

        def fc(r: ct.Reactor) -> float:
            return r.phase.mass_fraction_dict().get(SPECIES, 0.0)
    elif VARIABLE == "smd":
        # r.reactor.spray.r_droplet_smd
        vmin, vmax = 0, 15
        cmap = "PuRd"
        datakey = "smd"

        def fc(r: ct.Reactor) -> float:
            if not isinstance(r, SprayReactorBase):
                return 0.0
            return r.spray.r_droplet_smd * 1e6  # convert to microns
    else:
        raise ValueError(f"Variable {VARIABLE} not supported")

    fig, crn_ax = plotting.figax()

    crn_ax.set_axis_off()

    plotting.compare_crns_mirror(
        crnA,
        crnB,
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

    ax_formatter = plotting.AxFormatter(
        grid=False,
        xlim=(-burner_geometry.W_WIDE_ZONE, burner_geometry.W_WIDE_ZONE),
        ylim=(burner_geometry.INLET_AXC_BURNER, MAXAX),
        ax=crn_ax,
    )
    ltx: Callable[[str], str] = plotting.latexify if USE_LATEX else lambda x: x
    crn_ax.text(
        0.2, 0.05 * (0.06 / MAXAX), ltx(NAME_A), ha="center", va="baseline", transform=crn_ax.transAxes, fontsize=40
    )
    crn_ax.text(
        0.8, 0.05 * (0.06 / MAXAX), ltx(NAME_B), ha="center", va="baseline", transform=crn_ax.transAxes, fontsize=40
    )

    crn_ax.set_clip_on(False)

    fig.subplots_adjust(wspace=0.05)

    if USE_LATEX:
        fig.save("compare_crns.pdf", dpi=250, layout_pad=0, pad_inches=0, tight_layout=False)
    else:
        plotting.showall(blocking=True, fullscreen=True)
