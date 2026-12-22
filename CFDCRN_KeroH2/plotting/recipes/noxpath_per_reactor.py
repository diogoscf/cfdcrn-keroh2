import matplotlib.colors as mpl_colors

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.chem import mechanisms
from CFDCRN_KeroH2.chem.nox_reactions import NOxPath
from CFDCRN_KeroH2.postprocessing.nox_pathways import get_noxpaths_rates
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
    HPS = 1.0
    ENERGY = True
    MAXAX = 0.1  # standard is 0.06, 0.1 for creation rates
    PV_PATH: str | None = None
    SP_PATH: str | None = None
    SHOW_PREVAP = False
    PLOT_MIRROR = True  # only relevant if SHOW_PREVAP is False
    NOX_PATH = NOxPath.N2O  # NOxPath.THERMAL, NOxPath.PROMPT, NOxPath.N2O

    # 28 good if SHOW_CFD is on or if maxax is 0.1, otherwise 40
    fs = 28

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

    def fc(r: ct.Reactor) -> float:
        rates = get_noxpaths_rates(r, mechanisms.hychem_nox_skeletal, bulk=False, minval=0.0)
        return rates[NOX_PATH] * 1e3  # convert to mol/m3/s

    fig, ax = plotting.figax()

    ax.set_axis_off()

    vmax = 1e-2
    if SHOW_PREVAP:
        plotting.compare_crns_mirror(
            crn_pv,
            crn_sp,
            fc,
            ax=ax,
            pfr_method="gasmass_avg",  # not showing any PFRs anyways, but correct is usually this
            vmin=-vmax,
            vmax=vmax,
            rotate=True,
            cmap="coolwarm",
            edgecolor="w",
            draw_divline=True,
            divline_kwargs={"ls": "-", "lw": 3.0},
            norm=mpl_colors.SymLogNorm(linthresh=vmax * 1e-2, vmin=-vmax, vmax=vmax, clip=True),
            draw_colorbar=False,
        )
    else:
        plotting.plot_crndata_per_poly(
            crn_sp,
            fc,
            ax=ax,
            pfr_method="gasmass_avg",  # not showing any PFRs anyways, but correct is this
            vmin=-vmax,
            vmax=vmax,
            rotate=True,
            cmap="coolwarm",
            edgecolor="w",
            norm=mpl_colors.SymLogNorm(linthresh=vmax * 1e-2, vmin=-vmax, vmax=vmax, clip=True),
            draw_colorbar=False,
            plot_as_mirror=PLOT_MIRROR,
            plot_burner_symaxis=False,
        )
    plotting.clip_to_burner(ax, include_mixarea=False, rotate=True, both_sides=True, maxax=MAXAX)

    xlim = (
        (-burner_geometry.W_WIDE_ZONE, burner_geometry.W_WIDE_ZONE)
        if SHOW_PREVAP
        else ((-burner_geometry.W_WIDE_ZONE, 0.0) if not PLOT_MIRROR else (0.0, burner_geometry.W_WIDE_ZONE))
    )

    ax_formatter = plotting.AxFormatter(
        grid=False,
        xlim=xlim,
        ylim=(burner_geometry.INLET_AXC_BURNER, MAXAX),
        ax=ax,
    )
    if SHOW_PREVAP:
        y_txt = 0.05 * (0.06 / MAXAX)
        ltx: Callable[[str], str] = plotting.latexify if USE_LATEX else lambda x: x
        ax.text(0.2, y_txt, ltx("Pre%%-%%Vaporised"), ha="center", va="baseline", transform=ax.transAxes, fontsize=fs)
        ax.text(0.8, y_txt, ltx("With Spray"), ha="center", va="baseline", transform=ax.transAxes, fontsize=fs)

    ax.set_clip_on(False)

    fig.subplots_adjust(wspace=0.05)

    if USE_LATEX:
        fig.save("noxpath_per_reactor.pdf", dpi=250, layout_pad=0, pad_inches=0, tight_layout=False)
    else:
        plotting.showall(blocking=True, fullscreen=True)
