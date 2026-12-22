from __future__ import annotations

import math

from CFDCRN_KeroH2 import postprocessing
from CFDCRN_KeroH2.chem import chemtools
from CFDCRN_KeroH2.plotting.plot_comparison import plot_compare
from CFDCRN_KeroH2.plotting.util import AxFormatter, ColourMarkerCycler, figax, showall, toggle_latex
from CFDCRN_KeroH2.postprocessing import flame_length
from CFDCRN_KeroH2.util import logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable

    import cantera as ct

    from CFDCRN_KeroH2.CRN import CRN_HOPE


def reactor_emissions(reactor: ct.Reactor, species: str) -> float:
    d = chemtools.concentration_units(reactor.phase.mole_fraction_dict(), unit_out="ppm", dry=True, O2_adj=True)
    return d.get(species, 0.0)


def CRN_emissions_function(axval: float, species: str) -> Callable[[CRN_HOPE], float]:
    def _reactor_em_fc(r: ct.Reactor) -> float:
        return reactor_emissions(r, species)

    return lambda crn: postprocessing.data_at_axval(crn, _reactor_em_fc, ax=axval, filter_method="mainpath_only")


_flamelengths = {
    "RANS HPS=0.0": 0.051,
    "SBES HPS=0.0": 0.079,
    "SBES HPS=0.6": 0.066,
    "SBES HPS=1.0": 0.058,
    "RANS HPS=1.0": 0.040,
}


# first spray, then pre-vap

# note: not including HPS=1.0 cases for Z79 as kinda useless => no CO bc 1.0, no NO bc Z79, what to plot?
Z79_CASES = postprocessing.crn_loader("""
            CRN_HOPE-20261019-212635-a017-SBES_Z79_JetA_0.60_nospray_noenergy
            CRN_HOPE-20261019-213804-7ff9-SBES_Z79_JetA_0.60_spray_noenergy
            CRN_HOPE-20261114-155125-08df-SBES_Z79_JetA_0.60_spray_noenergy_2bins

            CRN_HOPE-20261114-174613-bb70-SBES_Z79_JetA_0.60_spray_noenergy_4bins
            CRN_HOPE-20261019-224024-3cd8-SBES_Z79_JetA_0.60_spray_noenergy
            """)

HYC_CASES = postprocessing.crn_loader("""
            CRN_HOPE-20261019-212636-ec1d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_noenergy
            CRN_HOPE-20261020-055722-519a-SBES_HyChem_A2NOx_skeletal_0.60_spray_noenergy
            CRN_HOPE-20261120-140029-8c69-SBES_HyChem_A2NOx_skeletal_0.60_spray_noenergy_2bins
            """)

if __name__ == "__main__":
    SPECIES = "CO"
    USE_LATEX = True

    if USE_LATEX:
        toggle_latex("on")

    # outlet ax: ~0.5
    AXVAL = 1.5 if SPECIES == "CO" else 0.5  # w.r.t flame length if ABS_AXVAL=False, else absolute value in m
    ABS_AXVAL = SPECIES == "NO"  # abs val for NO => outlet, relative to flame for CO
    FLAMELENGTH_FROM_CFD = True  # if True, use flame lengths from CFD, else calculate from CRN based on HRR
    MINHRR_FOR_FLAME = 1e6  # W/m3

    props_cycler = ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-", colours=["r", "b", "g", "y", "c"])

    fig, ax = figax()
    crn_series = {"Z79": Z79_CASES, "HYC": HYC_CASES}

    for (
        series_name,
        crn_loader,
    ) in crn_series.items():
        logtools.log(f"{series_name} at {AXVAL}")

        emissions = []
        N_bins = []
        for crn in crn_loader():
            fl = _flamelengths["SBES HPS=0.6"] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
            act_axval = AXVAL if ABS_AXVAL else AXVAL * fl
            em_func = CRN_emissions_function(act_axval, SPECIES)

            # skip CO cases at HPS=1.0 as they are all 0 and would break log plot
            if SPECIES == "CO" and math.isclose(crn.inlet_params["HPS"], 1.0):
                continue

            N_bins.append(crn.get_N_bins())
            emissions.append(em_func(crn))

        plot_compare(
            y_values=emissions,
            x_values=N_bins,
            ax=ax,
            **props_cycler.next_kwargs(label=series_name),
        )

        logtools.log(f"Finished plotting {series_name} spray series. Emissions: {emissions}")

    ylim = (1.0, 100.0) if SPECIES == "CO" else (0.01, 100.0)
    ax.axhline(35 if SPECIES == "CO" else 1.0, color="k", ls="--", lw=2, label="Experimental")
    ax_formatter = AxFormatter(
        ax=ax,
        grid=True,
        minor_grid=True,
        xlabel="\\# Bins [-]",
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]",
        legend=False,  # or {"loc": "upper left", "framealpha": 1.0},
        yscale="log",
        ylim=(1.0, 100),
        xlim=(-0.05, 5.05),
    )

    if USE_LATEX:
        fig.save("multibin_emissions.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
