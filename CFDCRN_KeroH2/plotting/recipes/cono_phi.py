from __future__ import annotations

import matplotlib.ticker as mpl_ticker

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
    from CFDCRN_KeroH2.util import types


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

HYC_CASES = {
    "SBES HPS=0.0": (
        postprocessing.crn_loader(""),  # no phi sweep with spray for HPS=0.0
        postprocessing.crn_loader("""
            CRN_HOPE-20261103-142313-8aa1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.10
            CRN_HOPE-20261103-144522-9100-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.20
            CRN_HOPE-20261103-144649-a01d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.30
            CRN_HOPE-20261103-150550-f4e1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.40
            CRN_HOPE-20261103-141719-5c62-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.50
            CRN_HOPE-20261103-141334-5fa7-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.51
            CRN_HOPE-20261103-143143-8552-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.60
            CRN_HOPE-20261103-150831-1557-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.70
            CRN_HOPE-20261103-153855-91c3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.80
            CRN_HOPE-20261103-154508-edd3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.85
            CRN_HOPE-20261103-155635-79f3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.90
            CRN_HOPE-20261103-163147-b268-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.95
            CRN_HOPE-20261103-165812-8ab5-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.00
            CRN_HOPE-20261103-170504-137d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.05
            CRN_HOPE-20261103-171740-1dd9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.10
            CRN_HOPE-20261103-171452-6e9a-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.15
            CRN_HOPE-20261103-165152-30fb-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.20
            CRN_HOPE-20261103-164232-1819-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.30
            CRN_HOPE-20261103-161231-f5e6-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.40
            CRN_HOPE-20261103-150714-c951-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.50
            CRN_HOPE-20261104-184458-570d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.60
            CRN_HOPE-20261104-183723-2669-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.70
            CRN_HOPE-20261104-183735-89ed-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.80
            CRN_HOPE-20261104-183353-35c1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.90
            CRN_HOPE-20261104-194405-15b3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_2.00
            """),
    ),
    "SBES HPS=0.6": (
        postprocessing.crn_loader("""
            CRN_HOPEv2-20261124-162258-9648-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.40
            CRN_HOPEv2-20261124-162259-0854-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.46
            CRN_HOPEv2-20261124-162307-a08b-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.50
            CRN_HOPEv2-20261124-162412-f581-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.60
            CRN_HOPEv2-20261124-162547-0068-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.70
            CRN_HOPEv2-20261124-162626-4854-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.80
            CRN_HOPEv2-20261126-112043-2223-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.85
            CRN_HOPEv2-20261124-162702-5840-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.90
            CRN_HOPEv2-20261124-162705-34bc-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_0.95
            CRN_HOPEv2-20261126-112044-13bc-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_1.00
            CRN_HOPEv2-20261126-112044-fbb1-SBES_HyChem_A2NOx_skeletal_0.60_spray_solveenergy_1bin_phi_1.05
            """),
        postprocessing.crn_loader("""
            CRN_HOPE-20261104-183455-1c63-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.10
            CRN_HOPE-20261104-214635-e1e9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.20
            CRN_HOPE-20261104-230742-ec6c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.30
            CRN_HOPE-20261104-092541-ff23-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.40
            CRN_HOPE-20261104-094426-803d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.46
            CRN_HOPE-20261104-093929-e8b2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.50
            CRN_HOPE-20261104-094229-59d4-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.60
            CRN_HOPE-20261104-101314-6f44-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.70
            CRN_HOPE-20261104-102936-552a-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.80
            CRN_HOPE-20261104-110110-82cf-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.85
            CRN_HOPE-20261104-135249-455d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.90
            CRN_HOPE-20261104-200304-34e6-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.95
            CRN_HOPE-20261105-013606-0607-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.00
            CRN_HOPE-20261104-204412-29ce-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.05
            CRN_HOPE-20261104-145351-f417-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.10
            CRN_HOPE-20261104-120949-526b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.15
            CRN_HOPE-20261104-124720-57b2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.20
            CRN_HOPE-20261104-115620-1ea2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.30
            CRN_HOPE-20261104-110303-3935-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.40
            CRN_HOPE-20261104-103041-a51b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.50
            CRN_HOPE-20261104-164619-58f2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.60
            CRN_HOPE-20261104-163929-e324-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.70
            CRN_HOPE-20261104-163859-a460-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.80
            CRN_HOPE-20261104-162754-769b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.90
            CRN_HOPE-20261104-164041-a68c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_2.00
            """),
    ),
    "SBES HPS=1.0": (
        postprocessing.crn_loader("""
            CRN_HOPE-20261027-175400-326a-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.3
            CRN_HOPE-20261027-174340-6920-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.4
            CRN_HOPE-20261027-182403-e21b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.4
            CRN_HOPE-20261028-150122-2443-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.50
            CRN_HOPE-20261027-211547-de5f-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.6
            CRN_HOPE-20261027-231747-ea37-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.7
            CRN_HOPE-20261028-010149-9454-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.8
            CRN_HOPE-20261028-021055-9ae9-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.8
            CRN_HOPE-20261028-150122-7987-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.90
            CRN_HOPE-20261028-040428-e0a7-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.9
            CRN_HOPE-20261028-150122-c191-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.00
            CRN_HOPE-20261028-150122-79a9-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.05
            CRN_HOPE-20261028-061426-2912-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.1
            CRN_HOPE-20261028-150122-f9a1-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.15
            CRN_HOPE-20261028-150122-8ee6-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.20
            CRN_HOPE-20261028-063708-9fe8-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.3
            CRN_HOPE-20261028-071140-e344-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.4
            CRN_HOPE-20261028-062923-fc5d-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.5
            CRN_HOPE-20261028-061736-8f72-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.6
            CRN_HOPE-20261028-062910-5f7e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.7
            CRN_HOPE-20261028-150122-c1c8-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.80
            CRN_HOPE-20261028-150122-1936-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.90
            CRN_HOPE-20261028-150122-e8b6-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_2.00
            """),
        postprocessing.crn_loader(""),  # all is prevap at HPS=1.0
    ),
}


if __name__ == "__main__":
    SPECIES = "NO"
    PLOT_PREVAP = True
    USE_LATEX = True
    MECHANISM = "HYC"

    if USE_LATEX:
        toggle_latex("on")

    # NAME: ([spray series...], [prevap series...])
    crn_series = HYC_CASES

    # outlet ax: ~0.5
    AXVAL = 1.5 if SPECIES == "CO" else 0.5  # w.r.t flame length if ABS_AXVAL=False, else absolute value in m
    ABS_AXVAL = SPECIES == "NO"  # abs val for NO => outlet, relative to flame for CO
    FLAMELENGTH_FROM_CFD = True  # if True, use flame lengths from CFD, else calculate from CRN based on HRR
    MINHRR_FOR_FLAME = 1e6  # W/m3

    props_cycler = ColourMarkerCycler(mfc_alpha=0.2, lw=3, ms=20, mew=2.0, ls="-")
    fig, ax = figax()

    next(props_cycler)  # skip first colour, which would usually be for experimental data

    zorders = [10, 9, 8, 7, 6, 5]  # first series should be on top, last series on bottom

    for (series_name, (spray_loader, pv_loader)), zorder in zip(crn_series.items(), zorders, strict=False):
        if "HPS=1.0" in series_name and SPECIES == "CO":
            next(props_cycler)  # move on to next colour to keep things consistent between plots
            logtools.log(f"Skipping {series_name} as no CO for HPS=1.0")
            continue
        logtools.log(f"{series_name} at {AXVAL}")

        emissions_spray = []
        phi_spray = []
        for crn in spray_loader():
            fl = _flamelengths[series_name] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
            act_axval = AXVAL if ABS_AXVAL else AXVAL * fl
            em_func = CRN_emissions_function(act_axval, SPECIES)
            phi_spray.append(crn.inlet_params["phi"])
            emissions_spray.append(em_func(crn))

        curr_properties = props_cycler.next_kwargs()
        plot_compare(
            y_values=emissions_spray,
            x_values=phi_spray,
            ax=ax,
            **(curr_properties | {"label": f"{series_name}, Spray", "zorder": zorder}),
        )

        logtools.log(f"Finished plotting {series_name} spray series. Emissions: {emissions_spray}")

        if PLOT_PREVAP:
            emissions_prevap = []
            phi_prevap = []
            for crn in pv_loader():
                fl = _flamelengths[series_name] if FLAMELENGTH_FROM_CFD else flame_length(crn, MINHRR_FOR_FLAME)
                act_axval = AXVAL if ABS_AXVAL else AXVAL * fl
                em_func = CRN_emissions_function(act_axval, SPECIES)
                phi_prevap.append(crn.inlet_params["phi"])
                emissions_prevap.append(em_func(crn))

            default_properties: types.AxPlotKwargs = {
                "label": f"{series_name}, Prevaporised",
                "ls": ":",
                "lw": 1.5,
                "ms": 12,
                "mew": 1.5,
                "zorder": 1,  # prevap behind spray series
            }
            plot_compare(
                y_values=emissions_prevap,
                x_values=phi_prevap,
                ax=ax,
                **(curr_properties | default_properties),
            )

            logtools.log(f"Finished plotting {series_name} pre-vap series. Emissions: {emissions_prevap}")

    ylim = (0.1, 100000.0) if SPECIES == "CO" else (0.1, 10000.0)  # ok for both CO and NO!
    ax_formatter = AxFormatter(
        ax=ax,
        grid=True,
        minor_grid=True,
        xlabel="$\\phi$ [-]",
        ylabel=f"\\ce{{{SPECIES}}} [ppmvd @ 15% \\ce{{O2}}]",
        legend=False,
        yscale="log",
        ylim=ylim,
        ymajticks=mpl_ticker.LogLocator(numticks=15),
        yminticks=mpl_ticker.LogLocator(numticks=15, subs=(2, 3, 4, 5, 6, 7, 8, 9)),
        xlim=(0.0, 2.0),
        spine={"lw": 1.5},
    )

    if USE_LATEX:
        fig.save("emissions_vs_phi.pdf", dpi=500)
    else:
        showall(blocking=True, fullscreen=True)
