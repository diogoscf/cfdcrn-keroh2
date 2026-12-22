import matplotlib.ticker as mpl_ticker

from CFDCRN_KeroH2 import plotting, postprocessing
from CFDCRN_KeroH2.chem.nox_reactions import NOxPath

if __name__ == "__main__":
    USE_LATEX = True

    if USE_LATEX:
        plotting.toggle_latex("on")

    # following: SBES HPS = 0.0
    # crns = postprocessing.crn_loader("""
    #     CRN_HOPE-20261103-142313-8aa1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.10
    #     CRN_HOPE-20261103-144522-9100-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.20
    #     CRN_HOPE-20261103-144649-a01d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.30
    #     CRN_HOPE-20261103-150550-f4e1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.40
    #     CRN_HOPE-20261103-141719-5c62-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.50
    #     CRN_HOPE-20261103-141334-5fa7-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.51
    #     CRN_HOPE-20261103-143143-8552-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.60
    #     CRN_HOPE-20261103-150831-1557-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.70
    #     CRN_HOPE-20261103-153855-91c3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.80
    #     CRN_HOPE-20261103-154508-edd3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.85
    #     CRN_HOPE-20261103-155635-79f3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.90
    #     CRN_HOPE-20261103-163147-b268-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_0.95
    #     CRN_HOPE-20261103-165812-8ab5-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.00
    #     CRN_HOPE-20261103-170504-137d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.05
    #     CRN_HOPE-20261103-171740-1dd9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.10
    #     CRN_HOPE-20261103-171452-6e9a-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.15
    #     CRN_HOPE-20261103-165152-30fb-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.20
    #     CRN_HOPE-20261103-164232-1819-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.30
    #     CRN_HOPE-20261103-161231-f5e6-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.40
    #     CRN_HOPE-20261103-150714-c951-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.50
    #     CRN_HOPE-20261104-184458-570d-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.60
    #     CRN_HOPE-20261104-183723-2669-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.70
    #     CRN_HOPE-20261104-183735-89ed-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.80
    #     CRN_HOPE-20261104-183353-35c1-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_1.90
    #     CRN_HOPE-20261104-194405-15b3-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_phi_2.00
    #     """)

    # following: SBES HPS = 0.6
    # crns = postprocessing.crn_loader("""
    #     CRN_HOPE-20261104-183455-1c63-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.10
    #     CRN_HOPE-20261104-214635-e1e9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.20
    #     CRN_HOPE-20261104-230742-ec6c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.30
    #     CRN_HOPE-20261104-092541-ff23-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.40
    #     CRN_HOPE-20261104-094426-803d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.46
    #     CRN_HOPE-20261104-093929-e8b2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.50
    #     CRN_HOPE-20261104-094229-59d4-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.60
    #     CRN_HOPE-20261104-101314-6f44-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.70
    #     CRN_HOPE-20261104-102936-552a-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.80
    #     CRN_HOPE-20261104-110110-82cf-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.85
    #     CRN_HOPE-20261104-135249-455d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.90
    #     CRN_HOPE-20261104-200304-34e6-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.95
    #     CRN_HOPE-20261105-013606-0607-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.00
    #     CRN_HOPE-20261104-204412-29ce-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.05
    #     CRN_HOPE-20261104-145351-f417-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.10
    #     CRN_HOPE-20261104-120949-526b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.15
    #     CRN_HOPE-20261104-124720-57b2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.20
    #     CRN_HOPE-20261104-115620-1ea2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.30
    #     CRN_HOPE-20261104-110303-3935-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.40
    #     CRN_HOPE-20261104-103041-a51b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.50
    #     CRN_HOPE-20261104-164619-58f2-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.60
    #     CRN_HOPE-20261104-163929-e324-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.70
    #     CRN_HOPE-20261104-163859-a460-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.80
    #     CRN_HOPE-20261104-162754-769b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_1.90
    #     """)
    # crns = postprocessing.crn_loader("""
    #     CRN_HOPE-20261104-183455-1c63-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.10
    #     CRN_HOPE-20261104-200304-34e6-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_phi_0.95
    #     """)

    # following: SBES HPS = 1.0, HYC
    # crns = postprocessing.crn_loader("""
    #     CRN_HOPE-20261027-175400-326a-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.3
    #     CRN_HOPE-20261027-174340-6920-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.4
    #     CRN_HOPE-20261027-182403-e21b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.4
    #     CRN_HOPE-20261028-150122-2443-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.50
    #     CRN_HOPE-20261027-211547-de5f-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.6
    #     CRN_HOPE-20261027-231747-ea37-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.7
    #     CRN_HOPE-20261028-010149-9454-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.8
    #     CRN_HOPE-20261028-021055-9ae9-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.8
    #     CRN_HOPE-20261028-150122-7987-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.90
    #     CRN_HOPE-20261028-040428-e0a7-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_0.9
    #     CRN_HOPE-20261028-150122-c191-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.00
    #     CRN_HOPE-20261028-150122-79a9-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.05
    #     CRN_HOPE-20261028-061426-2912-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.1
    #     CRN_HOPE-20261028-150122-f9a1-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.15
    #     CRN_HOPE-20261028-150122-8ee6-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.20
    #     CRN_HOPE-20261028-063708-9fe8-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.3
    #     CRN_HOPE-20261028-071140-e344-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.4
    #     CRN_HOPE-20261028-062923-fc5d-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.5
    #     CRN_HOPE-20261028-061736-8f72-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.6
    #     CRN_HOPE-20261028-062910-5f7e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.7
    #     CRN_HOPE-20261028-150122-c1c8-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.80
    #     CRN_HOPE-20261028-150122-1936-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_1.90
    #     CRN_HOPE-20261028-150122-e8b6-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_phi_2.00
    #     """)

    # following: SBES HPS = 1.0, WEN
    crns = postprocessing.crn_loader("""
        CRN_HOPE-20261027-164646-6c2e-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.1
        CRN_HOPE-20261027-164655-eb08-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.2
        CRN_HOPE-20261027-164719-d3a8-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.3
        CRN_HOPE-20261027-164736-8279-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.4
        CRN_HOPE-20261027-164750-74c0-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.4
        CRN_HOPE-20261028-114956-f7c6-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.50
        CRN_HOPE-20261027-164824-c331-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.6
        CRN_HOPE-20261027-165008-29cd-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.7
        CRN_HOPE-20261027-165015-a198-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.8
        CRN_HOPE-20261027-165015-5489-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.8
        CRN_HOPE-20261027-165009-e645-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.9
        CRN_HOPE-20261027-165017-d09f-SBES_wen_1.00_nospray_solveenergy_1bin_phi_0.9
        CRN_HOPE-20261027-165017-7f23-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.0
        CRN_HOPE-20261027-165015-9142-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.1
        CRN_HOPE-20261027-165016-12bc-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.1
        CRN_HOPE-20261027-165015-68dd-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.1
        CRN_HOPE-20261027-165017-5b8c-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.2
        CRN_HOPE-20261027-165008-5538-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.3
        CRN_HOPE-20261027-165010-95cc-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.4
        CRN_HOPE-20261027-165014-6d22-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.5
        CRN_HOPE-20261027-165013-b428-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.6
        CRN_HOPE-20261027-164841-90a7-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.7
        CRN_HOPE-20261027-165012-81e4-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.8
        CRN_HOPE-20261027-165010-88ae-SBES_wen_1.00_nospray_solveenergy_1bin_phi_1.9
        CRN_HOPE-20261028-115021-c0d4-SBES_wen_1.00_nospray_solveenergy_1bin_phi_2.00
        """)

    fig, ax = plotting.figax()

    props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=2, ms=12, mew=2.0, ls="-")
    next(props_cycler)  # skip first colour as that is black and will be used for total

    # done separately so user can run in -i mode and have the data without needing to re-load all CRNs
    pathways = [NOxPath.THERMAL, NOxPath.PROMPT, NOxPath.N2O, NOxPath.NNH]  # last one: NH3 or NNH
    path_to_lines, x_range, noxpath_order, residence_times = plotting.plot_nox.get_noxpaths_lines(
        crns, x_values="phi", minval=-1.0, noxpath_order=pathways
    )
    plotting.plot_nox_compare(
        ax=ax,
        path_to_lines=path_to_lines,
        x_values=x_range,
        noxpath_order=noxpath_order,
        residence_times=residence_times,
        plot_kwargs=props_cycler,
        minval=-1.0,
    )

    ymajformatter = mpl_ticker.ScalarFormatter(useOffset=False)
    ymajformatter.set_scientific(True)
    ymajformatter.set_powerlimits((-1, 1))
    ax_formatter = plotting.AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="$\\phi$ [-]",
        ylabel="\\ce{N2} consumption [mol/s]",
        ax=ax,
        xlim=(0.0, 2.0),
        ylim=(-2e-5, 2e-4),  # (-2e-5, 2e-4) for full extent, (-8e-6, 3e-5) or (-1.5e-5, 2.5e-5) for zoomed in
        ymajformatter=ymajformatter,
    )

    if USE_LATEX:
        fig.save("nox_with_phi.pdf", dpi=300)
    else:
        plotting.showall(blocking=True, fullscreen=True)
