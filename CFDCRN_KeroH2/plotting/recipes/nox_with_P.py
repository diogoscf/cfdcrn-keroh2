from CFDCRN_KeroH2 import plotting, postprocessing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable

    from CFDCRN_KeroH2.CRN.layout import CRN_PSR


# PREVAP ONLY = due to issues with spray at higher pressure

# note: not including HPS=1.0 cases for Z79 as kinda useless => no CO bc 1.0, no NO bc Z79, what to plot?

CONST_MDOT_CASES = {
    "SBES HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220307-bbe9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-221144-7936-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-220956-fe45-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-221747-06ae-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-221537-4621-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-221225-015a-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-223840-9b2b-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-230118-a2bd-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261107-225457-06f4-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261107-225959-b7b8-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261107-231113-89bf-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261107-230715-f9b7-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261107-233609-0e9f-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220406-b473-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-221336-02bd-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-214753-7ff0-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-215102-667d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-215233-4460-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-215612-4fdd-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-221957-7e5b-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-222025-6b96-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261107-225648-9fb7-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261107-225502-ddd9-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261107-230442-810e-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261107-230206-8926-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261107-232945-831f-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "SBES HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-215201-0898-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-214932-fd7e-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-214744-6c4b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-215041-c767-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-215851-9e6c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-220118-a8d8-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-220237-0b4c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-220156-0a6f-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261107-221123-e016-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261107-221209-0001-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261107-221230-839f-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261107-221426-2b16-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261107-222245-048c-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-222627-4d3c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261107-221543-d8a8-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261107-223037-1f40-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261107-222828-4073-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261107-231154-faea-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261107-234238-351c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261107-232649-ca22-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261107-233055-8693-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261108-000045-be95-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261108-000842-2ebb-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261108-001003-e9bc-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261108-004530-5cc5-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261108-010341-3205-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
    "RANS HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261106-164852-7f4b-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPE-20261106-164840-31a0-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.52bar_T293.1K
        CRN_HOPE-20261106-165004-df09-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.03bar_T293.1K
        CRN_HOPE-20261106-164939-3377-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p2.53bar_T293.1K
        CRN_HOPE-20261106-165245-3bbc-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p3.04bar_T293.1K
        CRN_HOPE-20261106-165418-c9c2-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p4.05bar_T293.1K
        CRN_HOPE-20261106-165448-1930-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p5.07bar_T293.1K
        CRN_HOPE-20261106-165552-dbc3-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p6.08bar_T293.1K
        CRN_HOPE-20261106-165933-306f-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.09bar_T293.1K
        CRN_HOPE-20261106-170139-caba-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p7.60bar_T293.1K
        CRN_HOPE-20261106-170119-973a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p8.11bar_T293.1K
        CRN_HOPE-20261106-170053-c240-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p9.12bar_T293.1K
        CRN_HOPE-20261106-170553-563c-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p10.13bar_T293.1K
        """),
}


ADJ_MDOT_CASES = {
    "SBES HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220307-bbe9-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-191812-469e-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-191813-6e91-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-191813-f660-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-234217-eea6-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261202-083720-9c6b-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261202-163740-5767-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261202-221512-1dbc-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261203-005015-820f-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261203-031905-fc2c-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261203-041019-7644-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261203-051419-7f47-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261203-071133-b135-SBES_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "SBES HPS=0.6": postprocessing.crn_loader("""
        CRN_HOPE-20261107-220406-b473-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-191812-e24c-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-204338-0b9e-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261202-024309-76fa-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-191813-c2d4-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261202-153638-c3bd-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261203-034852-2ed8-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261203-091522-a7b0-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261203-130923-0e28-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261204-084753-44ae-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261203-013433-7f81-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261203-175152-c353-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261203-191414-a63d-SBES_HyChem_A2NOx_skeletal_0.60_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "SBES HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-215201-0898-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-192502-fa42-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-192502-bf51-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-192503-7484-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-192502-85e5-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-192502-3ba3-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-192502-ce41-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-192502-ae2b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-192503-11c5-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-192502-91c6-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-192502-9d7b-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-192502-37e7-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-192502-f34d-SBES_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "RANS HPS=0.0": postprocessing.crn_loader("""
        CRN_HOPE-20261107-222627-4d3c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-204333-e974-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-204333-ec4f-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-204333-f860-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-204333-4082-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-204333-b95c-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-204333-ba61-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-204334-65a4-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-204334-d878-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-204334-c89f-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-212239-bf57-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-214912-c3c8-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-224331-923f-RANS_HyChem_A2NOx_skeletal_0.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
    "RANS HPS=1.0": postprocessing.crn_loader("""
        CRN_HOPE-20261106-164852-7f4b-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_p1.01bar_T293.1K
        CRN_HOPEv2-20261201-193548-d630-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p1.52bar_T293.1K
        CRN_HOPEv2-20261201-193701-18fe-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.03bar_T293.1K
        CRN_HOPEv2-20261201-193548-f634-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p2.53bar_T293.1K
        CRN_HOPEv2-20261201-193904-b80d-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p3.04bar_T293.1K
        CRN_HOPEv2-20261201-193548-455a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p4.05bar_T293.1K
        CRN_HOPEv2-20261201-193548-f708-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p5.07bar_T293.1K
        CRN_HOPEv2-20261201-201957-99a4-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p6.08bar_T293.1K
        CRN_HOPEv2-20261201-193548-9d76-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.09bar_T293.1K
        CRN_HOPEv2-20261201-193548-8b16-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p7.60bar_T293.1K
        CRN_HOPEv2-20261201-193549-f10a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p8.11bar_T293.1K
        CRN_HOPEv2-20261201-193549-584b-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p9.12bar_T293.1K
        CRN_HOPEv2-20261201-204333-4d3a-RANS_HyChem_A2NOx_skeletal_1.00_nospray_solveenergy_1bin_adjmdot_p10.13bar_T293.1K
        """),
}


def _filter_reactor_below_phi(phi: float | None) -> Callable[[CRN_PSR], bool] | None:
    """
    Returns a filter function that checks if the reactor's equivalence ratio is below the specified value.

    Parameters
    ----------
    phi : float
        The equivalence ratio threshold.

    Returns
    -------
    (CRN_PSR) -> bool
        A function that takes a CRN_PSR object and returns True if its equivalence ratio is below the specified value.
    """
    if phi is None:
        return None  # phi None => no filter, take all reactors
    return lambda psr: psr.reactor.phase.equivalence_ratio() <= phi


if __name__ == "__main__":
    SOLVER = "SBES"
    HPS = 0.6
    ADJMDOT = True
    USE_LATEX = True
    LEGEND = False
    FILTER_PHI_ABOVE: float | None = None

    if USE_LATEX:
        plotting.toggle_latex("on")

    fig, ax = plotting.figax()

    props_cycler = plotting.ColourMarkerCycler(mfc_alpha=0.2, lw=2, ms=16, mew=2.0, ls="-", zorder=3)
    total_kw = props_cycler.next_kwargs(ms=16)  # first colour is black and will be used for total

    crns = (ADJ_MDOT_CASES if ADJMDOT else CONST_MDOT_CASES)[f"{SOLVER} HPS={HPS:.1f}"]

    # done separately so user can run in -i mode and have the data without needing to re-load all CRNs
    path_to_lines, x_range, noxpath_order, residence_times = plotting.plot_nox.get_noxpaths_lines(
        crns,
        x_values=lambda crn: crn.inlet_params["P"] / 1e5,  # convert Pa to bar
        filter_method=_filter_reactor_below_phi(FILTER_PHI_ABOVE),
    )
    plotting.plot_nox_compare(
        ax=ax,
        path_to_lines=path_to_lines,
        x_values=x_range,
        noxpath_order=noxpath_order,
        residence_times=residence_times,
        plot_kwargs=props_cycler,
        plot_total=total_kw,
    )

    ax_formatter = plotting.AxFormatter(
        grid=True,
        minor_grid=True,
        xlabel="Pressure [bar]",
        ylabel="\\ce{N2} consumption [mol/s]",
        legend={"framealpha": 1.0, "loc": "best"} if LEGEND else False,
        ax=ax,
        xlim=(0.0, 10.5),
        ylim=(-1.5e-7, 10e-7) if FILTER_PHI_ABOVE is None else (-2e-8, 2.5e-7),
    )

    if USE_LATEX:
        fig.save("nox_with_P.pdf", dpi=300, width_inches=16, height_inches=12)
    else:
        plotting.showall(blocking=True, fullscreen=True)
