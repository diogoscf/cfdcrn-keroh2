from enum import StrEnum

from CFDCRN_KeroH2.chem import mechanisms


class NOxPath(StrEnum):
    THERMAL = "Thermal"
    PROMPT = "Prompt"
    N2O = "N2O"
    NNH = "NNH"
    NH3 = "NH3"


MECH_TO_NOPATHS = {
    # source: 10.1016/j.pecs.2018.01.002
    mechanisms.hychem_nox_skeletal: {
        NOxPath.THERMAL: (
            358,  # N + NO <=> N2 + O
        ),
        NOxPath.PROMPT: (
            434,  # N + NCO <=> CO + N2
            435,  # 2 NCO <=> 2 CO + N2
            467,  # CH + N2 <=> H + NCN
            468,  # CH + N2 <=> HNCN
            477,  # CN + N <=> C + N2
            506,  # NCN + M <=> C + N2 + M
            515,  # 2 NCN <=> 2 CN + N2
            # HCN reactions
            399,  # CN + NO2 <=> CO2 + N2
            429,  # NCO + NO <=> CO2 + N2
            459,  # CH2 + N2 <=> HCN + NH
            537,  # H2CN + N <=> CH2 + N2
        ),
        NOxPath.N2O: (
            370,  # N2O (+M) <=> N2 + O (+M)
            371,  # H + N2O <=> N2 + OH
            373,  # N2O + O <=> N2 + O2
            374,  # N2O + OH <=> HO2 + N2
            376,  # N2O + NO <=> N2 + NO2
            437,  # CO + N2O <=> CO2 + N2
            466,  # CH2* + N2O <=> CH2O + N2
        ),
        NOxPath.NNH: (),  # no NNH reactions for HyChem A2NOx skeletal
        NOxPath.NH3: (
            340,  # N + NH2 <=> 2 H + N2
            342,  # NH2 + NO <=> H2O + N2
            351,  # N + NH <=> H + N2
            353,  # NH + NO <=> N2 + OH
        ),
    },
    mechanisms.wen: {
        NOxPath.THERMAL: (
            67,  # N + NO <=> N2 + O
        ),
        NOxPath.PROMPT: (),  # not a thing without carbon!
        NOxPath.N2O: (
            153,  # N2O (+M) <=> N2 + O (+M)
            154,  # H + N2O <=> N2 + OH
            156,  # N2O + O <=> N2 + O2
            157,  # N2O + OH <=> HO2 + N2
            159,  # N2O + NO <=> N2 + NO2
        ),
        NOxPath.NNH: (
            68,  # NNH <=> H + N2
            69,  # H + NNH <=> H2 + N2
            71,  # NNH + O <=> N2 + OH
            73,  # NNH + OH <=> H2O + N2
            74,  # NNH + O2 <=> HO2 + N2
            75,  # NH + NNH <=> N2 + NH2
            76,  # NH2 + NNH <=> N2 + NH3
            77,  # NNH + NO <=> HNO + N2
            198,  # H2NN <=> H2 + N2
        ),
        NOxPath.NH3: (
            45,  # N + NH2 <=> 2 H + N2
            47,  # NH2 + NO <=> H2O + N2
            59,  # N + NH <=> H + N2
            61,  # NH + NO <=> N2 + OH
        ),
    },
}
