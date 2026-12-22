from __future__ import annotations

from CFDCRN_KeroH2.chem import composition

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final

# KERO MECHANISMS

# Creck mechanisms (from PoliMi)
c1c16: Final = "CreckC1-C16_HT_LT_NOX.yaml"  # .            537 species, 18250 reactions, includes NOx
c1c16_soot: Final = "CreckC1-C16_HT_LT_SOOT_NOX.yaml"  # .  621 species, 27829 reactions, includes NOx

# Dagaut-like mechanisms (Luche is reduced Dagaut)
dagaut: Final = "Dagaut.yaml"  # .                          225 species,  1800 reactions, includes NOx
dagaut_hp: Final = "Dagaut_HP.yaml"  # .                    209 species,  1673 reactions, no NOx
luche1: Final = "Luche1.yaml"  # .                          89 species,   680 reactions, includes NOx
luche2: Final = "Luche2.yaml"  # .                          91 species,   694 reactions, includes NOx
luche3: Final = "Luche3.yaml"  # .                          91 species,   991 reactions, includes NOx

# Z79
z79: Final = "Z79_JetA.yaml"  # .                           31 species,    79 reactions, no NOx

# HyChem mechanisms.
# Note that the non-skeletal versions have some inconsistencies in the thermo phase that cause annoying warnings
hychem: Final = "HyChem_A2highT.yaml"  # .                  119 species,   841 reactions, no NOx
hychem_skeletal: Final = "HyChem_A2skeletal.yaml"  # .       41 species,   202 reactions, no NOx
hychem_nox: Final = "HyChem_A2NOx.yaml"  # .                201 species,   682 reactions, includes NOx
hychem_nox_skeletal: Final = "HyChem_A2NOx_skeletal.yaml"  # 71 species,   538 reactions, includes NOx


# NON-KERO MECHANISMS (all H2 focused except gri30, which is CH4 focused)
gri30: Final = "gri30.yaml"  # .                             53 species,   325 reactions, includes NOx
wen: Final = "wen.yaml"  # .                                 30 species,   210 reactions, includes NOx
capurso: Final = "Capurso.yaml"  # .                         15 species,    94 reactions, includes NOx

# Dagaut HP likely not needed, it is for pressure in the 10-40 atm range


# Only kero mechanisms
MECH_KERO_MAP: Final = {
    c1c16: composition.aachen,
    c1c16_soot: composition.aachen,
    dagaut: composition.dagaut,
    dagaut_hp: composition.dagaut,
    luche1: composition.dagaut,
    luche2: composition.dagaut,
    luche3: composition.dagaut,
    z79: composition.z79,
    hychem: composition.hychem,
    hychem_skeletal: composition.hychem,
    hychem_nox: composition.hychem,
    hychem_nox_skeletal: composition.hychem,
}
