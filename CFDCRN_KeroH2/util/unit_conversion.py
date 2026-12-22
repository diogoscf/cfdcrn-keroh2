from CFDCRN_KeroH2.util.constants import G_0


def kg_to_N(kg: float) -> float:
    return G_0 * kg


def c_to_k(c: float) -> float:
    return c + 273.15


def k_to_c(k: float) -> float:
    return k - 273.15
