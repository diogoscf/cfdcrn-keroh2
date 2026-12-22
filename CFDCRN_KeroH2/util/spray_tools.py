import math
from dataclasses import dataclass

import scipy.special as sc
from CoolProp import CoolProp as CP

from CFDCRN_KeroH2.util import config, constants

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self


# also possible: [T: (float, FloatNDArr)] (and then D and return are type T) => need to change to numpy functions
def Q_RR(D: float, X: float, q: float = config.DEFAULT_RR_Q, *, modified: bool = False) -> float:
    """
    Rosin-Rammler model for spray diameter spread.

    Parameters
    ----------
    D : float or array-like
        The diameter of the spray droplet.
    X : float
        The characteristic diameter (same units as D)
    q : float, default 3.0
        The Rosin-Rammler exponent (measure of spread of drop sizes).
    modified : bool, default False
        Whether to use the modified Rosin-Rammler model.
        This model has lnD/lnX in the exponent instead of D/X.
        Note that for modified, the units are not arbitrary (as ln(D*k)/ln(X*k) = (lnD + lnk)/(lnX + lnk)).
        Generally, the units used are μm, but one must be careful, as D < 1 returns 0, while X < 1 is nonsensical.


    Returns
    -------
    float or array of float
        The Q-value at each D. That is, the fraction of total volume in drops with diameter at most D.
    """

    if modified:
        exponent: float = (math.log(D) / math.log(X)) ** q
    else:
        exponent = (D / X) ** q

    Q = 1 - math.exp(-exponent)
    return max(Q, 0.0)  # ensure Q is non-negative, as it is a fraction of volume


def SMD_RR(X: float, q: float = config.DEFAULT_RR_Q, *, modified: bool = False) -> float:
    """
    Sauter mean diameter of a Rosin-Rammler distribution.

    Parameters
    ----------
    X : float
        The characteristic diameter (same units as SMD)
    q : float, default 3.0
        The Rosin-Rammler exponent (measure of spread of drop sizes).

    modified : bool, default False
        Whether to use the modified Rosin-Rammler model.
        This model has lnD/lnX in the exponent instead of D/X.
        Modified case not implemented for SMD-X conversion

    Returns
    -------
    float
        The Sauter mean diameter (same units as X).
    """

    if modified:
        raise NotImplementedError

    # NOTE: if I ever need to pass arrays, numpy does NOT have an equivalent
    # but scipy thankfully does: https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.gamma.html
    return X / math.gamma(1 - 1 / q)


def X_from_SMD(SMD: float, q: float = config.DEFAULT_RR_Q, *, modified: bool = False) -> float:
    """
    Representative diameter X of a Rosin-Rammler distribution, from the SMD.

    Parameters
    ----------
    SMD : float
        The Sauter mean diameter (same units as X).
    q : float, default 3.0
        The Rosin-Rammler exponent (measure of spread of drop sizes).

    modified : bool, default False
        Whether to use the modified Rosin-Rammler model.
        This model has lnD/lnX in the exponent instead of D/X.
        Modified case not implemented for SMD-X conversion

    Returns
    -------
    float
        The characteristic diameter (same units as SMD)
    """
    if modified:
        raise NotImplementedError
    return SMD * math.gamma(1 - 1 / q)


def D_from_Q(Q: float, X: float, q: float = config.DEFAULT_RR_Q) -> float:
    """
    Inverse of the Rosin-Rammler model for spray diameter spread.

    Parameters
    ----------
    Q : float
        The fraction of total volume in drops with diameter at most D.
    X : float
        The characteristic diameter (same units as D)
    q : float, default 3.0
        The Rosin-Rammler exponent (measure of spread of drop sizes).
    modified : bool, default False
        Whether to use the modified Rosin-Rammler model.
        This model has lnD/lnX in the exponent instead of D/X.
        Note that for modified, the units are not arbitrary (as ln(D*k)/ln(X*k) = (lnD + lnk)/(lnX + lnk)).
        Generally, the units used are μm, but one must be careful, as D < 1 returns 0, while X < 1 is nonsensical.

    Returns
    -------
    float
        The diameter of the spray droplet corresponding to the given Q.
    """
    if Q < 0.0 or Q > 1.0:
        raise ValueError("Q must be in the range [0, 1]")
    if math.isclose(X, 0.0):
        return 0.0  # if X is 0, then D is also 0 (no droplets)
    if math.isclose(Q, 1.0):
        return math.inf

    expd_part: float = (math.log(1 / (1 - Q))) ** (1 / q)
    return X * expd_part


def SMD_on_interval(D1: float, D2: float, X: float, q: float = config.DEFAULT_RR_Q) -> float:
    """
    Sauter mean diameter of the particles with diameter in the interval [D1, D2],
    based on a Rosin-Rammler distribution.

    Parameters
    ----------
    D1 : float
        The lower bound of the diameter interval.
    D2 : float
        The upper bound of the diameter interval.
    X : float
        The characteristic diameter (same units as SMD)
    q : float, default 3.0
        The Rosin-Rammler exponent (measure of spread of drop sizes).

    Returns
    -------
    float
        The Sauter mean diameter on the interval [D1, D2] (same units as X).
    """
    if D1 > D2:
        raise ValueError("D1 cannot be greater than D2")
    if D1 == D2:  # then the middle is just D1 = D2, so return that value
        return D1

    exp_D2: float = (D2 / X) ** q
    exp_D1: float = (D1 / X) ** q
    # the typing for gammainc is a mess, hence all the ty/type ignores => but return value is correctly a float!
    # gammainc is normalised lower incomplete gamma function => need to multiply by gamma(1 - 1/q)
    inc_gamma_D2 = sc.gammainc(1 - 1 / q, exp_D2)  # ty: ignore[no-matching-overload]
    inc_gamma_D1 = sc.gammainc(1 - 1 / q, exp_D1)  # ty: ignore[no-matching-overload]

    numerator = Q_RR(D2, X, q) - Q_RR(D1, X, q)
    denominator: float = inc_gamma_D2 - inc_gamma_D1  # type: ignore[assignment]

    if math.isclose(denominator, 0.0):
        # denominator can be 0 (i.e. < machine epsilon) if D1 and D2 are much bigger than X
        # physically, there is essentially no volume in that interval so should be discarded anyways
        # to avoid issues if D2 = math.inf, return D1
        return D1

    return (X / math.gamma(1 - 1 / q)) * numerator / denominator


@dataclass
class SprayBin_RosinRammler:
    SMD: float
    lower: float
    upper: float
    q: float = config.DEFAULT_RR_Q

    @classmethod
    def init_from_edges(cls, lower: float, upper: float, X: float, q: float = config.DEFAULT_RR_Q) -> Self:
        return cls(SMD_on_interval(lower, upper, X, q), lower, upper, q=q)

    @property
    def radius_SMD(self) -> float:
        return self.SMD / 2.0


def split_equal_bins(
    N_bins: int, SMD_fulldist: float, q: float = config.DEFAULT_RR_Q
) -> Iterator[SprayBin_RosinRammler]:
    """
    Split a Rosin-Rammler distribution into N_bins equal-volume bins.

    Parameters
    ----------
    N_bins : int
        The number of bins to split the distribution into.
    SMD_fulldist : float
        The Sauter mean diameter for the full distribution.
    q : float, default 3.0
        The Rosin-Rammler exponent (measure of spread of drop sizes).

    Yields
    -------
    SprayBin_RosinRammler
        An object representing a bin of the distribution, with its SMD and bounds (lower and upper).
    """
    X_init = X_from_SMD(SMD_fulldist, q)
    lower_limit = 0.0  # D = 0.0 at Q = 0.0
    for i in range(1, N_bins + 1):
        upper_limit = D_from_Q(i / N_bins, X_init, q)
        yield SprayBin_RosinRammler.init_from_edges(lower_limit, upper_limit, X_init, q=q)
        lower_limit = upper_limit


def lefebvre_simplex_SMD(
    mf: float,
    deltaP: float,
    T: float | None = None,
    *,
    T_air: float | None = None,
    P_air: float = constants.P_0,
    fluid: str = "Dodecane",
) -> float:
    r"""
    Calculate the Sauter mean diameter (SMD) for a SIMPLEX atomizer using the Lefebvre correlation.

    Parameters
    ----------
    mf : float
        Liquid injection flow rate [kg/s]
    deltaP : float
        Pressure drop across the injector [Pa]

    T : float, optional
        Temperature of the liquid.
        Defaults to `config.DEFAULT_T_LIQUID`.
    T_air : float, optional
        Air temperature [K]
        If None, `T_air = T`
    P_air : float, default 101325
        Air pressure [Pa]
    fluid : str, default "Dodecane"
        Fluid name for CoolProp to use for properties

    Returns
    -------
    float
        Sauter mean diameter (SMD) [m]

    Notes
    -----
    Lefebvre correlation [1]_ for SMD in a SIMPLEX atomizer is given by:
        .. math:: SMD = 2.25 \cdot \sigma^{0.25} \cdot \mu_l^{0.25} \cdot \dot{m_f}^{0.25} \cdot \Delta P^{-0.5}
            \cdot \rho_{air}^{-0.25}

    References
    ----------
    .. [1]  Lefebvre, A. H., and McDonell, V. G., "Atomization and Sprays,"
            CRC Press, Boca Raton, FL, 2nd ed., March 2017
            `DOI:10.1201/9781315120911<https://doi.org/10.1201/9781315120911>`_

    """
    if deltaP <= 0.0:
        return 0.0

    T = T or config.DEFAULT_T_LIQUID
    T_air = T_air or T

    sigma = CP.PropsSI("I", "Q", 0, "T", T, fluid)  # surface tension [N/m]
    mu_l = CP.PropsSI("V", "Q", 0, "T", T, fluid)  # dynamic viscosity [Pa.s]
    rho_air = CP.PropsSI("D", "T", T_air, "P", P_air, "Air")  # air density [kg/m^3]

    sigma_expd: float = sigma**0.25
    mu_l_expd: float = mu_l**0.25
    mf_expd: float = mf**0.25
    deltaP_expd: float = deltaP**-0.5
    rho_air_expd: float = rho_air**-0.25

    # Lefebvre correlation (p.142) for SMD
    return 2.25 * sigma_expd * mu_l_expd * mf_expd * deltaP_expd * rho_air_expd  # m


def dP_from_SMD_lefebvre(
    SMD: float,
    mf: float,
    T: float | None = None,
    *,
    T_air: float | None = None,
    P_air: float = constants.P_0,
    fluid: str = "Dodecane",
) -> float:
    """
    Calculate the pressure drop across a SIMPLEX atomizer using the Lefebvre correlation for a given
    Sauter mean diameter (SMD).
    This is the inverse of the `lefebvre_simplex_SMD` function.

    Parameters
    ----------
    SMD : float
        Sauter mean diameter (SMD) [m]
    mf : float
        Liquid injection flow rate [kg/s]
    T : float, optional
        Temperature of the liquid.
        Defaults to `config.DEFAULT_T_LIQUID`.
    T_air : float, optional
        Air temperature [K]
        If None, `T_air = T`
    P_air : float, default 101325
        Air pressure [Pa]
    fluid : str, default "Dodecane"
        Fluid name for CoolProp to use for properties

    Returns
    -------
    float
        Pressure drop across the injector [Pa]
    """
    T = T or config.DEFAULT_T_LIQUID
    T_air = T_air or T

    sigma = CP.PropsSI("I", "Q", 0, "T", T, fluid)  # surface tension [N/m]
    mu_l = CP.PropsSI("V", "Q", 0, "T", T, fluid)  # dynamic viscosity [Pa.s]
    rho_air = CP.PropsSI("D", "T", T_air, "P", P_air, "Air")  # air density [kg/m^3]

    sigma_expd: float = sigma**0.25
    mu_l_expd: float = mu_l**0.25
    mf_expd: float = mf**0.25
    rho_air_expd: float = rho_air**-0.25
    return (2.25 * sigma_expd * mu_l_expd * mf_expd * rho_air_expd / SMD) ** 2
