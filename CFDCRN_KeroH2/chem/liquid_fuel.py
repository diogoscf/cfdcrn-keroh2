from __future__ import annotations

import math

from CoolProp import CoolProp as CP

from CFDCRN_KeroH2.chem import composition
from CFDCRN_KeroH2.util import constants, logtools, overwriteable_property

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final, Self, TypedDict, Unpack

    import cantera as ct

    class LiqFuel_OptKwargs(TypedDict, total=False):
        X_fuel: dict[str, float]
        gas: ct.Solution
        density_slope: float


class LiquidFuelProperties:
    """
    Class representing the (unchanging) properties of the fuel
    Also includes some useful methods using these properties

    Attributes
    ----------
    T_bn : float
        Boiling temperature (K)
    T_cr : float
        Critical temperature (K)
    WF : float
        Fuel molecular weight (g/mol)

    gas : ct.Solution
        Gas object used to compute mass fractions of the fuel (Y_fuel) from mole fractions (X_fuel).
        Must be initialised by the user before accessing the `Y_fuel` property.
    """

    _default_X_fuel = composition.dagaut

    def __init__(
        self,
        *,
        T_bn: float,
        T_cr: float,
        WF: float,
        rho_F0: float,
        LTbn: float,
        a_value: float,
        b_value: float,
        X_fuel: dict[str, float] | None = None,
        gas: ct.Solution | None = None,
        density_slope: float = -0.75,
    ):
        """
        Parameters
        ----------
        T_bn : float
            Boiling temperature (K)
        T_cr : float
            Critical temperature (K)
        WF : float
            Fuel molecular weight (g/mol)
        rho_F0 : float
            Fuel density (kg/m^3) at 288.6K
        LTbn : float
            Latent heat of vaporization at boiling temperature (J/kg)
        a_value : float
            First parameter for the Clausius-Claperyon relation for vapour pressure
        b_value : float
            Second parameter for the Clausius-Claperyon relation for vapour pressure
        X_fuel : dict[str, float], optional
            Composition of the fuel (mole fractions)
            Can also be instantiated later by setting the `X_fuel` attribute.
            If not set, will use the default composition (Dagaut) and issue a warning.
        gas : ct.Solution, optional
            Can be used to compute the mass fractions of the fuel (Y_fuel) from the mole fractions (X_fuel).
            Can also be set later by setting the `gas` attribute.
        density_slope : float, optional
            Slope of the linear relation for fuel density as a function of temperature (kg/m^3/K)
            Default value from experimental data for Jet-A-1 (https://pubs.acs.org/doi/pdf/10.1021/ef1004978)
            Anecdotal evidence suggests that this value is similar for other hydrocarbon fuels, but should be verified.
        """
        self._warned_about_default_X_fuel = False
        self._saved_X_fuel: dict[str, float] | None = X_fuel  # if None, self.X_fuel will return default composition

        self.T_bn: Final = T_bn
        self.T_cr: Final = T_cr
        self.WF: Final = WF

        self._rho_F0: Final = rho_F0
        self._LTbn: Final = LTbn

        # For Clausius-Claperyon relation
        self._a_value: Final = a_value
        self._b_value: Final = b_value

        self._density_slope: Final = density_slope

        self.gas = gas  # can still be modified

        self._rho_F289: Final = self.rho_liq(289.0)
        self._cp_liq_denom: Final[float] = math.sqrt(0.001 * self._rho_F289)

    @classmethod
    def init_from_CP(
        cls, liquid_name: str, a_value: float = 15.1600, b_value: float = 4800.0, **kwargs: Unpack[LiqFuel_OptKwargs]
    ) -> Self:
        T_bn_value = CP.PropsSI("T", "P", constants.P_0, "Q", 1, liquid_name)
        T_cr_value = CP.PropsSI("Tcrit", liquid_name)
        WF_value = CP.PropsSI("M", liquid_name) * 1000
        rho_F0_value = CP.PropsSI("D", "T", 288.6, "P", constants.P_0, liquid_name)

        H_V = CP.PropsSI("H", "P", constants.P_0, "Q", 1, liquid_name)
        H_L = CP.PropsSI("H", "P", constants.P_0, "Q", 0, liquid_name)
        LTbn_value = H_V - H_L  # Latent heat of vaporization at boiling point (J/kg)

        return cls(
            T_bn=T_bn_value,
            T_cr=T_cr_value,
            WF=WF_value,
            rho_F0=rho_F0_value,
            LTbn=LTbn_value,
            a_value=a_value,
            b_value=b_value,
            **kwargs,
        )

    def p_vap(self, temperature: float) -> float:
        """
        Vapour Pressure as a function of temperature.
        Based on the Clausius-Clapeyron relation.

        Parameters
        ----------
        temperature : float
            Temperature

        Returns
        -------
        float
            Vapour pressure
        """
        # math.exp is a lot faster than np.exp
        min_temp = 43.0  # below this temperature, the vapour pressure is effectively zero
        return math.exp(self._a_value - self._b_value / (temperature - 43.0)) * 1e3 if temperature >= min_temp else 0.0

    def cp_vap(self, temperature: float) -> float:
        """
        Vapour specific heat as a function of temperature.
        Based on Lefebvre.

        Parameters
        ----------
        temperature : float
            Temperature (K)

        Returns
        -------
        float
            Vapour specific heat (J/kg K)

        """
        return (363.0 + 0.467 * temperature) * (5 - 0.001 * self._rho_F0)

    def k_vap(self, temperature: float) -> float:
        """
        Conductivity of fuel vapour.
        Based on Lefebvre.

        Parameters
        ----------
        temperature : float
            Temperature (K)

        Returns
        -------
        float
            Vapour conductivity (W/m K)

        """
        n = 2.0 - 0.0372 * (temperature / self.T_bn) ** 2
        T_ratio_to_n: float = (temperature / 273.0) ** n
        return 1e-3 * (13.2 - 0.0313 * (self.T_bn - 273.0)) * T_ratio_to_n

    def Lv(self, temperature: float) -> float:
        """
        Latent heat of vaporization as a function of temperature.
        Based on Lefebvre and Watson.

        Parameters
        ----------
        temperature : float
            Temperature (K)

        Returns
        -------
        float
            Latent heat of vaporization (J/kg)

        """
        # note that lefebvre (p.213) says the exponent is -0.38 but that makes no sense, it is 0.38
        ratio_to_pow: float = ((self.T_cr - temperature) / (self.T_cr - self.T_bn)) ** 0.38

        # For T > T_cr, there is no phase change => Lv = 0.0
        # If we use the equation above, we end up with complex values
        if temperature > self.T_cr:
            return 0.0

        return self._LTbn * ratio_to_pow

    def rho_liq(self, temperature: float) -> float:
        """
        Fuel density as a function of temperature.
        Based on experimental data

        Parameters
        ----------
        temperature : float
            Temperature (K)

        Returns
        -------
        float
            Fuel density (kg/m^3)

        """
        return self._rho_F0 + self._density_slope * (temperature - 288.15)

    def cp_liq(self, temperature: float) -> float:
        """
        Fuel (liquid) specific heat as a function of temperature.

        Parameters
        ----------
        temperature : float or array of float
            Temperature (K)

        Returns
        -------
        float or array of float
            Fuel specific heat (J/kg K)

        """
        return (760.0 + 3.35 * temperature) / self._cp_liq_denom

    @property
    def X_fuel(self) -> dict[str, float]:
        """
        Fuel composition (mole fractions).
        If not explicitly set, will return the default composition (Dagaut) and issue a warning.
        """
        if self._saved_X_fuel is not None:
            return self._saved_X_fuel

        if not self._warned_about_default_X_fuel:
            logtools.warn(
                "LiquidFuelProperties: Using default fuel composition (Dagaut). Consider specifying the composition."
            )
            self._warned_about_default_X_fuel = True

        return self._default_X_fuel

    @X_fuel.setter
    def X_fuel(self, value: dict[str, float]) -> None:
        self._saved_X_fuel = value

        if self.gas is not None:
            self.Y_fuel = self._get_Y_fuel()  # Update Y_fuel when X_fuel is set

    def _get_Y_fuel(self) -> dict[str, float]:
        """
        Fuel composition (mass fractions).
        Requires a Cantera gas object to compute the mass fractions from the mole fractions.
        """
        if self.X_fuel == {}:  # there is no liquid fuel here, so return an empty dict
            return {}
        if self.gas is None:
            raise ValueError(
                f"{self.__class__.__name__}: 'gas' attribute not set. Cannot compute Y_fuel without a gas object."
            )

        self.gas.X = self.X_fuel
        return self.gas.mass_fraction_dict()  # Calculate Y_fuel from X_fuel

    @overwriteable_property
    def Y_fuel(self) -> dict[str, float]:
        """
        Fuel composition (mass fractions).
        Requires a Cantera gas object to compute the mass fractions from the mole fractions.
        """
        Y_fuel = self._get_Y_fuel()  # Calculate Y_fuel from X_fuel

        if self._saved_X_fuel is not None:  # X_fuel is saved, so we can cache Y_fuel
            self.Y_fuel = Y_fuel

        return Y_fuel


jp5_props = LiquidFuelProperties(  # based on table 8.2 of Lefebvre
    T_bn=495.3, T_cr=684.8, WF=169.0, rho_F0=827.0, a_value=15.1600, b_value=4768.77, LTbn=266.5 * 1e3
)
