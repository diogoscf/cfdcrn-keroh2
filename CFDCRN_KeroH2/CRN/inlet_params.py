from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping  # Iterable is used in isinstance
from copy import copy
from typing import Final, Literal, Self, TypeIs, final, overload, override  # overload needed at runtime

import cantera as ct

from CFDCRN_KeroH2.chem import chemtools, composition, init_gas_kero
from CFDCRN_KeroH2.util import config, constants, fit_data, logtools, make_hashable_recursive, number_types, spray_tools

TYPE_CHECKING = False

type NumParamsKeys = Literal[
    "phi",
    "HPS",
    "PW",
    "AAI",
    "mdot_air",
    "mdot_swirl_air",
    "mdot_axial_air",
    "mdot_H2",
    "mdot_kero",
    "mdot_premix",
    "mdot_gas",
    "mdot_fuel",
    "mdot_overall",
    "T_air",
    "T_H2",
    "T_kero",
    "T_premix",
    "T_gas",
    "T_fuel",
    "T_overall",
    "P",
    "dP_kero_inj",
    "SMD_kero_inj",
]

type CompParamsKeys = Literal[
    "X_air",
    "X_H2",
    "X_kero",
    "Y_air",
    "Y_H2",
    "Y_kero",
    "X_fuel",
    "X_premix",
    "X_gas",
    "X_overall",
    "Y_fuel",
    "Y_premix",
    "Y_gas",
    "Y_overall",
]

type AllParamsKeys = NumParamsKeys | CompParamsKeys

type FinalParamTypes = float | Mapping[str, float]
type ParamTypes = FinalParamTypes | None


def is_mapping_str_float(d: object) -> TypeIs[Mapping[str, float]]:
    if not isinstance(d, Mapping):
        return False
    return all(isinstance(k, str) and isinstance(v, number_types.AllNumbers) for k, v in d.items())


@final
class _NoValueSentinel:
    pass


class CRN_inlet_params(logtools.LogClass):
    """
    Parameters for the CRN inlet.
    This class extends a standard dictionary, with parameters represented as key value pairs.

    Parameters
    ----------
    init_params : Mapping[str, float or Mapping[str, float]]
        A partial set of parameters to use to calculate all other parameters.
        These should be a subset of the parameters in the `num_params` and `comp_params` attributes.
        These parameters should be sufficient to calculate the entire set of inlet parameters.

        Note that some combination of initial parameters may not be supported,
        even if they could be used to calculate all others. Given that class initialisation is fast, it is recommended
        to test your preferred combination to see if it is supported.
    h2_only : bool, default False
        Whether to calculate parameters for a pure H2 system.
        If True, will avoid unnecessary calculations,
        and will not complain about un-computable parameters related to kerosene.

    Other Parameters
    ----------------
    gas : ct.Solution, optional
        The gas object to use for the calculation. Defaults to the default gas in `chemtools`.
    kero : Mapping[str, float] or None, optional
        The kerosene composition to use for calculating parameters.
        Can be None if `h2_only` is True (any provided value will be ignored anyways).
        Defaults to the default kerosene in `chemtools`.
    air : Mapping[str, float], optional
        The air composition to use for calculating parameters. Defaults to the default air in `chemtools`.

    Attributes
    ----------
    gas : ct.Solution
        The gas object to use for the calculation.
    kero : Mapping[str, float] or None
        The kerosene composition to use for calculating parameters.
        None if `h2_only` is True (any provided value will be ignored)
    air : Mapping[str, float]
        The air composition to use for calculating parameters.
    h2_only : bool
        Whether to calculate parameters for a pure H2 system.
        This parameter is necessary such that a lighter mechanism can be used.
    """

    fluid_for_coolprop: str = "Dodecane"
    gas: ct.Solution
    kero: Mapping[str, float] | None
    air: Mapping[str, float]
    mechanism: str | None

    def __init__(
        self,
        init_params: Mapping[str, FinalParamTypes] | CRN_inlet_params,
        *,
        h2_only: bool = False,
        gas: ct.Solution | type[_NoValueSentinel] = _NoValueSentinel,
        kero: Mapping[str, float] | type[_NoValueSentinel] | None = _NoValueSentinel,
        air: Mapping[str, float] | type[_NoValueSentinel] = _NoValueSentinel,
        mechanism: str | None = None,
    ):
        self.fully_calculated = False

        if gas is _NoValueSentinel:
            gas = init_params.gas if isinstance(init_params, CRN_inlet_params) else chemtools.DEFAULT_GAS
        if kero is _NoValueSentinel:
            kero = init_params.kero if isinstance(init_params, CRN_inlet_params) else chemtools.DEFAULT_KERO
        if air is _NoValueSentinel:
            air = init_params.air if isinstance(init_params, CRN_inlet_params) else chemtools.DEFAULT_AIR
        mechanism = mechanism or (init_params.mechanism if isinstance(init_params, CRN_inlet_params) else None)

        self.gas = gas
        self.mechanism = mechanism

        self.kero = kero if not h2_only else None
        self.air = air
        self.h2_only: Final = h2_only

        if self.kero is None and not self.h2_only:
            raise ValueError("kero must be provided if h2_only is False")

        self._num_params: dict[str, float | None] = {
            "phi": None,
            "HPS": None,
            "PW": None,
            "AAI": None,
            # Mass flow rates
            "mdot_air": None,
            "mdot_swirl_air": None,
            "mdot_axial_air": None,
            "mdot_H2": None,
            "mdot_kero": None if not h2_only else 0,
            "mdot_premix": None,
            "mdot_gas": None,
            "mdot_fuel": None,
            "mdot_overall": None,
            # Temperatures
            "T_air": None,  # we assume swirl and axial air are at the same temperature
            "T_H2": None,
            "T_kero": None,
            "T_premix": None,
            "T_gas": None,
            "T_fuel": None,
            "T_overall": None,  # temperature if we mixed everything WITHOUT reactions
            # Pressure
            "P": constants.P_0,  # assume everything is at the same pressure
            # Injection pressure for kerosene
            "dP_kero_inj": None if not h2_only else 0,
            "SMD_kero_inj": None if not h2_only else 0,
        }

        self._comp_params: dict[str, Mapping[str, float] | None] = {
            # Mole and mass fractions of main streams (i.e. compositions, NOT fractions of total)
            "X_air": air,
            "X_H2": composition.H2,
            "X_kero": self.kero,  # None if h2_only is True
            "Y_air": chemtools.Y_from_X(air, gas=gas),
            "Y_H2": chemtools.Y_from_X(composition.H2, gas=gas),
            "Y_kero": chemtools.Y_from_X(self.kero, gas=gas) if self.kero is not None else None,
            # Mole and mass fractions of mixtures
            "X_fuel": (
                None if not h2_only else composition.H2
            ),  # this is for a hypothetical mixture of the fuel (H2 + kero)
            "X_premix": None,  # this is for the premixed stream (H2 + swirl air)
            "X_gas": None,  # this is for the (inlet) gas mixture (H2 + axial air + swirl air)
            "X_overall": None,
            "Y_fuel": None if not h2_only else chemtools.Y_from_X(composition.H2, gas=gas),
            "Y_premix": None,
            "Y_gas": None,
            "Y_overall": None,
        }

        # we should be able to calculate mdot_kero (=0)
        self.kero_params = {"X_kero", "Y_kero", "T_kero", "dP_kero_inj"}

        accept_none = isinstance(init_params, CRN_inlet_params)  # only accept None if we are copying another instance
        self._assign_userparams(init_params, accept_none=accept_none)

        self._calc_full_params()
        self.fully_calculated = True

    @classmethod
    def init_from_mechanism(
        cls,
        init_params: Mapping[str, FinalParamTypes],
        mechanism: str,
        *,
        air: Mapping[str, float] = chemtools.DEFAULT_AIR,
        h2_only: bool | None = None,
    ) -> Self:
        """
        Initialise the CRN_inlet_params class from a mechanism name, and optionally a kerosene composition.

        Parameters
        ----------
        init_params : Mapping[str, float or Mapping[str, float]]
            A partial set of parameters to use to calculate all other parameters.
            These should be a subset of the parameters in the `num_params` and `comp_params` attributes.

        mechanism : str
            The (file)name of the mechanism to use for the calculation.
            This will be used to initialise the gas and kerosene compositions.
            This should be a mechanism name as supported by `init_gas_kero`

        air : Mapping[str, float], optional
            The composition of air to use for the calculation.
            Defaults to the default air composition in `chemtools`.
        h2_only : bool, optional
            Whether to calculate parameters for a pure H2 system.
            If None, will attempt to infer from the provided initial parameters and the mechanism.

        Returns
        -------
        CRN_inlet_params
            An instance of the CRN_inlet_params class, with all parameters calculated.
        """

        kero: Mapping[str, float] | None
        gas, kero = init_gas_kero(mechanism, raise_error_nokero=False)

        # the default value is None since it tells us nothing if not specified
        HPS_val = init_params.get("HPS", None)
        mdot_kero_val = init_params.get("mdot_kero", None)

        # the isinstance checks are for type checking before isclose, since an error will be thrown later anyways
        if not isinstance(HPS_val, number_types.RealNumbers) and HPS_val is not None:
            raise TypeError(f"HPS must be a number, got {type(HPS_val)} instead")
        if not isinstance(mdot_kero_val, number_types.RealNumbers) and mdot_kero_val is not None:
            raise TypeError(f"mdot_kero must be a number, got {type(mdot_kero_val)} instead")

        HPS_ok = HPS_val is None or math.isclose(HPS_val, 1.0)
        mdot_kero_ok = mdot_kero_val is None or math.isclose(mdot_kero_val, 0.0)

        if kero == {}:  # no kero available for this mechanism
            if h2_only is False:  # tried to force h2_only=False but failed
                raise ValueError(f"Mechanism {mechanism} does not support kero, despite h2_only=False being specified")

            if not HPS_ok or not mdot_kero_ok:
                # NOTE: this does not cover an alternative specification (with neither HPS nor mdot_kero)
                # that evaluates to HPS != 1.0, but there is only so much that can be checked at this stage
                # and that spec will eventually throw an error in the later calculations
                raise ValueError(
                    f"Mechanism {mechanism} does not support kero, "
                    f"despite non-pure H2 case being specified ({init_params})"
                )

            h2_only = True  # either h2_only=True or h2_only=None and could not get kero -> set to True
            kero = None  # no kero, call should be with None rather than {}

        elif h2_only is None and not (HPS_val is mdot_kero_val is None):
            # h2_only not specified, try to infer from available input (HPS or mdot_kero or both)
            # case where both are None is ignored, as it tells us nothing
            # it does mean some cases may have h2_only inferred as False even if HPS = 1.0 is calculated
            # but such cases are rare as most specs will include either HPS or mdot_kero
            h2_only = HPS_ok and mdot_kero_ok

        else:
            h2_only = False

        return cls(init_params, gas=gas, kero=kero, air=air, h2_only=h2_only, mechanism=mechanism)

    @classmethod
    def init_from_default(
        cls,
        HPS: float,
        mechanism: str,
        *,
        further_inlet_params: Mapping[str, FinalParamTypes] | None = None,
        air: Mapping[str, float] = chemtools.DEFAULT_AIR,
        h2_only: bool | None = None,
    ) -> Self:
        """
        Initialise the CRN_inlet_params class from the default parameters, specifying HPS and mechanism.
        See `config.DEFAULT_CRN_INLET_PARAMS` for the default parameters.

        Parameters
        ----------
        HPS : float
            The HPS value to use for the calculation.
            This will be used to calculate all other parameters based on the default values.
        mechanism : str
            The (file)name of the mechanism to use for the calculation.
            This will be used to initialise the gas and kerosene compositions.
            This should be a mechanism name as supported by `init_gas_kero`

        further_inlet_params : Mapping[str, float or Mapping[str, float]], optional
            A partial set of parameters to use to calculate all other parameters.
            These should be a subset of the parameters in the `num_params` and `comp_params` attributes.
        air : Mapping[str, float], optional
            The composition of air to use for the calculation.
            Defaults to the default air composition in `chemtools`.
        h2_only : bool, optional
            Whether to calculate parameters for a pure H2 system.
            If None, will attempt to infer from the provided initial parameters and the mechanism.

        Returns
        -------
        CRN_inlet_params
            An instance of the CRN_inlet_params class, with all parameters calculated.
        """
        init_params = config.DEFAULT_CRN_INLET_PARAMS | dict(further_inlet_params or {}) | {"HPS": HPS}
        return cls.init_from_mechanism(init_params, mechanism, air=air, h2_only=h2_only)

    @overload
    def _assign_userparams(
        self, user_params: Mapping[str, FinalParamTypes] | CRN_inlet_params, *, accept_none: Literal[False] = ...
    ) -> None: ...
    @overload
    def _assign_userparams(
        self, user_params: Mapping[str, FinalParamTypes | None] | CRN_inlet_params, *, accept_none: bool
    ) -> None: ...
    def _assign_userparams(
        self, user_params: Mapping[str, FinalParamTypes | None] | CRN_inlet_params, *, accept_none: bool = False
    ) -> None:
        for key, value in user_params.items():
            if value is None and not accept_none:
                raise ValueError(f"Value for {key} cannot be None (accept_none=False)")
            if key in self._num_params:
                # the isinstance(dict) check is to avoid a subclass of both np.number and dict
                # that is not really valid, but ty thinks it's possible
                if isinstance(value, Mapping) or not (isinstance(value, number_types.AllNumbers) or value is None):
                    raise TypeError(f"Value for {key} must be a number")
                self._num_params[key] = value
            elif key in self._comp_params:
                if value is not None:
                    if not isinstance(value, dict):
                        raise TypeError(f"Value for {key} must be a dict")
                    if not all(isinstance(v, number_types.AllNumbers) for v in value.values()):
                        raise TypeError(f"All values in the dict for {key} must be numbers (int or float)")
                self._comp_params[key] = value
            else:
                raise KeyError(f"Unknown input parameter: {key}")

    def recalculate(self, overwrite_params: Mapping[str, FinalParamTypes | None] | None = None) -> None:
        """
        Re-calculate the full parameters based on the initial parameters, optionally overwriting some of them.

        Note that any previously calculated values will not change.
        If you want to re-calculate them, set them to None in the `overwrite_params` argument.

        Parameters
        ----------
        overwrite_params : Mapping[str, float or Mapping[str, float]], optional
            A mapping of parameter names to their new values.
            If provided, these values will be used to overwrite the existing ones.
        """
        self.fully_calculated = False
        if overwrite_params is not None:
            self._assign_userparams(overwrite_params, accept_none=True)
        self._calc_full_params()
        self.fully_calculated = True

    def _calc_full_params(self) -> None:
        """
        Calculate the full parameters based on the initial parameters.

        Raises
        ------
        ValueError
            If an unknown input parameter is provided.
        ValueError
            If not all parameters can be calculated (i.e. non-supported initial parameter set)
        """
        # All initial parameters are in full params, so we can work with that dict
        # This is better as it also allows us to work with parameters previously calculated.

        orig_len_None = len([v for v in self.values() if v is None])

        self._cross_update_mass_flow_rates()

        self._setifnone_from_chemtools("HPS", chemtools.HPS_from_mfuel, "mdot_H2", "mdot_kero")
        self._setifnone_from_chemtools("PW", chemtools.PW_from_mfuel, "mdot_H2", "mdot_kero")

        if self._num_params["mdot_H2"] is not None and self._num_params["mdot_kero"] is not None:
            self._setifnone("mdot_fuel", self["mdot_H2"] + self["mdot_kero"])
            self._cross_update_mass_flow_rates()  # should do this whenever mass flows are updated

        if (fuelYs := self._run_chemtools(chemtools.fuel_Y_from_HPS, "HPS")) is not None:
            self._setifnone("Y_fuel", fuelYs[2])

        if (mdots := self._run_chemtools(chemtools.mdot_from_phi_HPS_PW, "phi", "HPS", "PW")) is not None:
            self._setifnone(["mdot_air", "mdot_H2", "mdot_kero"], mdots)
            self._cross_update_mass_flow_rates()  # should do this whenever mass flows are updated
        elif (mdots_fuel := self._run_chemtools(chemtools.mfuel_from_HPS_PW, "HPS", "PW")) is not None:
            self._setifnone(["mdot_H2", "mdot_kero"], mdots_fuel)
            self._cross_update_mass_flow_rates()  # should do this whenever mass flows are updated

        self._setifnone_from_chemtools("phi", chemtools.phi_from_HPS_PW_mair, "HPS", "PW", "mdot_air")
        self._setifnone_from_chemtools("X_overall", chemtools.X_from_phi_HPS, "phi", "HPS")

        # if at this point, we still have not calculated AAI, we cannot do so, so assume no AAI
        self._setifnone("AAI", 0.0)
        self._cross_update_mass_flow_rates()  # will update air mass flow rates assuming AAI=0

        self._setifnone_from_chemtools("X_premix", chemtools.X_premix_from_phi_HPS, "phi", "HPS", "AAI")

        # By not providing AAI, the function assumes AAI=0, i.e. mixing all air with hydrogen
        self._setifnone_from_chemtools("X_gas", chemtools.X_premix_from_phi_HPS, "phi", "HPS")

        self._cross_update_stream_fractions()
        self._cross_update_mass_flow_rates()
        self._calc_temperatures()
        self._calc_liq_params()

        new_len_None = len([v for v in self.values() if v is None])
        if any(p is None for k, p in self.items() if not (self.h2_only and k in self.kero_params)):
            if new_len_None == orig_len_None:
                raise self._missing_params_error()

            self._calc_full_params()  # try again with updated values -> iterative process!

        # use self["HPS"] so type checkers know it's a float. If it was still None, the above would have raised an error
        if self.h2_only and not math.isclose(self["HPS"], 1.0):
            raise ValueError(
                f"HPS must be 1.0 when h2_only is True. Instead, given or calculated as {self._num_params['HPS']}"
            )

    def _calc_temperatures(self) -> None:
        """
        Calculate the temperatures of the streams.
        Assumes T_air, T_H2 and T_kero are known, and calculates the remaining (if not specified).
        If any of T_air, T_H2 or T_kero are not specified, they are assumed to be atmospheric (293.15 K).
        """
        self._setifnone(
            ["T_air", "T_H2", "T_kero"], [config.DEFAULT_GAS_TEMP, config.DEFAULT_GAS_TEMP, config.DEFAULT_FUEL_TEMP]
        )
        if self.h2_only:
            self._num_params["T_kero"] = None

        # By using self[k] instead of self.num_params[k], we tell the type checker the value is not None
        # They should be set already - but if they are not for some reason, __getitem__ will raise an error

        air_qty = ct.Quantity(self.gas)
        air_qty.TPX = self["T_air"], self["P"], self["X_air"]

        hydrogen_qty = ct.Quantity(self.gas)
        hydrogen_qty.TPX = self["T_H2"], self["P"], self["X_H2"]

        kero_qty = ct.Quantity(self.gas)
        if not self.h2_only:
            kero_qty.TPX = self["T_kero"], self["P"], self["X_kero"]

        for stream in ("premix", "gas", "fuel", "overall"):
            X_stream = self._comp_params[f"X_{stream}"]
            if X_stream is None:
                continue

            air_qty.moles = sum(m for sp, m in X_stream.items() if sp in self.air)
            hydrogen_qty.moles = sum(m for sp, m in X_stream.items() if sp in composition.H2)
            # the copy is needed so we don't modify air_qty when modifying mix
            mix = air_qty + hydrogen_qty if hydrogen_qty.moles != 0 else copy(air_qty)

            if not self.h2_only:
                if TYPE_CHECKING:
                    # h2_only=False and kero=None raise an erro at __init__ already but type checkers cannot track
                    assert self.kero is not None

                kero_qty.moles = sum(m for sp, m in X_stream.items() if sp in self.kero)
                mix += kero_qty

            self._num_params[f"T_{stream}"] = mix.T

    def _cross_update_stream_fractions(self) -> None:
        """
        Update the streams'(fuel, premix, overall) mass and mole fractions based on each other.
        """
        for stream in ("fuel", "premix", "overall", "gas"):
            X_st = self._comp_params[f"X_{stream}"]
            Y_st = self._comp_params[f"Y_{stream}"]
            if X_st is not None and Y_st is None:
                self._setifnone(f"Y_{stream}", chemtools.Y_from_X(X_st, gas=self.gas))
            elif Y_st is not None and X_st is None:
                self._setifnone(f"X_{stream}", chemtools.X_from_Y(Y_st, gas=self.gas))

    def _cross_update_mass_flow_rates(self) -> None:
        """
        Update the mass flow rates based on each other.
        """

        self._cross_update_air_flows()
        self._massflows_from_fractions()

        mdots_list = [p for p in self._num_params if p.startswith("mdot_")]
        undef_mdots_orig = [self._num_params[p] for p in mdots_list if self._num_params[p] is None]
        if len(undef_mdots_orig) == 0 or len(undef_mdots_orig) == len(mdots_list):
            return  # no point in continuing since we either know everything or nothing

        # Note: some things may be needlessly re-calculated depending on the inputs, but that's OK as it's quite fast
        # ALso, note that all air flow cross-calculation is done in cross_update_air_flows

        if self._num_params["mdot_H2"] is not None:
            if self._num_params["mdot_kero"] is not None:
                self._setifnone("mdot_fuel", self["mdot_H2"] + self["mdot_kero"])
            elif self._num_params["mdot_fuel"] is not None:
                self._setifnone("mdot_kero", self["mdot_fuel"] - self["mdot_H2"])

            if self._num_params["mdot_swirl_air"] is not None:
                self._setifnone("mdot_premix", self["mdot_H2"] + self["mdot_swirl_air"])
            elif self._num_params["mdot_premix"] is not None:
                self._setifnone("mdot_swirl_air", self["mdot_premix"] - self["mdot_H2"])
                self._cross_update_air_flows()  # should do this whenever any air-related flow is changed

            if self._num_params["mdot_air"] is not None:
                self._setifnone("mdot_gas", self["mdot_H2"] + self["mdot_air"])
            elif self._num_params["mdot_gas"] is not None:
                self._setifnone("mdot_air", self["mdot_gas"] - self["mdot_H2"])
                self._cross_update_air_flows()  # should do this whenever any air-related flow is changed

        if self._num_params["mdot_kero"] is not None:
            if self._num_params["mdot_fuel"] is not None:  # reverse direction covered above
                self._setifnone("mdot_H2", self["mdot_fuel"] - self["mdot_kero"])

            if self._num_params["mdot_overall"] is not None:
                self._setifnone("mdot_gas", self["mdot_overall"] - self["mdot_kero"])
            elif self._num_params["mdot_gas"] is not None:
                self._setifnone("mdot_overall", self["mdot_kero"] + self["mdot_gas"])

        if self._num_params["mdot_swirl_air"] is not None and self._num_params["mdot_premix"] is not None:
            self._setifnone("mdot_H2", self["mdot_premix"] - self["mdot_swirl_air"])

        if self._num_params["mdot_axial_air"] is not None:
            if self._num_params["mdot_premix"] is not None:
                self._setifnone("mdot_gas", self["mdot_axial_air"] + self["mdot_premix"])
            elif self._num_params["mdot_gas"] is not None:
                self._setifnone("mdot_premix", self["mdot_gas"] - self["mdot_axial_air"])

        if self._num_params["mdot_fuel"] is not None:
            if self._num_params["mdot_overall"] is not None:
                self._setifnone("mdot_air", self["mdot_overall"] - self["mdot_fuel"])
                self._cross_update_air_flows()  # should do this whenever any air-related flow is changed
            elif self._num_params["mdot_air"] is not None:
                self._setifnone("mdot_overall", self["mdot_fuel"] + self["mdot_air"])

        if self._num_params["mdot_air"] is not None:
            if self._num_params["mdot_overall"] is not None:
                self._setifnone("mdot_fuel", self["mdot_overall"] - self["mdot_air"])

            if self._num_params["mdot_gas"] is not None:
                self._setifnone("mdot_H2", self["mdot_gas"] - self["mdot_air"])

        if self._num_params["mdot_gas"] is not None:
            if self._num_params["mdot_overall"] is not None:
                self._setifnone("mdot_kero", self["mdot_overall"] - self["mdot_gas"])

            if self._num_params["mdot_premix"] is not None:
                self._setifnone("mdot_axial_air", self["mdot_gas"] - self["mdot_premix"])
                self._cross_update_air_flows()  # should do this whenever any air-related flow is changed

        undef_mdots_new = [self._num_params[p] for p in mdots_list if self._num_params[p] is None]
        if len(undef_mdots_new) != len(undef_mdots_orig):
            self._cross_update_mass_flow_rates()  # recurse until all possible are cross-updated

    def _cross_update_air_flows(self) -> None:
        """
        Updates the AAI and (air) mass flow rates based on each other
        """

        if self._num_params["AAI"] is not None:
            if self._num_params["mdot_air"] is not None:
                self._setifnone("mdot_swirl_air", (1 - self["AAI"]) * self["mdot_air"])
                self._setifnone("mdot_axial_air", self["AAI"] * self["mdot_air"])
            elif self._num_params["mdot_swirl_air"] is not None:
                self._setifnone("mdot_air", self["mdot_swirl_air"] / (1 - self["AAI"]))
                self._setifnone("mdot_axial_air", self["AAI"] * self["mdot_air"])  # m_air just calculated
            elif self._num_params["mdot_axial_air"] is not None:
                self._setifnone("mdot_air", self["mdot_axial_air"] / self["AAI"])
                self._setifnone("mdot_swirl_air", (1 - self["AAI"]) * self["mdot_air"])  # m_air just calculated

        elif self._num_params["mdot_air"] is not None:
            if self._num_params["mdot_swirl_air"] is not None:
                self._setifnone("mdot_axial_air", self["mdot_air"] - self["mdot_swirl_air"])
                self._setifnone("AAI", self["mdot_axial_air"] / self["mdot_air"])  # m_ax_air just calculated
            elif self._num_params["mdot_axial_air"] is not None:
                self._setifnone("mdot_swirl_air", self["mdot_air"] - self["mdot_axial_air"])
                self._setifnone("AAI", self["mdot_axial_air"] / self["mdot_air"])

        elif self._num_params["mdot_swirl_air"] is not None and self._num_params["mdot_axial_air"] is not None:
            self._setifnone("mdot_air", self["mdot_swirl_air"] + self["mdot_axial_air"])
            self._setifnone("AAI", self["mdot_axial_air"] / self["mdot_air"])  # m_air just calculated

    def _massflows_from_fractions(self) -> None:
        """
        Calculate the mass flow rates based on the mass fractions and other mass flow rates.
        """
        if self._num_params["mdot_overall"] is not None and self._comp_params["Y_overall"] is not None:
            for comp in ("fuel", "air", "H2", "kero"):
                if (X_comp := self._comp_params[f"X_{comp}"]) is not None:
                    self._setifnone(
                        f"mdot_{comp}",
                        self["mdot_overall"] * sum(Y for sp, Y in self["Y_overall"].items() if sp in X_comp),
                    )

        if self._num_params["mdot_fuel"] is not None and self._comp_params["Y_fuel"] is not None:
            for comp in ("H2", "kero"):
                if (X_comp := self._comp_params[f"X_{comp}"]) is not None:
                    self._setifnone(
                        f"mdot_{comp}", self["mdot_fuel"] * sum(Y for sp, Y in self["Y_fuel"].items() if sp in X_comp)
                    )

        if self._num_params["mdot_premix"] is not None and self._comp_params["Y_premix"] is not None:
            X_H2 = self._comp_params["X_H2"]
            X_air = self._comp_params["X_air"]
            if TYPE_CHECKING:  # X_air and X_H2 have default values so can never be set to None
                assert X_H2 is not None
                assert X_air is not None

            self._setifnone("mdot_H2", self["mdot_premix"] * sum(Y for sp, Y in self["Y_premix"].items() if sp in X_H2))
            self._setifnone(
                "mdot_swirl_air", self["mdot_premix"] * sum(Y for sp, Y in self["Y_premix"].items() if sp in X_air)
            )

        if self._num_params["mdot_gas"] is not None and self._comp_params["Y_gas"] is not None:
            for comp in ("H2", "air"):
                X_comp = self._comp_params[f"X_{comp}"]
                if TYPE_CHECKING:
                    assert X_comp is not None  # X_air and X_H2 have default values so can never be set to None

                Y_in_stream = sum(Y for sp, Y in self["Y_gas"].items() if sp in X_comp)
                self._setifnone(f"mdot_{comp}", self["mdot_gas"] * Y_in_stream)

        if self._comp_params["Y_overall"] is not None:
            if self._num_params["mdot_kero"] is not None and (X_kero := self._comp_params["X_kero"]) is not None:
                if (Ykero_in_stream := sum(Y for sp, Y in self["Y_overall"].items() if sp in X_kero)) != 0:
                    self._setifnone("mdot_overall", self["mdot_kero"] / Ykero_in_stream)
            # elifs as we only need to set mdot_total once
            elif self._num_params["mdot_H2"] is not None and (X_H2 := self._comp_params["X_H2"]) is not None:
                if (YH2_in_stream := sum(Y for sp, Y in self["Y_overall"].items() if sp in X_H2)) != 0:
                    self._setifnone("mdot_overall", self["mdot_H2"] / YH2_in_stream)
            elif self._num_params["mdot_air"] is not None and (X_air := self._comp_params["X_air"]) is not None:
                if (Yair_in_stream := sum(Y for sp, Y in self["Y_overall"].items() if sp in X_air)) != 0:
                    self._setifnone("mdot_overall", self["mdot_air"] / Yair_in_stream)
            elif self._num_params["mdot_fuel"] is not None and (X_fuel := self._comp_params["X_fuel"]) is not None:
                Yfuel_in_stream = sum(Y for sp, Y in self["Y_overall"].items() if sp in X_fuel)
                if Yfuel_in_stream != 0:
                    self._setifnone("mdot_overall", self["mdot_fuel"] / Yfuel_in_stream)

        if self._comp_params["Y_fuel"] is not None:
            if self._num_params["mdot_kero"] is not None and (X_kero := self._comp_params["X_kero"]) is not None:
                if (Ykero_in_stream := sum(Y for sp, Y in self["Y_fuel"].items() if sp in X_kero)) != 0:
                    self._setifnone("mdot_fuel", self["mdot_kero"] / Ykero_in_stream)
            elif self._num_params["mdot_H2"] is not None and (X_H2 := self._comp_params["X_H2"]) is not None:
                YH2_in_stream = sum(Y for sp, Y in self["Y_fuel"].items() if sp in X_H2)
                if YH2_in_stream != 0:
                    self._setifnone("mdot_fuel", self["mdot_H2"] / YH2_in_stream)

        if self._comp_params["Y_gas"] is not None:
            if self._num_params["mdot_H2"] is not None and (X_H2 := self._comp_params["X_H2"]) is not None:
                if (YH2_in_stream := sum(Y for sp, Y in self["Y_gas"].items() if sp in X_H2)) != 0:
                    self._setifnone("mdot_gas", self["mdot_H2"] / YH2_in_stream)
            elif self._num_params["mdot_air"] is not None and (X_air := self._comp_params["X_air"]) is not None:
                Yair_in_stream = sum(Y for sp, Y in self["Y_gas"].items() if sp in X_air)
                if Yair_in_stream != 0:
                    self._setifnone("mdot_gas", self["mdot_air"] / Yair_in_stream)

        if self._comp_params["Y_premix"] is not None:
            if self._num_params["mdot_H2"] is not None and (X_H2 := self._comp_params["X_H2"]) is not None:
                if (YH2_in_stream := sum(Y for sp, Y in self["Y_premix"].items() if sp in X_H2)) != 0:
                    self._setifnone("mdot_premix", self["mdot_H2"] / YH2_in_stream)
            elif self._num_params["mdot_swirl_air"] is not None and (X_air := self._comp_params["X_air"]) is not None:
                Yair_in_stream = sum(Y for sp, Y in self["Y_premix"].items() if sp in X_air)
                if Yair_in_stream != 0:
                    self._setifnone("mdot_premix", self["mdot_swirl_air"] / Yair_in_stream)

        self._cross_update_air_flows()  # should do this whenever any air-related flow is changed

    def _calc_liq_params(self) -> None:
        """
        Calculate the liquid parameters based on the initial parameters.
        """
        if self.h2_only:
            return  # no liquid params to calculate

        if self._num_params["dP_kero_inj"] is None and self._num_params["mdot_kero"] is not None:
            # csv data is in mf[g/h] vs dP[MPa], so we need to convert mf from kg/s and dP to Pa
            self._setifnone(
                "dP_kero_inj", fit_data.pchip_from_exp_csv(self["mdot_kero"] * 3600 * 1000, "dP_mf.csv") * 1e6
            )

        common_required = ("mdot_kero", "T_kero", "T_air", "P")

        if self._num_params["SMD_kero_inj"] is None and not any(
            self._num_params[v] is None for v in (*common_required, "dP_kero_inj")
        ):
            self._setifnone(
                "SMD_kero_inj",
                spray_tools.lefebvre_simplex_SMD(
                    self["mdot_kero"],
                    self["dP_kero_inj"],
                    T=self["T_kero"],
                    T_air=self["T_air"],
                    P_air=self["P"],
                    fluid=self.fluid_for_coolprop,
                ),
            )

        if self._num_params["dP_kero_inj"] is None and not any(
            self._num_params[v] is None for v in (*common_required, "SMD_kero_inj")
        ):
            self._setifnone(
                "dP_kero_inj",
                spray_tools.dP_from_SMD_lefebvre(
                    self["SMD_kero_inj"],
                    self["mdot_kero"],
                    T=self["T_kero"],
                    T_air=self["T_air"],
                    P_air=self["P"],
                    fluid=self.fluid_for_coolprop,
                ),
            )

    # not realistic to statically type check the argument types of chemtools_func so use ... and ignore explicit any
    def _run_chemtools[T](self, chemtools_func: Callable[..., T], *arg_keys: AllParamsKeys) -> T | None:  # type: ignore[explicit-any]
        """
        Run a chemtools function with the current parameters as arguments.

        Parameters
        ----------
        chemtools_func : Callable
            The chemtools function to run. Must accept the parameters in arg_keys as keyword arguments.
        *arg_keys : str
            The keys of the parameters to pass to the chemtools function.
            These should correspond to both the argument name in the chemtools function
            and the key to the parameter within this class.

        Returns
        -------
        The result of the chemtools function, or None if any of the required parameters is None.
        """
        key_val_pairs = {key: self._getitem_or_none(key) for key in arg_keys}
        if any(v is None for v in key_val_pairs.values()):
            # if the value is already None, self.setifnone replaces None with None.
            # If there is a value, this return is ignored anyways
            return None

        # do not raise an error if kero is missing when required
        # error message will not be very helpful => if it is a problem, some values will not be calculatable,
        # or there will be a mismatch, and this class's errors will explain better!
        return chemtools_func(**key_val_pairs, gas=self.gas, kero=self.kero, air=self.air, error_no_kero=False)

    @overload
    def _setifnone(self, keys: str, values: ParamTypes) -> None: ...
    @overload
    def _setifnone(self, keys: list[str], values: Iterable[ParamTypes]) -> None: ...

    def _setifnone(self, keys: str | list[str], values: ParamTypes | Iterable[ParamTypes]) -> None:
        """
        If the key is not in the dictionary or if the value is None, set it to the value.

        Parameters
        ---------
        keys : str or list of str
            The key(s) to set. Can be a list of keys or just one.
            Note that for multiple keys, it must be a list!
            Other iterables (e.g. tuples) may be hashable and thus used as a single key
        values
            The value(s) to set. Must be a list or other iterable if key is a list
        """

        if isinstance(keys, list):
            if not isinstance(values, Iterable) or isinstance(values, Mapping):
                raise TypeError("If keys is a list, values must be an iterable as well (dicts not allowed)")
            zipobj: zip[tuple[str, ParamTypes]] = zip(keys, values, strict=True)
            for key, value in zipobj:
                self._setifnone(key, value)
        else:
            if isinstance(values, Iterable) and not isinstance(values, Mapping):
                raise TypeError("If keys is a single key, values must be a single value (not an iterable)")
            if isinstance(values, Mapping) and not is_mapping_str_float(values):
                err_msg = (
                    "If values is a dict, all keys must be strings and all values must be numbers (int or float). "
                    f"Got {values} instead."
                )
                raise TypeError(err_msg)

            key, value = keys, values  # rename for clarity
            if key in self:
                # __setitem__ will take care of invalid values
                if self._getitem_or_none(key) is None and value is not None:
                    self[key] = value
            else:
                raise KeyError(key)

    def _setifnone_from_chemtools[**P](
        self, keys: str, chemtools_fc: Callable[P, ParamTypes], *arg_keys: AllParamsKeys
    ) -> None:
        """
        Run a chemtools function with the current parameters as arguments, and set the result if it is not None.

        Parameters
        ----------
        chemtools_fc : (...) -> float or Mapping[str, float]
            The chemtools function to run. Must accept the parameters in arg_keys as keyword arguments.
        *arg_keys : str
            The keys of the parameters to pass to the chemtools function.
        """
        if self._getitem_or_none(keys) is not None:
            return  # key already has value, no need to run chemtools_func
        self._setifnone(keys, self._run_chemtools(chemtools_fc, *arg_keys))

    def _missing_params_error(self) -> ValueError:
        """
        Raise a ValueError with the missing parameters.
        """
        all_missing_params = {p for p, v in self.items() if v is None and not (self.h2_only and p in self.kero_params)}
        err_msg = (
            "Please ensure your input fully describes the input flow."
            f" The following parameter(s) could not be computed: {', '.join(all_missing_params)}."
        )

        return ValueError(err_msg)

    # _getitem_or_none can return None if the value is None
    # __getitem__ (i.e. self[k]) calls _getitem_or_none and raises ValueError if the value is None
    @overload
    def _getitem_or_none(self, key: NumParamsKeys) -> float | None: ...
    @overload
    def _getitem_or_none(self, key: CompParamsKeys) -> Mapping[str, float] | None: ...
    @overload
    def _getitem_or_none(self, key: str) -> ParamTypes: ...

    def _getitem_or_none(self, key: str) -> ParamTypes:
        """
        Get the value of a parameter, or None if it has not been calculated yet.
        """
        if key in self._num_params:
            return self._num_params[key]
        if key in self._comp_params:
            return self._comp_params[key]

        raise KeyError(key)

    @overload
    def __getitem__(self, key: NumParamsKeys) -> float: ...
    @overload
    def __getitem__(self, key: CompParamsKeys) -> Mapping[str, float]: ...
    @overload
    def __getitem__(self, key: str) -> FinalParamTypes: ...

    def __getitem__(self, key: str) -> FinalParamTypes:
        value = self._getitem_or_none(key)
        if value is None:
            err_msg = f"Value for {key} has not been calculated (yet)."
            if self.h2_only and key in self.kero_params:
                err_msg += (
                    " This may be due to the key being a kerosene-specific parameter, "
                    "which is not calculated for hydrogen only cases."
                )

            raise ValueError(err_msg)

        return value

    def __setitem__(self, key: str, value: FinalParamTypes) -> None:
        if self.fully_calculated:
            raise RuntimeError("Cannot set item after full parameters have been calculated")

        if key in self._num_params:
            # the isinstance(dict) check is to avoid a subclass of both np.number and dict
            # in reality, that subclass would crash, but ty does not seem to know that
            if isinstance(value, Mapping) or not isinstance(value, number_types.AllNumbers):
                raise TypeError(f"Value for {key} must be a float")
            self._num_params[key] = value
        elif key in self._comp_params:
            if not isinstance(value, Mapping):
                raise TypeError(f"Value for {key} must be a mapping")
            if not all(isinstance(v, number_types.AllNumbers) for v in value.values()):
                raise TypeError(f"All values in the dict for {key} must be numbers (int or float)")
            self._comp_params[key] = value
        else:
            raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return key in self._num_params or key in self._comp_params

    def __iter__(self) -> Iterator[str]:
        for key in self._num_params:
            yield key
        for key in self._comp_params:
            yield key

    @overload
    def get(self, key: NumParamsKeys, default: None = ...) -> float | None: ...
    @overload
    def get[T](self, key: NumParamsKeys, default: T) -> float | T: ...
    @overload
    def get(self, key: CompParamsKeys, default: None = ...) -> Mapping[str, float] | None: ...
    @overload
    def get[T](self, key: CompParamsKeys, default: T) -> Mapping[str, float] | T: ...
    @overload
    def get(self, key: str, default: None = ...) -> FinalParamTypes | None: ...
    @overload
    def get[T](self, key: str, default: T) -> FinalParamTypes | T: ...

    def get[T](self, key: str, default: T | None = None) -> FinalParamTypes | T | None:
        """
        Get the value of a parameter, or the default value if it has not been calculated yet.
        """
        try:
            return self[key]
        except KeyError, ValueError:
            return default

    def items(self) -> Iterable[tuple[str, ParamTypes]]:
        """
        Return a dict.items()-like view of the parameters.
        """
        return (self._num_params | self._comp_params).items()

    def values(self) -> Iterable[ParamTypes]:
        """
        Return a dict.values()-like view of the parameters.
        """
        return (self._num_params | self._comp_params).values()

    def keys(self) -> Iterable[str]:
        """
        Return a dict.keys()-like view of the parameters.
        """
        return (self._num_params | self._comp_params).keys()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CRN_inlet_params):
            return NotImplemented
        return self._num_params == other._num_params and self._comp_params == other._comp_params

    @override
    def __hash__(self) -> int:
        return hash(make_hashable_recursive(self._num_params | self._comp_params))

    # note that this is not a deep copy, so especially the (mutable) composition variables are not copied
    # this is for performance gains, and should generally not be an issue as the dicts themselves should not be modified
    # only changed to new dicts possibly
    def copy(self) -> Self:
        """
        Return a copy of the object.
        """
        # other initial parameters will be automatically copied
        return self.__class__(self, h2_only=self.h2_only)

    def __copy__(self) -> Self:
        return self.copy()
