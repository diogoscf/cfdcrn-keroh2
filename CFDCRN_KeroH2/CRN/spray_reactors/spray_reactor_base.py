from __future__ import annotations

import itertools
import math
import weakref
from abc import ABC, abstractmethod
from typing import ClassVar, Final, Self, TypedDict, TypeGuard, Unpack, final  # override at runtime

import cantera as ct

from CFDCRN_KeroH2.chem.liquid_fuel import LiquidFuelProperties, jp5_props
from CFDCRN_KeroH2.util import (
    cache_keepsignature,
    config,
    profile_keepsignature,
    spray_tools,
)

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    # avoid circular import
    from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_connectors import SprayInjector, SprayReactorConnector
    from CFDCRN_KeroH2.util.types import Float1DArr, MutSeqOrMemView, ctReactorKwargs

_STATE_VARS_PER_SPRAY: Final = 3  # number of state variables per spray bin (e.g. T_liquid, m_liquid, r_droplet)


class SprayPropertiesBase(ABC):
    """
    Class representing the properties of the spray in a reactor
    This is an abstract base class defining the base methods, it must be subclassed.

    Attributes
    ----------
    spray_init_params : tuple of (3) floats
        Initial spray parameters. Tuple of 3 floats, representing (T_liquid, m_liquid, r_droplet) in SI units.
    fuel_props : LiquidFuelProperties
        Properties of the fuel
    var_names : tuple[str, str, str]
        Names of the state variables (e.g. "T_liquid", "m_liquid", "r_droplet")
    relative_factors : tuple[float, float, float]
        Factors to convert from state variables to SI units (e.g. K, kg, m)
    Tl_init: float
        Initial liquid temperature (K). Useful when the energy equation is disabled.
    parent_reactor : SprayReactorBase
        The reactor instance using this spray properties instance.

    idx: int
        Index of the spray bin in the reactor (if applicable).
        Default is -1 (not applicable).
    on: bool
        Whether the spray bin is active.
        True by default.
    """

    _r_droplet_conv: float = 1e-3  # conversion factor from m to mm
    relative_factors: tuple[float, float, float]
    var_names: tuple[str, str, str]
    fuel_props: LiquidFuelProperties
    Tl_init: float  # used if the energy equation is disabled

    _state: tuple[float, float, float]  # stored state

    # these attributes are only relevant if used as a spray bin in a reactor
    idx: int = -1
    _spray_on: bool = True

    def __init__(
        self,
        spray_init_params: tuple[float, float, float],
        fuel_props: LiquidFuelProperties,
        parent_reactor: SprayReactorBase,
        *,
        relative_factors: tuple[float | None, float | None, float | None] = (None, None, None),
        radius_cutoff: float | None = None,
        mliq_cutoff: float | None = None,
        neg_tol: float | None = None,
    ):
        """
        Initialize the spray properties.

        Parameters
        ----------
        spray_init_params : tuple of (3) floats
            Initial spray parameters. Represents (T_liquid, m_liquid, r_droplet) in SI units.
        fuel_props : LiquidFuelProperties
            Properties of the fuel used in the spray.
        parent_reactor : SprayReactorBase
            The reactor instance using this spray properties instance.

        Other Parameters
        ----------------
        radius_cutoff : float, optional
            Cutoff for droplet radius.
            If the droplet radius is below this value, the spray is considered to have evaporated completely.
            By default, uses `config.SPRAY_REACTOR_RADIUS_CUTOFF`.
        mliq_cutoff : float, optional
            Cutoff for liquid mass.
            If the liquid mass is below this value, the spray is considered to have evaporated completely.
            By default, uses `config.SPRAY_REACTOR_MLIQ_CUTOFF`.
        neg_tol : float, optional
            Tolerance for negative values. Values down to this small negative value are considered to be zero.
            Values further negative than this will raise an error.
            By default, uses `config.SPRAY_REACTOR_NEG_TOL`.
        """
        self.spray_init_params = spray_init_params
        self.fuel_props = fuel_props
        # weakref to avoid circular reference that means the lru_cache objects keep objects alive forever
        self.parent_reactor = weakref.ref(parent_reactor)

        self._radius_cutoff: Final = radius_cutoff if radius_cutoff is not None else config.SPRAY_REACTOR_RADIUS_CUTOFF
        self._mliq_cutoff: Final = mliq_cutoff if mliq_cutoff is not None else config.SPRAY_REACTOR_MLIQ_CUTOFF
        self._neg_tol: Final = neg_tol if neg_tol is not None else config.SPRAY_REACTOR_NEG_TOL
        self._permissive_neg: Final = config.SPRAY_REACTOR_PERMISSIVENEG

        default_relative_factors = self._get_default_relative_factors()
        self.relative_factors = (
            relative_factors[0] or default_relative_factors[0],
            relative_factors[1] or default_relative_factors[1],
            relative_factors[2] or default_relative_factors[2],
        )

        self.set_state_from_Tmr(*self.spray_init_params)  # set the state from the initial parameters

        if math.isclose(self.spray_init_params[0], -1.0):  # inactive bin -> likely a re-start with bin off already
            self.on = False

    @abstractmethod
    def set_state_from_Tmr(self, Tl_init: float, ml_init: float, rd_init: float) -> None:
        """
        Set the state of the spray from the initial parameters.
        Should also set relative factors if needed.
        Must be implemented in a subclass.
        """
        ...

    _unmodified_relative_factors: ClassVar[tuple[float, float, float]] = (1.0, 1.0, 1.0)
    """For subclasses that do not modify the relative factors."""

    def _get_default_relative_factors(self) -> tuple[float, float, float]:
        """
        Get the default relative factors for the spray properties.

        This is a method rather than a variable, as it is expected that subclasses may use `config` and want the value
        at class initialisation time rather than at module import time.
        """
        return self._unmodified_relative_factors

    @abstractmethod
    def _set_state(self, value: tuple[float, float, float]) -> None:
        """
        Sets the current state of the spray.
        Must be implemented in a subclass.
        """
        ...

    @property
    def state(self) -> tuple[float, float, float]:
        """Current state of the spray."""
        return self._state

    @state.setter
    def state(self, value: tuple[float, float, float]) -> None:
        self._set_state(value)

    def state_SI(self) -> tuple[float, float, float]:
        """
        Returns the state in SI units.
        Note that the meaning of the state variables may vary between subclasses.

        Returns
        -------
        tuple of float (length 3)
            The state in SI units. The meaning of each variable is subclass-dependent.
            An example may be (T_liquid, m_liquid, r_droplet), in SI units (K, kg, m).
        """
        state, factors = self._state, self.relative_factors
        return (state[0] * factors[0], state[1] * factors[1], state[2] * factors[2])

    def _set_state_to_zero(self) -> None:
        """
        Reset the state of the spray to zero.
        This is useful when the spray has evaporated completely.
        """
        # set T to 300 (rel T = 1.0) for numerical stability
        self.state = (1.0, 0.0, 0.0)

    @property
    def on(self) -> bool:
        """Whether the spray bin is active (on)."""
        return self._spray_on

    @on.setter
    def on(self, value: bool) -> None:
        if value == self._spray_on:
            return  # no need to change anything
        self._spray_on = value

        if value:  # has been changed from False to True => set back to initial state
            if math.isclose(self.spray_init_params[0], -1.0):  # inactive bin -> likely a re-start with bin off already
                err_msg = (
                    "Cannot activate a spray bin that was initialized as inactive!"
                    f"Initial parameters: {self.spray_init_params}"
                )
                raise ValueError(err_msg)
            self.set_state_from_Tmr(*self.spray_init_params)
        else:
            self._set_state_to_zero()

    # _state serves as a cache key
    @abstractmethod
    def _get_T_liq(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the temperature of the liquid fuel [K].
        Must be implemented in a subclass.

        Given how frequently this is used, it is recommended to cache the value in a subclass,
        possibly using @cache_keepsignature.
        """
        ...

    @abstractmethod
    def _get_m_liq(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the mass of the liquid fuel [kg].
        Must be implemented in a subclass.

        Given how frequently this is used, it is recommended to cache the value in a subclass,
        possibly using @cache_keepsignature.
        """
        ...

    @abstractmethod
    def _get_r_droplet(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the radius of a droplet [m].
        Must be implemented in a subclass.

        Given how frequently this is used, it is recommended to cache the value in a subclass,
        possibly using @cache_keepsignature.
        """
        ...

    @abstractmethod
    def _get_N_droplets(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the number of droplets in the spray.
        Must be implemented in a subclass.

        Given how frequently this is used, it is recommended to cache the value in a subclass,
        possibly using @cache_keepsignature.
        """
        ...

    @property
    def m_liquid(self) -> float:
        """The total mass of liquid fuel [kg] at the current state."""
        return self._get_m_liq(self._state)

    @property
    def T_liquid(self) -> float:
        """The temperature of the liquid [K] at the current state."""
        return self._get_T_liq(self._state)

    @property
    def r_droplet(self) -> float:
        """The radius of a droplet [m] at the current state."""
        return self._get_r_droplet(self._state)

    @property
    def N_droplets(self) -> float:
        """The number of droplets in the spray at the current state."""
        return self._get_N_droplets(self._state)

    def Tmr(self) -> tuple[float, float, float]:
        """Current state of the spray in SI units (T_liquid, m_liquid, r_droplet)."""
        return (self.T_liquid, self.m_liquid, self.r_droplet)

    @cache_keepsignature  # _state serves as a cache key
    def _get_Lv(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the latent heat of vaporization of the fuel at the liquid temperature [J/kg]
        """
        return self.fuel_props.Lv(self.T_liquid)

    @cache_keepsignature  # _state serves as a cache key
    def _get_cp_l(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the specific heat capacity of the liquid fuel at the liquid temperature [J/kg/K]
        """
        return self.fuel_props.cp_liq(self.T_liquid)

    @cache_keepsignature  # _state serves as a cache key
    def _get_rho_l(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the density of the liquid fuel at the liquid temperature [kg/m^3]
        """
        return self.fuel_props.rho_liq(self.T_liquid)

    _4thirdspi: Final = 4 / 3 * math.pi  # we call this a lot so worth it

    @cache_keepsignature  # _state serves as a cache key
    def _get_m_droplet(self, _state: tuple[float, float, float]) -> float:
        """
        Returns the mass of a single droplet [kg]
        """
        return self.rho_l * self._4thirdspi * self.r_droplet**3

    @property
    @final  # subclass should override _get_Lv, not this property
    def Lv(self) -> float:
        """Latent heat of vaporization of the fuel [J/kg] at the current state."""
        return self._get_Lv(self._state)

    @property
    @final  # subclass should override _get_cp_l, not this property
    def cp_l(self) -> float:
        """Specific heat capacity (cp) of the liquid fuel [J/kg/K] at the current state."""
        return self._get_cp_l(self._state)

    @property
    @final  # subclass should override _get_rho_l, not this property
    def rho_l(self) -> float:
        """Liquid density [kg/m3] at the current state."""
        return self._get_rho_l(self._state)

    @property
    @final  # subclass should override _get_m_droplet, not this property
    def m_droplet(self) -> float:
        """Mass of a single droplet [kg] at the current state."""
        return self._get_m_droplet(self._state)

    def YFs(self, W_gas: float, p_gas: float, T_liquid: float | None = None) -> float:
        """
        Fuel mass fraction at the surface

        Parameters
        ----------
        W_gas : float
            Gas molecular weight (g/mol)
        p_gas : float
            Gas pressure (Pa)

        Returns
        -------
        float
            Fuel mass fraction at surface.
        """
        p_vap = self.fuel_props.p_vap(T_liquid or self.T_liquid)

        if math.isclose(p_vap, 0.0):
            return 0.0
        if p_vap >= p_gas:  # YFs would be > 1 otherwise!!
            return 1.0

        return 1.0 / (1.0 + (W_gas / self.fuel_props.WF) * (p_gas / p_vap - 1.0))

    def _err_msg(self, base_msg: str) -> str:
        """
        Return a formatted error message including the reactor name.

        Parameters
        ----------
        base_msg : str
            The base error message to format.

        Returns
        -------
        str
            The formatted error message including the reactor name.
        """
        parent_reactor = self.parent_reactor()
        parent_reactor_name = parent_reactor.name if parent_reactor is not None else "[unknown reactor]"
        return f"{self.__class__.__name__} (reactor: '{parent_reactor_name}'): " + base_msg


class SprayReactorLiquidPhase:
    """
    A class representing the liquid phase of a spray reactor,
    which is a collection of spray property objects (one per spray 'bin').
    """

    def __init__(
        self,
        N_bins: int,
        *,
        fuel_props: LiquidFuelProperties,
        parent_reactor: SprayReactorBase,
        spray_bin_class: type[SprayPropertiesBase],
        spray_init_params: tuple[float, ...],
        **spray_properties_kwargs: Unpack[SprayPropertiesKwargs],
    ):
        self.N_bins: Final = N_bins
        self.parent_reactor: Final = parent_reactor
        self.fuel_props: Final = fuel_props

        init_params_per_bin = self._init_params_per_bin(spray_init_params)

        self.all_spray_bins: Final = tuple(
            self._create_bin_with_idx(
                spray_bin_class=spray_bin_class,
                bin_idx=i,
                spray_init_params=init_params_per_bin[i],
                **spray_properties_kwargs,
            )
            for i in range(N_bins)
        )

        self.all_var_names: Final = tuple(
            f"{s.var_names[vi]}_bin{s.idx}" for s in self.all_spray_bins for vi in range(_STATE_VARS_PER_SPRAY)
        )

        self._update_active_bins()  # initialize active_spray_bins, var_names and relative_factors

    def _create_bin_with_idx(
        self,
        spray_bin_class: type[SprayPropertiesBase],
        bin_idx: int,
        spray_init_params: tuple[float, float, float],
        **spray_properties_kwargs: Unpack[SprayPropertiesKwargs],
    ) -> SprayPropertiesBase:
        sb = spray_bin_class(
            fuel_props=self.fuel_props,
            parent_reactor=self.parent_reactor,
            spray_init_params=spray_init_params,
            **spray_properties_kwargs,
        )
        sb.idx = bin_idx

        return sb

    def _init_params_per_bin(self, spray_init_params: tuple[float, ...]) -> tuple[tuple[float, float, float], ...]:
        """
        Split the spray_init_params into a tuple of tuples, one per bin.

        Parameters
        ----------
        spray_init_params : tuple of float
            The initial spray parameters for all bins.
            The length should be either 3 (total parameters for all bins => mass divided by N_bins)
            or `3 * N_bins` (specific parameters for each bin).

        Returns
        -------
        tuple[tuple[float, ...], ...]
            A tuple of tuples, where each inner tuple contains the initial spray parameters for a single bin.
        """
        if len(spray_init_params) == _STATE_VARS_PER_SPRAY:
            # initial radius per bin is determined by Rosin-Rammler distribution, and mass is divided equally among bins
            rr_dist = spray_tools.split_equal_bins(self.N_bins, spray_init_params[2] * 2.0, q=config.DEFAULT_RR_Q)
            return tuple((spray_init_params[0], spray_init_params[1] / self.N_bins, rrb.radius_SMD) for rrb in rr_dist)

        if len(spray_init_params) != _STATE_VARS_PER_SPRAY * self.N_bins:
            raise ValueError(
                f"Expected spray_init_params to have length {_STATE_VARS_PER_SPRAY} (for all bins) "
                f"or {_STATE_VARS_PER_SPRAY * self.N_bins} (for each bin), "
                f"but got {len(spray_init_params)}"
            )

        # the following could be done inline with comprehension, but then type checker cannot tell length of tuples
        all_params = []
        for i in range(self.N_bins):
            params_for_bin = spray_init_params[i * _STATE_VARS_PER_SPRAY : (i + 1) * _STATE_VARS_PER_SPRAY]
            if TYPE_CHECKING:
                assert len(params_for_bin) == _STATE_VARS_PER_SPRAY  # type checker cannot infer length otherwise
            all_params.append(params_for_bin)
        return tuple(all_params)

    def activate_or_deactivate_bin(self, bin_idx: int, *, activate: bool | None = None) -> None:
        """
        Activate or deactivate a spray bin in the reactor.

        Note that the associated reactor should also be reinitialised after this function is called,
        to reflect the updated number of variables.
        That can be done by running `initialize()` on the reactor network it is in (`reinitalize()` is insufficient).

        Parameters
        ----------
        bin_idx : int
            Index of the spray bin to activate or deactivate.
        activate : bool, optional
            If True, activate the bin. If False, deactivate the bin.
            By default, toggle the current state.
        """
        spray_bin = self.all_spray_bins[bin_idx]
        activate = (not spray_bin.on) if activate is None else activate  # change if not specified
        spray_bin.on = activate

        self._update_active_bins()  # update active_spray_bins, var_names and relative_factors

    def _update_active_bins(self) -> None:
        """
        Update the active spray bins and the corresponding variable names and relative factors.
        This should be called whenever the `on` status of any spray bin changes.
        """
        self.active_spray_bins = [s for s in self.all_spray_bins if s.on]
        self.inactive_spray_bins = [s for s in self.all_spray_bins if not s.on]

        # need to repeat the spray bin 3x for each of the state variables
        rep_sbs = itertools.chain(*(itertools.repeat(sb, _STATE_VARS_PER_SPRAY) for sb in self.all_spray_bins))
        self.var_names = tuple(name for (sb, name) in zip(rep_sbs, self.all_var_names, strict=True) if sb.on)
        self.relative_factors = tuple(f for s in self.active_spray_bins for f in s.relative_factors)

    def state_iter(self) -> Iterator[float]:
        """Current state of the liquid phase (iterator concatenating individual spray states)."""
        for sb in self.active_spray_bins:
            yield from sb.state

    @property
    def state(self) -> tuple[float, ...]:
        """Current state of the liquid phase."""
        return tuple(self.state_iter())

    @state.setter
    def state(self, new_state: Iterable[float]) -> None:
        state_per_bin = itertools.batched(new_state, _STATE_VARS_PER_SPRAY, strict=True)
        for sb in self.active_spray_bins:
            sb.state = next(state_per_bin)

    def _fullstate_as_Tmr_iter(self, *, return_init_for_inactive: bool = False) -> Iterator[float]:
        for sb in self.all_spray_bins:
            if not sb.on and return_init_for_inactive:
                yield from sb.spray_init_params
            else:
                yield from sb.Tmr()

    def fullstate_as_Tmr(self, *, return_init_for_inactive: bool = False) -> tuple[float, ...]:
        """
        Current state of the liquid phase in SI units (tuple concatenating individual spray states).
        Here, the state is represented as `T_liquid`, `m_liquid`, and `r_droplet` for each spray bin.
        Note that this includes inactive spray bins!

        Parameters
        ----------
        return_init_for_inactive : bool, default False
            If True, the state of inactive spray bins will be returned as their initial state.
            If False, the state of inactive spray bins will be returned as their current state (likely zeroed out).
            Default is False.

        Returns
        -------
        tuple of float
            The current state of the liquid phase in SI units, concatenated for all spray bins.
            Each bin contributes 3 values: `T_liquid`, `m_liquid`, and `r_droplet`, in SI units.
        """
        return tuple(self._fullstate_as_Tmr_iter(return_init_for_inactive=return_init_for_inactive))

    def fullstate_with_onoff(self) -> tuple[float, ...]:
        """
        Current state of the liquid phase in SI units (tuple concatenating individual spray states).
        Here, the state is represented as `T_liquid`, `m_liquid`, and `r_droplet` for each spray bin.
        Note that this includes inactive spray bins, which will have their state set to (-1.0, -1.0, -1.0).
        This is such that the state can be saved in a solution array and later restored.
        """
        return tuple(itertools.chain(*(sb.Tmr() if sb.on else (-1.0, -1.0, -1.0) for sb in self.all_spray_bins)))

    def restore_fullstate(self, fullstate: Sequence[float] | Float1DArr) -> None:
        """
        Restore the state of the liquid phase from a fullstate tuple.
        This is the inverse of `fullstate_with_onoff()`.
        """
        for i, sb in enumerate(self.all_spray_bins):
            bin_state: tuple[float, ...] = tuple(fullstate[_STATE_VARS_PER_SPRAY * i : _STATE_VARS_PER_SPRAY * (i + 1)])
            if TYPE_CHECKING:
                assert len(bin_state) == _STATE_VARS_PER_SPRAY  # type checker cannot infer length otherwise
            if math.isclose(bin_state[0], -1.0):  # inactive bin
                sb.on = False
            else:
                sb.on = True
                sb.set_state_from_Tmr(*bin_state)  # set the state from the Tmr values
        self._update_active_bins()

    @property
    def mliq_tot(self) -> float:
        """Total mass of liquid fuel in the spray reactor [kg]."""
        return sum(sb.m_liquid for sb in self.active_spray_bins)

    @property
    def r_droplet_smd(self) -> float:
        """Sauter Mean radius (SMD/2) of the droplets in the spray reactor [m]."""
        numerator = 0.0
        denominator = 0.0
        # SMD value = sum(D_i^3 * n_i) / sum(D_i^2 * n_i)
        for sb in self.active_spray_bins:
            r, n = sb.r_droplet, sb.N_droplets
            numerator += r**3 * n
            denominator += r**2 * n
        return numerator / denominator if denominator > 0.0 else 0.0

    @property
    def N_active_bins(self) -> int:
        """Number of active spray bins in the reactor."""
        return len(self.active_spray_bins)

    @property
    def T_liq_avg(self) -> float:
        """Average liquid temperature in the spray reactor [K]."""
        return sum(sb.T_liquid * sb.m_liquid for sb in self.active_spray_bins) / self.mliq_tot

    def all_on(self) -> bool:
        """Check if all spray bins are active (on)."""
        return self.N_active_bins == self.N_bins

    def bin_by_idx(self, idx: int) -> SprayPropertiesBase:
        """Get a spray bin by its index. Does not check if the bin is active or not."""
        return self.all_spray_bins[idx]


if TYPE_CHECKING:

    class SprayReactorKwargs(ctReactorKwargs, TypedDict, total=False):
        N_spray_bins: int
        spray_init_params: tuple[float, ...]
        fuel_props: LiquidFuelProperties
        T_max: float
        radius_cutoff: float
        mliq_cutoff: float

    class SprayPropertiesKwargs(TypedDict, total=False):
        radius_cutoff: float | None
        mliq_cutoff: float | None
        neg_tol: float | None
        relative_factors: tuple[float | None, float | None, float | None]


class SprayReactorBase(ABC, ct.ExtensibleIdealGasReactor):
    """
    Spray reactor within a liquid-gas CRN.
    This is an abstract base class defining the base methods, it must be subclassed.

    Attributes
    ----------
    spray : SprayPropertiesBase
        An object representing the state of the spray (liquid phase) within the reactor.
        The exact formulation of the state can vary, but it is composed of 3 state variables,
        such as liquid temperature, droplet radius, and number of droplets - or any equivalent formulation.
    fuel_props : LiquidFuelProperties
        Properties of the fuel used in the spray.

    spray_inlets : list of SprayReactorConnector or SprayInjector
        List of spray inlets to the reactor.
    spray_outlets : list of SprayReactorConnector
        List of spray outlets from the reactor.

    spray_on : list of bool
        Whether the spray is active in the reactor, per bin.
        If False, that bin is considered to have no spray, and the liquid phase equations are not evaluated.
        True by default, generally only turned off during iteration if converging towards no spray in reactor.
    """

    __dict__: dict[str, object]
    spray: SprayReactorLiquidPhase
    spray_idxs: tuple[int, ...]
    spray_bin_class: ClassVar[type[SprayPropertiesBase]]

    type: ClassVar = "SprayReactorBase"

    def __init__(
        self,
        sol_obj: ct.Solution,
        *,
        N_spray_bins: int | None = None,
        fuel_props: LiquidFuelProperties = jp5_props,
        spray_properties_kwargs: SprayPropertiesKwargs | None = None,
        spray_init_params: tuple[float, ...] = config.DEFAULT_SPRAY_PARAMS,
        radius_cutoff: float | None = None,
        mliq_cutoff: float | None = None,
        frozen_spray: bool = False,
        **kwargs: Unpack[ctReactorKwargs],
    ):
        super().__init__(sol_obj, **kwargs)

        # the sol obj actually used by the reactor (self.phase) is a copy, so sol_obj can be used for calculations
        self._sol_obj: Final = sol_obj
        self.fuel_props: Final = fuel_props

        self._gas_phase = self.phase  # accessing reactor.phase of the upstream object is weirdly slow...
        self._fuel_Y = self.fuel_props.Y_fuel  # cache to avoid repeated calls to fuel_props.Y_fuel

        N_spray_bins = N_spray_bins or config.DEFAULT_N_SPRAY_BINS
        if N_spray_bins < 1:
            raise ValueError(f"N_spray_bins must be >= 1, got {N_spray_bins}")

        self.spray = SprayReactorLiquidPhase(
            N_spray_bins,
            fuel_props=fuel_props,
            parent_reactor=self,
            spray_init_params=spray_init_params,
            spray_bin_class=self.spray_bin_class,
            **(spray_properties_kwargs or {}),
        )

        self._P_init: Final = self._gas_phase.P

        self._radius_cutoff: Final = radius_cutoff if radius_cutoff is not None else config.SPRAY_REACTOR_RADIUS_CUTOFF
        self._mliq_cutoff: Final = mliq_cutoff if mliq_cutoff is not None else config.SPRAY_REACTOR_MLIQ_CUTOFF

        self.spray_inlets: list[SprayReactorConnector | SprayInjector] = []
        self.spray_outlets: list[SprayReactorConnector] = []

        self.frozen_spray = frozen_spray

    def after_initialize(self, _: float) -> None:
        self.fuel_comp_keys = tuple(self.fuel_props.X_fuel.keys())  # call tuple to 'freeze' order
        self.fuel_comp_Y_idxs = tuple(self._gas_phase.species_index(k) for k in self.fuel_comp_keys)
        self.fuel_comp_eq_idxs = tuple(self.component_index(k) for k in self.fuel_comp_keys)

        self.m_gas_idx = self.component_index("mass")
        self.T_gas_idx = self.component_index("temperature")

        orig_nvars = self.n_vars
        self.n_vars += _STATE_VARS_PER_SPRAY * self.spray.N_active_bins  # add whatever N_vars is needed

        self.spray_idxs = tuple(range(orig_nvars, self.n_vars))
        # slice objects to easily index the equations/variables per spray bin
        self.spray_idxs_slices = tuple(
            slice(self.spray_idxs[i], self.spray_idxs[i] + _STATE_VARS_PER_SPRAY, 1)
            for i in range(0, len(self.spray_idxs), _STATE_VARS_PER_SPRAY)
        )

        if self.frozen_spray:
            self._calc_frozen_gasphase_effect(real_nvars=orig_nvars)

            # must be done AFTER the above calc as that calc relies on temporarily setting the reactor to unfrozen
            self.n_vars = orig_nvars  # reset n_vars to original value, as we don't want to add spray variables
            self.spray_idxs = ()  # no spray variables
            self.spray_idxs_slices = ()  # no spray variables

    # type of y as passed by Cantera is a memoryview of the underlying array, which is a sort of mutable sequence
    # also allow other mutable sequences for debugging and similar purposes
    def after_get_state(self, y: MutSeqOrMemView[float]) -> None:
        if self.frozen_spray:
            return

        for i, s_val in zip(self.spray_idxs, self.spray.state_iter(), strict=True):
            y[i] = s_val

    def after_update_state(self, y: MutSeqOrMemView[float]) -> None:
        if self.frozen_spray:
            return

        # the state setter accepts any iterable => passing the generator is quicker
        self.spray.state = (y[i] for i in self.spray_idxs)

    def before_component_index(self, name: str) -> int | None:
        try:
            idx = self.spray.var_names.index(name)
            return self.spray_idxs[idx]
        except ValueError, KeyError:
            # name not in spray.var_names or spray_idxs not set (e.g. before initialize or frozen spray)
            return None

    def before_component_name(self, i: int) -> str | None:
        try:
            idx = self.spray_idxs.index(i)
            return self.spray.var_names[idx]
        except ValueError:  # i is not in spray_idxs
            return None

    def after_eval(self, _t: float, LHS: MutSeqOrMemView[float], RHS: MutSeqOrMemView[float]) -> None:
        """
        After evaluation of the reactor, update the mass flow rates of the spray inlets and outlets.

        Parameters
        ----------
        _t : float
            Current time [s] (not currently used)
        LHS : mutable sequence of float
            Left-hand side of the ODE system
        RHS : mutable sequence of float
            Right-hand side of the ODE system
        """
        if self.frozen_spray:
            self._apply_frozen_gasphase_effect(RHS)
            return  # no need to evaluate the spray equations if the spray is frozen

        Yg: Float1DArr
        Tg, Pg, Yg = self._gas_phase.TPY
        mdot_evap_tot, Qdot_in_tot = 0.0, 0.0
        mliq_tot = self.spray.mliq_tot
        Yfuel = self._fuel_Y
        sol_obj = self._sol_obj

        spidx_slices = self.spray_idxs_slices  # only access once
        liqeq_per_bin_fc = self._liq_phase_equations_per_bin  # only access once
        evapd_enthalpy = 0.0

        for sb_idx, spray_bin in enumerate(self.spray.active_spray_bins):
            # cannot use spray_bin.idx as we want the current index of the active spray bins,
            # not the original index of the bin in the reactor
            slice_obj = spidx_slices[sb_idx]
            mdot_evap_bin, Qdot_in_bin, T_liq = liqeq_per_bin_fc(
                spray_bin,
                LHS[slice_obj],
                RHS[slice_obj],
                Tg=Tg,
                Pg=Pg,
                Yg=Yg,
                mliq_tot=mliq_tot,
            )
            mdot_evap_tot += mdot_evap_bin
            Qdot_in_tot += Qdot_in_bin

            if self.energy_enabled:  # no point if energy equation is not enabled => enthalpy would not be used
                sol_obj.TPY = T_liq, Pg, Yfuel  # evaluate properties of evaporated fuel
                evapd_enthalpy += mdot_evap_bin * sol_obj.enthalpy_mass  # enthalpy of evaporated fuel

        self._rescale_RHS(RHS)
        self._effect_on_gas_phase(RHS, mdot_evap_tot, Qdot_in_tot, Yg, evapd_enthalpy)

    @profile_keepsignature
    def _surface_values(self, T_liq: float, Tg: float, _: float, Yg: Float1DArr, Yf_ref: float) -> tuple[float, float]:
        """
        Returns useful surface values for the equation calculation.

        Parameters
        ----------
        T_liq : float
            Liquid temperature [K]
        Tg : float
            Gas temperature [K]
        _: float
            Gas pressure [Pa]. Not currently used, but could be useful in certain implementations
        Yg : Float1DArr
            Gas mass fractions
        Yf_ref : float
            Reference fuel mass fraction at the surface

        Returns
        -------
        YFs : float
            Fuel mass fraction at the surface
        YF_inf : float
            Fuel mass fraction in the gas phase
        cp_s : float
            Specific heat capacity of the mixture at the surface [J/kg/K]
        k_s : float
            Thermal conductivity of the mixture at the surface [W/m/K]
        """
        # reference condition at which to evaluate thermodynamic properties (cp, k, etc.)
        Tref = (2.0 / 3.0) * T_liq + (1.0 / 3.0) * Tg

        # P_init instead of Pg to avoid weird solver behaviour -> Pg will converge to P_init anyways
        sol_obj = self._sol_obj
        sol_obj.TPY = Tref, self._P_init, Yg  # evaluate properties at reference conditions
        cp_g_ref = sol_obj.cp_mass
        k_g_ref = sol_obj.thermal_conductivity

        fuel_props = self.fuel_props
        cp_vap_ref = fuel_props.cp_vap(Tref)
        k_vap_ref = fuel_props.k_vap(Tref)

        cp_s = Yf_ref * cp_vap_ref + (1 - Yf_ref) * cp_g_ref
        k_s = Yf_ref * k_vap_ref + (1 - Yf_ref) * k_g_ref

        return cp_s, k_s

    @profile_keepsignature
    def _liq_inlet_flows(self, bin_idx: int) -> Iterator[tuple[float, float, float, float, float]]:
        """
        Calculate the (liquid) inlet flows into the spray reactor.

        This is a generator, as it is expected that the main equation function (`after_eval`)
        will iterate over the inlets and calculate the contributions to the mass and energy balances.

        Parameters
        ----------
        bin_idx : int
            Index of the spray bin for which to calculate the inlet flows.
        spray_obj : SprayPropertiesBase, optional
            The spray object to pass to the inlet `spray_flow` method.
            If not provided, determined from `bin_idx`.

        Yields
        -------
        tuple of 5 floats
            Values per (liquid) inlet. In order:
            Liquid temperature [K], liquid mass flow [kg/s], droplet radius [m],
            liquid specific heat [J/kg/K], liquid density [kg/m^3]
        """
        # TODO: by calling this with bin_idx we have to iterate over the inlets for each bin, which is not ideal.
        # better would be to somehow iterate once and obtain values per bin after

        # access only once
        radius_cutoff, mliq_cutoff = self._radius_cutoff, self._mliq_cutoff
        fp_cp_fc, fp_rho_fc = self.fuel_props.cp_liq, self.fuel_props.rho_liq

        # If there were many inlets per reactor, it could be better to use numpy arrays
        # but their creation is slow, so for low number of inlets this is much faster
        for inl in self.spray_inlets:
            T, mflow, r = inl.spray_flow(bin_idx)
            if r > radius_cutoff and mflow > mliq_cutoff:  # only consider valid inlets
                yield T, mflow, r, fp_cp_fc(T), fp_rho_fc(T)

    _4pi: Final = 4 * math.pi  # we call this a lot so worth it
    _very_large_number: Final = 1e30  # used to "simulate" infinity

    @profile_keepsignature
    def _evap_lefebvre(
        self,
        spray_obj: SprayPropertiesBase,
        *,
        Tg: float,
        Pg: float,
        Yg: Float1DArr,
        Tl: float | None = None,
        rd: float | None = None,
        Nd: float | None = None,
    ) -> tuple[float, float, float]:
        """
        Returns the evaporation rate and heat transfer rate for the spray in the reactor using Lefebvre's correlation.

        The arguments are most easily obtained from the reactor's phase (e.g. `self.phase.TPY`),
        but are passed to avoid repeated calls to the phase object.

        Parameters
        ----------
        spray_obj : SprayPropertiesBase
            The spray object containing the state of the a spray bin (liquid phase) in the reactor.
        Tg : float
            Gas temperature [K]
        Pg : float
            Gas pressure [Pa]
        Yg : Float1DArr
            Gas mass fractions (with the same order as the reactor's phase)
        T_liquid : float
            Liquid temperature [K]. If not provided, the reactor's spray object will be used.
        r_droplet : float
            Droplet radius [m]. If not provided, the reactor's spray object will be used.
        N_droplets : float
            Number of droplets. If not provided, the reactor's spray object will be used.

        Returns
        -------
        mdot_evap_d : float
            Evaporation rate for one droplet [kg/s]
        mdot_evap_tot : float
            Total evaporation rate in the reactor [kg/s]. Equal to `mdot_evap_d * N_droplets`
        Qdot_in_tot : float
            Total heat transfer rate in the reactor [W]
        """
        T_liquid = Tl if Tl is not None else spray_obj.T_liquid
        r_droplet = rd if rd is not None else spray_obj.r_droplet
        N_droplets = Nd if Nd is not None else spray_obj.N_droplets

        # P_init instead of Pg to avoid weird solver behaviour -> Pg will converge to P_init anyways
        YFs = spray_obj.YFs(self._gas_phase.mean_molecular_weight, self._P_init, T_liquid)
        Yg_flat = Yg.flat
        YF_inf = sum(Yg_flat[i] for i in self.fuel_comp_Y_idxs)  # faster than Yg[self.fuel_comp_Y_idxs].sum()
        Yf_ref = (2.0 / 3.0) * YFs + (1.0 / 3.0) * YF_inf

        cp_s, k_s = self._surface_values(T_liquid, Tg, Pg, Yg, Yf_ref)

        fuel_props = self.fuel_props  # access only once
        T_cr = fuel_props.T_cr

        B: float
        if YFs < 1.0:  # normal case, droplet is below boiling point
            B = (YFs - YF_inf) / (1 - YFs)  # driving force parameter
        elif Tg < T_cr:
            # this means that the droplet is at its boiling point (or higher)
            # normally this should mean T_gas is higher than that, otherwise droplet should cool down
            # if somehow Tg < Tbn, then set B=0 as droplet should cool rather than evaporate
            # here we switch to the other definition of B => BT = cpg(T_inf-Tb)/Lv
            # note that we use T_bn for (T_inf - Tb) BUT Lv(T_liq), since T_liq > T_bn, so Lv(T_liq) < Lv(T_bn)
            Tbn = fuel_props.T_bn
            B = cp_s * (Tg - Tbn) / spray_obj.Lv if Tg >= Tbn else 0.0  # driving force parameter
        else:
            # somehow we are above critical temperature, so Lv is 0
            # not really physical but want to avoid an error
            # in this case, mdot_evap goes to infinity, and Q goes to 0
            # cantera cannot really deal with infinite values, so just return unreasonably large number
            # to be stable numerically, also scale by overshoot
            mdot_droplet = self._very_large_number * (Tg / T_cr)
            return mdot_droplet, mdot_droplet * N_droplets, 0.0

        B = max(B, 0.0)  # avoid negative values of B

        ln1pB = math.log(1 + B)  # used in both evaporation and heat transfer equations
        fourpi_rd_ks = self._4pi * r_droplet * k_s  # used in both evaporation and heat transfer equations
        # evaporation rate (kg/s) - single droplet
        # mdot_d = 4π r_d * (k_s / cp_s) * ln(1 + B)
        mdot_evap_d = fourpi_rd_ks / cp_s * ln1pB

        # heat transfer rate (W) - single droplet
        ln1pB_over_B = ln1pB / B if B > 0.0 else 1.0  # avoid division by zero -> limit goes to 1.0
        # Qdot_in_d = 4π r_d * k_s * (Tg - T_liquid) * ln(1 + B) / B
        Qdot_in_d = fourpi_rd_ks * (Tg - T_liquid) * ln1pB_over_B

        # evaporation rate per droplet (kg/s), total evaporation rate (kg/s), total heat transfer rate (W)
        return mdot_evap_d, mdot_evap_d * N_droplets, Qdot_in_d * N_droplets

    def mvQ(self) -> tuple[list[float], list[float], list[float]]:
        """
        Return the evaporation rate and heat transfer rate for the spray in the reactor.
        Especially useful for post-processing and debugging.

        Returns
        -------
        mdot_evap_d : list of float
            Evaporation rate for one droplet [kg/s], per bin
        mdot_evap_tot : list of float
            Total evaporation rate [kg/s], per bin
        Qdot_in_tot : list of float
            Total heat transfer rate [W], per bin
        """
        if not hasattr(self, "fuel_comp_Y_idxs"):
            raise RuntimeError("SprayReactor must be initialised before attempting to access mvQ")

        Tg, Pg, Yg = self._gas_phase.TPY
        mdot_evap_d: list[float] = []
        mdot_evap_tot: list[float] = []
        Qdot_in_tot: list[float] = []
        for spray in self.spray.active_spray_bins:
            mvd_bin, mv_tot_bin, Q_tot_bin = self._evap_lefebvre(spray, Tg=Tg, Pg=Pg, Yg=Yg)
            mdot_evap_d.append(mvd_bin)
            mdot_evap_tot.append(mv_tot_bin)
            Qdot_in_tot.append(Q_tot_bin)

        return mdot_evap_d, mdot_evap_tot, Qdot_in_tot

    def _rescale_RHS(self, RHS: MutSeqOrMemView[float]) -> None:
        """
        Rescale the RHS of the ODE system to account for the units of the spray variables.

        Parameters
        ----------
        RHS : mutable sequence of float
            Right-hand side of the ODE system
        """
        for idx, factor in zip(self.spray_idxs, self.spray.relative_factors, strict=True):
            RHS[idx] /= factor

    def _effect_on_gas_phase(
        self,
        RHS: MutSeqOrMemView[float],
        mdot_evap_tot: float,
        Qdot_in_tot: float,
        Yg: Float1DArr,
        evapd_enthalpy: float,
    ) -> None:
        # Mass equation
        RHS[self.m_gas_idx] += mdot_evap_tot

        # Species k equation => additional term (Y_k_in_fuel - Yk) * mdot_evap_tot
        # Temperature equation => additional term (-Qdot_in_tot - mdot_evap_tot * sum_k [uk/Wk * Y_k_in_fuel])
        T_sum_term = 0.0
        Y_in_fuel = self._fuel_Y

        # u_part should actually be partial_molar_int_energies_TV but that will only be available from cantera 4.0
        # it is the same as partial_molar_int_energies for IDEAL GAS only, which is OK for here
        u_part = self._gas_phase.partial_molar_int_energies
        MW = self._gas_phase.molecular_weights

        for sp, k_eq, k_Y in zip(self.fuel_comp_keys, self.fuel_comp_eq_idxs, self.fuel_comp_Y_idxs, strict=True):
            Y_sp_in_fuel = Y_in_fuel[sp]
            Yf_in_gas: float = Yg[k_Y]
            RHS[k_eq] += (Y_sp_in_fuel - Yf_in_gas) * mdot_evap_tot  # species k equation
            up_k: float = u_part[k_Y]
            MW_k: float = MW[k_Y]
            T_sum_term += up_k / MW_k * Y_sp_in_fuel

        if self.energy_enabled:
            RHS[self.T_gas_idx] += -Qdot_in_tot - mdot_evap_tot * T_sum_term + evapd_enthalpy  # temperature equation

    def _calc_frozen_gasphase_effect(self, real_nvars: int) -> None:
        self.frozen_spray = False  # temporarily unfreeze to calculate the effect on the gas phase
        fict_LHS, fict_RHS = [0.0] * self.n_vars, [0.0] * self.n_vars
        self.after_eval(0.0, fict_LHS, fict_RHS)  # run the after_eval function to calculate the effect on the gas phase
        self._frozen_gasphase_effect = [
            (i, fict_RHS[i]) for i in range(real_nvars) if not math.isclose(fict_RHS[i], 0.0)
        ]

        self.frozen_spray = True  # re-freeze the spray after calculating the effect on the gas phase

    def _apply_frozen_gasphase_effect(self, RHS: MutSeqOrMemView[float]) -> None:
        for idx, val in self._frozen_gasphase_effect:
            RHS[idx] += val

    def _total_flow_rate(self) -> float:
        """
        Total flow rate (liquid + gaseous) through the reactor. Assumes that the flow rates are balanced (steady-state).
        """
        mflow_gas = sum(o.mass_flow_rate for o in self.outlets)
        mflow_liq = sum(o.mf_liq_tot for o in self.spray_outlets)
        return mflow_gas + mflow_liq

    @property
    def residence_time(self) -> float:
        """
        Residence time in the reactor
        """
        mflow_tot = self._total_flow_rate()
        return (self.mass + self.spray.mliq_tot) / mflow_tot if mflow_tot > 0 else math.inf

    @abstractmethod
    def _liq_phase_equations_per_bin(
        self,
        spray_obj: SprayPropertiesBase,
        LHS: MutSeqOrMemView[float],
        RHS: MutSeqOrMemView[float],
        *,
        Tg: float,
        Pg: float,
        Yg: Float1DArr,
        mliq_tot: float,
    ) -> tuple[float, float, float]:
        """
        Calculate the liquid phase differential equations for a single spray bin.
        Must be implemented in a subclass, where LHS and RHS are modified in-place to account for the
        liquid phase equations.

        Parameters
        ----------
        spray_obj : SprayPropertiesBase
            The spray properties object.

        LHS, RHS : mutable sequence of float or None
            Left- or Right-hand side of the ODE system.
            Should have length 3 (likely a slice of the full LHS/RHS object).

        Tg : float
            Gas temperature [K]
        Pg : float
            Gas pressure [Pa]
        Yg : Float1DArr
            Gas mass fractions (with the same order as the reactor's phase)
        mliq_tot : float
            Total mass of liquid fuel in the spray reactor [kg]

        Returns
        -------
        mdot_evap_tot : float
            Total evaporation rate [kg/s]
        Qdot_in_tot : float
            Total heat transfer (from gas to liquid) [W]
        T_liq : float
            Liquid temperature in the reactor bin [K]
        """
        ...

    @property
    def is_spray_on(self) -> bool:
        return self.spray.N_active_bins > 0

    # Note: TypeGuard and not TypeIs, because if False, it does not mean that the type is not SprayReactorBase
    # However, if True, it does mean that the type is SprayReactorBase
    # (and additionally that at least one bin has spray on)
    @classmethod
    def is_sprayreactor_and_on(cls, potential_spray_reactor: object) -> TypeGuard[Self]:
        """
        Check if the given object is a spray reactor and that spray is on (that is, at least one spray bin is on).

        Parameters
        ----------
        potential_spray_reactor : object
            The object to check.

        Returns
        -------
        bool
            True if the object is a spray reactor and spray is on, False otherwise.
        """
        return isinstance(potential_spray_reactor, cls) and potential_spray_reactor.is_spray_on

    # see explanation for TypeGuard above
    @classmethod
    def is_spray_partly_on(cls, potential_spray_reactor: object) -> TypeGuard[Self]:
        """
        Check if the given object is a spray reactor and any spray bin might be off

        Parameters
        ----------
        potential_spray_reactor : object
            The object to check.

        Returns
        -------
        bool
            True if the object is a spray reactor and any spray bin is off but not all, False otherwise.
        """
        return cls.is_sprayreactor_and_on(potential_spray_reactor) and not potential_spray_reactor.spray.all_on()


class SprayReactorNegativeError(ct.CanteraError):
    """
    Exception raised when the spray reactor state is invalid (e.g. negative mass, temperature, or droplet radius).
    This exception serves to tell the solver which reactors are convering towards a zero or negative state,
    so the layout can be reset to transform the reactor into a non-spray reactor.

    Attributes
    ----------
    spray_obj : SprayPropertiesBase
        The spray object that raised the exception.
    bin_idx : int or None
        If applicable, the index of the spray bin that raised the exception.
    consider_convert : bool, default True
        Whether the solver catching this exception should consider converting the reactor to a non-spray reactor.
        For example, a negative temperature makes no sense and should not result in a non-spray reactor.
        Meanwhile a negative liquid mass simply means there is no spray here,
        and the reactor can (and perhaps should) be converted to a non-spray reactor.
    """

    def __init__(self, *msgs: str, spray_obj: SprayPropertiesBase, consider_convert: bool = True) -> None:
        self.spray_obj = spray_obj
        self.consider_convert = consider_convert
        super().__init__(*msgs)
