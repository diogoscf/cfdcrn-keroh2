from __future__ import annotations

import contextlib
import math
from typing import final  # override at runtime

import cantera as ct
from scipy.interpolate import PchipInterpolator

from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_base import SprayReactorBase
from CFDCRN_KeroH2.util import config, constants, logtools, spray_tools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Final, Protocol, Self, TypeIs

    from CFDCRN_KeroH2.util import types


class SprayInjector:
    """
    Class representing a spray injector in a CRN

    Attributes
    ----------
    mf : float
        Mass flow rate kg/s
    T : float
        Temperature
    rd_m : float
        Droplet radius [m]
    """

    def __init__(
        self,
        reactor: SprayReactorBase,
        mf: float,
        rd_m: float,
        T: float = config.DEFAULT_T_LIQUID,
        *,
        N_spray_bins: int | None = None,
        name: str | None = None,
        q: float | None = None,
    ):
        self.reactor = reactor
        self.reactor.spray_inlets.append(self)

        self.N_spray_bins = N_spray_bins or config.DEFAULT_N_SPRAY_BINS
        self.mf_tot = mf
        self.T = T  # same for all bins
        self.rd_m_SMD = rd_m  # Sauter Mean Radius (SMD/2), if all bins are together

        self.name = name if name is not None else "Spray Injector"
        self.q = q if q is not None else config.DEFAULT_RR_Q

        self._spray_flow_per_bin = self._calc_spray_flow_per_bin()  # calculate the spray flow parameters for each bin

    @classmethod
    def init_from_dP(
        cls,
        reactor: SprayReactorBase,
        mf: float,
        deltaP: float,
        T: float | None = None,
        *,
        T_air: float | None = None,
        P_air: float = constants.P_0,
        fluid: str = "Dodecane",
        N_spray_bins: int | None = None,
        name: str | None = None,
        q: float | None = None,
    ) -> Self:
        """
        Initialize a SprayInjector from a pressure drop across the injector.
        Based on the Lefebvre correlation for SMD in a SIMPLEX atomizer.

        Parameters
        ----------
        reactor : SprayReactor
            The SprayReactor to which the injector is connected.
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
        SprayInjector
            SprayInjector object
        """
        T = T or config.DEFAULT_T_LIQUID
        # divide by 2 to convert diameter to radius
        rd_SMD = spray_tools.lefebvre_simplex_SMD(mf, deltaP, T, T_air=T_air, P_air=P_air, fluid=fluid) / 2.0
        return cls(reactor, mf, rd_SMD, T, N_spray_bins=N_spray_bins, name=name, q=q)

    def _calc_spray_flow_per_bin(self) -> dict[int, tuple[float, float, float]]:
        """
        Calculate the spray flow parameters for each bin.
        This is based on equal volume distribution (and thus mass distribution) of droplets across the bins,
        and uses the Rosin-Rammler distribution to determine the droplet radius for each bin.

        Returns
        -------
        dict {int: (tuple of (3) float)}
            Spray flow parameters for each bin.
        """
        rosin_rammler_bins = spray_tools.split_equal_bins(self.N_spray_bins, self.rd_m_SMD * 2.0, q=self.q)
        mf_per_bin = self.mf_tot / self.N_spray_bins
        return {i: (self.T, mf_per_bin, rrb.radius_SMD) for i, rrb in enumerate(rosin_rammler_bins)}

    def spray_flow(self, bin_idx: int) -> tuple[float, float, float]:
        """
        Spray flow values for a given spray bin.
        Values given as (T_liquid, mass_flow, droplet_radius), in SI units.

        Parameters
        ----------
        bin_idx : int
            Index of the spray bin for which to get the flow values.

        Returns
        -------
        tuple of 3 floats
            T_liquid [K], mass_flow [kg/s], droplet_radius [m] for the given bin.
        """
        return self._spray_flow_per_bin[bin_idx]


def _is_reservoir(ct_reactor: ct.ReactorBase) -> TypeIs[ct.Reservoir]:
    return ct_reactor.reactor_type == "Reservoir"


@final
class _NoChangeSentinel:
    pass


if TYPE_CHECKING:

    class CallableOptionalFirst(Protocol):
        def __call__(self, arg: float | None = None, /) -> float: ...


class SprayReactorConnector:
    """
    Class representing a flow device that can be used to inject or extract spray from a reactor.

    Parameters
    ----------
    upstream : ct.Reactor or ct.Reservoir
        The upstream reactor or reservoir
    downstream : ct.Reactor or ct.Reservoir
        The downstream reactor or reservoir
    massflow : float
        The total mass flow rate [kg/s]

    act_upstream : ct.Reactor, optional
        The actual upstream reactor, if this is a connector between strongly connected components (SCC).
        In that case, `upstream` should be a `ct.Reservoir`.
    act_downstream : ct.Reactor, optional
        The actual downstream reactor, if this is a connector between strongly connected components (SCC).
        In that case, `downstream` should be a `ct.Reservoir`.

    preset_spray_flow : {int: (tuple of (3) float) or None} or bool, optional
        A dictionary mapping spray bin indices to preset spray flow parameters.
        Each entry should be a tuple of (T_liquid, mass_flow, droplet_radius).
        For the bins specified in the dictionary, the calculation procedure
        will be skipped and the preset values will be used instead.
        If True, calculates the spray flow once and re-uses that value as a constant.
        If False or None, implies spray flow is unspecified (calculated).
    pressure_dependent : bool, default True
        Whether the (gaseous) mass flow is pressure dependent or not.
        This is mostly used to keep the pressure in the reactor constant,
        as changes in pressure will cause mass flow inbalances.
        This is also beneficial numerically
    pressure_dependent_Kval : float, default 10.0
        The K value for the pressure dependent mass flow calculation.
        The mass flow is calculated as: `mf = mf_gas * (1 + Kval * (P_upstream / P_init - 1))`
    radius_cutoff : float, optional
        Radii below this value will be considered as 0, i.e. no liquid flow.
        If not specified, `config.SPRAY_REACTOR_RADIUS_CUTOFF` will be used.

    Attributes
    ----------
    upstream : ct.Reactor or ct.Reservoir
        The upstream reactor or reservoir
    downstream : ct.Reactor or ct.Reservoir
        The downstream reactor or reservoir
    mf_total : float
        The total mass flow rate [kg/s]

    act_upstream : ct.Reactor or None
        The actual upstream reactor, if the upstream is a reservoir and
        this is a connector between strongly connected components (SCC)
    act_downstream : ct.Reactor or None
        The actual downstream reactor, if the downstream is a reservoir and
        this is a connector between strongly connected components (SCC)
    """

    _preset_spray_flow: dict[int, tuple[float, float, float] | None]
    # Tl = 300 for numerical stability, it will anyways be multiplied by zero
    _zero_spray_flow: tuple[float, float, float] = (config.DEFAULT_T_LIQUID, 0.0, 0.0)
    _flowratio_from_mgmt_func: Callable[[float], float]  # function to calculate the flow ratio based on mgmt
    _get_flow_ratio: CallableOptionalFirst  # calculate ratio of gas flow to total flow
    _use_correction_rgt: types.PossibleRGTCorrectionTypes
    _get_mf_gas: Callable[[], float]  # function to calculate the gaseous mass flow rate

    def __init__(
        self,
        upstream: ct.Reactor | ct.Reservoir,
        downstream: ct.Reactor | ct.Reservoir,
        massflow: float,
        *,
        act_upstream: ct.Reactor | None = None,
        act_downstream: ct.Reactor | None = None,
        preset_spray_flow: Mapping[int, tuple[float, float, float] | None] | None = None,
        pressure_dependent: bool = False,
        pressure_dependent_Kval: float = 10.0,
        radius_cutoff: float | None = None,
        mgmt_rgt: tuple[float, float] = (1.0, 1.0),
    ):

        self.upstream = upstream
        self.downstream = downstream

        self.mf_total = massflow

        self._act_upstream = act_upstream
        self._act_downstream = act_downstream

        # cache some values as some calls to ct.Reactor are kinda slow
        self._up_phase = upstream.phase
        self._up_volume = act_upstream.volume if act_upstream is not None else upstream.volume
        self._up_P_init = upstream.phase.P

        self._pressure_dependent = pressure_dependent
        self._pressure_dependent_Kval: Final = pressure_dependent_Kval

        self._mgmt_rgt = mgmt_rgt

        self._radius_cutoff = radius_cutoff if radius_cutoff is not None else config.SPRAY_REACTOR_RADIUS_CUTOFF
        self.controller = ct.MassFlowController(self.upstream, self.downstream)  # mdot value set in init_or_reinit

        # calling dict creates a copy of the mapping, so one can modify the original mapping without affecting this
        self._preset_spray_flow = dict(preset_spray_flow) if preset_spray_flow is not None else {}

        self._init_or_reinit()

    # here, None has special meaning: unspecified (calculated) mf/T/rd
    #   => need a sentinel to distinguish between "no change" and "unspecified"
    def reinit(
        self,
        *,
        preset_spray_flow: Mapping[int, tuple[float, float, float] | None]
        | type[_NoChangeSentinel]
        | None = _NoChangeSentinel,
    ) -> None:
        """
        Reinitialize the connector with new specified liquid mass flow and/or temperature.

        Parameters
        ----------
        preset_spray_flow : {int: (tuple of (3) float) or None} or None, optional
            A dictionary mapping spray bin indices to preset spray flow parameters.
            If None, implies spray flow is unspecified (calculated).
            By default (no value passed), uses the existing specification.
        """
        # not using _is_spray_reactor here, because we want to remove the connector from the list even if not spray_on
        # _init_or_reinit will re-add if needed
        if isinstance(self.upstream, SprayReactorBase):
            with contextlib.suppress(ValueError):  # in case the connector was not in the list
                self.upstream.spray_outlets.remove(self)
        if isinstance(self.downstream, SprayReactorBase):
            with contextlib.suppress(ValueError):  # in case the connector was not in the list
                self.downstream.spray_inlets.remove(self)

        if preset_spray_flow is not _NoChangeSentinel:
            self._preset_spray_flow = dict(preset_spray_flow) if preset_spray_flow is not None else {}
        self._init_or_reinit()

    def _init_or_reinit(self) -> None:
        self._const_mf = False  # may be set later to True
        self._use_correction_rgt = config.USE_RGT_CORRECTION_SPRAYCONN
        self._set_flowratio_factor_func()

        # set default methods to calculate spray flow parameters. overwritten for frozen flow.
        self.mf_liq = self._calc_mf_liq
        self.spray_flow = self._calc_spray_flow

        self._frozen_flow = False  # default False, may be set to True later

        mf_total = self.mf_total  # no need to evaoluate self.mf_total at each call
        get_flowratio_fc = self._get_flow_ratio  # avoid re-evaluating self. at each call
        self._get_mf_gas = lambda: mf_total * get_flowratio_fc()  # could later be set to a constant func

        # is_spray_and_on checks both for SprayReactorBase and spray on
        spray_up = SprayReactorBase.is_sprayreactor_and_on(self.upstream)
        spray_down = SprayReactorBase.is_sprayreactor_and_on(self.downstream)

        inlet_connector = _is_reservoir(self.upstream)
        outlet_connector = _is_reservoir(self.downstream)

        scc_inlet = inlet_connector and self._act_upstream is not None
        scc_outlet = outlet_connector and self._act_downstream is not None
        self.scc_connector = scc_inlet or scc_outlet

        # whether this is a 'fake' inlet/outlet representing an SCC connector, that should also pass spray
        scc_spray_inlet = inlet_connector and SprayReactorBase.is_sprayreactor_and_on(self._act_upstream) and spray_down
        scc_spray_outlet = (
            outlet_connector and SprayReactorBase.is_sprayreactor_and_on(self._act_downstream) and spray_up
        )

        if ((spray_up and not spray_down) or (not spray_up and spray_down)) and not (
            scc_spray_inlet or outlet_connector
        ):
            spray, nonspray = (self.upstream, self.downstream) if spray_up else (self.downstream, self.upstream)
            logtools.debug(
                f"{self.__class__.__name__}: Connecting a SprayReactor ({spray.name}) "
                f"to a non-spray reactor ({nonspray.name}). Liquid mass flow will be zero.",
                level=4,
            )

        self.passes_spray = (
            (spray_up and spray_down)  # normal case, both reactors are spray reactors
            or scc_spray_inlet  # connecting 'fake' inlet that passes spray
            or scc_spray_outlet  # connecting 'fake' outlet that passes spray
            or (
                outlet_connector and self._act_downstream is None and spray_up
            )  # real outlet, upstream is spray reactor
        )

        partial_spray = self.passes_spray and (
            SprayReactorBase.is_spray_partly_on(self.upstream)
            or SprayReactorBase.is_spray_partly_on(self.downstream)
            or (scc_spray_inlet and SprayReactorBase.is_spray_partly_on(self._act_upstream))
            or (scc_spray_outlet and SprayReactorBase.is_spray_partly_on(self._act_downstream))
        )

        # note: do not register a spray inlet/outlet if no spray passing, would just slow down iteration
        # can't use the spray_up / spray_down variables as type check fails...
        if self.passes_spray and SprayReactorBase.is_sprayreactor_and_on(self.upstream):
            self.upstream.spray_outlets.append(self)
        if self.passes_spray and SprayReactorBase.is_sprayreactor_and_on(self.downstream):
            self.downstream.spray_inlets.append(self)

        self._liq_phase_upstream = (
            self.upstream.spray
            if SprayReactorBase.is_sprayreactor_and_on(self.upstream)
            else (self._act_upstream.spray if SprayReactorBase.is_sprayreactor_and_on(self._act_upstream) else None)
        )

        if not self.passes_spray:
            self._liq_phase_upstream = None  # reset to None even if some reactors are spray reactors => no spray here
            self._const_mf = True

            self._get_mf_gas = lambda: mf_total  # overwrite method to return total mass flow

            # no need to set _preset_spray_flow, as spray_flow() will return 0.0 for all bins if passes_spray is False
            if self._preset_spray_flow and any((v is not None and v[1] != 0) for v in self._preset_spray_flow.values()):
                raise ValueError(
                    f"{self.__class__.__name__}: Cannot specify a non-zero liquid mass flow in preset_spray_flow"
                    f"({self._preset_spray_flow}) when connecting a SprayReactor to a non-spray reactor."
                )
        elif partial_spray:
            # must check each bin separately to find ones with spray off and set their flow to zero
            off_bin_idxs: set[int] = set()
            for possible_partial_reactor in (self.upstream, self.downstream, self._act_upstream, self._act_downstream):
                if SprayReactorBase.is_spray_partly_on(possible_partial_reactor):
                    off_bin_idxs.update(sb.idx for sb in possible_partial_reactor.spray.inactive_spray_bins)
            for bin_idx in off_bin_idxs:
                if (psf_at_idx := self._preset_spray_flow.get(bin_idx)) is not None and psf_at_idx[1] != 0:
                    raise ValueError(
                        f"{self.__class__.__name__}: Cannot specify a non-zero liquid mass flow in preset_spray_flow"
                        f"({psf_at_idx}) for a spray bin that is off (bin_idx={bin_idx})."
                    )
                self._preset_spray_flow[bin_idx] = self._zero_spray_flow

        self.name = (
            f"({'SCC-' if self.scc_connector else ''}{'[S]' if self.passes_spray else ''}M"
            f"{'V' if self._pressure_dependent else ''}) {self.upstream.name} => {self.downstream.name}"
        )
        self.controller.name = self.name  # set the name of the cantera object to match
        self.controller.mass_flow_rate = self._gen_mfc_mffc()

        # note that if both up_frozen and act_up_frozen are not spray reactors,
        # then there is no spray,and freeze flow is not needed
        # here it is assumed that the freeze status of the flow depends only on the status of the upstream reactor
        up_frozen = isinstance(self.upstream, SprayReactorBase) and self.upstream.frozen_spray
        act_up_frozen = isinstance(self._act_upstream, SprayReactorBase) and self._act_upstream.frozen_spray
        if up_frozen or act_up_frozen:
            self._freeze_flow()

    def _freeze_flow(self) -> None:
        """Freeze the flow by setting the mass flows to a constant value (current calculated value)."""
        # all_spray_flow can be None if the connector does not pass spray (then empty dict)
        # need to call dict for type-checker, as all_spray_flow does not include possibility of value being None
        # which is a possibility for _preset_spray_flow (typing wise, not here)
        frozen_spray_flow = self.all_spray_flow() or {}

        # set methods to return the frozen values, instead of calculating them again
        # this will be re-set if _init_or_reinit is called again
        def frozen_flow_bin(bin_idx: int, *_: object, **__: object) -> tuple[float, float, float]:
            return frozen_spray_flow[bin_idx]

        def frozen_mfliq_bin(bin_idx: int, *_: object, **__: object) -> float:
            return frozen_spray_flow[bin_idx][1]

        self.mf_liq = frozen_mfliq_bin
        self.spray_flow = frozen_flow_bin

        self._const_mf = True
        mf_gas = self._get_mf_gas()  # evaluate the current gas mass flow
        self._get_mf_gas = lambda: mf_gas
        self.controller.mass_flow_rate = self._gen_mfc_mffc()  # re-set controller mass flow rate to use the const

        self._frozen_flow = True  # set the frozen flow flag to True

    def _gen_mfc_mffc(self) -> Callable[[object], float] | float:
        """Generate the mass flow function for the mass flow controller"""
        # these do not change. by assigning rather than getattr, saves a small fraction of time
        K = self._pressure_dependent_Kval
        up_P_init = self._up_P_init
        up_phase = self._up_phase  # pointer => always access new value with .P

        get_mf_gas_fc = self._get_mf_gas  # avoid re-evaluating self. at each call

        mf_func: Callable[[object], float] | float
        if self._const_mf:
            mf_gas = get_mf_gas_fc()  # only need to evaluate once
            if self._pressure_dependent:
                # pre-calculate constant parts for speedup
                c1 = mf_gas * (1 - K)
                c2 = mf_gas * K / up_P_init

                def mf_func(_: object) -> float:
                    return c1 + c2 * up_phase.P
            else:
                mf_func = mf_gas

        elif self._pressure_dependent:
            frac = K / up_P_init  # pre-calculate fraction for speed-up

            def mf_func(_: object) -> float:
                return get_mf_gas_fc() * ((up_phase.P - up_P_init) * frac + 1)
        else:

            def mf_func(_: object) -> float:
                return get_mf_gas_fc()

        return mf_func

    def _set_flowratio_factor_func(self) -> None:
        """
        Set the function to calculate the flow ratio based on upstream mass fraction.

        This is based on a piecewise linear function with two segments,
        defined by the points `(0, 0)`, `(mgmt_known, rgt_known)`, and `(1, 1)`.
        """
        mgmt_known, rgt_known = self._mgmt_rgt
        if self._use_correction_rgt is False or math.isclose(mgmt_known, 1.0) or math.isclose(mgmt_known, 0.0):
            # known point is at end => single segment => fg/ftot = mg/mtot
            self._flowratio_from_mgmt_func = lambda mgmt: mgmt
            self._get_flow_ratio = self._get_upmass_ratio
            return

        if self._use_correction_rgt == "piecewise":
            # use known point from mg/mtot to fg/ftot => piecewise linear function
            # (0.0, 0.0) + known point + (1.0, 1.0) => two segments
            slope_low = rgt_known / mgmt_known
            slope_high = (1 - rgt_known) / (1 - mgmt_known)
            # _y_intercept_low is 0.0
            y_intercept_high = (rgt_known - mgmt_known) / (1 - mgmt_known)

            def fc(mgmt: float, /) -> float:
                if mgmt <= mgmt_known:
                    return slope_low * mgmt
                return slope_high * mgmt + y_intercept_high

        elif self._use_correction_rgt == "monotonic_spline":
            # use known point from mg/mtot to fg/ftot => monotonic spline interpolation
            y = [0.0, rgt_known, 1.0]  # y is typed improperly so infers any if inline...
            pchip = PchipInterpolator([0.0, mgmt_known, 1.0], y)

            def fc(mgmt: float, /) -> float:
                return float(pchip(mgmt))
        else:
            raise ValueError(
                f"{self.__class__.__name__}: Invalid value for config.USE_KNOWNRGT_SPRAYCONN: "
                f"{self._use_correction_rgt}. Must be False, 'piecewise', or 'monotonic_spline'."
            )

        self._flowratio_from_mgmt_func = fc

        upmass_ratio_fc = self._get_upmass_ratio  # avoid re-evaluating self. at each call

        def full_fc(up_mliq: float | None = None) -> float:
            return fc(upmass_ratio_fc(up_mliq))

        self._get_flow_ratio = full_fc

    def _get_upmass_ratio(self, up_mliq: float | None = None) -> float:  # massflow_gas / massflow_total
        """
        Ratio of the gaseous mass to the total mass in the upstream reactor.
        """
        up_liq_phase = self._liq_phase_upstream
        if not self.passes_spray or up_liq_phase is None:
            return 1.0

        up_mliq = up_mliq or up_liq_phase.mliq_tot
        # self.upstream.mass also works but is weirdly like 10x slower
        up_mgas = self._up_phase.density * self._up_volume
        return up_mgas / (up_mgas + up_mliq)

    # not necessarily optimised, as not called during simulation itself
    @property
    def mf_liq_tot(self) -> float:
        """Total liquid mass flow rate [kg/s]"""
        if self.passes_spray:
            return (1 - self._get_flow_ratio()) * self.mf_total
        return 0.0

    def _calc_mf_liq(
        self, bin_idx: int, *, up_mliq_bin: float | None = None, up_mliq_tot: float | None = None
    ) -> float:
        """
        Liquid mass flow rate for the given bin.

        Parameters
        ----------
        bin_idx : int
            The bin to return the liquid mass flow rate for.

        Returns
        -------
        float
            Liquid mass flow rate [kg/s] for the given bin.

        Other Parameters
        ----------------
        spray_bin_upstream : SprayPropertiesBase, optional
            The spray object to use in calculating the liquid mass flow rate.
            Should be the object associated with the upstream reactor.
            If not provided, obtained based on `bin_idx`.
        """
        # the self.passes_spray test is sufficient
        # but type checkers does nto understand that _liq_phase_upstream is a SprayReactor if self.passes_spray is True
        up_liq_phase = self._liq_phase_upstream
        if not self.passes_spray or up_liq_phase is None:
            return 0.0

        if (sp := self._preset_spray_flow.get(bin_idx)) is not None:
            return sp[1]

        up_mliq_bin = up_mliq_bin or up_liq_phase.bin_by_idx(bin_idx).m_liquid
        up_mliq_tot = up_mliq_tot or up_liq_phase.mliq_tot
        fliq_ratio = 1 - self._get_flow_ratio(up_mliq_tot)
        return self.mf_total * fliq_ratio * (up_mliq_bin / up_mliq_tot if up_mliq_tot > 0.0 else 0.0)

    def _calc_spray_flow(self, bin_idx: int, up_mliq_tot: float | None = None) -> tuple[float, float, float]:
        """
        Returns the state of the flow device for the given bin.

        Parameters
        ----------
        bin_idx : int
            The bin to return the flow state for.

        Returns
        -------
        tuple of float (length 3)
            State of the flow device for the given bin,
            as liquid temperature [K], liquid mass flow rate [kg/s], and droplet radius [m].
        """
        # the self.passes_spray test is sufficient
        # but type checkers does nto understand that self.upstream is a SprayReactor if self.passes_spray is True
        up_liq_phase = self._liq_phase_upstream
        if not self.passes_spray or up_liq_phase is None:
            return self._zero_spray_flow

        if (sp := self._preset_spray_flow.get(bin_idx)) is not None:
            return sp

        spray_bin = up_liq_phase.bin_by_idx(bin_idx)

        Tl, ml, rd = spray_bin.Tmr()

        mf_liq = self.mf_liq(bin_idx, up_mliq_bin=ml, up_mliq_tot=up_mliq_tot)

        if mf_liq > 0.0 and rd > 0.0:
            return Tl, mf_liq, rd

        return self._zero_spray_flow

    # not necessarily optimised, as not called during simulation itself
    def all_spray_flow(self) -> dict[int, tuple[float, float, float]] | None:
        """
        Returns the state of the flow device for all bins.

        Returns
        -------
        dict: {int: tuple of float (length 3)} or None
            State of the flow device for all bins,
            as a dictionary mapping bin index to a tuple of
            liquid temperature [K], liquid mass flow rate [kg/s], and droplet radius [m].
            Returns None if the connector does not pass spray (e.g. connecting a spray reactor to a non-spray reactor).
        """
        if not self.passes_spray or self._liq_phase_upstream is None:
            return None

        up_mliq_tot = self._liq_phase_upstream.mliq_tot
        return {
            bin_idx: self._calc_spray_flow(bin_idx, up_mliq_tot=up_mliq_tot)
            for bin_idx in range(self._liq_phase_upstream.N_bins)
        }
