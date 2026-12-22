from __future__ import annotations

import itertools
import math
from enum import Enum
from typing import Final, Literal, TypedDict, Unpack, overload, override  # overload/override at runtime

import cantera as ct
import numpy as np

from CFDCRN_KeroH2.CRN.spray_reactors import spray_reactor_map
from CFDCRN_KeroH2.util import BidirMap, config, constants, geometry, logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_base import SprayReactorKwargs  # typing import only
    from CFDCRN_KeroH2.util.types import Bool1DArr, Bool2DArr, Float1DArr, Float2DArr, Float3DArr, ReactorClassType

# inlet name: (stream name, reservoir name)
type MultiPhaseStreams = Literal["kero"]  # available both as liquid or gas inlet
type InletStreamNames = MultiPhaseStreams | Literal["H2", "air", "premix", "gas", "fuel", "overall"]
type InletReservoirNames = InletStreamNames | Literal["AAI", "swirl_air"]
type LiqInletNames = Literal["kero_liquid"]
type ReservoirNames = InletReservoirNames | Literal["outlet"]

AVAILABLE_GAS_INLETS: dict[InletReservoirNames, tuple[InletStreamNames, str]] = {
    "H2": ("H2", "H2 inlet"),
    "AAI": ("air", "AAI inlet"),
    "swirl_air": ("air", "Swirl air inlet"),
    "air": ("air", "Air inlet"),
    "premix": ("premix", "Premix (swirl air+H2) inlet"),
    "gas": ("gas", "Gases (all air+H2) inlet"),
    "kero": ("kero", "Kerosene inlet"),  # gaseous kerosene!!
    "fuel": ("fuel", "Fuel (kero+H2) inlet"),
    "overall": ("overall", "Combined (air+kero+H2) inlet"),
}

AVAILABLE_LIQ_INLETS: dict[LiqInletNames, tuple[MultiPhaseStreams, str]] = {
    "kero_liquid": ("kero", "Kerosene injector"),
}

GAS_LIQ_INLET_MAP: BidirMap[InletReservoirNames, LiqInletNames] = BidirMap({"kero": "kero_liquid"})


class ConnType(Enum):
    MF = "mass_flow"
    PV = "pressure_valve"


if TYPE_CHECKING:

    class FurtherReactorParams(TypedDict, total=False):
        T_init: float | None
        P_init: float
        X_init: dict[str, float] | None
        N_spray_bins: int | None
        spray_init_params: tuple[float | None, ...]
        is_spray_reactor: bool
        solve_energy: bool
        cold_flow: bool
        reactor_cls: ReactorClassType | None


class ReactorParams:
    """
    A class to store reactor params.
    Used to initialise the `CRN_reactor` class.

    Attributes
    ----------
    volume : float
        The volume of the reactor (m^3)
    rtype : {"PSR", "PFR"}
        Whether the reactor is a perfectly stirred reactor (PSR) or a plug flow reactor (PFR).

    name : str
        The name of the reactor.
    poly : geometry.Polygon or None
        The polygon that defines the area this reactor encompasses.

    N_components : int
        The number of components in the reactor.
        For PSR reactors, this is always 1.
        For PFR reactors, this is the number of PSR components that make up the PFR.

    PSR_lst : sequence of CRN_PSR or None
        A sequence of PSR reactors, as components of the reactor.
        Length is equal to `N_components` (which is 1 for PSR reactors).
    """

    __dict__: dict[str, object]
    PSR_lst: Sequence[CRN_PSR] | None = None  # will be set when PSRs property is accessed
    N_components: int | None

    def __init__(
        self,
        volume: float,
        *,
        rtype: Literal["PSR", "PFR"] = "PSR",
        N_components: int | None = None,  # defaults to 2 for PFR
        component_conn: ConnType = ConnType.MF,
        component_conn_val: float | None = None,
        name: str = "",
        polys: Sequence[geometry.MonotoneXPoly] = (),
        **further_reactor_params: Unpack[FurtherReactorParams],
    ):
        self.volume = volume
        self.rtype = rtype

        self.further_reactor_params = further_reactor_params

        # next three only relevant for PFR reactor
        self.component_conn = component_conn
        self.component_conn_val = component_conn_val

        self.name = name

        self.polys = polys

        if self.rtype == "PSR":
            if N_components not in {None, 1}:
                raise ValueError("N_components must be None or 1 for PSR reactor")
            self.N_components = 1  # should not be reset by a default

        elif self.rtype == "PFR":
            # defaults to 2
            self.N_components = N_components  # can be None => will be resolved at CRN construction time

            if self.N_components is not None and self.N_components < 1:
                raise ValueError("N_components must be at least 1")
            if self.N_components == 1:
                logtools.warn("PFR reactor specified with single component, will behave as PSR reactor.")
            # elif since we can ignore component connections if the PFR behaves as a PSR
            elif self.component_conn not in ConnType:
                raise ValueError(f"Invalid component_conn type ({self.component_conn}) for PFR reactor.")
            elif self.component_conn is ConnType.PV and self.component_conn_val is None:
                raise ValueError("component_conn_val must be specified for pressure valve connection")

        else:
            raise ValueError("rtype must be 'PSR' or 'PFR'")

    @override
    def __repr__(self) -> str:
        r = f"{self.__class__.__name__}(name={self.name!r}, volume={self.volume}, rtype={self.rtype!r}"
        if self.rtype == "PFR":
            r += f", N_components={self.N_components}, component_conn={self.component_conn!r},"
            r += f" component_conn_val={self.component_conn_val}"
        r += ")"
        return r

    def __setstate__(self, state: dict[str, object]) -> None:
        # Legacy support => old objects with a single poly marked rather than a tuple of polys
        if "poly" in state and "polys" not in state:
            state["polys"] = (state.pop("poly"),)
        self.__dict__.update(state)


class CRN_PFR:
    def __init__(
        self, PSRs: Sequence[CRN_PSR], component_conn: ConnType, component_conn_val: float | None = None, name: str = ""
    ):
        if len(PSRs) < 1:
            raise ValueError("PFR must have at least one PSR component")
        self.component_psrs = PSRs
        self.component_conn = component_conn
        self.component_conn_val = component_conn_val
        self.name = name


class CRN_PSR:
    """
    A class to represent a PSR reactor in the CRN.
    It is an indirect wrapper around the Cantera Reactor object.

    Attributes
    ----------
    id : Hashable
        The identifier of the reactor (e.g. name, number, etc.)
        Should be unique within the CRN!!
    params : dict[str, float]
        The parameters of the reactor
    downstream, upstream : list[tuple[CRN_PSR, str, float]]
        The downstream/upstream reactors and connections
    inlets : list[tuple[str, float]]
        The inlets of the reactor
    outlet_conn : list[tuple[str, float]] or None
        The connection from the reactor to the outlet.
        If None, not connected to an outlet reservoir.
    reactor_cls : ReactorClassType, default ct.IdealGasReactor
        The Cantera reactor class to use

    P_init, T_init : float
        The initial pressure and temperature of the reactor.
    X_init : dict[str, float] or None
        The initial composition of the reactor (gas species mole fractions).
        If None, will be set based on the inlet composition.

    Methods
    -------
    create_reactor(gas, **kwargs)
        Create the Cantera Reactor object using the parameters of the reactor
    """

    __dict__: dict[str, object]
    reactor_cls: ReactorClassType
    parent_PFR: CRN_PFR | None = None  # by default, not part of a PFR

    def __init__(
        self,
        identifier: object,
        volume: float,
        *,
        idx: int | None = None,
        T_init: float | None = None,
        P_init: float = constants.P_0,
        X_init: dict[str, float] | None = None,
        N_spray_bins: int | None = None,
        spray_init_params: tuple[float | None, ...] | None = None,
        create_reactor: bool = False,
        is_spray_reactor: bool = True,
        gas: ct.Solution | None = None,
        reactor_cls: ReactorClassType | None = None,
        solve_energy: bool = False,
        cold_flow: bool = False,
    ):
        self.idx = idx
        self.id = str(identifier)

        self.volume = volume
        self.solve_energy = solve_energy
        self.cold_flow = cold_flow

        if T_init is None:
            T_init = config.DEFAULT_GAS_TEMP if self.cold_flow else config.HIGH_TEMP
        self.T_init = T_init
        self.P_init = P_init
        self.X_init = X_init  # can be None at this stage

        self.is_spray_reactor = is_spray_reactor

        # this slightly weird way of setting reactor_cls (no ternaries) is to avoid an any-expr type error
        if reactor_cls is None:
            reactor_cls = ct.IdealGasReactor
            if self.is_spray_reactor:
                reactor_cls = spray_reactor_map[config.DEFAULT_SPRAY_REACTOR_TYPE]

        self.reactor_cls = reactor_cls

        self.N_spray_bins = N_spray_bins if N_spray_bins is not None else config.DEFAULT_N_SPRAY_BINS
        # T_liquid, m_liquid, r_droplet
        if spray_init_params is None:
            spray_init_params = config.DEFAULT_SPRAY_PARAMS
        spray_init_wo_none = tuple(
            k if k is not None else config.DEFAULT_SPRAY_PARAMS[i % 3] for i, k in enumerate(spray_init_params)
        )

        if len(spray_init_wo_none) not in {3, 3 * self.N_spray_bins}:
            raise ValueError(
                "spray_init_params must be of length 3 (same for all bins) or "
                f"3*N_spray_bins ({3 * self.N_spray_bins}), but got {len(spray_init_wo_none)}"
            )

        self.spray_init_params = spray_init_wo_none

        # format: (CRN_reactor, conn_type, conn_value, (mg/mt known, fg/ft known)) where conn_type is "mdot" or "valve"
        self.downstream: list[tuple[CRN_PSR, ConnType, float, tuple[float, float]]] = []
        self.upstream: list[tuple[CRN_PSR, ConnType, float, tuple[float, float]]] = []

        # inlet name must be one in AVAILABLE_GAS_INLETS
        self.inlets: list[tuple[InletReservoirNames, float]] = []  # format: (inlet_name, mdot_value)
        # injector name must be one in AVAILABLE_LIQ_INLETS
        self.injectors: list[tuple[LiqInletNames, float]] = []  # format: (inlet_name, mdot_value)

        # format: (conn_type, conn_value) where conn_type is "mdot" or "valve"
        # If a value is given, the reactor will be connected to an outlet reservoir
        self.outlet_conn: tuple[ConnType, float] | None = None

        if create_reactor:  # Immediately create the reactor if requested
            if gas is None:
                raise ValueError("If create_reactor is True, gas must be provided")
            self.gas = gas
            self.create_reactor(self.gas)

    @property
    def name(self) -> str:
        return self.id

    @name.setter
    def name(self, value: str) -> None:
        self.id = value

    def create_reactor(
        self,
        gas: ct.Solution,
        *,
        override_reactor_cls: ReactorClassType | None = None,
        X_init_backup: Mapping[str, float] | None = None,
        **kwargs: Unpack[SprayReactorKwargs],
    ) -> ct.Reactor:
        """
        Create the Cantera Reactor object.

        Parameters
        ---------
        gas : ct.Solution
            The gas object to use for the reactor.
            It is expected that this gas is setup with the correct temperature and pressure already
            That is, using T_init and P_init unless otherwise specified
        **kwargs
            Additional keyword arguments to pass to the Reactor constructor.
            These overwrite the default keyword arguments

        Returns
        -------
        ct.Reactor
            The created Cantera reactor object
        """
        default_kwargs: SprayReactorKwargs = {
            "energy": "on" if self.solve_energy else "off",
            "clone": True,
            "name": self.name,
        }
        if self.is_spray_reactor:
            default_kwargs["spray_init_params"] = self.spray_init_params
            default_kwargs["N_spray_bins"] = self.N_spray_bins
        kwargs = default_kwargs | kwargs  # with this order, default_kwargs are overwritten if also in kwargs

        self.gas = gas
        if self.X_init is None:
            if X_init_backup is None:
                raise ValueError("X_init must be provided either in the reactor or as an argument to create_reactor")
            self.gas.TPX = self.T_init, self.P_init, X_init_backup
            if not self.cold_flow:
                self.gas.equilibrate("HP")
                self.gas.TP = self.T_init, self.P_init  # only wanted to guess X, still use T and P init
            self.X_init = self.gas.mole_fraction_dict()  # for future reference if needed
        else:
            self.gas.TPX = self.T_init, self.P_init, self.X_init

        reactor_cls: ReactorClassType = self.reactor_cls
        if override_reactor_cls is not None and override_reactor_cls != self.reactor_cls:
            logtools.warn(
                f"Overriding default reactor class ({self.reactor_cls}) with ({override_reactor_cls}).",
                "Note that the initial spray parameters may not be compatible with the new reactor class.",
                maxrepeats=1,
                extra_msg_on_lim=None,
            )
            reactor_cls = override_reactor_cls

        self.reactor = reactor_cls(self.gas, **kwargs)
        self.reactor.volume = self.volume

        return self.reactor

    @override
    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state.pop("reactor", None)  # remove non-pickleable reactor if present
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        # temporarily renamed id to name so need to do this to avoid breaking pickles from that time
        if "name" in state:
            state["id"] = state.pop("name")
        self.__dict__.update(state)

    @override
    def __repr__(self) -> str:
        return (
            self.__class__.__name__
            + f"(id={self.name!r}, volume={self.volume}, T_init={self.T_init}, P_init={self.P_init})"
        )

    @override
    def __hash__(self) -> int:
        return hash(self.name)


class CRN_layout:
    """
    A class to represent a CRN layout.

    Simple to construct, used for storage of the CRN layout.
    Can be parsed by `CRN_HOPE` to build reactors and the full CRN

    Attributes
    ----------
    reactor_list : sequence of ReactorParams
        The list of reactors in the layout, defined by their parameters
    conn_massflows, conn_pvalves : array of float
        The mass flow/pressure valve connections between reactors
        Structure is such that entry [i,j] means from reactor i to reactor j
    inlet_conn : dict[str, 1D array of float]
        The (mass flow rate) connections between reactors and inlet(s)
    outlet_massflow, outlet_pvalve : 1D array of float
        The mass flow/pressure valve outlet connections
    """

    # optional name for the layout. included here as old pickled layouts may not have it, so this assigns a default
    name: str = "(unnamed)"

    ConnType = ConnType  # for convenience, so that users can access it as CRN_layout.ConnType

    # will be set when corresponding property is accessed
    _PSRs: tuple[CRN_PSR, ...] | None = None
    _PFRs: list[CRN_PFR] | None = None
    _name_to_reactor_mapping: dict[str, tuple[ReactorParams | None, CRN_PSR | CRN_PFR]] | None = None

    def __init__(
        self,
        reactor_list: Sequence[ReactorParams],
        *,  # the rest should be passed as keywords to avoid confusion in terms of order
        conn_massflows: Float2DArr | None = None,
        conn_pvalves: Float2DArr | None = None,
        inlet_conn: dict[InletReservoirNames, Float1DArr] | None = None,
        inj_conn: dict[LiqInletNames, Float1DArr] | None = None,
        mf_conn_rgt: Float3DArr | None = None,
        outlet_massflow: Float1DArr | None = None,
        outlet_pvalve: Float1DArr | None = None,
        name: str = "(unnamed)",
    ):
        self.name = name

        self.reactor_list: Final = reactor_list
        self._name_unnamed()

        Nr = len(reactor_list)

        # structure is [i,j] => from reactor i to reactor j
        self.conn_massflows = conn_massflows if conn_massflows is not None else np.zeros((Nr, Nr))
        self.conn_pvalves = conn_pvalves if conn_pvalves is not None else np.zeros((Nr, Nr))
        # [i,j] => reactor i to j, each is pair of known (mg/mtot ratio, fg/ftot ratio)
        self.mf_conn_rgt = mf_conn_rgt if mf_conn_rgt is not None else np.ones((Nr, Nr, 2))

        self.set_inlets_outlets_to_zero()  # default initial values: all zero
        if inlet_conn is not None:
            self.inlet_conn = inlet_conn
        if inj_conn is not None:
            self.inj_conn = inj_conn
        if outlet_massflow is not None:
            self.outlet_massflow = outlet_massflow
        if outlet_pvalve is not None:
            self.outlet_pvalve = outlet_pvalve

        if inlet_conn is None or outlet_massflow is None or outlet_pvalve is None or inj_conn is None:
            self.check_integrity(init=True)
        else:
            self.check_integrity()

    def _name_unnamed(self) -> None:
        for idx, r in enumerate(self.reactor_list):
            if not r.name:  # None or empty string
                r.name = f"{idx}_psr" if r.rtype == "PSR" else f"{idx}_pfr"

    def _bad_reactor_names(self, cond: Bool1DArr) -> str:
        idx_lst: list[int] = cond.nonzero()[0].tolist()
        return ", ".join([self.reactor_list[i].name for i in idx_lst])

    @overload
    def check_integrity(
        self, *, raise_error: Literal[True] = ..., log_error: bool | None = ..., init: bool = ...
    ) -> Literal[True]: ...
    @overload
    def check_integrity(  # using raise_error: bool here catches both Literal[False] and bool of unknown specificity
        self, *, raise_error: bool = ..., log_error: bool | None = ..., init: bool = ...
    ) -> bool: ...
    def check_integrity(self, *, raise_error: bool = True, log_error: bool | None = None, init: bool = False) -> bool:
        """
        Check if the CRN layout is valid.

        Parameters
        ---------
        raise_error : bool, default True
            If True, raise an error if the CRN layout is not valid.
            Otherwise, simply return whether the layout is valid.
        log_error : bool, optional
            If True, log the error messages, using `logtools.error`.
            By default, log_error is True if raise_error is False, and True otherwise.
        init : bool, default False
            If True, ignore the inlet and outlet connections.
            This is useful when the class is initialised without inlets and outlets

        Returns
        -------
        bool
            True if the CRN layout is valid, False otherwise.
            Note that if `raise_error` is True, this function will raise an error instead of returning False.

        Raises
        ------
        ValueError
            If the CRN layout is not valid and `raise_error` is True.
        """
        err_txts: list[str] = []

        mflow_defined: Bool2DArr = self.conn_massflows != 0
        pvalve_defined: Bool2DArr = self.conn_pvalves != 0
        if np.any(mflow_defined & pvalve_defined):
            err_txts.append(
                "Cannot specify both mass flow and pressure valve in the same direction between two reactors."
                f" Check reactors: {self._bad_reactor_names(mflow_defined & pvalve_defined)}"
            )

        mflow_to_outlet: Bool1DArr = self.outlet_massflow != 0
        pvalve_to_outlet: Bool1DArr = self.outlet_pvalve != 0
        if np.any(mflow_to_outlet & pvalve_to_outlet):
            err_txts.append(
                "Cannot specify both mass flow and valve outlet for the same reactor. "
                f"Check reactors: {self._bad_reactor_names(mflow_to_outlet & pvalve_to_outlet)}"
            )

        self_conn_mf: Bool1DArr = self.conn_massflows.diagonal() != 0
        self_conn_pv: Bool1DArr = self.conn_pvalves.diagonal() != 0
        if np.any(self_conn_mf | self_conn_pv):
            err_txts.append(
                "A reactor cannot be connected to itself. "
                f"Check reactors: {self._bad_reactor_names(self_conn_mf | self_conn_pv)}"
            )

        inlet_flows: Float2DArr = np.array(tuple(self.inlet_conn.values()))
        inj_flows: Float2DArr = np.array(tuple(self.inj_conn.values()))

        inlet_flow_tot: float = inlet_flows.sum() + inj_flows.sum()
        outlet_flow_tot: float = self.outlet_massflow.sum()
        outlet_valve_sum: float = self.outlet_pvalve.sum()

        if not init:
            if inlet_flow_tot == 0:
                err_txts.append("No inlets specified.")

            if outlet_flow_tot == 0 and outlet_valve_sum == 0:
                err_txts.append("No outlets specified.")

            inf: Float1DArr = inlet_flows.sum(axis=0) + inj_flows.sum(axis=0) + self.conn_massflows.sum(axis=0)
            outf: Float1DArr = self.conn_massflows.sum(axis=1) + self.outlet_massflow
            valve_conn: Bool1DArr = pvalve_defined.any(axis=0) | pvalve_defined.any(axis=1)

            # flow in differs from flow out AND no pressure valve
            inconsistent = ~np.isclose(inf, outf, rtol=1e-7) & ~valve_conn & ~pvalve_to_outlet
            if np.any(inconsistent):
                err_txts.append(
                    f"Some reactors ({self._bad_reactor_names(inconsistent)}) have inconsistent flows."
                    " That is, those reactors have differing in and out flow, and no valve connections."
                )

        if np.any(inlet_flows < 0):
            err_txts.append(
                f"Inlet flow cannot be negative. Please check reactors: {self._bad_reactor_names(inlet_flows < 0)}"
            )

        if np.any(inj_flows < 0):
            err_txts.append(
                f"Injector flow cannot be negative. Please check reactors: {self._bad_reactor_names(inj_flows < 0)}"
            )

        if np.any(self.outlet_massflow < 0):
            err_txts.append(
                "Outlet flow cannot be negative. "
                f"Please check reactors: {self._bad_reactor_names(self.outlet_massflow < 0)}"
            )

        if any(k not in AVAILABLE_GAS_INLETS for k in self.inlet_conn):
            err_txts.append(
                f"Invalid inlet type(s): {', '.join(k for k in self.inlet_conn if k not in AVAILABLE_GAS_INLETS)}. "
                f"Must be one of {', '.join(AVAILABLE_GAS_INLETS)}"
            )

        if any(k not in AVAILABLE_LIQ_INLETS for k in self.inj_conn):
            err_txts.append(
                f"Invalid injector type(s): {', '.join(k for k in self.inj_conn if k not in AVAILABLE_LIQ_INLETS)}. "
                f"Must be one of {', '.join(AVAILABLE_LIQ_INLETS)}"
            )

        if np.any(self.mf_conn_rgt[:, :, 0] < 0) or np.any(self.mf_conn_rgt[:, :, 0] > 1):
            err_txts.append("Known phase mass ratios must be between 0 and 1.")
        if np.any(self.mf_conn_rgt[:, :, 1] < 0) or np.any(self.mf_conn_rgt[:, :, 1] > 1):
            err_txts.append("Known phase flow ratios must be between 0 and 1.")

        full_gas: Bool2DArr = np.isclose(self.mf_conn_rgt[:, :, 0], 1.0)
        flow_part_liq: Bool2DArr = ~np.isclose(self.mf_conn_rgt[:, :, 1], 1.0)
        if np.any(full_gas & flow_part_liq):
            err_txts.append("If the known phase mass ratio is 1, the known phase flow ratio must also be 1. ")

        full_liq: Bool2DArr = np.isclose(self.mf_conn_rgt[:, :, 0], 0.0)
        flow_part_gas: Bool2DArr = ~np.isclose(self.mf_conn_rgt[:, :, 1], 0.0)
        if np.any(full_liq & flow_part_gas):
            err_txts.append("If the known phase mass ratio is 0, the known phase flow ratio must also be 0. ")

        if not math.isclose(inlet_flow_tot, outlet_flow_tot) and outlet_valve_sum == 0:
            err_txts.append("Total inlet and outlet flows do not match. Non-steady CRN not supported.")

        if err_txts:
            if log_error or (log_error is None and not raise_error):
                logtools.error(*err_txts)
            if raise_error:
                raise ValueError(*err_txts)
        return not err_txts

    @property
    def PSRs(self) -> tuple[CRN_PSR, ...]:
        if self._PSRs is None:
            self._PSRs, self._PFRs = self._create_PSRs()
        return self._PSRs

    @property
    def PFRs(self) -> list[CRN_PFR]:
        if self._PFRs is None:
            self._PSRs, self._PFRs = self._create_PSRs()
        return self._PFRs

    def reinit_reactors(self, *, init_if_none: bool = True) -> None:
        """
        Reinitialise the reactors in the CRN layout.
        This is useful if the reactor list or connections have been modified after initialisation.

        Parameters
        ----------
        init_if_none : bool, default True
            If True, initialise the PSRs if they are None.
            If False, do nothing if the PSRs are None, and only reinitialise if they are already set.
        """
        if self._PSRs is None and not init_if_none:
            return
        self._PSRs, self._PFRs = self._create_PSRs()
        if self._name_to_reactor_mapping is not None:  # reinit mapping if it previously existed
            self._name_to_reactor_mapping = self._create_name_to_reactor_mapping()

    def _create_PSRs(self) -> tuple[tuple[CRN_PSR, ...], list[CRN_PFR]]:
        self.check_integrity()

        reactors: list[tuple[CRN_PSR, ...]] = []
        PFRs: list[CRN_PFR] = []

        r_components: tuple[CRN_PSR, ...]
        for idx, r in enumerate(self.reactor_list):
            if r.rtype == "PSR":
                first_r = last_r = CRN_PSR(r.name, r.volume, idx=idx, **r.further_reactor_params)
                r_components = (first_r,)

            elif r.rtype == "PFR":
                N_components = r.N_components if r.N_components is not None else config.DEFAULT_PFR_N_COMPONENTS
                V_each = r.volume / N_components
                further_params = r.further_reactor_params.copy()
                if "spray_init_params" in further_params:
                    # liquid mass (second element + repeats every 3 elements) needs to be divided between components
                    divisor = (1.0, N_components, 1.0)
                    further_params["spray_init_params"] = tuple(
                        k / divisor[i % 3] if k is not None else None
                        for i, k in enumerate(further_params["spray_init_params"])
                    )

                r_components = tuple(
                    CRN_PSR(f"{r.name}_{j}", V_each, idx=idx, **further_params) for j in range(N_components)
                )
                first_r, last_r = r_components[0], r_components[-1]
                PFRs.append(CRN_PFR(r_components, r.component_conn, r.component_conn_val, name=r.name))

            else:
                raise ValueError(f"Unknown reactor type: {r.rtype}")

            r.PSR_lst = r_components
            reactors.append(r_components)

            # Outlets
            outlet_mflow: float = self.outlet_massflow[idx]
            outlet_pvalve: float = self.outlet_pvalve[idx]
            if outlet_mflow > 0:
                last_r.outlet_conn = (ConnType.MF, outlet_mflow)
            elif outlet_pvalve > 0:
                last_r.outlet_conn = (ConnType.PV, outlet_pvalve)

            # Inlets
            for inlet, mflows in self.inlet_conn.items():
                mflow_from_inlet = mflows.flat[idx]
                if mflow_from_inlet > 0:
                    first_r.inlets.append((inlet, mflow_from_inlet))

            for injector, mfs_liq in self.inj_conn.items():
                inj_mf = mfs_liq.flat[idx]
                if inj_mf > 0:  # mass flow is not zero!
                    first_r.injectors.append((injector, inj_mf))

        self._create_PSR_connections(reactors, PFRs)

        return tuple(itertools.chain(*reactors)), PFRs  # flatten the list (faster than list comprehension)

    def _create_PSR_connections(self, reactors: Sequence[Sequence[CRN_PSR]], PFRs: Sequence[CRN_PFR]) -> None:
        """
        Create the connections between the PSRs in the CRN layout.
        This is useful if the PSRs have been modified after initialisation.

        Parameters
        ----------
        reactors : sequence of sequences of CRN_PSR
            The list of PSRs to create connections for.
            This is a list of lists, where each inner list contains the PSRs for a single reactor.
            For a PSR reactor, the inner list will contain a single PSR.
            For a PFR reactor, the inner list will contain multiple PSRs, one for each component of the PFR.
        PFRs : sequence of tuple of ReactorParams and sequence of CRN_PSR
            The list of PFRs to create connections for.
            Each PFR is represented by a tuple of its parameters and its list of PSR components.
        """
        # CONNECTING REACTORS (i.e. single PSRs and start/end of PFRs)
        i: int
        j: int
        connected_mf: Bool2DArr = self.conn_massflows != 0
        for i, j in np.argwhere(connected_mf):  # implies that i is upstream of j
            mflow_val: float = self.conn_massflows[i, j]
            mgmt_rgt: Float1DArr = self.mf_conn_rgt[i, j]
            mgmt_rgt_tup = tuple(mgmt_rgt)
            if TYPE_CHECKING:
                assert len(mgmt_rgt_tup) == 2  # noqa: PLR2004  # not really a magic value
            reactors[j][0].upstream.append((reactors[i][-1], ConnType.MF, mflow_val, mgmt_rgt_tup))
            reactors[i][-1].downstream.append((reactors[j][0], ConnType.MF, mflow_val, mgmt_rgt_tup))

        connected_pv: Bool2DArr = self.conn_pvalves != 0
        for i, j in np.argwhere(connected_pv):  # implies that i is upstream of j
            pvalve_val: float = self.conn_pvalves[i, j]
            # no known mfconn/rgt for pvalve connections
            reactors[j][0].upstream.append((reactors[i][-1], ConnType.PV, pvalve_val, (1.0, 1.0)))
            reactors[i][-1].downstream.append((reactors[j][0], ConnType.PV, pvalve_val, (1.0, 1.0)))

        # CONNECTING PFR COMPONENTS
        for pfr in PFRs:
            if (conn_type := pfr.component_conn) is ConnType.MF:
                first_r, last_r = pfr.component_psrs[0], pfr.component_psrs[-1]
                m_inlet_in = sum(inl[1] for inl in first_r.inlets)
                # outlet_conn // format: (conn_type, conn_value)

                out_last = last_r.outlet_conn
                m_outlet_out = None if out_last is not None else 0.0  # if it is not connected, then it is 0
                if out_last is not None and out_last[0] is ConnType.MF:
                    m_outlet_out = out_last[1]

                if pfr.component_conn_val is not None:
                    conn_val = pfr.component_conn_val

                # If not defined by user, try to infer
                elif len(first_r.upstream) == 0:
                    conn_val = m_inlet_in  # no upstream connections => must be connected to inlet (only)
                elif len(last_r.downstream) == 0 and m_outlet_out is not None:
                    conn_val = m_outlet_out  # no down conn. => must be connected to outlet (only)

                elif len(first_r.upstream) > 0 and all(c[1] is ConnType.MF for c in first_r.upstream):
                    # first reactor connected only by MFCs upstream => mf is sum
                    conn_val = sum(c[2] for c in first_r.upstream) + m_inlet_in
                elif (
                    len(last_r.downstream) > 0
                    and m_outlet_out is not None  # here, None means unknown, so we cannot infer if None
                    and all(c[1] is ConnType.MF for c in last_r.downstream)
                ):
                    # last reactor connected only by MFCs downstream => mf is sum
                    conn_val = sum(c[2] for c in last_r.downstream) + m_outlet_out

                else:
                    raise ValueError(
                        "Mass flow connections chosen between PFR components, but cannot infer mass flow rate."
                    )

            elif conn_type is ConnType.PV:
                if pfr.component_conn_val is None:
                    raise ValueError("Need to specify conn_val for pressure valve")
                conn_val = pfr.component_conn_val

            else:
                raise ValueError(f"Unknown connection type: {conn_type}")

            components = pfr.component_psrs
            for i, c in enumerate(components):
                # assumes Stk = 1.0 within PFR, no difference between mass phase ratio and flow phase ratio
                # also most likely a PFR will not have liquid
                if i > 0:
                    c.upstream.append((components[i - 1], conn_type, conn_val, (1.0, 1.0)))
                if i < len(components) - 1:
                    c.downstream.append((components[i + 1], conn_type, conn_val, (1.0, 1.0)))

    def update_mass_flows(
        self, ratio: float, *, update_inlets: bool = True, check_integrity_after: bool = True
    ) -> None:
        """
        Update the mass flows of the layout by a given ratio.
        This is useful for scaling the layout to match a given inlet mass flow.

        Parameters
        ----------
        ratio : float
            The ratio by which to scale the mass flows.
            For example, if ratio=2, all mass flows will be doubled.
        update_inlets : bool, default True
            If True, also update the inlet mass flows.
            Notably useful to set to `False` if the inlets are already modified,
            and this function is called to update the internal mass flows accordingly.
        check_integrity_after : bool, default True
            If True, check the integrity of the layout after updating the mass flows.
            Will raise an error if the layout is not valid after the update.
        """
        if self._PSRs is not None:
            raise ValueError("Cannot update mass flows after PSRs are created!!")

        connected_valve: Bool2DArr = self.conn_pvalves != 0
        outlet_valve: Bool1DArr = self.outlet_pvalve != 0
        if np.any(connected_valve | outlet_valve):
            raise ValueError("Cannot update mass flows if there are pressure valve connections in the layout.")

        self.conn_massflows *= ratio
        self.outlet_massflow *= ratio

        if update_inlets:
            for s_g in self.inlet_conn:
                self.inlet_conn[s_g] *= ratio
            for s_l in self.inj_conn:
                self.inj_conn[s_l] *= ratio  # only scale the mass flow, not the deltaP

        if check_integrity_after:
            self.check_integrity()  # check if the layout is still valid after updating mass flows

    def set_inlets_outlets_to_zero(
        self,
        *,
        override_initialised: bool = False,
        reset_inlet_conn: bool = True,
        reset_inj_conn: bool = True,
        reset_outlet_conn: bool = True,
    ) -> None:
        """
        Set all inlets and outlets to zero.
        This is useful for creating a layout without inlets and outlets, which can be added later.

        By default, all inlets and outlets are reset, though this behaviour can be fine tuned
        to target the inlets, injectors, or outlets, or some combination thereof.

        Parameters
        ----------
        override_initialised : bool, default False
            If True, allow setting inlets and outlets to zero even if PSRs have already been created.

        Other Parameters
        ----------------
        reset_inlet_conn : bool, default True
            If True, reset the inlet connections to zero.
        reset_inj_conn : bool, default True
            If True, reset the injector connections to zero.
        reset_outlet_conn : bool, default True
            If True, reset the outlet connections to zero.
        """
        if self._PSRs is not None and not override_initialised:
            raise ValueError("Cannot set inlets and outlets to zero after PSRs are created!!")

        Nr = len(self.reactor_list)
        if reset_inlet_conn:
            self.inlet_conn = {k: np.zeros(Nr) for k in AVAILABLE_GAS_INLETS}
        if reset_inj_conn:
            self.inj_conn = {k: np.zeros(Nr) for k in AVAILABLE_LIQ_INLETS}
        if reset_outlet_conn:
            self.outlet_massflow = np.zeros(Nr)
            self.outlet_pvalve = np.zeros(Nr)

    @property
    def rparams_mapping(self) -> dict[str, ReactorParams]:
        """
        A mapping from reactor names to ReactorParams objects.
        This is useful for quickly accessing reactor parameters by name.

        Returns
        -------
        dict[str, ReactorParams]
            A dictionary mapping reactor names to ReactorParams objects.
        """
        return {r.name: r for r in self.reactor_list}

    def _create_name_to_reactor_mapping(self) -> dict[str, tuple[ReactorParams | None, CRN_PSR | CRN_PFR]]:
        """
        Create a mapping from reactor names to CRN_PSR objects.
        This is useful for quickly accessing reactors by name.

        Returns
        -------
        dict[str, CRN_PSR]
            A dictionary mapping reactor names to CRN_PSR objects.
        """
        if self._PSRs is None or self._PFRs is None:
            raise ValueError("PSRs and PFRs must be created before creating name to reactor mapping.")

        PSR_mapping: dict[str, CRN_PSR] = {r.name: r for r in self._PSRs}
        PFR_mapping: dict[str, CRN_PFR] = {r.name: r for r in self._PFRs}
        reactor_params_mapping = self.rparams_mapping
        all_mappings: dict[str, tuple[ReactorParams | None, CRN_PSR | CRN_PFR]] = {}
        for name in PSR_mapping | PFR_mapping | reactor_params_mapping:
            all_mappings[name] = (
                reactor_params_mapping.get(name),
                # if the name is not in PFRs, should be in PSRs
                # if not, there is a problem and this will throw an error
                PFR_mapping.get(name) or PSR_mapping[name],
            )

        return all_mappings

    def allnames_to_reactor_map(self) -> dict[str, tuple[ReactorParams | None, CRN_PSR | CRN_PFR]]:
        """
        A mapping from reactor names to CRN_PSR objects.
        This is useful for quickly accessing reactors by name.

        Returns
        -------
        dict[str, CRN_PSR]
            A dictionary mapping reactor names to CRN_PSR objects.
        """
        if self._name_to_reactor_mapping is None:
            self._name_to_reactor_mapping = self._create_name_to_reactor_mapping()
        return self._name_to_reactor_mapping

    @property
    def name_to_reactor_map(self) -> dict[str, tuple[ReactorParams, CRN_PSR | CRN_PFR]]:
        return {r.name: (r, self.allnames_to_reactor_map()[r.name][1]) for r in self.reactor_list}
