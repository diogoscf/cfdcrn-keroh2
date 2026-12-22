from __future__ import annotations

import math
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import overload, override  # needed at runtime

import cantera as ct
import graphviz
import numpy as np

from CFDCRN_KeroH2.chem import chemtools, liquid_fuel, mechanisms
from CFDCRN_KeroH2.CRN.fix_advance_to_steady import advance_to_steady
from CFDCRN_KeroH2.CRN.inlet_params import CRN_inlet_params
from CFDCRN_KeroH2.CRN.layout import (
    AVAILABLE_GAS_INLETS,
    AVAILABLE_LIQ_INLETS,
    CRN_PSR,
    ConnType,
    CRN_layout,
    InletStreamNames,
    ReservoirNames,
)
from CFDCRN_KeroH2.CRN.spray_reactors import (
    SprayInjector,
    SprayReactorBase,
    SprayReactorConnector,
    SprayReactorNegativeError,
)
from CFDCRN_KeroH2.tarjan import tarjan
from CFDCRN_KeroH2.util import config, date_and_id, logtools, serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping
    from typing import Literal, Unpack

    # typing imports only
    from CFDCRN_KeroH2.CRN.layout import CRN_PFR
    from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_base import SprayPropertiesBase, SprayReactorKwargs
    from CFDCRN_KeroH2.util import types


type FlowDeviceType = ct.FlowDevice | SprayReactorConnector


class SubNetwork:
    __dict__: dict[str, object]
    at_steady_state: bool
    state_history: types.Float2DArr | None = None
    residuals: list[float] | None = None

    def __init__(self, reactors: Collection[CRN_PSR], parent_CRN: CRN_HOPE, identifier: str = ""):
        self.reactors = tuple(reactors)
        self.flowdevices: list[FlowDeviceType | SprayInjector] = []
        self.upstream_connecting_reservoirs: list[SCCConnectionReservoir] = []

        self.parent_CRN = parent_CRN
        self.id = identifier

        self.at_steady_state = False

        # logging
        self.log = parent_CRN.log
        self.loglevel = parent_CRN.loglevel
        self.warn = parent_CRN.warn
        self.error = parent_CRN.error
        self.logtime = parent_CRN.logtime

        self.initialised = False

    def create_rnet(self) -> None:
        self.rnet = ct.ReactorNet([r.reactor for r in self.reactors])
        self.rnet.rtol, self.rnet.atol = self.parent_CRN.sim_settings["rtol"], self.parent_CRN.sim_settings["atol"]

    def initialise(self) -> None:
        for conn_res in self.upstream_connecting_reservoirs:
            conn_res.create_and_connect_inlet_res()
        self.rnet.initialize()
        self.initialised = True

    def reinit_fdevs(self) -> None:
        for fdev in self.flowdevices:
            if isinstance(fdev, SprayReactorConnector):
                fdev.reinit()

    def steady_state(
        self,
        *,
        loglevel: int | None = None,
        max_steps: float = 1e6,
        try_solve_steady: bool = True,
        use_preconditioner: bool = False,
        handle_negative_error: bool = True,
        # see https://github.com/python/mypy/issues/14764 for why Literal[True, False] is used instead of bool
        # once that is fixed, bool can safely be used
        return_residuals: Literal[True, False] = False,  # noqa: RUF038
        return_state_history: Literal[True, False] = False,  # noqa: RUF038
        fallback_to_integration: bool = True,
        residual_threshold: float = 0.0,
    ) -> bool:
        """
        Solve the CRN to steady state.

        Parameters
        ---------
        loglevel : int, optional
            The log level to use for the (Cantera) solver. If None, uses the CRN's loglevel.
        max_steps : float, default 1e6
            The maximum number of iterations to use for the solver.
        try_solve_steady : bool, default True
            Whether to attempt to solve for steady state using Cantera's `solve_steady`.
        handle_negative_error : bool, default True
            Whether to handle a `SprayReactorNegativeError` if it occurs during `solve_steady`.
            If False, takes such an error like any other CanteraError, trying to advance to steady state instead
            (if `fallback_to_integration` is True).
        use_preconditioner : bool, default False
            Whether to use a preconditioner for the integration (only for `advance_to_steady`).
        return_residuals : bool, default True
            Whether to return the residuals and save in `self.residuals` (only for `advance_to_steady`).
        return_state_history : bool, default True
            Whether to return the state history and save in `self.state_history` (only for `advance_to_steady`).
        fallback_to_integration : bool, default True
            Whether to fall back to integration (`advance_to_steady`) if `solve_steady` fails.
        """

        self.log(f"Solving subnetwork {self.id} to steady state...", level=3)

        if loglevel is None:
            loglevel = self.loglevel

        if self.at_steady_state:
            self.warn(f"Subnetwork {self.id} is already at steady state. Skipping steady_state() call...")
            return True

        solve_steady_error = False
        t_start = logtools.get_time()

        err_time = 0.0  # define to keep type checker happy
        if try_solve_steady:
            try:
                self.log("Trying solve_steady first...", level=3)
                # Loglevel-2 as the function is a little too verbose for our loglevel definition
                self.rnet.solve_steady(loglevel=(loglevel - 2) if loglevel > 0 else 0)
                self.log("\n", level=3)  # The solver forgets a blank line at the end...

                self.at_steady_state = True
                self.solver_time = logtools.get_time() - t_start

            # error code: 1 => NumericalIssue ("The provided data did not satisfy the prerequisites.")
            # https://github.com/PX4/eigen/blob/7cf1c0179eb0f5499dfc1bffbd229783a7865fe1/Eigen/src/Core/util/Constants.h#L434
            # occurs if the jacobian is singular
            except ct.CanteraError as e:
                self.log(level=1)  # The solver forgets a blank line at the end...

                if handle_negative_error and isinstance(e, SprayReactorNegativeError) and e.consider_convert:
                    reactor = e.spray_obj.parent_reactor()
                    if reactor is None:
                        err_txt = (
                            "SprayReactorNegativeError was raised, but the parent reactor of the spray object"
                            " is no longer alive. This should never happen."
                        )
                        raise RuntimeError(err_txt) from e

                    self.log(f"Spray reactor {reactor.name} converging to zero spray (threw error).", level=2)
                    self.log(f"Error was (type {e.__class__.__name__}):\n{e}", level=4)
                    if self.parent_CRN.try_spray_onoff_reactor_bin(e.spray_obj, reactor, new_spray_state="off"):
                        self.reinit_fdevs()  # reinit the flow devices to reflect the new spray state
                        self.log(f"Succesfully turned off spray bin for {reactor.name}. Retrying...", level=2)

                        # .reinitialize does not actually update things, need .initialize for some reason
                        self.rnet.initialize()
                        # try again with changed network, but same kwargs
                        return self.steady_state(
                            loglevel=loglevel,
                            max_steps=max_steps,
                            try_solve_steady=try_solve_steady,
                            use_preconditioner=use_preconditioner,
                            handle_negative_error=handle_negative_error,
                            return_residuals=return_residuals,
                            return_state_history=return_state_history,
                            fallback_to_integration=fallback_to_integration,
                            residual_threshold=residual_threshold,
                        )

                    # cannot turn off spray => continue to normal error handling
                    self.log(f"Could not turn off spray for {reactor.name}.", level=2)

                solve_steady_error = True
                self.error(f"solve_steady threw an error (type {e.__class__.__name__}):\n{e}", flush=True)

                err_msg = "solve_steady failed to converge after {:.2f}s."
                if not fallback_to_integration:
                    self.logtime(t_start, err_msg, logtype="error")
                    return False  # not successful
                err_msg += " Trying advance_to_steady..."
                err_time = self.logtime(t_start, err_msg, logtype="warn")

        # TODO: handle SprayReactorNegativeError also for advance_to_steady?
        if not self.at_steady_state:
            min_loglevel_forverbose = 3
            if loglevel >= min_loglevel_forverbose:
                self.rnet.verbose = True

            if use_preconditioner:
                self.rnet.preconditioner = ct.AdaptivePreconditioner()
                self.rnet.reinitialize()  # ensure preconditioner is set before integration

            (success, ct_err), self.residuals, self.state_history = advance_to_steady(
                rnet=self.rnet,
                max_steps=int(max_steps),
                residual_threshold=residual_threshold,
                return_residuals=return_residuals,
                return_state_history=return_state_history,
            )

            if not success:
                self.log(level=1)  # The solver forgets a blank line at the end...
                self.error(f"advance_to_steady threw an error (type {ct_err.__class__.__name__}):\n{ct_err}")
                self.logtime(t_start, "advance_to_steady failed after {:.2f}s.", logtype="error", flush=True)
                return False  # not successful

            self.at_steady_state = True
            self.solver_time = logtools.get_time() - t_start

            self.log("Solver statistics:", level=3)
            l_prepend = len(logtools.msgprepend())
            for key, value in self.rnet.solver_stats.items():
                self.log(" " * l_prepend + f"{key:>24s}: {value}", override_prepend=True, level=3)

            if solve_steady_error:
                # actual time to converge, ignoring failed solve_steady
                self.solver_time = logtools.get_time() - err_time
                self.logtime(err_time, "Backup advance_to_steady succeeded in {:.2f}s.", level=3)

        self.logtime(t_start, f"Subnetwork {self.id} reached steady state in {{:.2f}}s.", level=2)
        return True  # succesful

    @override
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({', '.join([str(r.name) for r in self.reactors])})"

    @override
    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        del state["rnet"]
        state["flowdevices"] = []
        state["upstream_connecting_reservoirs"] = []
        state["initialised"] = False
        return state


class SCCConnectionReservoir:
    """
    Class representing a reservoir that connects between two strongly connected components.


    Notes
    -----
    In order to simplify the solution, the full CRN is split into strongly connected components (SCCs).
    To connect them, a 'fake' outlet is added to the upstream SCC, and a 'fake' inlet is added to the downstream SCC.
    This class represents this connection, including the reservoir used as the 'fake' inlet.
    """

    inlet_conn: ct.MassFlowController | SprayReactorConnector

    def __init__(
        self,
        gas: ct.Solution,
        *,
        up_reactor: CRN_PSR,
        down_reactor: CRN_PSR,
        outlet_reservoir: ct.Reservoir,
        mdot: float,
        subnet: SubNetwork,
        name: str = "",
        pressure_dependent_mfc: bool = True,
        mgmt_rgt: tuple[float, float] = (1.0, 1.0),
    ):
        self.up_reactor = up_reactor
        self.down_reactor = down_reactor
        self.gas = gas
        self.mdot = mdot
        self.name = name
        self.subnet = subnet

        self.mgmt_rgt = mgmt_rgt

        self._outlet_reservoir = outlet_reservoir
        self._create_outlet(pressure_dependent_mfc=pressure_dependent_mfc)

    def _create_outlet(self, *, pressure_dependent_mfc: bool = True) -> None:
        self.outlet_conn = SprayReactorConnector(
            upstream=self.up_reactor.reactor,
            downstream=self._outlet_reservoir,
            act_downstream=self.down_reactor.reactor,
            massflow=self.mdot,
            pressure_dependent=pressure_dependent_mfc,
            mgmt_rgt=self.mgmt_rgt,
        )
        self.subnet.flowdevices.append(self.outlet_conn)

    def create_and_connect_inlet_res(self) -> None:
        if hasattr(self, "reservoir"):  # only created in tandem with inlet_conn
            self._reinit_inlet_res()
            return

        self.gas.TPX = self.up_reactor.reactor.phase.TPX
        self.reservoir = ct.Reservoir(self.gas, clone=True, name=self.name)

        up_reactor_obj, down_reactor_obj = self.up_reactor.reactor, self.down_reactor.reactor

        if self.outlet_conn.passes_spray:
            # no need to use mgmt_rgt as flow is fully preset anyways
            self.inlet_conn = SprayReactorConnector(
                self.reservoir,
                down_reactor_obj,
                act_upstream=up_reactor_obj,
                massflow=self.mdot,
                preset_spray_flow=self.outlet_conn.all_spray_flow(),
                pressure_dependent=False,
            )
        else:
            ctr_name = f"(SCC-M) {self.up_reactor.name} => {self.down_reactor.name}"
            self.inlet_conn = ct.MassFlowController(self.reservoir, down_reactor_obj, mdot=self.mdot, name=ctr_name)

        self.subnet.flowdevices.append(self.inlet_conn)
        self.subnet.parent_CRN.reactor_fd_map[self.up_reactor, self.down_reactor] = self.inlet_conn

    def _reinit_inlet_res(self) -> None:
        self.reservoir.phase.TPX = self.up_reactor.reactor.phase.TPX
        self.reservoir.syncState()

        if isinstance(self.inlet_conn, SprayReactorConnector):
            # re-calculate preset spray flow
            self.inlet_conn.reinit(preset_spray_flow=self.outlet_conn.all_spray_flow())


class CRN_HOPE(logtools.LogClass):
    """
    A class to represent a CRN of the HOPE burner.
    Note that despite the name, this class can represent any CRN, not just the HOPE burner,
    by modifying the layout and inlet parameters.

    Attributes
    ----------
    mechanism : str
        The mechanism to use for the CRN.
    kero : dict[str, float]
        The kerosene composition to use for calculating parameters.
    air : dict[str, float]
        The air composition to use for calculating parameters.
    gas : ct.Solution
        The gas object for the mechanism.
    inlet_params : CRN_inlet_params[str, float]
        The inlet parameters for the CRN.
    """

    __dict__: dict[str, object]
    _frozen_spray: bool = False

    @logtools.LogClass.logcompletion(message="CRN Initialisation finished in {:.2f}s", level=2)
    def __init__(
        self,
        in_params: dict[str, float] | CRN_inlet_params,
        layout: CRN_layout,
        /,
        *,
        name: str = "",
        gas: ct.Solution | None = None,
        mechanism: str = mechanisms.dagaut,
        kero: dict[str, float] | None = None,
        air: dict[str, float] = chemtools.DEFAULT_AIR,
        liquid_fuel_props: liquid_fuel.LiquidFuelProperties = liquid_fuel.jp5_props,
        h2_only: bool | None = None,
        loglevel: int | None = None,
        sim_settings: dict[str, float] | None = None,
        pressure_dependent_mfc: bool = True,
        split_network_scc: bool = True,
        override_reactor_cls: types.ReactorClassType | None = None,
        log_include_name: bool = True,
        frozen_spray: bool = False,
    ):
        """
        Initialize the CRN_HOPE object.

        Parameters
        ---------
        in_params : dict[str, float] or CRN_inlet_params
            The input (inlet) parameters to use in the CRN.
            If passed as a dict, a new `CRN_inlet_params` object will be created, calculating all required parameters.
            If passed as an instance of `CRN_inlet_params`, please ensure it was
                created with a consistent mechanism and kero/air composition.
            In this case, the `mechanism`, `gas`, `kero`, `air` and `h2_only` parameters will be ignored,
                and instead set from the `in_params`.
        layout : CRN_layout
            The layout of the CRN.

        name : str, optional
            The name of the CRN.

        gas : ct.Solution, optional
            The gas object to use for the CRN. Ignored if `in_params` is a `CRN_inlet_params` object.
            If None (and `in_params` is a dict), a new gas object will be created based on the mechanism.
        kero : dict[str, float], optional
            The kerosene composition to use for calculating parameters.
            Mandatory if `gas` provided and `h2_only` is False.
            Optional if `gas` provided and `h2_only` is None. Leaving as None in this case assumes pure H2.
            Ignored for other cases.

        mechanism : str, default mechanisms.dagaut
            The mechanism to use for the CRN.
            Only relevant if `in_params` is a dict, and `gas` is not provided, ignored otherwise.
            When used, `gas` and `kero` derived from it. `h2_only` also inferred from the mechanism if not specified.


        air : dict[str, float], default {"O2": 0.21, "N2": 0.79}
            The air composition to use for calculating parameters. Oxygen and nitrogen used by default.
            Overriden if `in_params` is a `CRN_inlet_params` object.

        h2_only : bool, optional
            Whether to calculate parameters for a pure H2 system.
            This parameter is useful such that a lighter mechanism can be used.
            Overriden if `in_params` is a `CRN_inlet_params` object.
            Leaving as None leads to attempted inference, defaulting to False if a kero
                is provided or the mechanism supports kerosene (otherwise True).
            Setting to False with no kero or a mechanism not supporting kero will raise an error.


        loglevel : int, optional
            The logging level to use for this class. Default is 1.

        sim_settings : dict[str, float], optional
            Additional simulation settings.
        pressure_dependent_mfc : bool, default True
            Whether to make the mass flow in mass flow controllers (MFCs) pressure dependent.

            If True, the mass flow will decrease if the pressure in the reactor decreases
            (i.e. the gaseous mass is decreasing).
            This is mostly for computational reasons, ensuring constant pressures.
            If the entire network is made up of non-pressure dependent MFCs, the pressures become free variables.
            This option should thus only be set to `False` if there are sufficient valves pre-defined in the network.

        split_network_scc : bool, default True
            Whether to split the network into strongly connected components (SCCs) for solving.
            This allows for sequential solving of sub-networks, which is faster for large networks.
            If False, the entire network is solved as a single system.

        frozen_spray : bool, default False
            Whether to freeze the spray state (on/off) for all reactors.
        """
        self.name = name
        fname_end = "-" + self.name if len(self.name) > 0 else ""
        self.fullname = f"CRN_HOPEv2-{date_and_id()}{fname_end}"
        self.set_logfile(self.fullname + ".log")
        if loglevel is not None:
            self.loglevel = loglevel

        if log_include_name:
            if self._default_logkwargs is None:
                self._default_logkwargs = {}
            self._default_logkwargs["override_prepend"] = self._logprependfc

        if isinstance(in_params, CRN_inlet_params):
            # if it is already CRN_inlet_params, take all values from that
            self.inlet_params = in_params
            self.kero = self.inlet_params.kero
            self.gas = self.inlet_params.gas
            self.air = self.inlet_params.air
            self.h2_only = self.inlet_params.h2_only

            self.log(
                "inlet_params provided as CRN_inlet_params. Ignoring mechanism, gas, kero, air and h2_only parameters.",
                level=4,
            )

        elif gas is not None:
            if kero is None:
                # no kero was specified, assume pure H2 unless h2_only specifically set to False
                if h2_only is False:
                    raise ValueError("Must specify kero when specifying gas for a non-pure H2 case.")
                h2_only = True

            self.gas = gas
            self.air = air
            self.kero = kero if not h2_only else None  # force None for a pure H2 system
            self.h2_only = h2_only or False  # keep value if specified, False if None (now, only None if kero provided)

            self.inlet_params = CRN_inlet_params(
                in_params, gas=self.gas, kero=self.kero, air=self.air, h2_only=self.h2_only
            )
            self.log("Succesfully calculated inlet parameters.", level=3)

        else:
            self.inlet_params = CRN_inlet_params.init_from_mechanism(in_params, mechanism, air=air, h2_only=h2_only)
            self.kero = self.inlet_params.kero  # will already be None if h2_only was True
            self.gas = self.inlet_params.gas
            self.air = self.inlet_params.air
            self.h2_only = self.inlet_params.h2_only  # will already be True if h2_only was True

        self._liquid_fuel_props = liquid_fuel_props
        self.sim_settings = {"rtol": config.SOLVER_RTOL, "atol": config.SOLVER_ATOL}

        if sim_settings is not None:
            self.sim_settings.update(sim_settings)

        self.layout = layout
        self.reactors = self.layout.PSRs

        self._available_reservoirs: dict[ReservoirNames, tuple[InletStreamNames, str]] = AVAILABLE_GAS_INLETS | {
            "outlet": ("air", "Outlet")
        }
        self._available_injectors = AVAILABLE_LIQ_INLETS

        self.reservoirs: dict[str, ct.Reservoir] = {}
        self.injectors: dict[str, SprayInjector] = {}

        self.pressure_dependent_mfc = pressure_dependent_mfc

        self._init_fuel()  # needs to run even for h2 only, as it sets liqfuel.X_fuel correctly to {} for that case

        self.override_reactor_cls = override_reactor_cls
        self._initialise_reactors()  # creates the reactors and sets their initial state
        if split_network_scc:
            self.subnets = self.scc_split()
        else:
            self.subnets = [SubNetwork(self.reactors, self)]

        # (up_reactor, down_reactor) -> flow device
        self.reactor_fd_map: dict[tuple[CRN_PSR, CRN_PSR], FlowDeviceType] = {}

        self._build_CRN()

        self.solution_array: ct.SolutionArray[ct.Solution] | None = None

        self.saved_output_path: Path | None = None

        if frozen_spray:
            self._freeze_spray()

    def _logprependfc(self, msgtype: str = "INFO", *, show_date: bool = True, empty_msg: bool = False) -> str:
        if empty_msg:
            return ""
        return logtools.msgprepend(msgtype=msgtype, show_date=show_date) + f"[{self.fullname}] "

    @property
    def at_steady_state(self) -> bool:
        if not hasattr(self, "subnets"):
            return False
        return all(subnet.at_steady_state for subnet in self.subnets)

    @at_steady_state.setter
    def at_steady_state(self, value: bool) -> None:
        if not hasattr(self, "subnets"):
            raise ValueError("Cannot set at_steady_state before subnets are defined.")
        if value:  # not uncommon to set all to False, weird to set all to True
            self.warn("Forcibly setting all subnet as steady state. Are you sure you meant to do this?")
        for subnet in self.subnets:
            subnet.at_steady_state = value

    def _init_fuel(self) -> None:
        # H2 only - only the first check is enough, but two others for type checking
        if self.h2_only or self.kero is None:
            self._liquid_fuel_props.X_fuel = {}
            return

        stream, _ = self._available_reservoirs["kero"]
        T_stream = self.inlet_params[f"T_{stream}"]
        X_stream = self.inlet_params[f"X_{stream}"]

        if TYPE_CHECKING:
            # we know these are the correct types, but type checker can't infer due to f-string
            assert isinstance(T_stream, float)
            assert isinstance(X_stream, dict)

        self.gas.TPX = T_stream, self.inlet_params["P"], X_stream
        self._liquid_fuel_props.X_fuel = X_stream
        self._liquid_fuel_props.gas = self.gas  # so that Y_fuel can be computed

    def _get_reservoir(self, name: ReservoirNames) -> ct.Reservoir:
        if name not in self.reservoirs:
            stream, fancyname = self._available_reservoirs[name]
            T_stream = self.inlet_params[f"T_{stream}"]
            X_stream = self.inlet_params[f"X_{stream}"]
            if TYPE_CHECKING:
                # we know these are the correct types, but type checker can't infer due to f-string
                assert isinstance(T_stream, float)
                assert isinstance(X_stream, dict)
            self.gas.TPX = T_stream, self.inlet_params["P"], X_stream
            self.reservoirs[name] = ct.Reservoir(self.gas, clone=True, name=fancyname)

        return self.reservoirs[name]

    N_spray_bins: int | None = None
    solarr_spraycols: tuple[str, ...] = ()

    @logtools.LogClass.logstart(message="Initialising reactors...", level=3)
    def _initialise_reactors(self) -> None:
        t_s = logtools.get_time()
        N_spray_bins_check: set[int] = set()
        for reactor in self.reactors:
            kwargs: SprayReactorKwargs = {}
            if reactor.is_spray_reactor:
                kwargs = {"fuel_props": self._liquid_fuel_props}
                N_spray_bins_check.add(reactor.N_spray_bins)

            reactor.create_reactor(
                gas=self.gas,
                override_reactor_cls=self.override_reactor_cls,
                X_init_backup=self.inlet_params["X_gas"],
                **kwargs,
            )

        if len(N_spray_bins_check) > 1:
            raise ValueError(
                "All spray reactors must have the same number of spray bins, "
                f"but found differing values: {N_spray_bins_check}."
            )
        if len(N_spray_bins_check) == 1:
            self.N_spray_bins = N_spray_bins_check.pop()
            # this is not the same as all_var_names bc those refer to rellative values, while here it is SI units
            self.solarr_spraycols = tuple(
                n for idx in range(self.N_spray_bins) for n in (f"Tliq_K_{idx}", f"mliq_kg_{idx}", f"rd_SMD_m_{idx}")
            )

        self.logtime(t_s, f"Initialised {len(self.reactors)} reactors in {{:.2f}}s.", level=2)

    def scc_split(self) -> list[SubNetwork]:
        graph = {k: [d[0] for d in k.downstream] for k in self.reactors}
        for k in self.reactors:
            _: object
            for up_reactor, conn_type, *_ in k.upstream:
                if conn_type is ConnType.PV:  # a pressure valve means some level of upstream influence
                    graph[k].append(up_reactor)

        scc_components = tarjan(graph)[::-1]  # reverse to put in solve-order (i.e. upstream first)

        # re-reverse each component to put in correct order within the subnet
        subnets = [SubNetwork(scc_reactors[::-1], self, str(i)) for (i, scc_reactors) in enumerate(scc_components)]
        self.log(f"Split network into {len(subnets)} strongly connected components (SCCs).", level=2)

        return subnets

    @logtools.LogClass.logstart(message="Building CRN...", level=4)
    @logtools.LogClass.logcompletion(message="Succesfully built CRN, in {:.2f}s", level=3)
    def _build_CRN(self) -> None:
        controller: ct.MassFlowController | ct.Valve | SprayReactorConnector | SprayInjector
        outlet_reservoir = self._get_reservoir("outlet")  # used a handful of times below

        for subnet in self.subnets:
            for reactor in subnet.reactors:
                # deltaP_inj is None for gasesous inlets
                for inlet_name, mdot in reactor.inlets:  # gasesous inlets
                    inlet = self._get_reservoir(inlet_name)
                    ctr_name = f"(M) {inlet_name} => {reactor.name}"
                    controller = ct.MassFlowController(inlet, reactor.reactor, mdot=mdot, name=ctr_name)

                    subnet.flowdevices.append(controller)

                for inj_name, mdot in reactor.injectors:
                    if not isinstance(reactor.reactor, SprayReactorBase):
                        raise TypeError("Only a SprayReactor can be connected to a liquid injector.")

                    stream, fancyname = self._available_injectors[inj_name]
                    T_stream = self.inlet_params[f"T_{stream}"]
                    SMD_stream = self.inlet_params[f"SMD_{stream}_inj"]
                    if TYPE_CHECKING:
                        # we know it's a float, but type checker can't infer due to f-string
                        assert isinstance(T_stream, float)
                        assert isinstance(SMD_stream, float)

                    controller = SprayInjector(
                        reactor=reactor.reactor,
                        mf=mdot,
                        rd_m=SMD_stream / 2.0,  # convert diameter to radius
                        T=T_stream,
                        name=fancyname,
                        N_spray_bins=self.N_spray_bins,
                    )
                    self.injectors[inj_name] = controller

                if reactor.outlet_conn is not None:
                    conn_type, conn_param = reactor.outlet_conn
                    if conn_type is ConnType.MF:
                        controller = SprayReactorConnector(
                            upstream=reactor.reactor,
                            downstream=outlet_reservoir,
                            massflow=conn_param,
                            pressure_dependent=self.pressure_dependent_mfc,
                        )
                        subnet.flowdevices.append(controller)
                    elif conn_type is ConnType.PV:
                        ctr_name = f"(V) {reactor.name} => {outlet_reservoir.name}"
                        controller = ct.Valve(reactor.reactor, outlet_reservoir, K=conn_param, name=ctr_name)
                        subnet.flowdevices.append(controller)
                    else:
                        raise ValueError(f"Unknown connection type: {conn_type}")

                _: object
                for up_reactor, conn_type, conn_param, (mgmt, fgft) in reactor.upstream:
                    if up_reactor not in subnet.reactors:
                        if conn_type is ConnType.MF:
                            connecting_reservoir = SCCConnectionReservoir(
                                gas=self.gas,
                                up_reactor=up_reactor,
                                down_reactor=reactor,
                                outlet_reservoir=outlet_reservoir,
                                mdot=conn_param,
                                subnet=subnet,
                                name=f"res_{up_reactor.name}_to_{reactor.name}",
                                pressure_dependent_mfc=self.pressure_dependent_mfc,
                                mgmt_rgt=(mgmt, fgft),
                            )
                            subnet.upstream_connecting_reservoirs.append(connecting_reservoir)
                        else:
                            raise ValueError(f"Connection type {conn_type} impossible for (SCC-)disconnected reactors")
                        continue  # don't create a normal connection

                    if conn_type is ConnType.MF:
                        controller = SprayReactorConnector(
                            upstream=up_reactor.reactor,
                            downstream=reactor.reactor,
                            massflow=conn_param,
                            pressure_dependent=self.pressure_dependent_mfc,
                            mgmt_rgt=(mgmt, fgft),
                        )
                        subnet.flowdevices.append(controller)
                        self.reactor_fd_map[up_reactor, reactor] = controller
                    elif conn_type is ConnType.PV:
                        ctr_name = f"(V) {up_reactor.name} => {reactor.name}"
                        controller = ct.Valve(up_reactor.reactor, reactor.reactor, K=conn_param, name=ctr_name)
                        subnet.flowdevices.append(controller)
                        self.reactor_fd_map[up_reactor, reactor] = controller
                    else:
                        raise ValueError(f"Unknown connection type: {conn_type}")

            subnet.create_rnet()

    def _freeze_spray(self, *, freeze: bool = True) -> None:
        """
        Freeze (or un-freeze) the spray in all spray reactors in the CRN.

        Especially useful for faster convergence, solving the gaseous phase with frozen spray state,
        then unfreezing the spray and solving again to steady state, which may only require a few iterations.

        Parameters
        ----------
        freeze : bool, default True
            Whether to freeze (True) or unfreeze (False) the spray in all spray reactors
        unset_steady_state : bool, optional
            Whether to unset the steady state flag for all subnets after freezing/unfreezing the spray
            By default, only unsets if unfreezing the spray, as freezing a previously steady-state solution
            should not change the steady state status
        """
        self._frozen_spray = freeze
        for reactor in self.reactors:
            if isinstance(reactor.reactor, SprayReactorBase):
                reactor.reactor.frozen_spray = freeze

        for subnet in self.subnets:
            if subnet.initialised:
                subnet.initialise()  # reinitialise the rnet to reflect the new spray state
            subnet.reinit_fdevs()  # reinitialise the flow devices to reflect the new spray

    @logtools.LogClass.logstart(message="Solving CRN to steady state...", level=1)
    def steady_state(
        self,
        *,
        loglevel: int | None = None,
        max_steps: float = 1e6,
        try_solve_steady: bool = True,
        use_preconditioner: bool = False,
        handle_negative_error: bool = True,
        return_residuals: bool = True,
        fallback_to_integration: bool = True,
        residual_threshold: float = 0.0,
        re_solve_all: bool = False,
        try_frozen_spray_first: bool | None = None,
        logprepend: str = "",
        prev_time: float = 0.0,
    ) -> bool:
        """
        Solve the CRN to steady state.

        Parameters
        ---------
        loglevel : int, optional
            The log level to use for the (Cantera) solver. If None, uses the CRN's loglevel.
        max_steps : float, default 1e6
            The maximum number of iterations to use for the solver.
        try_solve_steady : bool, default True
            Whether to attempt to solve for steady state using Cantera's `solve_steady`.
        use_preconditioner : bool, default False
            Whether to use a preconditioner for the integration (only for `advance_to_steady`).
        handle_negative_error : bool, default True
            Whether to handle a `SprayReactorNegativeError` if it occurs during `solve_steady`.
            If False, takes such an error like any other CanteraError, trying to advance to steady state instead
            (if `fallback_to_integration` is True).
        return_residuals : bool, default True
            Whether to return the residuals and save them in `self.residuals` (only for `advance_to_steady`).
        fallback_to_integration : bool, default True
            Whether to fall back to integration (`advance_to_steady`) if `solve_steady` fails.
        residual_threshold : float, default 0.0
            The threshold for the residuals to consider the system at steady state (only for `advance_to_steady`).
            If provided as 0.0, the default threshold is used.

        re_solve_all : bool, default False
            Whether to re-solve all subnets, even if they are already at steady state.
        try_frozen_spray_first : bool, optional
            Whether to try solving with frozen spray first, and using that as a starting guess for the full solution.
            This may lead to faster convergence especially for a good initial spray guess.
            By default, True for spray cases (that are not already frozen), False otherwise.
        prev_time : float, default 0.0
            The time taken for the steady state solution before this call.
            This is added to the time taken for this call, and saved in `self.time_to_steady`.
            Useful if pre-runs or something similar were used.

        Returns
        -------
        bool
            True if the CRN reached steady state, False otherwise.
        """
        s = logtools.get_time()

        if try_frozen_spray_first is None:
            try_frozen_spray_first = self.is_spray_case() and not self._frozen_spray

        if try_frozen_spray_first:
            if self._frozen_spray:
                self.warn(
                    logprepend + "Trying to solve with frozen spray first, but spray is already frozen. "
                    "The frozen spray will be used as the initial guess for a full unfrozen solution!",
                )

            self._freeze_spray(freeze=True)
            self.log("Trying to solve with frozen spray first...", level=1)
            self.log("\n\n*************** FROZEN SPRAY **************\n")
            frozen_success = self.steady_state(
                loglevel=loglevel,
                max_steps=max_steps,
                try_solve_steady=try_solve_steady,
                use_preconditioner=use_preconditioner,
                handle_negative_error=handle_negative_error,
                return_residuals=return_residuals,
                fallback_to_integration=fallback_to_integration,
                residual_threshold=residual_threshold,
                re_solve_all=re_solve_all,
                try_frozen_spray_first=False,
                logprepend=logprepend + "[FROZEN SPRAY] ",
            )

            self.log("\n*************** END FROZEN SPRAY **************\n\n")

            if frozen_success:
                self.log(
                    logprepend + "Succesfully solved with frozen spray. Now solving with full spray, "
                    "using frozen spray result as initial guess...",
                    level=1,
                )
            else:
                self.error(
                    logprepend + "Failed to solve with frozen spray. "
                    "Ignoring and trying to solve with full spray nevertheless...",
                    level=1,
                )

            self._freeze_spray(freeze=False)  # unfreeze spray for the full solution
            re_solve_all = True  # force re-solving all subnets

        if re_solve_all:
            self.at_steady_state = False  # sets all subnets to not at steady state, so they will be solved again

        for subnet in self.subnets:
            subnet.initialise()
            success = subnet.steady_state(
                loglevel=loglevel,
                max_steps=max_steps,
                try_solve_steady=try_solve_steady,
                use_preconditioner=use_preconditioner,
                handle_negative_error=handle_negative_error,
                return_residuals=return_residuals,
                fallback_to_integration=fallback_to_integration,
                residual_threshold=residual_threshold,
            )

            if not success:
                self.error(logprepend + f"Subnetwork {subnet.id} failed to reach steady state.", level=1)
                return False

        t_end = self.logtime(s, logprepend + "Reached steady state, in {:.2f}s", level=1)

        self.time_to_steady = (t_end - s) + prev_time

        return True

    def try_spray_onoff_reactor_bin(
        self,
        spray_bin: SprayPropertiesBase,
        parent_reactor: SprayReactorBase,
        *,
        new_spray_state: bool | Literal["on", "off"] = "off",
    ) -> bool:
        """
        Turn off (or on) a spray reactor in the CRN.

        Parameters
        ----------
        spray_bin : SprayPropertiesBase
            The spray bin to turn off (or on).
        parent_reactor : SprayReactorBase
            The spray reactor that contains the spray bin.
        new_spray_state : {"on", "off"} or bool, default "off"
            The desired spray state. Turns the spray off by default.

        Returns
        -------
        bool
            True if the spray reactor bin was successfully turned off/on, False otherwise.
            The operation may be unsuccesful if the spray reactor is connected to a spray injector,
            or to a spray inlet from an SCC connector, so the spray cannot be turned off.
        """

        new_spray_state = new_spray_state in {"on", True}  # narrow to bool
        if spray_bin.on == new_spray_state:
            self.log(
                f"Spray reactor {parent_reactor.name} bin {spray_bin.idx} already has spray state {new_spray_state}."
                " No changes needed",
                level=4,
            )
            return True

        reactor_spray_inlets = parent_reactor.spray_inlets

        # need to check if we can turn off spray, i.e. no spray injectors or SCC connectors connected
        # always possible to turn on spray for a spray reactor, so no check needed for that case
        if new_spray_state is False:
            for inlet in reactor_spray_inlets:
                if isinstance(inlet, SprayInjector):
                    self.log(
                        f"Cannot turn off spray in reactor {parent_reactor.name}: "
                        f"it is connected to a spray injector ({inlet.name}).",
                        level=3,
                    )
                    return False
                if inlet.scc_connector and inlet.passes_spray:
                    self.log(
                        f"Cannot turn off spray in reactor {parent_reactor.name}: "
                        f"connected to a spray inlet ({inlet.name}) from an SCC connector.",
                        level=3,
                    )
                    return False

        parent_reactor.spray.activate_or_deactivate_bin(spray_bin.idx, activate=new_spray_state)
        return True

    def _update_solution_array(self) -> None:
        if self.solution_array is None:
            raise ValueError("Cannot update solution array: not initialized.")

        # weirdly, not all phases are properly updated when a solution array is created
        # this seems to happen with arrays with a single row? not entirely sure
        # so doing solution_array.T for example, might return the underlying gas object's temperature,
        # which can change separately
        # by accessing a property of a slice like below, it is not only correct, but forces an update of the whole array
        # meaning it will then be as expected!
        _ = self.solution_array[:].T

    @logtools.LogClass.logstart(message="Saving calculated steady state...", level=3)
    @logtools.LogClass.logcompletion(message="Results saved in solution array, in {:.2f}s", level=2)
    def get_solution_array(self) -> ct.SolutionArray[ct.Solution]:
        if not self.at_steady_state:
            raise ValueError("get_solution_array() called before steady_state()")

        extra_dict_str: dict[str, list[str]] = {"rname": []}
        extra_dict_float: dict[str, list[float]] = {"vol": []}
        default_spray_state: tuple[float, ...] = ()
        if self.N_spray_bins is not None:  # at least one reactor has spray
            extra_dict_float.update({k: [] for k in self.solarr_spraycols})
            default_spray_state = (-1.0,) * len(self.solarr_spraycols)  # default spray state is all off

        for r in self.reactors:
            extra_dict_str["rname"].append(r.name)
            extra_dict_float["vol"].append(r.volume)
            spray_state = (
                r.reactor.spray.fullstate_with_onoff()
                if isinstance(r.reactor, SprayReactorBase)
                else default_spray_state
            )
            for sk, sv in zip(self.solarr_spraycols, spray_state, strict=True):
                extra_dict_float[sk].append(sv)

        gas_states = np.vstack([r.reactor.phase.state for r in self.reactors])
        # need to do the following and then call dict() because of dict invariance, as
        # ct.SolutionArray expects a dict with supertype values (namely dict[str, ArrayLike])
        extra_dict = extra_dict_float | extra_dict_str

        self.solution_array = ct.SolutionArray(self.gas, states=gas_states, extra=dict(extra_dict))

        return self.solution_array

    @logtools.LogClass.logstart(message="Saving solution array to file...", level=3)
    def save_output_state(
        self,
        *,
        override_name: str | None = None,
        overwrite: bool = True,
        basis: Literal["mass", "mole"] | None = "mass",
    ) -> Path:
        """
        Save the solution array to a CSV file.

        Parameters
        ----------
        override_name : str, optional
            The name of the file to save the solution array to.
            If None, the filename will be derived from the CRN instance.
        overwrite : bool, default True
            Whether to overwrite an existing file.
        basis : {"mass", "mole"} or None, default "mass"
            The basis of the concentration. If None, the default basis of the underlying phase will be used.

        Returns
        -------
        str
            The (absolute) path to the saved file.
        """
        if self.solution_array is None:
            raise ValueError("Solution array not available. Call get_solution_array() first.")

        fname = override_name if override_name is not None else self.fullname + ".out.csv"
        if len(fname) == 0:
            raise ValueError("override_name cannot be empty string")

        relpath = Path("output_data", "CRN_state", fname)
        abspath = config.PROJECT_ROOT / relpath
        self._update_solution_array()
        self.solution_array.save(abspath, basis=basis, overwrite=overwrite)
        self.saved_output_path = abspath

        self.log(f"Saved solution array to file {relpath}", level=1)
        return abspath

    @logtools.LogClass.logstart(message="Reloading solution array from file...", level=3)
    @logtools.LogClass.logcompletion(message="Solution array loaded from file, in {:.2f}s", level=1)
    def reload_output_state(self) -> ct.SolutionArray[ct.Solution]:
        if self.saved_output_path is None:
            raise ValueError("No saved file to reload state. Please first save the state or set saved_output_path.")

        sarr = ct.SolutionArray(self.gas)
        sarr.read_csv(str(self.saved_output_path))
        self.solution_array = sarr

        return self.solution_array

    def restore_from_solutionarray(self, *, raise_ifnone: bool = True) -> None:
        if self.solution_array is None:
            if raise_ifnone:
                raise ValueError("No solution array to restore from!")
            return  # no raising, but nothing to restore either, so just return

        self._update_solution_array()  # ensure not using changed gas phase

        # using flat so type checker understands that index returns float
        T_flat = self.solution_array.T.flat
        P_flat = self.solution_array.P.flat
        X_all: types.Float2DArr = self.solution_array.X
        # this double iteration guarantees the order is preserved
        if self.solarr_spraycols:
            spray_dict = self.solution_array.collect_data(self.solarr_spraycols)
            cols = [spray_dict[attr] for attr in self.solarr_spraycols]
            spray_state_all = np.array(cols).T
        else:
            spray_state_all = np.zeros((len(self.reactors), 0))

        for i, r in enumerate(self.reactors):
            # numpy not properly typed so need to specify it's a 1D array
            X_reactor: types.Float1DArr = X_all[i]
            r.reactor.phase.TPX = T_flat[i], P_flat[i], X_reactor
            r.reactor.syncState()
            if isinstance(r.reactor, SprayReactorBase):
                # if we get here, we know that the solution array has the spray state extras
                spray_state_reactor: types.Float1DArr = spray_state_all[i]
                r.reactor.spray.restore_fullstate(spray_state_reactor)

        for subnet in self.subnets:
            subnet.at_steady_state = True  # could do this as self.at_steady_state = True, but would raise a warning
            subnet.initialise()
            for r in subnet.reactors:
                r.reactor.syncState()
            subnet.reinit_fdevs()  # there may be some sprays turned off, make sure to reflect that on flow devices

    @logtools.LogClass.logstart(message="Pickling CRN...", level=3)
    def pickle(self, override_name: str | None = None) -> None:
        # Not super useful, since cantera cannot pickle most of its objects...
        # Does save time in terms of loading the gas, I suppose
        if override_name is not None:
            filename = override_name
            if len(filename) == 0:
                raise ValueError("override_name cannot be empty string")
        else:
            filename = self.fullname + ".pkl"

        fp_fromroot = serializing.save_to_file(self, "CRN", filename)

        self.log(f"Saved CRN_HOPE instance to {fp_fromroot}", level=1)

    @staticmethod
    def _species_label_from_dict(
        s_dict: dict[str, float],
        *,
        species: Literal[True, "X", "Y"] | Iterable[str] = True,
        species_units: Literal["percent", "ppm"] = "percent",
    ) -> str:
        s_label = "Y" if species == "Y" else "X"  # label is X except if mass fractions, then Y
        if species_units == "percent":
            s_label += " (%)\\n" + "\\n".join([f"{s}: {v * 100:.2f}" for s, v in s_dict.items()])
        else:
            s_label += " (ppm)\\n" + "\\n".join([f"{s}: {v * 1e6:.1f}" for s, v in s_dict.items()])
        return s_label

    @staticmethod
    def _species_dict_for_label(
        reactor: ct.ReactorBase,
        species: Literal[True, "X", "Y"] | Iterable[str],
        species_threshold: float = 1e-5,
    ) -> dict[str, float]:
        if species == "Y":
            return reactor.phase.mass_fraction_dict(species_threshold)
        if species is not True and species != "X":  # individual species provided as iterable of str
            all_species = reactor.phase.mole_fraction_dict(threshold=-1)
            return {s: all_species[s] for s in species}
        return reactor.phase.mole_fraction_dict(species_threshold)

    def _species_label(
        self,
        reactor: ct.ReactorBase,
        *,
        species: Literal[True, "X", "Y"] | Iterable[str],
        species_units: Literal["percent", "ppm"],
        species_threshold: float = 1e-5,
        species_dict: dict[str, float] | None = None,
    ) -> str:
        s_dict = (
            species_dict
            if species_dict is not None
            else self._species_dict_for_label(reactor, species, species_threshold)
        )
        return self._species_label_from_dict(s_dict, species=species, species_units=species_units)

    def _draw_inlets_outlets(
        self,
        g: graphviz.Digraph,
        *,
        full_liquid_info: bool = False,
        species: bool | Literal["X", "Y"] | Iterable[str] = False,
        species_units: Literal["percent", "ppm"] = "percent",
        species_threshold: float = 1e-5,
    ) -> None:
        # INLETS
        outlet_reservoir = self._get_reservoir("outlet")
        for name, res in self.reservoirs.items():
            if res is outlet_reservoir:
                continue  # if we draw the outlet now, the order will be weird
            T, P = res.phase.T, res.phase.P / 1e5
            thermo_label = f"T (K)\\n{T:.2f}|P (bar)\\n{P:.3f}"
            if species:  # if printing species (modified from Cantera)
                s_label = self._species_label(
                    res,
                    # for the inlet, don't care about specific species, just use Y or X as appropriate
                    species="Y" if species == "Y" else "X",
                    species_threshold=species_threshold,
                    species_units=species_units,
                )
                label = f"{{{res.name}|{{{{{thermo_label}}}|{s_label}}}}}"
            else:
                label = f"{{{res.name}|{{{thermo_label}}}}}"
            g.node(name, label=label, shape="record")

        # INJECTORS
        for name, inj in self.injectors.items():
            T_part, rd_part = "T[l] (K)", "rd (μm)"
            first_col = ""
            if full_liquid_info:
                first_col = "#\\n" + "\\n".join(str(i) for i in range(inj.N_spray_bins)) + "|"
                for bidx in range(inj.N_spray_bins):
                    T, _ml, rd = inj.spray_flow(bidx)
                    T_part += f"\\n{T:.2f}"
                    rd_part += f"\\n{rd * 1e6:.3f}"
            else:
                T_part += f"\\n{inj.T:.2f}"
                rd_part += f"\\n{inj.rd_m_SMD * 1e6:.3f}"
            name_part = f"{inj.name} ({inj.N_spray_bins} bins)"
            thermo_part = f"{first_col}{T_part}|{rd_part}"
            if species:  # if printing species (modified from Cantera)
                # only if species is Y, use mass fractions, otherwise use mole fractions (X)
                sp_dict = self._liquid_fuel_props.Y_fuel if species == "Y" else self._liquid_fuel_props.X_fuel
                s_label = self._species_label_from_dict(sp_dict, species=species, species_units=species_units)
                label = f"{{{name_part}|{{{{{thermo_part}}}|{s_label}}}}}"
            else:
                label = f"{{{name_part}|{{{thermo_part}}}}}"
            g.node(name, label=label, shape="record")

        # OUTLET
        T, P = outlet_reservoir.phase.T, outlet_reservoir.phase.P / 1e5
        g.node(
            "outlet",  # NOT the same as outlet_reservoir.name, which is a fancyname
            label=f"{{{outlet_reservoir.name}|{{T (K)\\n{T:.2f}|P (bar)\\n{P:.3f}}}}}",
            shape="record",
        )

    # mappingproxytype to make it immutable
    _spray_evap_edge_attr = MappingProxyType({"color": "pink", "fontcolor": "pink", "style": "dashed"})

    def _draw_reactor(
        self,
        g: graphviz.Digraph,
        psr: CRN_PSR,
        *,
        species: bool | Literal["X", "Y"] | Iterable[str] = False,
        species_units: Literal["percent", "ppm"] = "percent",
        species_threshold: float = 1e-5,
        full_liquid_info: bool = False,
        include_idx: bool = True,
    ) -> None:
        Tg, Pg, mg = psr.reactor.phase.T, psr.reactor.phase.P / 1e5, psr.reactor.mass * 1e3  # P in bar, m in g
        phase_label = f"GAS|{{<tg>T (K)\\n{Tg:.2f}|P (bar)\\n{Pg:.3f}|<mg>m (g)\\n{mg:.3}}}"
        mflow_gas = sum(i.mass_flow_rate for i in psr.reactor.outlets)
        if isinstance(psr.reactor, SprayReactorBase):
            if psr.reactor.is_spray_on:
                Tl_part, rd_part, ml_part = "T[l] (K)", "rd (μm)", "m[l] (g)"
                if full_liquid_info:
                    first_col = "#\\n" + "\\n".join(str(i) for i in range(psr.reactor.spray.N_bins)) + "|"
                    for sb in psr.reactor.spray.all_spray_bins:
                        if sb.on:
                            Tl_part += f"\\n{sb.T_liquid:.2f}"
                            rd_part += f"\\n{sb.r_droplet * 1e6:.3f}"
                            ml_part += f"\\n{sb.m_liquid * 1e3:.3}"
                        else:
                            Tl_part += "\\n[off]"
                            rd_part += "\\n[off]"
                            ml_part += "\\n[off]"
                else:
                    first_col = ""
                    Tl_part += f"\\n{psr.reactor.spray.T_liq_avg:.2f}"
                    rd_part += f"\\n{psr.reactor.spray.r_droplet_smd * 1e6:.3f}"
                    ml_part += f"\\n{psr.reactor.spray.mliq_tot * 1e3:.3}"

                # no | after first col as it is optional => empty str (and no |) if not full_liquid_info
                liq_label = f"{{<tl>{first_col}{Tl_part}|{rd_part}|<ml>{ml_part}}}"
            else:
                liq_label = "[SPRAY OFF]"
            phase_label = (
                phase_label
                + f"|LIQ (active bins: {psr.reactor.spray.N_active_bins}/{psr.reactor.spray.N_bins})|"
                + liq_label
            )
            res_time = psr.reactor.residence_time
        else:
            res_time = psr.reactor.mass / mflow_gas if mflow_gas > 0 else math.inf

        name_part = f"{psr.name} (idx: {psr.idx})" if (psr.idx is not None and include_idx) else psr.name
        main_label = f"{{τ (s)\\n{res_time:.3}|V (cm³)\\n{psr.volume * 1e6:.3}}}|{phase_label}"
        if species:  # if printing species (modified from Cantera)
            s_label = self._species_label(
                psr.reactor, species=species, species_threshold=species_threshold, species_units=species_units
            )
            label = f"{{{name_part}|{{{{{main_label}}}|{s_label}}}}}"
        else:
            label = f"{{{name_part}|{main_label}}}"

        g.node(psr.name, label=label, shape="Mrecord")

        # add mass flow and heat rates between phases
        if SprayReactorBase.is_sprayreactor_and_on(psr.reactor):
            _mv_d, mv_tot, Q_tot = psr.reactor.mvQ()
            g.edge(
                psr.name + ":ml",
                psr.name + ":mg",
                label=f"ṁv = {sum(mv_tot) * 1e3:.3} g/s",
                # INCLUDING MVD: label=f"ṁv = {sum(mv_tot) * 1e3:.3} g/s\\nṁv_d = {mv_d * 1e3:.3} g/s",
                **self._spray_evap_edge_attr,
            )
            g.edge(psr.name + ":tg", psr.name + ":tl", label=f"Q̇ = {sum(Q_tot):.3} W", **self._spray_evap_edge_attr)

    @staticmethod
    def _reactor_moles(r: ct.Reactor) -> float:
        # mean molecular weight is in kg/kmol => multiply result by 1e3 to get moles
        return r.mass / r.phase.mean_molecular_weight * 1e3

    def _draw_pfr(
        self,
        g: graphviz.Digraph,
        pfr: CRN_PFR,
        *,
        species: bool | Literal["X", "Y"] | Iterable[str] = False,
        species_units: Literal["percent", "ppm"] = "percent",
        species_threshold: float = 1e-5,
        full_liquid_info: bool = False,
        draw_full_pfrs: bool = False,
    ) -> None:
        PSRs = pfr.component_psrs
        first_psr, last_psr = PSRs[0], PSRs[-1]
        N_psr = len(PSRs)

        pfr_idx_part = f"(idx: {first_psr.idx})" if first_psr.idx is not None else ""
        pfr_title = f"PFR: {pfr.name} {pfr_idx_part}"
        if draw_full_pfrs:
            c: graphviz.Digraph
            # weirly, the name needs to start with cluster for it to be a cluster
            with g.subgraph(name=f"cluster_{pfr.name}") as c:  # type: ignore[misc]
                c.attr(bgcolor="lightgrey")
                node_attr: dict[str, str] = c.node_attr
                node_attr.update(style="filled", color="black", fillcolor="white")
                for psr in PSRs:
                    self._draw_reactor(
                        c,
                        psr,
                        species=species,
                        species_units=species_units,
                        species_threshold=species_threshold,
                        full_liquid_info=full_liquid_info,
                        include_idx=False,  # same for all reactors, no point
                    )
                c.attr(label=pfr_title)
        else:
            if any(isinstance(psr.reactor, SprayReactorBase) for psr in PSRs):
                self.warn(
                    f"PFR {pfr.name} contains at least one spray reactor. "
                    "Drawing the PFR as a single node will hide any spray information."
                )

            pfr_title += f"\\n ({N_psr} PSRs)"

            mass = sum(psr.reactor.mass for psr in PSRs)
            Tg = sum(psr.reactor.phase.T * psr.reactor.mass for psr in PSRs) / mass
            Pg = sum(psr.reactor.phase.P * psr.reactor.mass for psr in PSRs) / mass
            # P in bar, m in g
            phase_label = f"GAS|{{<tg>T (K)\\n{Tg:.2f}|P (bar)\\n{Pg / 1e5:.3f}|<mg>m (g)\\n{mass * 1e3:.3}}}"
            mflow_gas = sum(i.mass_flow_rate for i in last_psr.reactor.outlets)
            res_time = mass / mflow_gas if mflow_gas > 0 else math.inf

            # all PSRs have same volume => just multiply by N_psr to get total volume of PFR
            main_label = f"{{τ (s)\\n{res_time:.3}|V (cm³)\\n{first_psr.volume * N_psr * 1e6:.3}}}|{phase_label}"
            if species:  # if printing species (modified from Cantera)
                sdict: dict[str, float] = {}
                for psr in PSRs:
                    sdict_sp = self._species_dict_for_label(psr.reactor, species, species_threshold)
                    divider = mass if species == "Y" else sum(self._reactor_moles(psr.reactor) for psr in PSRs)
                    for sp, v in sdict_sp.items():
                        weight = psr.reactor.mass if species == "Y" else self._reactor_moles(psr.reactor)
                        sdict[sp] = sdict.get(sp, 0.0) + v * (weight / divider)  # mass- or mole-weighted average
                s_label = self._species_label_from_dict(sdict, species=species, species_units=species_units)
                label = f"{{{pfr_title}|{{{{{main_label}}}|{s_label}}}}}"
            else:
                label = f"{{{pfr_title}|{main_label}}}"

            g.node(pfr.name, label=label, shape="Mrecord")

        # only the first and last PSRs can have inlets/outlets, so only draw those connections
        self._draw_reactor_inletoutlet_conns(g, first_psr, node_name=first_psr.name if draw_full_pfrs else pfr.name)
        self._draw_reactor_inletoutlet_conns(g, last_psr, node_name=last_psr.name if draw_full_pfrs else pfr.name)

    def _draw_reactor_inletoutlet_conns(self, g: graphviz.Digraph, psr: CRN_PSR, node_name: str | None = None) -> None:
        outlet_reservoir = self._get_reservoir("outlet")
        node_name = node_name if node_name is not None else psr.name
        # Connections to inlets/outlets
        for inlet_name, mflow in psr.inlets:
            g.edge(inlet_name, node_name, label=f"(M) {inlet_name} => {psr.name}\\nṁ_g = {mflow * 1e3:.3} g/s")
        for inj_name, mflow in psr.injectors:
            g.edge(inj_name, node_name, label=f"([S]M) {inj_name} => {psr.name}\\nṁ_l = {mflow * 1e3:.3} g/s")
        if psr.outlet_conn is not None:
            mflow = next(o for o in psr.reactor.outlets if o.downstream is outlet_reservoir).mass_flow_rate
            ctype = "V" if psr.outlet_conn[0] is ConnType.PV else ("M" if self.pressure_dependent_mfc else "MV")
            label = f"{psr.name} => Outlet\\nṁ_g = {mflow * 1e3:.3} g/s"
            if SprayReactorBase.is_sprayreactor_and_on(psr.reactor):
                conn_out = next(o for o in psr.reactor.spray_outlets if o.downstream is outlet_reservoir)
                if conn_out.passes_spray:
                    label += f"\\nṁ_l = {conn_out.mf_liq_tot * 1e3:.3} g/s"
                    ctype = "[S]" + ctype
            g.edge(node_name, "outlet", label=f"({ctype}) {label}")

    def _draw_subnet_conns(
        self,
        g: graphviz.Digraph,
        subnet: SubNetwork,
        *,
        show_scc_conn: bool,
        conn_count: int = 0,
        psr_to_pfr_map: dict[CRN_PSR, CRN_PFR] | None = None,
    ) -> int:
        if psr_to_pfr_map is None:
            psr_to_pfr_map = {}
        outlet_reservoir = self._get_reservoir("outlet")
        for r in subnet.reactors:  # TODO: pfrs?
            _: object
            for down_reactor, *_ in r.downstream:
                # if both reactors are in the same PFR, skip connection (map only defined if not drawing full PFRs)
                # use get to return itself such that compares as false if either is not in any PFR
                if psr_to_pfr_map.get(r, r) == psr_to_pfr_map.get(down_reactor, down_reactor):
                    continue
                up_node_name = psr_to_pfr_map.get(r, r).name
                down_node_name = psr_to_pfr_map.get(down_reactor, down_reactor).name

                flow_dev = self.reactor_fd_map.get((r, down_reactor), None)
                if flow_dev is None:
                    raise ValueError(f"Flow device not found for connection from {r.name} to {down_reactor.name}")
                mflow_gas = (
                    flow_dev.mass_flow_rate
                    if isinstance(flow_dev, ct.FlowDevice)
                    else flow_dev.controller.mass_flow_rate
                )

                if down_reactor in subnet.reactors:  # normal connection
                    label = f"{flow_dev.name}\\nṁ_g = {mflow_gas * 1e3:.3} g/s"
                    if isinstance(flow_dev, SprayReactorConnector) and flow_dev.passes_spray:
                        label += f"\\nṁ_l = {flow_dev.mf_liq_tot * 1e3:.3} g/s"
                    g.edge(up_node_name, down_node_name, label=label)

                else:  # SCC connection
                    label_mfpart = f"\\nṁ_g = {mflow_gas * 1e3:.3} g/s"  # this is used only for gas only cases

                    spray_fdev = False
                    if isinstance(flow_dev, SprayReactorConnector) and flow_dev.passes_spray:
                        label_mfpart += f"\\nṁ_l = {flow_dev.mf_liq_tot * 1e3:.3} g/s"
                        spray_fdev = True

                    if show_scc_conn:
                        scc_node = f"scc_conn_{conn_count}"
                        g.node(scc_node, label=f"{flow_dev.name}", shape="diamond")

                        fdev_fakeout: FlowDeviceType
                        # iff flow_dev passes spray (spray_fdev is True), there is a spray outlet. otherwise, use normal
                        if isinstance(r.reactor, SprayReactorBase) and spray_fdev:
                            fdev_fakeout = next(o for o in r.reactor.spray_outlets if o.downstream is outlet_reservoir)
                            label_mfpart_out = (
                                f"\\nṁ_g = {fdev_fakeout.controller.mass_flow_rate * 1e3:.3} g/s"
                                f"\\nṁ_l = {fdev_fakeout.mf_liq_tot * 1e3:.3} g/s"
                            )
                        else:
                            fdev_fakeout = next(o for o in r.reactor.outlets if o.downstream is outlet_reservoir)
                            label_mfpart_out = f"\\nṁ_g = {fdev_fakeout.mass_flow_rate * 1e3:.3} g/s"
                        g.edge(up_node_name, scc_node, label=f"{fdev_fakeout.name}{label_mfpart_out}")

                        g.edge(
                            scc_node,
                            down_node_name,
                            label=f"{flow_dev.name}{label_mfpart}",
                        )
                        conn_count += 1
                    else:
                        g.edge(up_node_name, down_node_name, label=f"{flow_dev.name}{label_mfpart}")

        return conn_count

    @logtools.LogClass.logstart(message="Drawing graph...", level=3)
    def draw_graph(
        self,
        *,
        override_name: str | None = None,
        outformat: str = "pdf",
        species: bool | Literal["X", "Y"] | Iterable[str] = False,
        species_units: Literal["percent", "ppm"] = "percent",
        species_threshold: float = 1e-5,
        full_liquid_info: bool = False,
        draw_full_pfrs: bool = False,
        show_scc_conn: bool = False,
        ensure_all_initialised: bool = False,
        render: bool = True,
        **render_kwargs: Unpack[types.GVizRenderKwargs_NoFiles],
    ) -> graphviz.Digraph:
        """
        Draw the CRN as a graph using Graphviz.

        Parameters
        ----------
        override_name : str, optional
            The name of the output file. If None, the filename will be derived from the CRN instance.
        outformat : str, default "pdf"
            The output format for the graph. Can be any format supported by Graphviz (e.g., "pdf", "png", "svg").
        species : bool, "X", "Y", or iterable of str, default False
            Whether to include species information in the graph.
            If True or "X", includes mole fractions of all species.
            If "Y", includes mass fractions of all species.
            If an iterable of str, includes only the specified species (as mole fractions).
        species_units : {"percent", "ppm"}, default "percent"
            The units to use for species information in the graph.
        full_liquid_info : bool, default False
            Whether to include full liquid information (i.e. info per spray bin) for spray reactors in the graph.
        show_scc_conn : bool, default False
            Whether to explicitly show connections between strongly connected components (SCCs) in the graph.
            If True, connections between SCCs are shown in the way they are implemented, with a reservoir in between.
            Otherwise, the connections are shown as direct connections between reactors.
        draw_full_pfrs : bool, default False
            Whether to draw the full PFRs in the graph, including all discretized segments.
            By default, a single node represents a PFR.
        ensure_all_initialised : bool, default False
            Whether to ensure that all reactors are initialised before drawing the graph.
            If True, any uninitialised reactors will be initialised.
            This may lead to unexpected behaviour if the reactors are not in a valid state,
            so this option is False by default.
            Note that if a drawing attempt is made with this option off and uninitialised reactors,
            an error is likely to be thrown
        render : bool, default True
            Whether to render the graph using Graphviz.
            If False, the graph is returned as a `graphviz.Digraph` object without rendering.
        render_kwargs
            Additional keyword arguments to pass to the `render` method of the `graphviz.Digraph` object.

        Returns
        -------
        graphviz.Digraph
            The Graphviz Digraph object representing the CRN.
        """

        fname = override_name if override_name is not None else self.fullname + ".gv"
        if len(fname) == 0:
            raise ValueError("override_name cannot be empty string")
        outfile = fname + f".{outformat}"
        g: graphviz.Digraph = graphviz.Digraph(fname)

        if ensure_all_initialised:
            for subnet in self.subnets:
                if not subnet.initialised:
                    subnet.initialise()

        self._draw_inlets_outlets(
            g,
            full_liquid_info=full_liquid_info,
            species=species,
            species_units=species_units,
            species_threshold=species_threshold,
        )
        psr_to_pfr_map: dict[CRN_PSR, CRN_PFR] = {}
        for _, r in self.layout.name_to_reactor_map.values():
            if isinstance(r, CRN_PSR):
                self._draw_reactor(
                    g,
                    r,
                    species=species,
                    species_units=species_units,
                    species_threshold=species_threshold,
                    full_liquid_info=full_liquid_info,
                )
                self._draw_reactor_inletoutlet_conns(g, r)
            else:
                psr_to_pfr_map.update(dict.fromkeys(r.component_psrs, r))
                self._draw_pfr(
                    g,
                    r,
                    species=species,
                    species_units=species_units,
                    species_threshold=species_threshold,
                    full_liquid_info=full_liquid_info,
                    draw_full_pfrs=draw_full_pfrs,
                )

        # CONNECTIONS BETWEEN REACTORS
        conn_count = 0
        for subnet in self.subnets:
            conn_count = self._draw_subnet_conns(
                g,
                subnet,
                show_scc_conn=show_scc_conn,
                conn_count=conn_count,
                psr_to_pfr_map=psr_to_pfr_map if not draw_full_pfrs else None,
            )

        if render:
            graph_dir = Path("output_data", "CRN_graph")
            gdir_abs = config.PROJECT_ROOT / graph_dir
            g.render(
                filename=gdir_abs / fname,
                format=outformat,
                outfile=gdir_abs / outfile,
                **render_kwargs,
            )

            self.log(f"Saved graph drawing to file {graph_dir / fname}(.{outformat})", level=1)

        return g

    def _get_outlet_reactor(self) -> CRN_PSR:
        outlet_rs = [r for r in self.reactors if r.outlet_conn is not None]

        if len(outlet_rs) == 1:
            return outlet_rs[0]

        if len(outlet_rs) == 0:
            raise ValueError("No outlet reactor found in CRN.")
        raise ValueError("Multiple outlet reactors found in CRN, please specify which one to use.")

    @cached_property
    def outlet_reactor(self) -> CRN_PSR:
        return self._get_outlet_reactor()

    @overload
    def species_emissions(
        self,
        species: types.SequenceNotStr[str] | None = ...,
        *,
        basis: Literal["mass", "mole"] = ...,
        reactor_idx: int | None = ...,
        error_on_unknown: bool = ...,
        **concentration_kwargs: Unpack[chemtools.ConcentrationUnits_Kwargs_NoBasis],
    ) -> Mapping[str, float]: ...

    @overload
    def species_emissions(
        self,
        species: str,
        *,
        basis: Literal["mass", "mole"] = ...,
        reactor_idx: int | None = ...,
        error_on_unknown: bool = ...,
        **concentration_kwargs: Unpack[chemtools.ConcentrationUnits_Kwargs_NoBasis],
    ) -> float: ...

    def species_emissions(
        self,
        species: str | types.SequenceNotStr[str] | None = None,
        *,
        basis: Literal["mass", "mole"] = "mole",
        reactor_idx: int | None = None,
        error_on_unknown: bool = False,
        **concentration_kwargs: Unpack[chemtools.ConcentrationUnits_Kwargs_NoBasis],
    ) -> Mapping[str, float] | float:
        """
        Calculate the emissions of species at the outlet of the CRN.

        Parameters
        ----------
        species : str or sequence of str, optional
            The species for which to calculate emissions. If None, emissions for all species are returned.
        basis : {"mole", "mass"}, default "mole"
            Whether to express the emissions in terms of mole fractions or mass fractions.
        reactor_idx : int, optional
            The index of the reactor. If None, the default outlet reactor is used.
        error_on_unknown : bool, default False
            If True, a KeyError will be raised if a specified species is not found in the outlet.
            Otherwise, species not present in the outlet will be set to zero in the returned dictionary.
        **concentration_kwargs : dict
            Additional keyword arguments for concentration units conversion.
            See `chemtools.concentration_units` for details.

        Returns
        -------
        dict {str: float}or float
            The emissions of the specified species at the outlet of the CRN.
            Single value if a single species is specified, otherwise a dictionary of species and their emissions.
        """
        if not self.at_steady_state:
            raise RuntimeError("Reactor network not at steady state cannot get emissions.")

        outlet_reactor = self.reactors[reactor_idx] if reactor_idx is not None else self.outlet_reactor

        phase = outlet_reactor.reactor.phase
        fractions_dict: Mapping[str, float] = (
            phase.mass_fraction_dict() if basis == "mass" else phase.mole_fraction_dict()
        )
        full_kwargs: chemtools.ConcentrationUnits_Kwargs = {
            "unit_in": "fraction",
            "basis": basis,
            "gas": self.gas,
            **concentration_kwargs,
        }
        fractions_dict = chemtools.concentration_units(fractions_dict, **full_kwargs)

        if species is None:
            return fractions_dict

        if not error_on_unknown:
            return (
                fractions_dict.get(species, 0.0)
                if isinstance(species, str)
                else {s: fractions_dict.get(s, 0.0) for s in species}
            )

        # the following will automatically raise a KeyError for unknown species
        return fractions_dict[species] if isinstance(species, str) else {s: fractions_dict[s] for s in species}

    def is_spray_case(self) -> bool:
        """
        Check if the CRN contains any spray reactors.

        Returns
        -------
        bool
            True if the CRN contains at least one spray reactor, False otherwise.
        """
        return any(isinstance(r.reactor, SprayReactorBase) for r in self.reactors)

    def get_N_bins(self) -> int:
        """
        Get the number of spray bins in the CRN.

        Returns
        -------
        int
            The number of spray bins if the CRN contains spray reactors.
            0 if the CRN does not contain any spray reactors.
        """
        if not self.is_spray_case():
            return 0
        return next(r.reactor.spray.N_bins for r in self.reactors if isinstance(r.reactor, SprayReactorBase))

    def is_energy_on(self) -> bool:
        """
        Check if energy equations are enabled in the CRN.

        Returns
        -------
        bool
            True if energy equations are enabled, False otherwise.

        Notes
        -----
        This method checks if any of the reactors in the CRN have energy equations enabled.
        In principle, it is possible for some reactors to have energy equations enabled while others do not,
        but this is unexpected and not recommended. It can thus be generally assumed that if this value is True,
        all reactors have energy equations enabled, and if False, all reactors have energy equations disabled.
        """
        return any(r.reactor.energy_enabled for r in self.reactors)

    @override
    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()

        state["reservoirs"] = {}
        state["injectors"] = {}  # technically pickleable, but will be recreated, and has non-pickleable attributes
        state["reactor_fd_map"] = {}

        # solution array is pickleable, but the implementaion is buggy, so preferable to save separately and reload
        # e.g. it weirdly does not keep extra columns if there is only one row
        if self.solution_array is not None:
            self._update_solution_array()
            state["_solarr_data"] = self.solution_array.collect_data()
            del state["solution_array"]  # not pickleable, but will be recreated

        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        prevarr_data = state.pop("_solarr_data", None)
        if TYPE_CHECKING:  # we know this is a dict[str, types.FloatNDArr] | None
            assert isinstance(prevarr_data, dict) or prevarr_data is None

        self.__dict__.update(state)

        # in old pickles, solution_array is saved and can be directly loaded
        # in newer pickles this is avoided due to buggy behaviour, so recover from data instead
        if not hasattr(self, "solution_array") or self.solution_array is None:
            self.solution_array = None  # default if not available
            if prevarr_data is not None:
                sarr = ct.SolutionArray(self.gas)
                sarr.restore_data(prevarr_data)
                self.solution_array = sarr

        with logtools.suppress_logs():  # don't log CRN building on unpickling
            self._initialise_reactors()
            self._build_CRN()
            self.restore_from_solutionarray(raise_ifnone=False)  # set reactor state from solution array (if available)

    @override
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', at_steady_state={self.at_steady_state})"
