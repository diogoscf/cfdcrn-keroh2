from __future__ import annotations

import math

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Protocol, TypedDict, Unpack

    from CFDCRN_KeroH2.bridge.run_stack import LoadOrGenLayoutKwargs
    from CFDCRN_KeroH2.CRN import CRN_inlet_params, CRN_layout

    class CfdCrnName_Kwargs(TypedDict, total=False):
        mechanism: str | None
        HPS: float
        spray: bool | str | None
        solve_energy: bool
        cluster_type: str | None
        cfd_solver: str | None
        spray_layout_kwargs: LoadOrGenLayoutKwargs | None

    class CfdCrnNameCallable(Protocol):
        def __call__(
            self,
            *,
            mechanism: str | None,
            HPS: float,
            spray: bool | str | None = None,
            solve_energy: bool = True,
            cluster_type: str | None = None,
            cfd_solver: str | None = None,
            spray_layout_kwargs: LoadOrGenLayoutKwargs | None = None,
        ) -> str: ...


def cfdcrn_name(
    *,
    mechanism: str | None,
    HPS: float,
    spray: bool | str | None = None,
    solve_energy: bool = True,
    cluster_type: str | None = None,
    cfd_solver: str | None = None,
    spray_layout_kwargs: LoadOrGenLayoutKwargs | None = None,
) -> str:
    if spray is None:
        if spray_layout_kwargs is not None:
            if spray_layout_kwargs.get("force_spray_reactors"):
                spray = True  # at least some have spray
            elif spray_layout_kwargs.get("force_non_spray_reactors") is True:
                spray = "nospray"  # this would normally have spray, so make it clear that not spray
        if spray is None:  # not set yet
            spray = HPS < 1.0

    bins_part = ""  # by default (no spray or unknown N bins)
    if spray and spray_layout_kwargs is not None and (Nb := spray_layout_kwargs.get("N_spray_bins")) is not None:
        bins_part = f"_{Nb}bin" + ("s" if Nb > 1 else "")

    if cfd_solver is None and spray_layout_kwargs is not None:
        cfd_solver = spray_layout_kwargs.get("cfd_solver", "RANS")  # RANS is default if not specified

    clustering_part = cluster_type + "_" if cluster_type is not None else ""
    spray_part = spray + "_" if isinstance(spray, str) else "spray_" if spray else ""
    mech_part = "".join(mechanism.split(".")[:-1]) + "_" if mechanism is not None else ""
    energy_part = "solveenergy" if solve_energy else "noenergy"

    return f"{cfd_solver}_{clustering_part}{mech_part}{HPS:.2f}_{spray_part}{energy_part}{bins_part}"


def append_to_cfdcrn_name_fc(append_str: str) -> CfdCrnNameCallable:
    def fc(**kwargs: Unpack[CfdCrnName_Kwargs]) -> str:
        return cfdcrn_name(**kwargs) + "_" + append_str

    return fc


def crn_layout_name(*, HPS: float, cfd_solver: str, cluster_type: str = "manualcluster") -> str:
    return f"layout_{cluster_type}_{HPS:.2f}_{cfd_solver}"


def check_layout_inlet_consistency(
    layout: CRN_layout, inlet_params: CRN_inlet_params, *, assume_prevap: bool = False
) -> tuple[bool, list[str]]:
    """
    Check that the layout and inlet parameters are consistent.

    Parameters
    ----------
    layout : CRN_layout
        The layout to check.
    inlet_params : CRN_inlet_params
        The inlet parameters to check against.

    assume_prevap : bool, default False
        If True, assume that the liquid fuel is pre-vaporized.

    Returns
    -------
    bool
        True if the layout and inlet parameters are consistent, False otherwise.
    list of str
        A list of messages describing the inconsistencies. Empty list if consistent.
    """
    consistency_msgs: list[str] = []
    gas_inflow_layout: float = sum(v.sum() for v in layout.inlet_conn.values())
    liq_inflow_layout: float = sum(v.sum() for v in layout.inj_conn.values())

    if not math.isclose(inlet_params["mdot_overall"], gas_inflow_layout + liq_inflow_layout, rel_tol=1e-6):
        consistency_msgs.append(
            f"Total mass flow mismatch: layout = {gas_inflow_layout + liq_inflow_layout:.6}, "
            f"inlet = {inlet_params['mdot_overall']:.6}."
        )

    gas_ip = inlet_params["mdot_gas"]
    liq_ip = inlet_params["mdot_kero"]
    if assume_prevap:
        gas_ip += liq_ip
        liq_ip = 0.0

    if not math.isclose(gas_ip, gas_inflow_layout, rel_tol=1e-6):
        consistency_msgs.append(f"Gas mass flow mismatch: layout = {gas_inflow_layout:.6}, inlet = {gas_ip:.6}.")
    if not math.isclose(liq_ip, liq_inflow_layout, rel_tol=1e-6):
        consistency_msgs.append(f"Liquid mass flow mismatch: layout = {liq_inflow_layout:.6}, inlet = {liq_ip:.6}")

    outflow_layout: float = layout.outlet_massflow.sum()
    # cannot know outlet mass flow if there are valve outlets
    if not any(layout.outlet_pvalve) and not math.isclose(inlet_params["mdot_overall"], outflow_layout, rel_tol=1e-6):
        consistency_msgs.append(
            f"Total mass flow mismatch: layout = {outflow_layout:.6}, inlet = {inlet_params['mdot_overall']:.6}."
        )

    return (len(consistency_msgs) == 0), consistency_msgs
