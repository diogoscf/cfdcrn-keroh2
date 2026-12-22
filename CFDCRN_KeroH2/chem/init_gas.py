from __future__ import annotations

import weakref
from typing import override

import cantera as ct

from CFDCRN_KeroH2.chem.mechanisms import MECH_KERO_MAP
from CFDCRN_KeroH2.util import config

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypedDict, Unpack

    class GasKwargs(TypedDict, total=False):
        origin: ct.solutionbase._SolutionBase | None
        yaml: str | None
        thermo: str | None
        species: Sequence[ct.thermo.Species] | None
        reactions: Sequence[ct.reaction.Reaction] | None
        init: bool


def init_gas_kero(
    mech_file_name: str,
    *,
    init_thermo: dict[str, float] | None = None,
    init_X: dict[str, float] | None = None,
    raise_error_nokero: bool = True,
    **kwargs: Unpack[GasKwargs],
) -> tuple[ct.Solution, dict[str, float]]:
    """
    A helper function to initialize a Cantera Solution object for kerosene combustion.
    Also returns the appropriate kero composition for the given mechanism.

    Parameters
    ---------
    mech_file_name : str
        The name of the mechanism file, e.g. 'Z79_JetA.yaml'
    init_thermo : dict[str, float], optional
        The initial thermodynamic state.
    init_X : dict[str, float], optional
        The initial gas composition.

    raise_error_nokero : bool, default True
        If True, raise an error if the mechanism is not mapped to a kerosene composition.
        Otherwise, returns the gas object and `{}` for the kero composition.
    **kwargs
        Additional arguments to pass to ct.Solution

    Returns
    -------
    tuple[ct.Solution, dict[str, float]]
        The Cantera Solution object created, and the corresponding kerosene composition.
    """

    gas = init_gas(mech_file_name, init_thermo=init_thermo, init_X=init_X, **kwargs)
    if mech_file_name in MECH_KERO_MAP:
        kero = MECH_KERO_MAP[mech_file_name]
    else:
        if raise_error_nokero:
            raise ValueError(
                f"Mechanism {mech_file_name} not mapped to a kerosene composition. Call init_gas directly if needed."
            )

        kero = {}

    return gas, kero


class _PatchSolution(ct.Solution):
    # Patch cantera Solution class to allow for pickling
    # the current implementation causes _references to be set to None on unpickle
    # reason is it is set to None at cinit (called by __new__ so also on unpickle),
    # but only set to WeakKeyDictionary at init (called by __init__ so not on unpickle)
    # this is fine for most use cases, but not when trying to init a Quantity object with unpickled Solution

    @override
    def __setstate__(self, pkl: str) -> None:
        super().__setstate__(pkl)
        self._references: weakref.WeakKeyDictionary[object, bool] = weakref.WeakKeyDictionary()


# The following two functions are modified from S.R. van Dalen's work
# https://resolver.tudelft.nl/uuid:a0dfe5d4-a42b-4cf8-b180-d1cd7fc3765f


def init_gas(
    mech_file_name: str,
    *,
    init_thermo: dict[str, float] | None = None,
    init_X: dict[str, float] | None = None,
    **kwargs: Unpack[GasKwargs],
) -> ct.Solution:
    """
    A wrapper around ct.Solution that looks for the mechanism file in the data/kinetic_mechanisms folder.

    Parameters
    ---------
    mech_file_name : str
        The name of the mechanism file, e.g. 'gri30.yaml'
    init_thermo : dict[str, float], optional
        The initial thermodynamic state. Must contain either (T, P), (T, D), (H, P), (U, V), (S, P) or (S, V)
    init_X : dict[str, float], optional
        The initial gas composition.
    **kwargs
        Additional arguments to pass to ct.Solution

    Returns
    -------
    ct.Solution
        The Cantera Solution object created.
    """

    # I wanted this to be a subclass of ct.Solution
    # But the implementation of ct.Solution makes this pretty much impossible

    mech_path = config.PROJECT_ROOT / "input_data" / "kinetic_mechanisms" / mech_file_name
    gas = _PatchSolution(mech_path, **kwargs)

    if init_X is not None:
        gas.X = init_X

    if init_thermo is not None:
        set_thermo(gas, init_thermo)

    return gas


def set_thermo(gas: ct.Solution, thermo_state: dict[str, float]) -> None:
    """
    A helper function to set the thermo state of a Cantera Solution object.

    Parameters
    ---------
    gas : ct.Solution
        The Cantera Solution object to set the state of.
    thermo_state : dict[str, float]
        A dictionary containing the thermodynamic state.
    """
    # set thermodynamic initial state
    if "T" in thermo_state and "P" in thermo_state:
        gas.TP = thermo_state["T"], thermo_state["P"]
    elif "T" in thermo_state and "D" in thermo_state:
        gas.TD = thermo_state["T"], thermo_state["D"]
    elif "H" in thermo_state and "P" in thermo_state:
        gas.HP = thermo_state["H"], thermo_state["P"]
    elif "U" in thermo_state and "V" in thermo_state:
        gas.UV = thermo_state["U"], thermo_state["V"]
    elif "S" in thermo_state and "P" in thermo_state:
        gas.SP = thermo_state["S"], thermo_state["P"]
    elif "S" in thermo_state and "V" in thermo_state:
        gas.SV = thermo_state["S"], thermo_state["V"]
    else:
        raise ValueError("Invalid thermo state. Must contain either (T, P), (T, D), (H, P), (U, V), (S, P) or (S, V).")
