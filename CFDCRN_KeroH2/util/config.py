"""
Configuration file for CFDCRN_KeroH2 project.

The user can set `config.<option>` to change the default behavior of the code.

Note that many classes only evaluate the configuration at initialization,
so changing the configuration after creating objects may not have any effect.

It is also not excluded that the configuration may sometimes be evaluated at import time.
This is not intended, but users should be aware of the possibility.
"""

import os
import sys
from pathlib import Path

from CFDCRN_KeroH2.util import python_tools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util.types import AvailableSprayReactors, PossibleRGTCorrectionTypes

# increase recursion limit for deep CRN layouts
# it is virtually impossible to run anything without calling config, so this is a good place to set it
sys.setrecursionlimit(5000)

DEV_MODE: bool = False
"""If True, enables development mode, which enables the line profiler, among others"""

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
"""Root directory of the project. Used to find input data and other resources."""

CFD_DATA_DIR: Path = PROJECT_ROOT / "input_data" / "CFD"
"""Directory for CFD input files."""
EXP_DATA_DIR: Path = PROJECT_ROOT / "input_data" / "exp_data"
"""Directory for experimental data files."""

# Floor to zero below a certain threshold
SPRAY_REACTOR_RADIUS_CUTOFF: float = 1e-20
"""Cutoff radius for spray reactors. Droplets with radius below this value are considered to have zero radius."""
SPRAY_REACTOR_MLIQ_CUTOFF: float = 1e-20
"""Cutoff liquid mass for spray reactors. If the liquid mass goes below this value, it is considered to be zero.
    Note that this cutoff is also applied to liquid mass *flows*"""
SPRAY_REACTOR_ND_CUTOFF: float = 1e-3
"""Cutoff number of droplets for spray reactors. If the droplet count goes below this value, it is considered zero."""

SPRAY_REACTOR_NEG_TOL: float = 1e-20
"""Tolerance for negative values in spray reactors. Values below `-SPRAY_REACTOR_NEG_TOL` cause errors to be raised.
    This value should be equal or larger than the cutoff values."""
SPRAY_REACTOR_PERMISSIVENEG: bool = False
"""If True (default), any negative value in spray reactors is converted to zero.
If False, negative values (beyond the tolerance) will raise an error. Usually recommended to stay as False."""

DEFAULT_SPRAY_REACTOR_TYPE: AvailableSprayReactors = "m_liquid"
"""Default type of spray reactor to use. Can be either "N_droplets" or "m_liquid"."""

SOLVER_RTOL: float = 1e-12
"""Relative tolerance for ODE solver. Lowest possible: 1e-16."""
SOLVER_ATOL: float = 1e-16
"""Absolute tolerance for ODE solver. Lowest possible: 1e-19."""

T_MAX: float = 3000.0  # maximum temperature for scaling (used in spray reactors)
"""Maximum temperature for scaling in spray reactors. Used to convert temperature to a dimensionless form.
    Important when trying to use the `solve_steady()` solver, as it only allows values up to 1.0"""
ND_MAX: float = 1e9  # maximum number of droplets per spray reactor (for scaling)
"""Maximum number of droplets for scaling in spray reactors. Used to convert droplet count to a dimensionless form.
    Important when trying to use the `solve_steady()` solver, as it only allows values up to 1.0"""

# T liquid, N droplets, r droplet
DEFAULT_T_LIQUID: float = 300.0
"""Default initial temperature (K) of the liquid in spray reactors when not specified."""
DEFAULT_R_DROPLET: float = 0.0
"""Default initial radius (m) of droplets in spray reactors when not specified."""
DEFAULT_M_LIQUID: float = 0.0
"""Default initial mass (kg) of liquid in spray reactors when not specified."""
DEFAULT_SPRAY_PARAMS = (DEFAULT_T_LIQUID, DEFAULT_M_LIQUID, DEFAULT_R_DROPLET)
"""Default initial spray parameters (T_liquid, m_liquid, r_droplet) for spray reactors when not specified."""

DEFAULT_N_SPRAY_BINS: int = 1
"""Default number of spray bins for spray reactors when not specified. Must be a positive integer."""

DEFAULT_GAS_TEMP: float = 293.15  # i.e. 20°C
"""Default gas temperature (K) for Cantera gas objects when not specified."""
DEFAULT_FUEL_TEMP: float = DEFAULT_T_LIQUID  # by default same as (init) DEFAULT_T_LIQUID, but user can set separately
"""Default fuel temperature (K) for CRN inlet parameters (when not specified)."""
HIGH_TEMP: float = 1500.0
"""Default high temperature (K) for hot flow conditions when not specified."""

DEFAULT_RR_Q: float = 3.0
"""Default Rosin-Rammler exponent (measure of spread of drop sizes) for spray reactors"""

DEFAULT_CRN_INLET_PARAMS: dict[str, float] = {"PW": 10e3, "AAI": 0.2, "mdot_air": 6.68e-3}
"""Default inlet parameters for all cases.
    Includes power at 10 KW, AAI at 0.2, and air mass flow rate at 6.68 g/s.
    Can fully define the inlet conditions together with HPS (and the default temperatures)."""

DEFAULT_PFR_N_COMPONENTS: int = 10
"""Default number of components for PFR reactors when not specified. Must be a positive integer."""

DEFAULT_MF_CONN_RGT_THRESHOLD: float = 0.95
"""Default threshold to determine a special case of flow phase ratio vs mass phase ratio in the connection
    between two reactors. If the ratio of liquid and gas in the upstream reactor AND
    the ratio of liquid and gas in the flow (from CFD) are both BELOW this threshold,
    a known ratio of liquid and gas in the flow is used to determine the mass flow split between the two reactors.

    See (function TBD) for more details."""

USE_RGT_CORRECTION_SPRAYCONN: PossibleRGTCorrectionTypes = "piecewise"
"""If True, the a correction factor based on CFD data is applied to

    See (function TBD) for more details."""


RUN_PARALLEL: bool = True
"""If True, the code will run in parallel using multiprocessing when possible. If False, it will run serially"""

MAX_PROCESSES: int = os.cpu_count() or 1  # os.cpu_count can return None (rare but possible), so default to 1
"""Maximum number of processes to use for parallel execution. Defaults to the number of CPU cores available."""


def curr_config() -> dict[str, object]:
    glob: dict[str, object] = globals()
    return python_tools.filter_locvariables(
        glob, exclude={"TYPE_CHECKING", "curr_config", "orig_config", "set_config", "get_config_changes"}
    )


def set_config(**kwargs: object) -> None:
    glob: dict[str, object] = globals()
    glob.update(kwargs)


orig_config = curr_config()


def get_config_changes() -> dict[str, tuple[object, object]]:
    """
    Returns a dictionary of configuration changes made since the original configuration.
    The keys are the names of the changed variables, and the values are tuples of (original_value, current_value).
    """
    curr = curr_config()
    changes: dict[str, tuple[object, object]] = {}
    for key in orig_config | curr:
        if key not in orig_config:
            changes[key] = (None, curr[key])  # must be in curr
        elif key not in curr:
            changes[key] = (orig_config[key], None)  # must be in orig
        elif orig_config[key] != curr[key]:
            changes[key] = (orig_config[key], curr[key])
    return changes
