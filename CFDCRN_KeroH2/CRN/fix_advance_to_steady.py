from __future__ import annotations

import math
from typing import Literal, overload  # overload is needed at runtime

import cantera as ct
import numpy as np

from CFDCRN_KeroH2.util import logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util import types


@overload
def advance_to_steady(
    rnet: ct.ReactorNet,
    *,
    max_steps: int = ...,
    residual_threshold: float = ...,
    atol: float = ...,
    adjust_residual_dt: bool = ...,
    return_residuals: Literal[False] = ...,
    return_state_history: Literal[False] = ...,
    save_step: int | None = ...,
    N_saves: int = ...,
) -> tuple[tuple[Literal[True], None] | tuple[Literal[False], Exception], None, None]: ...


@overload
def advance_to_steady(
    rnet: ct.ReactorNet,
    *,
    max_steps: int = ...,
    residual_threshold: float = ...,
    atol: float = ...,
    adjust_residual_dt: bool = ...,
    return_residuals: Literal[True] = ...,
    return_state_history: Literal[False] = ...,
    save_step: int | None = ...,
    N_saves: int = ...,
) -> tuple[tuple[Literal[True], None] | tuple[Literal[False], Exception], list[float], None]: ...


@overload
def advance_to_steady(
    rnet: ct.ReactorNet,
    *,
    max_steps: int = ...,
    residual_threshold: float = ...,
    atol: float = ...,
    adjust_residual_dt: bool = ...,
    return_residuals: Literal[False] = ...,
    return_state_history: Literal[True] = ...,
    save_step: int | None = ...,
    N_saves: int = ...,
) -> tuple[tuple[Literal[True], None] | tuple[Literal[False], Exception], None, types.Float2DArr]: ...


@overload
def advance_to_steady(
    rnet: ct.ReactorNet,
    *,
    max_steps: int = ...,
    residual_threshold: float = ...,
    atol: float = ...,
    adjust_residual_dt: bool = ...,
    return_residuals: Literal[True] = ...,
    return_state_history: Literal[True] = ...,
    save_step: int | None = ...,
    N_saves: int = ...,
) -> tuple[tuple[Literal[True], None] | tuple[Literal[False], Exception], list[float], types.Float2DArr]: ...


def advance_to_steady(
    rnet: ct.ReactorNet,
    *,
    max_steps: int = 10000,
    residual_threshold: float = 0.0,
    atol: float = 0.0,
    adjust_residual_dt: bool = True,
    return_residuals: bool = False,
    return_state_history: bool = False,
    save_step: int | None = None,
    N_saves: int = 1000,
) -> tuple[tuple[Literal[True], None] | tuple[Literal[False], Exception], list[float] | None, types.Float2DArr | None]:
    r"""
    Advance the reactor network in time until steady state is reached.

    The steady state is defined by requiring that the state of the system
    only changes below a certain threshold. The residual is computed using
    feature scaling:

    .. math:: r = \left| \frac{x(t + \Delta t) - x(t)}{\text{max}(x) + \text{atol}} \right|
            \cdot \frac{1}{\sqrt{n_x}} \cdot \Delta t

    Parameters
    ----------
    rnet : ct.ReactorNet
        The reactor network to be advanced to steady state.

    max_steps : int, default 10000
        Maximum number of steps to be taken.
    residual_threshold : float, optional
        Threshold below which the feature-scaled residual r should drop such
        that the network is defines as steady state. By default, residual_threshold
        is 10 times the solver rtol.
    atol : float, optional
        The smallest expected value of interest. Used for feature scaling.
        By default, this atol is identical to the solver atol.

    Returns
    -------
    success: bool
        True if the network reached steady state, False otherwise.
    err: Exception or None
        Error message if the network did not reach steady state, None otherwise.
    residuals: np.ndarray (or None)
        The residual time series. Only returned if `return_residuals` is set to `True`.
    state_history: np.ndarray (or None)
        The state history. Only returned if `return_state_history` is set to `True`.

    Other Parameters
    ----------------
    adjust_residual_dt : bool, default True
        Whether to adjust the residual by the time step.
        This is useful for stiff systems, where the time step can become very small.
    return_residuals : bool, default False
        If set to `True`, this function returns the residual time series
        as a vector with length `max_steps`.
    return_state_history : bool, default False
        If set to `True`, this function returns the state history as a 2D array
    save_step : int, optional
        If set, the state history is saved every `save_step` steps.
        If None, it is set to `max_steps // N_saves`.
        Note that the state history may have up to `N_saves + 1` entries, as the last state is always saved.
        Only relevant if `return_state_history` is set to `True`.
    N_saves : int, default 1000
        Maximum number of state history entries to save.
        Only used if `save_step` is None and `return_state_history` is set to `True`.

    Notes
    --------
    This function is a modified version of Cantera's `advance_to_steady_state` function for a reactor network.
    It is improved by taking the time step into account when computing the residual,
    and by allowing to return the state history.
    """
    # get default tolerances:
    if not atol:
        atol = rnet.atol
    if not residual_threshold:
        residual_threshold = 10.0 * rnet.rtol
    if residual_threshold <= rnet.rtol:
        raise RuntimeError(
            "Residual threshold (" + str(residual_threshold) + ") should be above solver rtol (" + str(rnet.rtol) + ")"
        )
    residuals: list[float] = []
    save_step = max(save_step or max_steps // N_saves, 1)
    state_history = []
    # check if system is initialized
    if not rnet.n_vars:
        rnet.reinitialize()

    scaling_n_vars = 1 / math.sqrt(rnet.n_vars)

    s_and_err: tuple[Literal[True], None] | tuple[Literal[False], Exception] = (True, None)

    max_state_values = rnet.get_state()  # denominator for feature scaling
    step = 0  # safety just in case max_steps is 0 or negative, when the loop would not be entered, and step not defined
    prev_state = rnet.get_state()
    for step in range(max_steps):
        try:
            ti = rnet.time
            # take 10 steps (just to increase speed)
            for _ in range(10):
                rnet.step()
            tf = rnet.time
            dt = tf - ti
        except ct.CanteraError as e:
            s_and_err = (False, e)
            break  # no need to continue if the solver failed

        state: types.Float1DArr = rnet.get_state()
        max_state_values = np.maximum(max_state_values, state)
        # determine feature_scaled residual
        residual: float = np.linalg.norm((state - prev_state) / (max_state_values + atol)) * scaling_n_vars
        if adjust_residual_dt:
            residual /= dt

        if step % 10 == 0 or step == max_steps - 1:
            logtools.log(f"Step {step}: dt = {dt:.4e}, residual = {residual:.4e}", level=3)
            if math.isclose(dt, 0.0) and residual == math.inf:
                err = RuntimeError(f"Residuals have blown up to infinity at step {step}.")
                s_and_err = (False, err)
                break
        if return_residuals:
            residuals.append(residual)
        if return_state_history and (step % save_step == 0 or step == max_steps - 1):  # always save last
            state_with_time: types.Float1DArr = np.hstack((tf, state))
            state_history.append(state_with_time)

        prev_state = state
        if residual < residual_threshold:
            break

    if step == max_steps - 1:
        # this exception may never be raised but the wrapper functions expect an exception
        err = RuntimeError(f"Maximum number of steps ({max_steps}) reached before convergence below maximum residual")
        s_and_err = (False, err)

    ret_residuals = residuals if return_residuals else None
    ret_state_history: types.Float2DArr | None = np.array(state_history) if return_state_history else None

    return s_and_err, ret_residuals, ret_state_history
