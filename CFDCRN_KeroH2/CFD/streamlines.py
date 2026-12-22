from __future__ import annotations

import math

import numpy as np
import scipy as sp

from CFDCRN_KeroH2.util import vectors

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import TypedDict, Unpack

    from CFDCRN_KeroH2.util.types import FloatNDArr


def _streamline_integrator(
    seed: tuple[float, ...],
    dp_func: Callable[[Iterable[float]], Iterable[float]],
    velocity_func: Callable[[tuple[float, ...]], Iterable[float]],
    terminate_if: Callable[[tuple[float, ...]], bool],
    max_steps: float,
) -> tuple[list[tuple[float, ...]], list[Iterable[float]]]:
    s_pos: list[tuple[float, ...]] = []
    s_vel: list[Iterable[float]] = []
    position = seed

    step = 0
    while True:
        V_vec = velocity_func(position)
        s_pos.append(position)
        s_vel.append(V_vec)

        step += 1
        if terminate_if(position) or np.any(np.isnan(position)) or step >= max_steps:
            break

        position = tuple(p + dp for p, dp in zip(position, dp_func(V_vec), strict=True))

    return s_pos, s_vel


if TYPE_CHECKING:

    class GenStreamline_Kwargs(TypedDict, total=False):
        dt: float | None
        dp: float | None
        dp_func: Callable[[Iterable[float]], Iterable[float]] | None
        terminate_if: Callable[[tuple[float, ...]], bool] | None
        max_steps: float | None
        reverse: bool


def gen_streamline(
    seed: tuple[float, ...],
    velocity_func: Callable[[tuple[float, ...]], Iterable[float]],
    /,
    *,
    dt: float | None = 1e-5,
    dp: float | None = None,
    dp_func: Callable[[Iterable[float]], Iterable[float]] | None = None,
    terminate_if: Callable[[tuple[float, ...]], bool] | None = None,
    max_steps: float | None = 1000,
    reverse: bool = False,
) -> tuple[FloatNDArr, FloatNDArr] | tuple[tuple[FloatNDArr, FloatNDArr], tuple[FloatNDArr, FloatNDArr]]:
    """ "
    Generate a streamline by integrating the velocity field starting from the seed position.
    Works for any number of dimensions.

    Parameters
    ---------
    seed : tuple of float
        The seed position of the streamline (e.g. x0, y0).
    velocity_func : ((float, ...)) -> (float, ...)
        A function that takes a position (e.g. x,y) and returns the velocity vector (e.g. u,v) at that point.
        Caller must ensure the function takes and returns the appropriate number of spatial dimensions.
    dt : float, default 1e-5
        The time step for integration. Changes in position determined by dt*V
    dp : float, optional
        The displacement step for integration. Changes in position determined by dp*unit(V). Overrides dt is provided.
    dp_func : ((float, ...)) -> (float, ...), optional
        A function that takes a velocity vector and returns the corresponding displacement vector.
        Overrides both dt and dp if provided.
    terminate_if : ((float, ...)) -> bool, default None
        A function that takes the current position and returns True if the streamline should terminate at that point.
        If None, the streamline will only terminate after max_steps.
        Caller must ensure the function takes the appropriate number of spatial dimensions.
    max_steps : int or None, default 1000
        The maximum number of integration steps to take. Can be set to None to terminate only based on `terminate_if`.
    reverse : bool, default False
        Whether to also find the streamline in the reverse direction (i.e. integrating backwards in time).
        If True, will return tuples for each direction (i.e. (`pos_fwd`, `vel_fwd`), (`pos_bwd`, `vel_bwd`)).

    Returns
    -------
    (tuple of array of float) or (tuple of tuples of array of float)
        Arrays (shape (`N_steps`, `N_dims`)) with the positions and velocity vectors along the streamline, respectively.
        Returns tuples for each direction if `reverse_direction` is True
        (i.e. (`pos_fwd`, `vel_fwd`), (`pos_bwd`, `vel_bwd`)).

    """
    if terminate_if is None:
        if max_steps is None:
            raise ValueError("Either terminate_if or max_steps must be provided.")

        def terminate_if(*_: tuple[float, ...]) -> bool:
            return False

    actual_dp_func: Callable[[Iterable[float]], Iterable[float]]
    if dp_func is not None:
        actual_dp_func = dp_func
    elif dp is not None:

        def actual_dp_func(V: Iterable[float]) -> tuple[float, ...]:
            newpt_tuple: tuple[float, ...] = tuple(dp * vectors.unit_vector(np.array(V, dtype=np.float64)))
            return newpt_tuple
    elif dt is not None:

        def actual_dp_func(V: Iterable[float], dt: float = dt) -> tuple[float, ...]:
            return tuple(dt * v for v in V)
    else:
        raise ValueError("At least one of dt, dp or dp_func must be provided.")

    if max_steps is None:
        max_steps = math.inf

    s_pos_fwd, s_vel_fwd = _streamline_integrator(seed, actual_dp_func, velocity_func, terminate_if, max_steps)
    arr_s_pos_fwd: FloatNDArr = np.array(s_pos_fwd)
    arr_s_vel_fwd: FloatNDArr = np.array(s_vel_fwd)
    if reverse:

        def dp_f_neg(V: Iterable[float]) -> tuple[float, ...]:
            return tuple(-dp for dp in actual_dp_func(V))

        s_pos_bwd, s_vel_bwd = _streamline_integrator(seed, dp_f_neg, velocity_func, terminate_if, max_steps)
        arr_s_pos_bwd: FloatNDArr = np.array(s_pos_bwd)
        arr_s_vel_bwd: FloatNDArr = np.array(s_vel_bwd)
        return (arr_s_pos_fwd, arr_s_vel_fwd), (arr_s_pos_bwd, arr_s_vel_bwd)

    return arr_s_pos_fwd, arr_s_vel_fwd


if TYPE_CHECKING:

    class LNDInterp_Kwargs(TypedDict, total=False):
        fill_value: float
        rescale: bool


def streamline_on_mesh(
    seed: tuple[float, ...],
    coords: FloatNDArr,
    velocity_field: FloatNDArr,
    interp_kwargs: LNDInterp_Kwargs | None = None,
    **kwargs: Unpack[GenStreamline_Kwargs],
) -> tuple[FloatNDArr, FloatNDArr] | tuple[tuple[FloatNDArr, FloatNDArr], tuple[FloatNDArr, FloatNDArr]]:
    V_fc: Callable[[tuple[float, ...]], Iterable[float]] = sp.interpolate.LinearNDInterpolator(
        coords, velocity_field, **(interp_kwargs if interp_kwargs is not None else {})
    )
    return gen_streamline(seed, V_fc, **kwargs)
