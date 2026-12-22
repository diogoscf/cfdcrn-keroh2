from __future__ import annotations

from collections.abc import Iterable  # isinstance check at runtime

from CFDCRN_KeroH2.plotting.util import figax

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Unpack

    import matplotlib.artist as mpl_artist
    import matplotlib.axes as mpl_axes

    from CFDCRN_KeroH2.CRN import CRN_HOPE
    from CFDCRN_KeroH2.CRN.inlet_params import NumParamsKeys
    from CFDCRN_KeroH2.util import types


def plot_compare(
    crns: Iterable[CRN_HOPE] | None = None,
    y_values: Iterable[float] | Callable[[CRN_HOPE], float] | None = None,
    *,
    ax: mpl_axes.Axes | None = None,
    x_values: Iterable[float] | Callable[[CRN_HOPE], float] | NumParamsKeys | None = None,
    **plot_kwargs: Unpack[types.AxPlotKwargs],
) -> tuple[mpl_axes.Axes, list[mpl_artist.Artist], list[float], list[float]]:
    """
    Plot the NOx production per pathway for a list of CRN_HOPE objects.

    Parameters
    ----------
    crns : iterable of CRN_HOPE, optional
        The CRN_HOPE objects to analyse for plotting.
        Required if `y_values` or `x_values` are provided as callables, or if `x_values` is provided as a string.
    y_values : iterable of float or (CRN_HOPE) -> float, optional
        Either a function that takes a CRN_HOPE object and returns the value to plot on the y-axis,
        or directly a list of values to plot on the y-axis.
        If not provided, the y values will be the index of the CRN_HOPE objects.

    ax : mpl_axes.Axes, optional
        Axis to plot on. New one created if not provided.
    x_values : iterable of float or (CRN_HOPE) -> float or str, optional
        The x-axis range to plot. Should be a range of values corresponding to the CRN_HOPE objects
          a callable that takes a CRN_HOPE object and returns a float, or a string corresponding to a key in the
          CRN_HOPE.inlet_params dictionary. In the latter case, only keys returning float values are valid.
        If not provided, the x-axis will be the index of the CRN_HOPE objects.

    Returns
    -------
    mpl_axes.Axes
        The axis on which the plot was made.
    list[mpl_artist.Artist]
        The list of artists created during the plotting.
    list[float], list[float]
        The x-axis and y-axis values used for plotting.
    """
    if ax is None:
        _, ax = figax()

    x_vals: list[float] = []
    y_vals: list[float] = []
    if crns is not None:
        i = -1  # in case len(crns) = 0, so that len_cases = 0
        for i, crn in enumerate(crns):  # noqa: B007  # loop variable used outside of loop to get length of iterator
            # exclude iterable in case callable and iterable (unlikely but possible)
            if callable(y_values) and not isinstance(y_values, Iterable):
                y_vals.append(y_values(crn))
            if callable(x_values) and not isinstance(x_values, Iterable):
                x_vals.append(x_values(crn))

            elif isinstance(x_values, str):
                if x_values not in crn.inlet_params:
                    raise ValueError(f"x_values string '{x_values}' not found in CRN_HOPE.inlet_params")
                x_val = crn.inlet_params[x_values]
                if not isinstance(x_val, float):
                    raise TypeError(f"x_values string '{x_values}' does not correspond to a float in inlet_params")
                x_vals.append(x_val)

        len_cases = i + 1  # last value of i is the length of the iterator

        # str is iterable so must exclude
        if x_values is None or (isinstance(x_values, Iterable) and not isinstance(x_values, str)):
            x_vals = list(x_values) if x_values is not None else list(range(len_cases))
        if y_values is None or isinstance(y_values, Iterable):
            y_vals = list(y_values) if y_values is not None else list(range(len_cases))
    else:
        if callable(y_values):
            raise ValueError("crns must be provided if y_values is a callable")
        if callable(x_values) or isinstance(x_values, str):
            raise ValueError("crns must be provided if x_values is a callable or a string")

        if y_values is not None:
            y_vals = list(y_values)
            len_cases = len(y_vals)
            x_vals = list(x_values) if x_values is not None else list(range(len_cases))
        elif x_values is not None:
            x_vals = list(x_values)
            len_cases = len(x_vals)
            y_vals = list(range(len_cases))  # y_values is None so need to generate here
        else:
            raise ValueError("Either crns or y_values or x_values must be provided")

    artists: list[mpl_artist.Artist] = []
    plot_kw = plot_kwargs or {}
    artists.extend(ax.plot(x_vals, y_vals, **plot_kw))

    return ax, artists, x_vals, y_vals
