from __future__ import annotations

from collections.abc import Iterable, Sequence  # isinstance check at runtime

import numpy as np

from CFDCRN_KeroH2.chem.nox_reactions import NOxPath
from CFDCRN_KeroH2.plotting.util import ColourMarkerCycler, figax
from CFDCRN_KeroH2.postprocessing.nox_pathways import crn_net_nox_rates, set_noxrates_units
from CFDCRN_KeroH2.util import logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Collection
    from typing import Literal

    import matplotlib.artist as mpl_artist
    import matplotlib.axes as mpl_axes

    from CFDCRN_KeroH2.CRN import CRN_HOPE
    from CFDCRN_KeroH2.CRN.inlet_params import NumParamsKeys
    from CFDCRN_KeroH2.CRN.layout import CRN_PSR
    from CFDCRN_KeroH2.util import types


def get_noxpaths_lines(
    crns: Iterable[CRN_HOPE],
    *,
    x_values: Iterable[float] | Callable[[CRN_HOPE], float] | NumParamsKeys | None = None,
    noxpath_order: Collection[NOxPath] | None = None,
    unit: Literal["rates", "fraction", "total"] = "rates",
    minval: float = 0.0,
    filter_method: Callable[[CRN_PSR], bool] | None = None,
) -> tuple[dict[NOxPath, list[float]], list[float] | None, list[NOxPath], list[float]]:
    x_range = None if x_values is None else ([] if callable(x_values) or isinstance(x_values, str) else list(x_values))
    noxpath_order = list(noxpath_order) if noxpath_order is not None else list(NOxPath)
    path_to_lines: dict[NOxPath, list[float]] = {k: [] for k in noxpath_order}
    paths_to_remove = set(path_to_lines)  # will be removed if no data above minval found (set of dict is its keys)

    for crn in crns:
        xval: float | None = None
        if isinstance(x_values, str):
            ip_value = crn.inlet_params[x_values]
            if TYPE_CHECKING:
                assert isinstance(ip_value, float)
            xval = ip_value
        elif callable(x_values) and not isinstance(x_values, Iterable):
            xval = x_values(crn)
        if xval is not None and x_range is not None:  # x_range is never None if xval is not None, but needed for typing
            x_range.append(xval)

        # take all values => process minval below
        nox_rates = crn_net_nox_rates(crn, unit_out=unit, minval=0.0, filter_method=filter_method)

        for path in noxpath_order:
            nox_rate = nox_rates.get(path, 0.0)
            if abs(nox_rate) > minval:  # not >= as e.g. 0.0 should be discarded if minval=0.0
                paths_to_remove.discard(path)
            else:
                nox_rate = 0.0  # don't cause unexpected jumps
            plot_val = nox_rate
            path_to_lines[path].append(plot_val)

    for path in paths_to_remove:
        del path_to_lines[path]
        if path in noxpath_order:
            noxpath_order.remove(path)

    residence_times = [sum(r.volume for r in crn.reactors) / crn.inlet_params["mdot_overall"] for crn in crns]

    return path_to_lines, x_range, noxpath_order, residence_times


def plot_nox_compare(
    crns: Iterable[CRN_HOPE] | None = None,
    ax: mpl_axes.Axes | None = None,
    *,
    path_to_lines: dict[NOxPath, list[float]] | None = None,
    cumulative: bool = False,
    x_values: Iterable[float] | Callable[[CRN_HOPE], float] | None = None,
    noxpath_order: Collection[NOxPath] | None = None,
    unit: Literal["rates", "fraction", "total"] | None = None,
    minval: float = 0.0,
    fill_between: bool = True,
    residence_times: list[float] | None = None,
    filter_method: Callable[[CRN_PSR], bool] | None = None,
    plot_total: bool | types.AxPlotKwargs | None = None,
    plot_kwargs: types.AxPlotKwargs | Sequence[types.AxPlotKwargs] | ColourMarkerCycler | None = None,
    fill_between_kwargs: types.FillBtwnKwargs | Sequence[types.FillBtwnKwargs] | None = None,
) -> tuple[mpl_axes.Axes, list[mpl_artist.Artist]]:
    """
    Plot the NOx production per pathway for a list of CRN_HOPE objects.

    Parameters
    ----------
    crns : iterable of CRN_HOPE, optional
        The CRN_HOPE objects to analyse for plotting.
        Must be provided if `path_to_lines` is not provided.
    ax : mpl_axes.Axes, optional
        Axis to plot on. New one created if not provided.
    path_to_lines : dict[NOxPath, list[float]], optional
        Precomputed lines to plot. If provided, `crns` is ignored.
    cumulative : bool, default True
        If True, NOx rates are plotted on top of one another, to also represent the total.
        If False, each pathway is plotted on a separate line.
    x_range : iterable of float, optional
        The x-axis range to plot. Should correspond to each of the CRN_HOPE objects.
        If not provided, the x-axis will be the index of the CRN_HOPE objects.
    unit : {"rates", "fraction", "total"}, optional
        The unit of the output rates. `"fraction"` means the rates are expressed as a fraction of the total NOx rate.
        Both `"rates"` and `"total"` mean the total NOx vaues, in kmol/s for `rates` and as `kmol` for `total`.
        If not provided, defaults to `"rates"` if `path_to_lines` is not provided,
        else uses the unit of the provided `path_to_lines`.
        If provided and `path_to_lines` is provided, the unit of `path_to_lines` is converted to the requested unit,
        assuming the user-provided values are in kmol/s.
    minval : float, default 0.0
        Minimum value for the rates. Rates below this value will be set to 0.0.
        The unit depends on the `unit` parameter.
    fill_between : bool, default True
        If True, the area under the lines will be filled with a transparent color.
        Only works if `cumulative` is True (ignored otherwise).
    residence_times : list of float, optional
        The residence times corresponding to each of the CRN_HOPE objects.
        Required if (and only if) `unit` is "total" and `path_to_lines` is provided, to convert the rates to total NOx.

    Returns
    -------
    tuple[mpl_axes.Axes, list[mpl_artist.Artist]]
        The axis and the list of artists created during the plotting.
    """
    if ax is None:
        _, ax = figax()

    if path_to_lines is None:
        if crns is None:
            raise ValueError("Either crns or path_to_lines must be provided.")
        if unit is None:
            unit = "rates"  # default if not provided
        path_to_lines, x_range, noxpath_order, _ = get_noxpaths_lines(
            crns,
            x_values=x_values,
            noxpath_order=noxpath_order,
            unit=unit,
            minval=0.0,  # get all values, process minval below
            filter_method=filter_method,
        )
        len_range = len(next(iter(path_to_lines.values())))
    else:
        if noxpath_order is None:
            noxpath_order = tuple(path_to_lines.keys())
        if callable(x_values):
            logtools.warn("x_values is callable but path_to_lines is provided, ignoring x_values.")
            x_range = None
        else:
            x_range = list(x_values) if x_values is not None else None

        len_range = len(next(iter(path_to_lines.values())))

        if unit is not None:
            if residence_times is None:
                if unit == "total":
                    raise ValueError("residence_times must be provided for unit='total' if path_to_lines is provided.")
                residence_times = [-1] * len_range  # dummy value, not used for rates or fraction

            # split path_to_lines into value per CRN
            dicts = [
                set_noxrates_units(
                    {p: path_to_lines[p][i] for p in path_to_lines}, unit_out=unit, res_time=residence_times[i]
                )
                for i in range(len_range)
            ]
            # re-assemble into path_to_lines
            path_to_lines = {p: [d.get(p, 0.0) for d in dicts] for p in path_to_lines}

    if not noxpath_order:  # no pathways to plot
        return ax, []

    artists: list[mpl_artist.Artist] = []
    if x_range is None:
        x_range = list(range(len_range))  # use the length of the first pathway

    prev_y: types.Float1DArr | float = 0.0  # first one should fill from 0.0 upwards
    total_nox = np.zeros(len_range)

    zorder = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]  # for up to 10 pathways
    for i, path in enumerate(noxpath_order):
        # don't actually need array if not cumulative, but cleaner
        nox_rates: types.Float1DArr = np.array(path_to_lines[path])
        if (np.abs(nox_rates) <= minval).all():  # no data above minval for this pathway => no plot
            continue

        total_nox += nox_rates

        y_to_plot = nox_rates if not cumulative else prev_y + nox_rates

        if isinstance(plot_kwargs, ColourMarkerCycler):
            plot_kw = plot_kwargs.next_kwargs()
        elif isinstance(plot_kwargs, Sequence):
            plot_kw = plot_kwargs[i]
        else:
            plot_kw = plot_kwargs if plot_kwargs is not None else {}

        plot_kw = {"zorder": zorder[i] if i < len(zorder) else 0} | plot_kw  # ensure zorder is set
        artists.extend(ax.plot(x_range, y_to_plot, label=str(path), **plot_kw))
        if cumulative and fill_between:
            fill_btw_kw = (
                (fill_between_kwargs if not isinstance(fill_between_kwargs, Sequence) else fill_between_kwargs[i])
                if fill_between_kwargs is not None
                else {}
            )
            artists.append(ax.fill_between(x_range, prev_y, y_to_plot, alpha=0.3, **fill_btw_kw))

        prev_y = y_to_plot

    # by default, plot total if not cumulative (cumulative already plots the total as the last line)
    plot_total = plot_total if plot_total is not None else (not cumulative)
    if plot_total:
        default_total_args: types.AxPlotKwargs = {"color": "k", "ls": "--", "zorder": 3}
        user_generic_plotkw = (
            plot_kwargs
            if plot_kwargs is not None and not isinstance(plot_kwargs, (ColourMarkerCycler, Sequence))
            else {}
        )
        plot_kw = plot_total if isinstance(plot_total, dict) else user_generic_plotkw
        artists.extend(ax.plot(x_range, total_nox, label="Total", **(default_total_args | plot_kw)))

    return ax, artists
