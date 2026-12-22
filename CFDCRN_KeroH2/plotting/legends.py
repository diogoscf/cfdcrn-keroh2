import matplotlib.colorbar as mpl_colorbar
import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from CFDCRN_KeroH2.plotting.util import latexify_text, using_latex

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Literal, Unpack

    import matplotlib.artist as mpl_artist
    import matplotlib.axes as mpl_axes
    import matplotlib.figure as mpl_figure
    import matplotlib.legend as mpl_legend

    from CFDCRN_KeroH2.util import types


def gen_colorbar(
    vmin: float = 0.0,
    vmax: float = 1.0,
    *,
    fig: mpl_figure.Figure | None = None,
    width: float = 0.1,
    height: float = 0.9,
    latexify_ifneeded: bool = True,
    xlabel: str = "",
    ylabel: str = "",
    label_loc: Literal["top", "center", "bottom", "left", "right"] | None = None,
    title: str | None = None,
    minorticks: bool | Sequence[float] = True,
    **kwargs: Unpack[types.ColorbarKwargs],
) -> tuple[mpl_figure.Figure, mpl_colorbar.Colorbar]:
    if fig is None:
        fig = plt.figure()

    # default kwargs
    norm = mpl_colors.Normalize(vmin=vmin, vmax=vmax)
    orientation = kwargs.pop("orientation", "horizontal") or "horizontal"  # None => horizontal
    kwargs = {"norm": norm, "orientation": orientation} | kwargs

    # if orientation is horizontal, swap width and height so that the colorbar is horizontal
    w, h = (width, height) if orientation == "vertical" else (height, width)
    ax = fig.add_axes((0.05, 0.05, w, h))

    cbar = mpl_colorbar.Colorbar(ax, **kwargs)

    if xlabel:
        if latexify_ifneeded and using_latex():
            xlabel = latexify_text(xlabel)
        label_loc = label_loc or "center"
        if label_loc not in {"left", "center", "right"}:
            raise ValueError(f"Invalid label_loc for xlabel: {label_loc}. Must be one of 'left', 'center', or 'right'.")
        cbar.ax.set_xlabel(xlabel, loc=label_loc)
    if ylabel:
        if latexify_ifneeded and using_latex():
            ylabel = latexify_text(ylabel)
        label_loc = label_loc or "center"
        if label_loc not in {"top", "center", "bottom"}:
            raise ValueError(f"Invalid label_loc for ylabel: {label_loc}. Must be one of 'top', 'center', or 'bottom'.")
        cbar.ax.set_ylabel(ylabel, loc=label_loc)
    if title:
        if latexify_ifneeded and using_latex():
            title = latexify_text(title)
        cbar.ax.set_title(title)
    if minorticks:
        if isinstance(minorticks, bool):
            cbar.ax.minorticks_on()
        else:
            cbar.ax.set_xticks(minorticks, minor=True)
    return fig, cbar


class CustomLegend:
    def __init__(self, lines: Iterable[types.Line2DKwargs] = (), *, latexify_ifneeded: bool = True) -> None:
        self.handles: list[mpl_artist.Artist] = []  # define in __init__ to avoid mutable default argument
        for line_kwargs in lines:
            self.add_line(latexify_ifneeded=latexify_ifneeded, **line_kwargs)

    @staticmethod
    def line(*, latexify_ifneeded: bool = True, **kwargs: Unpack[types.Line2DKwargs]) -> Line2D:
        kwargs = {"xdata": [0], "ydata": [0]} | kwargs
        if using_latex() and latexify_ifneeded and (label := kwargs.get("label", "")):
            label = latexify_text(str(label))  # label can be any object: convert to str first
            kwargs["label"] = label
        return Line2D(**kwargs)

    def add_line(self, *, latexify_ifneeded: bool = True, **kwargs: Unpack[types.Line2DKwargs]) -> None:
        line = self.line(latexify_ifneeded=latexify_ifneeded, **kwargs)
        self.handles.append(line)

    def generate(
        self,
        ax: mpl_axes.Axes | None = None,
        fig: mpl_figure.Figure | None = None,
        **kwargs: Unpack[types.LegendKwargs],
    ) -> mpl_legend.Legend:
        """
        Create the legend with the handles added to this GenLegend object.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axis to create the legend on.
            If not provided, will use `plt.legend()` to create the legend on the current axis.
        fig : matplotlib.figure.Figure, optional
            The figure to create the legend on.
            If not provided, will use `plt.legend()` to create the legend on the current axis.
            Ignored if `ax` is provided.
        kwargs
            Additional keyword arguments to pass to the matplotlib `legend()`

        Returns
        -------
        matplotlib.legend.Legend
            The legend object created.
        """
        ax_or_fig = ax or fig
        if ax_or_fig:
            return ax_or_fig.legend(handles=self.handles, **kwargs)
        return plt.legend(handles=self.handles, **kwargs)

    def __call__(
        self,
        ax: mpl_axes.Axes | None = None,
        fig: mpl_figure.Figure | None = None,
        **kwargs: Unpack[types.LegendKwargs],
    ) -> mpl_legend.Legend:
        """
        Create the legend with the handles added to this GenLegend object.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axis to create the legend on.
            If not provided, will use `plt.legend()` to create the legend on the current axis.
        fig : matplotlib.figure.Figure, optional
            The figure to create the legend on.
            If not provided, will use `plt.legend()` to create the legend on the current axis.
            Ignored if `ax` is provided.
        kwargs
            Additional keyword arguments to pass to the matplotlib `legend()`

        Returns
        -------
        matplotlib.legend.Legend
            The legend object created.
        """
        return self.generate(ax=ax, fig=fig, **kwargs)


def custom_lines_legend(
    lines: Iterable[types.Line2DKwargs] = (),
    *,
    ax: mpl_axes.Axes | None = None,
    fig: mpl_figure.Figure | None = None,
    latexify_ifneeded: bool = True,
    **kwargs: Unpack[types.LegendKwargs],
) -> mpl_legend.Legend:
    """
    Create a legend with custom lines.

    Parameters
    ----------
    lines : iterable of dict, optional
        The lines to create the legend for. Each line is a dictionary of keyword arguments to pass to `Line2D`.
        If not provided, will create an empty legend.
    ax : matplotlib.axes.Axes, optional
        The axis to create the legend on.
        If not provided, will use `plt.legend()` to create the legend on the current axis.
    fig : matplotlib.figure.Figure, optional
        The figure to create the legend on.
        If not provided, will use `plt.legend()` to create the legend on the current axis.
        Ignored if `ax` is provided.
    kwargs
        Additional keyword arguments to pass to the matplotlib `legend()`

    Returns
    -------
    matplotlib.legend.Legend
        The legend object created.
    """
    return CustomLegend(lines=lines, latexify_ifneeded=latexify_ifneeded)(ax=ax, fig=fig, **kwargs)
