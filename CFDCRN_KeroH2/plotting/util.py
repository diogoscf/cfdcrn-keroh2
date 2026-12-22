from __future__ import annotations

import itertools
import math
import re
import sys
from dataclasses import dataclass
from typing import cast, overload, override  # overload/override at runtime

import matplotlib as mpl
import matplotlib.backends as mpl_backends
import matplotlib.colors as mpl_colors
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt
import matplotlib.ticker as mpl_ticker
from cycler import Cycler, cycler

from CFDCRN_KeroH2.util import config, logtools

if sys.platform == "win32":
    import winsound

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from typing import Literal, Self, TypeIs, Unpack

    import matplotlib.axes as mpl_axes
    import matplotlib.transforms as mpl_transforms
    import matplotlib.typing as mptypes
    from mpl_toolkits.mplot3d import axes3d

    from CFDCRN_KeroH2.util import types


OUTPUT_DIR = "images"
LATEX_BY_DEFAULT = False

type FigType = mpl_figure.Figure


resolve_mpl_backend: Callable[[str | None], tuple[str, str | None]] = (
    mpl_backends.registry.backend_registry.resolve_backend
)


def get_backend_and_gui(backend: str | None = None) -> tuple[str, str | None]:
    bckend_ret: str
    gui: str | None
    bckend_ret, gui = resolve_mpl_backend(backend)

    return bckend_ret, gui


default_backend: str = get_backend_and_gui(None)[0]
BACKENDS = {
    "default": default_backend,
    "latex": "pgf",
}

COLOURSEQ = ["k", "r", "b", "g", "y", "c", "m", "orange", "purple", "pink"]
MARKERSEQ = ["o", "s", "^", "v", "D", "X", "p", "h", "*", "<", "P"]


def init_setup() -> None:
    mpl.use(BACKENDS["latex"] if LATEX_BY_DEFAULT else BACKENDS["default"])

    colour_cycle: Cycler[str, str] = cycler(color=COLOURSEQ)
    new_params: dict[mptypes.RcKeyType, float | str | Cycler[str, str]] = {
        "axes.labelsize": 48,
        "axes.titlesize": 28,
        "legend.fontsize": 48,
        "xtick.labelsize": 40,
        "ytick.labelsize": 40,
        "figure.labelsize": 24,
        "font.family": "Roboto",  # or Roboto if matching text font
        "axes.prop_cycle": colour_cycle,
        "text.usetex": LATEX_BY_DEFAULT,
        "pgf.texsystem": "lualatex",
        "axes.titlepad": 14.0,  # 6.0 by default, but when using latex, parentheses can be cut off => add some space
    }

    # also possible: \setmainfont{Roboto}\setmathsf{Roboto}
    new_params["text.latex.preamble"] = r"""
        \usepackage{fontspec}\usepackage{pict2e}\usepackage{amsmath}\usepackage{amssymb}\usepackage{unicode-math}
        \usepackage{siunitx}\sisetup{detect-all}\usepackage{mhchem}
        \setmainfont{TeX Gyre Pagella}\setmathsf{TeX Gyre Pagella}
        \setmathfont{TeX Gyre Pagella Math}\setmathrm{TeX Gyre Pagella}
        \newcommand\upmicro{\symup{\mu}}
        \makeatletter
        \DeclareRobustCommand{\Arrow}[1][]{%
            \check@mathfonts
            \if\relax\detokenize{#1}\relax
            \settowidth{\dimen@}{$\m@th\rightarrow$}%
            \else
            \setlength{\dimen@}{#1}%
            \fi
            \sbox\z@{\usefont{U}{lasy}{m}{n}\symbol{41}}%
            \begin{picture}(\dimen@,\ht\z@)
            \roundcap
            \put(\dimexpr\dimen@-.7\wd\z@,0){\usebox\z@}
            \put(0,\fontdimen22\textfont2){\line(1,0){\dimen@}}
            \end{picture}%
        }
        \makeatother
        \newcommand\veryshortrightarrow{\hspace{.2mm}\scalebox{.8}{\Arrow[.8cm]}\hspace{-2mm}}
    """

    new_params["pgf.preamble"] = new_params["text.latex.preamble"]

    mpl.rcParams.update(new_params)


def set_fontsizes(
    label: int | None = None, title: int | None = None, legend: int | None = None, ticks: int | None = None
) -> None:
    new_params: dict[mptypes.RcKeyType, int | str | Cycler[str, str]] = {}
    if label is not None:
        new_params["axes.labelsize"] = label
        new_params["figure.labelsize"] = label
    if title is not None:
        new_params["axes.titlesize"] = title
    if legend is not None:
        new_params["legend.fontsize"] = legend
    if ticks is not None:
        new_params["xtick.labelsize"] = ticks
        new_params["ytick.labelsize"] = ticks

    mpl.rcParams.update(new_params)


def using_latex() -> bool:
    latex_status: bool = mpl.rcParams["text.usetex"]
    return latex_status


def toggle_latex(new_status: Literal["on", "off"] | None = None, backend: str | None = None) -> None:
    """
    Toggle LaTeX rendering for matplotlib on or off

    new_status: {"on", "off"}, optional
        Whether LaTeX rendering should be on or off.
        By default (if this value is None or not provided), changes from current setting to other.
    backend: str, optional
        Name of the matplotlib backend to use.
        By default, uses the appropriate one for the new setting.
        That is, the matplotlib default backend if off, or `pgf` if on.
    """
    enable = not using_latex() if new_status is None else new_status.lower() == "on"

    newparams: dict[mptypes.RcKeyType, bool | str]
    if enable:
        mpl.use(backend or BACKENDS["latex"])
        newparams = {
            "text.usetex": True,
            "pgf.texsystem": "lualatex",
            "axes.unicode_minus": False,  # otherwise minus sign is not rendered correctly in latex mode
        }
    else:
        mpl.use(backend or BACKENDS["default"])
        newparams = {"text.usetex": False, "axes.unicode_minus": True}

    mpl.rcParams.update(newparams)
    plt.close()  # otherwise there may be saved figs still using the old backend


class BetterFigure(mpl_figure.Figure):
    def save(self, *fpath: str, **kwargs: Unpack[SaveKwargs]) -> None:
        save(self, *fpath, **kwargs)

    # NOTE: not always fig.show(), as it is not possible with pgf backend (and some others)
    # But this is convenient to quickly save to a temp file that gets overwritten
    @override
    def show(self, warn: bool = False, *, fmt: str = "pdf", **kwargs: Unpack[SaveKwargs]) -> None:
        self.tight_layout()

        if get_backend_and_gui(mpl.get_backend())[1] is not None:
            super().show()
        else:
            self.save(f"curr.{fmt}", **kwargs)

    @classmethod
    def gen_new(cls) -> Self:
        fig = plt.figure(FigureClass=cls)
        return cast("Self", fig)


@overload
def figax(
    nrows: Literal[1] = ..., ncols: Literal[1] = ..., **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, mpl_axes.Axes]: ...
@overload
def figax[NR: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]](
    nrows: NR = ..., ncols: Literal[1] = ..., **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, types.ObjArr[tuple[NR]]]: ...
@overload
def figax[NC: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]](
    nrows: Literal[1] = ..., ncols: NC = ..., **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, types.ObjArr[tuple[NC]]]: ...
@overload
def figax[NC: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], NR: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]](
    nrows: NR = ..., ncols: NC = ..., **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, types.ObjArr[tuple[NR, NC]]]: ...
@overload
def figax(
    nrows: int = ..., ncols: int = ..., **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, types.ObjNDArr]: ...


def figax(
    nrows: int = 1, ncols: int = 1, **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, mpl_axes.Axes | types.ObjNDArr]:
    kwargs = {"FigureClass": BetterFigure, **kwargs}
    # matplotlib is not very well typed
    # so it does not state the right return type for figure even with FigureClass specified
    # and furthermore it types the axes as Any
    return cast("tuple[BetterFigure, axes3d.Axes3D | types.ObjNDArr]", plt.subplots(nrows, ncols, **kwargs))


@overload
def figax_3d(
    nrows: Literal[1] = ..., ncols: Literal[1] = ..., **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, axes3d.Axes3D]: ...
@overload
def figax_3d(
    nrows: int = ..., ncols: int = ..., **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, types.ObjNDArr]: ...


def figax_3d(
    nrows: int = 1, ncols: int = 1, **kwargs: Unpack[types.PltSubplots_Kwargs]
) -> tuple[BetterFigure, axes3d.Axes3D | types.ObjNDArr]:
    kwargs = {"FigureClass": BetterFigure, **kwargs}
    subplot_kw: dict[str, object] = {"projection": "3d"}
    if "subplot_kw" in kwargs:
        subplot_kw |= kwargs["subplot_kw"]
    kwargs["subplot_kw"] = subplot_kw

    # see explanation for cast in figax() above
    return cast("tuple[BetterFigure, axes3d.Axes3D | types.ObjNDArr]", plt.subplots(nrows, ncols, **kwargs))


if TYPE_CHECKING:

    class SaveKwargs(types.SaveFigKwargs, total=False):
        tightbox_from_axes: mpl_axes.Axes | None
        expand_xy: tuple[float, float]
        width_inches: float | None
        height_inches: float | None
        tight_layout: bool
        layout_pad: float
        play_sound: str | None


def save(
    fig: FigType,
    *fpath: str,
    tightbox_from_axes: mpl_axes.Axes | axes3d.Axes3D | None = None,
    expand_xy: tuple[float, float] = (1.0, 1.0),
    width_inches: float | None = 16,
    height_inches: float | None = 9,
    tight_layout: bool = True,
    layout_pad: float = 1.08,  # default tight_layout() pad value
    play_sound: str | None = "WindowsUnlock" if sys.platform == "win32" else None,
    **kwargs: Unpack[types.SaveFigKwargs],
) -> None:
    if len(fpath) == 0:
        raise ValueError("No file path provided for saving the figure.")
    full_path = config.PROJECT_ROOT.joinpath(OUTPUT_DIR, *fpath)

    if width_inches is not None or height_inches is not None:
        bbox = fig.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        if height_inches is None:
            if TYPE_CHECKING:
                # we know it's not None we are only in scope here if at least one is not None
                assert width_inches is not None
            height_inches = width_inches * (bbox.height / bbox.width)
        elif width_inches is None:  # no need for type check here, as the orig if statement narrows it for type checkers
            width_inches = height_inches * (bbox.width / bbox.height)

        fig.set_size_inches(width_inches, height_inches)

    if tight_layout:
        fig.tight_layout(pad=layout_pad)

    bbox_inches: str | mpl_transforms.Bbox = "tight"
    if tightbox_from_axes is not None:
        tightbbox = tightbox_from_axes.get_tightbbox()
        if tightbbox is None:
            raise ValueError("Could not get tight bounding box for axes.")

        extent = tightbbox.transformed(fig.dpi_scale_trans.inverted())
        bbox_inches = extent.expanded(*expand_xy)

    # default kwargs
    kwargs = {"dpi": 300, "bbox_inches": bbox_inches} | kwargs
    fig.savefig(full_path, **kwargs)

    if play_sound is not None:
        if sys.platform == "win32":
            winsound.PlaySound(play_sound, winsound.SND_ALIAS)
        else:
            logtools.warn(f"Cannot play sound on this OS ({sys.platform}). Sound requested: {play_sound}")


def showall(*, blocking: bool = True, fullscreen: bool = True) -> None:
    """
    Show all open figures, or save them to files if the backend does not support showing.
    """
    if fullscreen:
        figManager = plt.get_current_fig_manager()
        if figManager is not None:
            figManager.full_screen_toggle()
        else:
            logtools.warn("Could not get current figure manager to toggle fullscreen.")

    if get_backend_and_gui(mpl.get_backend())[1] is not None:
        if blocking:
            plt.show()  # matplotlib already has this built-in
            return
        for fig_number in plt.get_fignums():
            plt.figure(fig_number).show()
        return

    # not in interactive mode
    for fig_number in plt.get_fignums():
        fig = plt.figure(fig_number)
        fig.tight_layout()
        if isinstance(fig, BetterFigure):  # type: ignore[misc]  # complains about Any due to mpl.figure signature
            fig.show()  # will handle saving rather than showing
        else:
            logtools.warn(f"Figure {fig_number} is not a BetterFigure, cannot show nor save it.")


def latexify_text(text: str) -> str:
    """
    Convert text to LaTeX format.

    Parameters
    ----------
    text : str
        The text to convert.

    Returns
    -------
    str
        The LaTeX-formatted text.
    """
    # inside mathrm to get right font
    # but if there are $ signs already => actual math mode => make sure to exit math mode
    txt = f"$\\mathrm{{{re.sub(r'\$(.+?)\$', r'}\1\\mathrm{', text)}}}$"
    # special case: %%xyz%% => typeset xyz outside math mode entirely
    txt = re.sub(r"%%(.+?)%%", r"}$\1$\\mathrm{", txt)
    return txt.replace(" ", "\\ ")


latexify = latexify_text  # alias for convenience


TICK_LOG_BLANK = (
    "$\\vphantom{{"
    "\\num[scientific-notation=true,round-mode=places,round-precision=0,retain-zero-exponent=true]{{{x}}}"
    "}}$"
)
TICK_BLANK = "$\\vphantom{{x}}$"
# not in class mostly as it is a dataclass and that would make these kwargs
_default_majorgrid_kwargs: types.AxGridKwargs = {"color": "k", "lw": 1.0}
# cannot set light gray as minor lines drawn OVER major grid lines for god knows what reason => set alpha
_default_minorgrid_kwargs: types.AxGridKwargs = {"lw": 0.5, "color": "k", "alpha": 0.1}


def _istickparamdict(tp: object) -> TypeIs[types.TickParamsKwargs]:
    return isinstance(tp, dict)


@dataclass(kw_only=True)
class AxFormatter:
    # arguments
    grid: bool | types.AxGridKwargs = True
    minor_grid: bool | types.AxGridKwargs = False
    spine: types.SpineKwargs | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    title: str | None = None
    xscale: types.AxScaleType | None = None
    yscale: types.AxScaleType | None = None
    xlim: tuple[float | None, float | None] | None = None
    ylim: tuple[float | None, float | None] | None = None
    xmajticks: mpl_ticker.Locator | tuple[float, float] | float | Literal["null"] | None = None
    xminticks: mpl_ticker.Locator | tuple[float, float] | float | Literal["null"] | None = None
    ymajticks: mpl_ticker.Locator | tuple[float, float] | float | Literal["null"] | None = None
    yminticks: mpl_ticker.Locator | tuple[float, float] | float | Literal["null"] | None = None
    xmajformatter: mpl_ticker.Formatter | str | None = None
    ymajformatter: mpl_ticker.Formatter | str | None = None
    xminformatter: mpl_ticker.Formatter | str | None = None
    yminformatter: mpl_ticker.Formatter | str | None = None
    tickparams: types.TickParamsKwargs | Sequence[types.TickParamsKwargs] | None = None
    legend: bool | types.LegendKwargs = False
    aspect: float | Literal["equal", "auto"] | None = None
    raw_aspect: float | Literal["equal", "auto"] | None = None  # overrides aspect with raw value
    make_latex_if_needed: bool = True
    ax: mpl_axes.Axes | None = None

    def __post_init__(self) -> None:
        if self.ax is not None:
            self(self.ax)  # immediately apply formatting to the provided axes

    def newaxis(self) -> mpl_axes.Axes:
        _, ax = figax()
        self(ax)
        return ax

    def _handle_ticks(self, ax: mpl_axes.Axes) -> None:
        if self.xmajticks is not None:
            if isinstance(self.xmajticks, mpl_ticker.Locator):
                locator = self.xmajticks
            elif self.xmajticks == "null":
                locator = mpl_ticker.NullLocator()
            else:
                base, offset = self.xmajticks if isinstance(self.xmajticks, tuple) else (self.xmajticks, 0.0)
                locator = mpl_ticker.MultipleLocator(base=base, offset=offset)
            ax.xaxis.set_major_locator(locator)
        if self.xminticks is not None:
            if isinstance(self.xminticks, mpl_ticker.Locator):
                locator = self.xminticks
            elif self.xminticks == "null":
                locator = mpl_ticker.NullLocator()
            else:
                base, offset = self.xminticks if isinstance(self.xminticks, tuple) else (self.xminticks, 0.0)
                locator = mpl_ticker.MultipleLocator(base=base, offset=offset)
            ax.xaxis.set_minor_locator(locator)
        if self.ymajticks is not None:
            if isinstance(self.ymajticks, mpl_ticker.Locator):
                locator = self.ymajticks
            elif self.ymajticks == "null":
                locator = mpl_ticker.NullLocator()
            else:
                base, offset = self.ymajticks if isinstance(self.ymajticks, tuple) else (self.ymajticks, 0.0)
                locator = mpl_ticker.MultipleLocator(base=base, offset=offset)
            ax.yaxis.set_major_locator(locator)
        if self.yminticks is not None:
            if isinstance(self.yminticks, mpl_ticker.Locator):
                locator = self.yminticks
            elif self.yminticks == "null":
                locator = mpl_ticker.NullLocator()
            else:
                base, offset = self.yminticks if isinstance(self.yminticks, tuple) else (self.yminticks, 0.0)
                locator = mpl_ticker.MultipleLocator(base=base, offset=offset)
            ax.yaxis.set_minor_locator(locator)

        if self.xmajformatter is not None:
            ax.xaxis.set_major_formatter(self.xmajformatter)
        if self.xminformatter is not None:
            ax.xaxis.set_minor_formatter(self.xminformatter)
        if self.ymajformatter is not None:
            ax.yaxis.set_major_formatter(self.ymajformatter)
        if self.yminformatter is not None:
            ax.yaxis.set_minor_formatter(self.yminformatter)

        if self.tickparams is not None:
            if _istickparamdict(self.tickparams):
                ax.tick_params(**self.tickparams)
            else:
                for tp in self.tickparams:
                    ax.tick_params(**tp)

    def __call__(self, ax: mpl_axes.Axes) -> None:
        # scaling needs to be set before ticks, as it affects the tick locations
        if self.xscale is not None:
            ax.set_xscale(self.xscale)
        if self.yscale is not None:
            ax.set_yscale(self.yscale)

        user_kwargs: types.AxGridKwargs
        if self.grid:
            user_kwargs = self.grid if self.grid is not True else {}
            ax.grid(**(_default_majorgrid_kwargs | user_kwargs))
        if self.minor_grid:
            user_kwargs = self.minor_grid if self.minor_grid is not True else {}
            ax.grid(**({"which": "minor"} | _default_minorgrid_kwargs | user_kwargs))
            # should turn on minor tick marks => will be overriden in _handle_ticks() if user specifies
            ax.xaxis.set_minor_locator(mpl_ticker.AutoMinorLocator())
            ax.yaxis.set_minor_locator(mpl_ticker.AutoMinorLocator())
        if self.xlabel is not None:
            xlab = latexify_text(self.xlabel) if self.make_latex_if_needed and using_latex() else self.xlabel
            ax.set_xlabel(xlab)
        if self.ylabel is not None:
            ylab = latexify_text(self.ylabel) if self.make_latex_if_needed and using_latex() else self.ylabel
            ax.set_ylabel(ylab)
        if self.title is not None:
            ax.set_title(self.title)
        if self.legend:
            legend = ax.legend() if self.legend is True else ax.legend(**self.legend)
            if self.make_latex_if_needed and using_latex():
                for text in legend.get_texts():
                    text.set_text(latexify_text(text.get_text()))

        if self.xlim is not None:
            ax.set_xlim(*self.xlim)
        if self.ylim is not None:
            ax.set_ylim(*self.ylim)

        if self.aspect is not None:
            if not isinstance(self.aspect, str):  # must be float then
                xl, xr = ax.get_xlim()
                yl, yr = ax.get_ylim()
                dx = xr - xl if ax.get_xscale() != "log" else math.log10(xr) - math.log10(xl)
                dy = yr - yl if ax.get_yscale() != "log" else math.log10(yr) - math.log10(yl)
                self.aspect *= dx / dy
            ax.set_aspect(self.aspect)

        if self.raw_aspect is not None:
            ax.set_aspect(self.raw_aspect)

        if self.spine is not None:
            for ax_sp in ["top", "bottom", "left", "right"]:
                ax.spines[ax_sp].set(**self.spine)

        self._handle_ticks(ax)


def colour_rgba(c: mptypes.ColourType, alpha: float = 1.0) -> tuple[float, float, float, float]:
    return mpl_colors.colorConverter.to_rgba(c, alpha=alpha)


def rgba_to_rgb(
    rgba: tuple[float, float, float, float], bg_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> tuple[float, float, float]:
    *rgb, alpha = rgba
    new_rgb = tuple(alpha * c1 + (1 - alpha) * c2 for (c1, c2) in zip(rgb, bg_rgb, strict=True))
    if TYPE_CHECKING:
        assert len(new_rgb) == 3  # noqa: PLR2004
    return new_rgb


def colour_alpha_to_rgb(
    c: mptypes.ColourType, alpha: float = 1.0, bg_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> tuple[float, float, float]:
    return rgba_to_rgb(colour_rgba(c, alpha=alpha), bg_rgb=bg_rgb)


def pastel(c: mptypes.ColourType, weight: float = 2.4) -> tuple[float, float, float]:
    """Convert colour into a pastel shade"""
    rgb: tuple[float, ...] = colour_alpha_to_rgb(c)
    # scale colour
    maxc = max(rgb)
    if maxc < 1.0 and maxc > 0:
        # scale colour
        scale = 1.0 / maxc
        rgb = tuple(v * scale for v in rgb)
    # now decrease saturation
    total = sum(rgb)
    slack = 0.0
    for x in rgb:
        slack += 1.0 - x

    # want to increase weight from total to weight
    # pick x s.t.  slack * x == weight - total
    x = (weight - total) / slack

    rgb = tuple(c + (x * (1.0 - c)) for c in rgb)
    if TYPE_CHECKING:
        assert len(rgb) == 3  # noqa: PLR2004

    return rgb


class ColourMarkerCycler:
    """
    Cycle through a list of colours and markers.

    Most likely usage is to pass `**cycler.next_kwargs()` to a plot function,
    which will return a dict with the next colour and marker properties in the cycle.

    Class instances are also iterators, yielding the next colour and marker in the cycle as a tuple.

    Parameters
    ----------
    colours : list of str, optional
        List of colours to cycle through. Default is COLOURSEQ.
    markers : list of str, optional
        List of markers to cycle through. Default is MARKERSEQ.
    mfc_alpha : float, optional
        Alpha value for the marker face colour. Default is 1.0.
        Note that this is for as if overlaid over a white background, not a real transparent background.

    **kwargs
        Additional keyword arguments to pass to a plot function.
        This is useful so the user can just use `**cycler.next_kwargs()` and also include common kwargs
        (e.g. `ms`, `lw`, etc.).

    Yields
    ------
    tuple of (colour, marker)
        The next colour and marker in the cycle.
    """

    def __init__(
        self,
        colours: list[mptypes.ColourType] | None = None,
        markers: list[mptypes.MarkerType] | None = None,
        mfc_alpha: float = 1.0,
        **kwargs: Unpack[types.AxPlotKwargs],
    ) -> None:
        self._colours = colours or COLOURSEQ
        self._markers = markers or MARKERSEQ
        self._mfc_alpha = mfc_alpha
        self.kwargs = kwargs

        self._iter = self._base_iterator()

    def _base_iterator(self) -> Iterator[tuple[mptypes.ColourType, mptypes.MarkerType]]:
        colour_cycler = itertools.cycle(self._colours)
        marker_cycler = itertools.cycle(self._markers)

        # the strict=True is for ruff only, the cyclers are endless
        yield from zip(colour_cycler, marker_cycler, strict=True)

    def __next__(self) -> tuple[mptypes.ColourType, mptypes.MarkerType]:
        return next(self._iter)

    def next_kwargs(self, **curr_kwargs: Unpack[types.AxPlotKwargs]) -> types.AxPlotKwargs:
        """
        Next colour and marker in the cycle, returned as a dict of keyword arguments for a plot function.

        Parameters
        ----------
        **curr_kwargs
            Additional keyword arguments to include in the returned dict.
            This can be used to overwrite  the default kwargs provided at initialization or from the cycler.

        Returns
        -------
        dict
            The next colour and marker in the cycle, as a dict of keyword arguments for a plot function.
            Also includes any additional keyword arguments provided at initialization or as arguments to this method.
        """
        c, m = next(self)
        colour_marker_kw: types.AxPlotKwargs = {
            "color": c,
            "marker": m,
            "markeredgecolor": c,
            "markerfacecolor": colour_alpha_to_rgb(c, alpha=self._mfc_alpha),
        }
        return {**colour_marker_kw, **self.kwargs, **curr_kwargs}

    def reset(self) -> None:
        """Reset the cycle to the beginning."""
        self._iter = self._base_iterator()


def rotate_xy[T: float | types.FloatNDArr](x: T, y: T, *, rotate: bool = True) -> tuple[T, T]:
    """
    Ensure that x and y are 1D arrays of the same length.

    Parameters
    ----------
    x : float or 1D array
        The x values.
    y : float or 1D array
        The y values.

    Returns
    -------
    tuple of 1D arrays
        The x and y values as 1D arrays of the same length.
    """
    if not rotate:
        return x, y
    return cast("T", -y), x
