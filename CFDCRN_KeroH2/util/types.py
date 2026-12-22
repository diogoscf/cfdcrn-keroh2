# ruff: noqa: ERA001
"""Various type definitions and protocols used throughout the CFDCRN_KeroH2 project."""

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, MutableSequence, Sequence
    from typing import ClassVar, Literal, Protocol, SupportsIndex, TypedDict, overload

    import cantera as ct
    import matplotlib.artist as mpl_artist
    import matplotlib.colorizer as mpl_colorizer
    import matplotlib.colors as mpl_colors
    import matplotlib.figure as mpl_figure
    import matplotlib.font_manager as mpl_font_manager
    import matplotlib.path as mpl_path
    import matplotlib.ticker as mpl_ticker
    import matplotlib.transforms as mpl_transforms
    import matplotlib.typing as mptypes
    import numpy as np

    type IntType = int | np.integer  # type: ignore[explicit-any]  # see explanation in number_types.py

    type FloatArr[S: tuple[int, ...]] = np.ndarray[S, np.dtype[np.float64]]
    type Float1DArr = FloatArr[tuple[int]]
    type Float2DArr = FloatArr[tuple[int, int]]
    type Float3DArr = FloatArr[tuple[int, int, int]]
    type FloatNDArr = FloatArr[tuple[int, ...]]

    type IntArr[S: tuple[int, ...]] = np.ndarray[S, np.dtype[np.int64]]
    type Int1DArr = IntArr[tuple[int]]
    type Int2DArr = IntArr[tuple[int, int]]
    type IntNDArr = IntArr[tuple[int, ...]]

    type BoolArr[S: tuple[int, ...]] = np.ndarray[S, np.dtype[np.bool_]]
    type Bool1DArr = BoolArr[tuple[int]]
    type Bool2DArr = BoolArr[tuple[int, int]]
    type BoolNDArr = BoolArr[tuple[int, ...]]

    type ObjArr[S: tuple[int, ...]] = np.ndarray[S, np.dtype[np.object_]]
    type Obj1DArr = ObjArr[tuple[int]]
    type ObjNDArr = ObjArr[tuple[int, ...]]

    class NotHashable_ClassVar(Protocol):
        __hash__: ClassVar[None]  # type: ignore[assignment]

    class NotHashable_InstanceVar(Protocol):
        __hash__: None  # type: ignore[assignment]

    type NotHashable = NotHashable_ClassVar | NotHashable_InstanceVar

    # # PEP-767 version, from 3.15?
    # class NotHashable(Protocol):
    #     __hash__: ReadOnly[None]

    type MutSeqOrMemView[T] = memoryview[T] | MutableSequence[T]

    # Source from https://github.com/python/typing/issues/256#issuecomment-1442633430
    # This works because str.__contains__ does not accept object (either in typeshed or at runtime)
    # based on https://stackoverflow.com/a/79310749
    class SequenceNotStr[T](Protocol):
        @overload
        def __getitem__(self, index: SupportsIndex, /) -> T: ...
        @overload
        def __getitem__(
            self, index: slice[SupportsIndex | None, SupportsIndex | None, SupportsIndex | None], /
        ) -> Sequence[T]: ...
        def __contains__(self, value: object, /) -> bool: ...
        def __len__(self) -> int: ...
        def __iter__(self) -> Iterator[T]: ...
        def index(self, value: T, start: int = 0, stop: int = ..., /) -> int: ...
        def count(self, value: T, /) -> int: ...
        def __reversed__(self) -> Iterator[T]: ...

    class GVizRenderKwargs_NoFiles(TypedDict, total=False):
        """kwargs for graphviz.Digraph.render() that do not involve file paths"""

        # directory: str | None
        view: bool
        cleanup: bool
        renderer: str | None
        formatter: str | None
        neato_no_op: bool | int | None
        quiet: bool
        quiet_view: bool
        engine: str | None
        raise_if_result_exists: bool
        overwrite_source: bool

    class GVizRenderKwargs(GVizRenderKwargs_NoFiles, TypedDict, total=False):
        """kwargs for graphviz.Digraph.render()"""

        filename: str | None
        format: str | None
        outfile: str | None

    class GridDataKwargs(TypedDict, total=False):
        """kwargs for scipy.interpolate.griddata()"""

        method: Literal["nearest", "linear", "cubic"]
        fill_value: float
        rescale: bool
        simplex_tolerance: float

    type ReactorClassType = type[ct.Reactor]
    type AvailableSprayReactors = Literal["N_droplets", "m_liquid"]  # types of spray reactors available
    type PossibleRGTCorrectionTypes = Literal[False, "piecewise", "monotonic_spline"]  # RGT correction methods

    class ctReactorKwargs(TypedDict, total=False):
        """kwargs for cantera.Reactor()"""

        clone: bool
        name: str
        energy: Literal["on", "off"]
        group_name: str
        node_attr: dict[str, str] | None

    # used by Figure, Line2D, PathCollection
    class BaseMPLKwargs(TypedDict, total=False):
        # agg_filter: filter function -> complicated description
        alpha: float | None
        animated: bool
        clip_box: mpl_transforms.BboxBase | None
        clip_on: bool
        # clip_path: Patch or (Path, Transform) or None
        gid: str
        in_layout: bool
        label: object
        mouseover: bool
        # path_effects: list of AbstractPathEffect
        # picker: float or callable[[Artist, Event], tuple[bool, dict]]
        rasterized: bool
        sketch_params: tuple[float, float, float]
        snap: bool | None
        url: str
        visible: bool
        zorder: float

    # kwargs used by both Line2D and PathColection
    class CommonPathKwargs(BaseMPLKwargs, TypedDict, total=False):
        color: mptypes.ColourType
        c: mptypes.ColourType  # alias for color
        figure: mpl_figure.Figure
        linestyle: mptypes.LineStyleType
        ls: mptypes.LineStyleType  # alias for linestyle
        pickradius: float

    type HatchType = Literal["/", "\\", "|", "-", "+", "x", "o", "O", ".", "*"]

    class MPLCollectionKwargs(CommonPathKwargs, TypedDict, total=False):
        antialiased: bool | list[bool]
        aa: bool | list[bool]  # alias for antialiased
        antialiaseds: list[bool]  # alias for antialiased
        # array: array-like or None => not entirely sure the shape or dtype
        capstyle: mptypes.CapStyleType
        clim: tuple[float, float]
        cmap: mpl_colors.Colormap | str | None
        edgecolor: mptypes.ColourType | list[mptypes.ColourType] | Literal["face"]
        ec: mptypes.ColourType | list[mptypes.ColourType] | Literal["face"]  # alias for edgecolor
        edgecolors: mptypes.ColourType | list[mptypes.ColourType] | Literal["face"]  # alias for edgecolor
        facecolor: mptypes.ColourType | list[mptypes.ColourType]
        fc: mptypes.ColourType | list[mptypes.ColourType]  # alias for facecolor
        facecolors: mptypes.ColourType | list[mptypes.ColourType]  # alias for facecolor
        hatch: HatchType
        # hatch_linewidth: unknown
        joinstyle: mptypes.JoinStyleType
        linewidth: float | list[float]
        lw: float | list[float]  # alias for linewidth
        linewidths: float | list[float]  # alias for linewidth
        norm: mpl_colors.Normalize | str | None
        # offset_transform: mpl_transforms.Transform
        # transOffset: mpl_transforms.Transform  # alias for offset_transform
        # offsets: (N, 2) or (2,) array-like
        # paths: unknown
        # transform: Transform
        urls: list[str] | None

    class PathCollectionKwargs(MPLCollectionKwargs, TypedDict, total=False):
        paths: list[mpl_path.Path]
        sizes: FloatNDArr | None

    # kwargs for matplotlib Line2D objects, also passed from Axes.plot()
    # kwargs too difficult to type properly are commented out, as not expected to be used in this project
    class Line2DKwargs(CommonPathKwargs, TypedDict, total=False):
        antialiased: bool
        aa: bool  # alias for antialiased
        dash_capstyle: mptypes.CapStyleType
        dash_joinstyle: mptypes.JoinStyleType
        dashes: Sequence[float] | None
        # data: (2, N) array or two 1D arrays
        drawstyle: mptypes.DrawStyleType
        ds: mptypes.DrawStyleType  # alias for drawstyle
        fillstyle: Literal["full", "left", "right", "bottom", "top", "none"]
        gapcolor: mptypes.ColourType | None
        linewidth: float
        lw: float  # alias for linewidth
        marker: mptypes.MarkerType
        markeredgecolor: mptypes.ColourType
        mec: mptypes.ColourType  # alias for markeredgecolor
        markeredgewidth: float
        mew: float  # alias for markeredgewidth
        markerfacecolor: mptypes.ColourType
        mfc: mptypes.ColourType  # alias for markerfacecolor
        markerfacecoloralt: mptypes.ColourType
        mfcalt: mptypes.ColourType  # alias for markerfacecoloralt
        markersize: float
        ms: float  # alias for markersize
        markevery: mptypes.MarkEveryType
        solid_capstyle: mptypes.CapStyleType
        solid_joinstyle: mptypes.JoinStyleType
        # transform: unknown
        xdata: Float1DArr | list[float]
        ydata: Float1DArr | list[float]

    class AxPlotKwargs(Line2DKwargs, TypedDict, total=False):
        """kwargs for plt.plot()"""

        scalex: bool
        scaley: bool
        data: Mapping[str, object] | None

    class FillBtwnKwargs(MPLCollectionKwargs, TypedDict, total=False):
        """kwargs for plt.fill_between()"""

        where: Sequence[bool] | None
        interpolate: bool
        step: Literal["pre", "post", "mid"]

    class TripColorKwargs(MPLCollectionKwargs, TypedDict, total=False):
        """kwargs for plt.tripcolor()"""

        shading: Literal["flat", "gouraud"]
        vmin: float | None
        vmax: float | None
        colorizer: mpl_colorizer.Colorizer | None

    class ScatterKwargs(PathCollectionKwargs, TypedDict, total=False):
        """kwargs for plt.scatter()"""

        # offsets: (N, 2) or (2,) array-like
        # transOffset: mpl_transforms.Transform
        # transform: unknown
        s: float | Float1DArr
        marker: mptypes.MarkerType
        vmin: float
        vmax: float
        colorizer: mpl_colorizer.Colorizer
        plotnonfinite: bool
        # data: If given, the following parameters also accept a string s, interpreted as data[s] if s is a key in data:
        # # x, y, s, linewidths, edgecolors, c, facecolor, facecolors, color

    class TriContourKwargs(TypedDict, total=False):
        """kwargs for matplotlib TriContour objects (tricontour and tricontourf)"""

        levels: int | Float1DArr
        colors: mptypes.ColourType | list[mptypes.ColourType] | None
        alpha: float
        cmap: mpl_colors.Colormap | str
        norm: mpl_colors.Normalize | str
        vmin: float
        vmax: float
        origin: Literal["upper", "lower", "image"] | None
        extent: tuple[float, float, float, float] | None
        locator: mpl_ticker.Locator
        extend: Literal["neither", "both", "min", "max"]
        # xunits: registered units
        # yunits: registered units
        antialiased: bool

        # # tricontour only:
        # linewidths: float | list[float]
        # linestyles: mptypes.LineStyleType | list[mptypes.LineStyleType]

        # # tricontourf only:
        # hatches: list[str]

    class StreamplotKwargs(TypedDict, total=False):
        """kwargs for matplotlib streamplot()"""

        density: float | tuple[float, float]
        linewidth: float | Float2DArr
        color: mptypes.ColourType  # or 2D array
        cmap: mpl_colors.Colormap | str
        norm: mpl_colors.Normalize | str
        arrowsize: float
        arrowstyle: str
        minlength: float
        # start_points: Float2DArr
        zorder: float
        maxlength: float
        integration_direction: Literal["forward", "backward", "both"]
        # data: If given, the following parameters also accept a string s, interpreted as data[s] if s is a key in data:
        # # x, y, u, v, start_points
        broken_streamlines: bool
        integration_max_step_scale: float
        integration_max_error_scale: float
        num_arrows: int

    class FigureKwargs(BaseMPLKwargs, TypedDict, total=False):
        """kwargs for matplotlib.figure.Figure()"""

        # canvas: FigureCanvas
        # constrained_layout: unknown
        # constrained_layout_pads: unknown
        figsize: tuple[float, float] | tuple[float, float, str]
        dpi: float
        edgecolor: mptypes.ColourType
        facecolor: mptypes.ColourType
        linewidth: float
        figheight: float
        frameon: bool
        # subplotpars: mpl.gridspec.SubplotParams
        tight_layout: bool  # | dict  -> not sure what type of dict??, use is discouraged anyways
        constrained_layout: bool
        layout: Literal["constrained", "compressed", "tight", "none"] | None  # also LayoutEngine
        layout_engine: Literal["constrained", "compressed", "tight", "none"] | None  # also LayoutEngine
        size_inches: tuple[float, float] | float
        # transform: mpl_transforms.Transform

    class PltFigureKwargs(FigureKwargs, TypedDict, total=False):
        """kwargs for plt.figure()"""

        num: int | str | mpl_figure.Figure
        FigureClass: type[mpl_figure.Figure]
        clear: bool

    class PltSubplots_Kwargs(PltFigureKwargs, TypedDict, total=False):
        """kwargs for plt.subplots()"""

        # nrows and ncols are defined in the plotting function signature already
        # nrows: int
        # ncols: int
        sharex: bool | Literal["none", "all", "row", "col"]
        sharey: bool | Literal["none", "all", "row", "col"]
        squeeze: bool
        # width_ratios: array-like of length ncols
        # height_ratios: array-like of length nrows
        subplot_kw: dict[str, object]
        gridspec_kw: dict[str, object]

    class AxGridKwargs(Line2DKwargs, TypedDict, total=False):
        """kwargs for ax.plot()"""

        visible: bool
        which: Literal["major", "minor", "both"]
        axis: Literal["x", "y", "both"]

    # copied from matplotlib
    type LegendLocType = (
        Literal[
            # for simplicity, we don't distinguish the between allowed positions for
            # Axes legend and figure legend. It's still better to limit the allowed
            # range to the union of both rather than to accept arbitrary strings
            "upper right",
            "upper left",
            "lower left",
            "lower right",
            "right",
            "center left",
            "center right",
            "lower center",
            "upper center",
            "center",
            # Axes only
            "best",
            # Figure only
            "outside upper left",
            "outside upper center",
            "outside upper right",
            "outside right upper",
            "outside right center",
            "outside right lower",
            "outside lower right",
            "outside lower center",
            "outside lower left",
            "outside left lower",
            "outside left center",
            "outside left upper",
        ]
        | tuple[float, float]
        | int
    )

    class LegendKwargs(TypedDict, total=False):
        """kwargs for ax.legend()"""

        loc: LegendLocType
        bbox_to_anchor: tuple[float, float] | tuple[float, float, float, float] | mpl_transforms.BboxBase
        ncols: int
        prop: mpl_font_manager.FontProperties | dict[str, object] | None
        fontsize: int | Literal["xx-small", "x-small", "small", "medium", "large", "x-large", "xx-large"]
        labelcolor: mptypes.ColourType | list[mptypes.ColourType]
        numpoints: int
        scatterpoints: int
        scatteryoffsets: Iterable[float]
        markerscale: float
        markerfirst: bool
        reverse: bool
        frameon: bool
        fancybox: bool
        shadow: bool | dict[str, object] | None
        framealpha: float
        facecolor: mptypes.ColourType | Literal["inherit"]
        edgecolor: mptypes.ColourType | Literal["inherit"]
        linewidth: float | None
        mode: Literal["expand"] | None
        bbox_transform: mpl_transforms.Transform | None
        title: str | None
        title_fontproperties: mpl_font_manager.FontProperties | dict[str, object] | None
        title_fontsize: int | Literal["xx-small", "x-small", "small", "medium", "large", "x-large", "xx-large"]
        alignment: Literal["center", "left", "right"]
        borderpad: float
        labelspacing: float
        handlelength: float
        handleheight: float
        handletextpad: float
        borderaxespad: float
        columnspacing: float
        handlermap: dict[str, object] | None
        draggable: bool

    type AxScaleType = Literal["asinh", "function", "functionlog", "linear", "log", "logit", "symlog"]

    class ColorbarKwargs(TypedDict, total=False):
        """kwargs for matplotlib.colorbar.Colorbar()"""

        mappable: mpl_colorizer.ColorizingArtist
        alpha: float
        location: Literal["left", "right", "top", "bottom"] | None
        extend: Literal["neither", "both", "min", "max"]
        extendfrac: Literal["auto"] | float | Sequence[float] | None
        extendrect: bool
        ticks: Sequence[float] | mpl_ticker.Locator
        format: str  # or Formatter
        drawedges: bool
        label: str
        # boundaries, values: None or a sequence
        spacing: Literal["uniform", "proportional"]
        cmap: mpl_colors.Colormap | str
        norm: mpl_colors.Normalize
        orientation: Literal["vertical", "horizontal"] | None
        ticklocation: Literal["left", "right", "top", "bottom", "auto"]

    class SaveFigKwargs(TypedDict, total=False):
        """kwargs for matplotlib.figure.Figure.savefig()"""

        transparent: bool
        dpi: float | Literal["figure"]
        format: str
        metadata: dict[str, object]
        bbox_inches: str | mpl_transforms.Bbox
        pad_inches: float
        facecolor: mptypes.ColourType | Literal["auto"]
        edgecolor: mptypes.ColourType | Literal["auto"]
        backend: str
        orientation: Literal["landscape", "portrait"]
        papertype: str
        bbox_extra_artists: list[mpl_artist.Artist]
        pil_kwargs: dict[str, object]

    class SpineKwargs(CommonPathKwargs, total=False):
        """kwargs for matplotlib.spines.Spine()"""

        antialiased: bool | None
        aa: bool | None  # alias for antialiased
        capstyle: mptypes.CapStyleType | Literal["projecting", "round", "butt"]
        edgecolor: mptypes.ColourType
        ec: mptypes.ColourType  # alias for edgecolor
        edgegapcolor: mptypes.ColourType | None
        facecolor: mptypes.ColourType
        fc: mptypes.ColourType  # alias for facecolor
        fill: bool
        hatch: HatchType
        hatch_linewidth: float
        hatchcolor: mptypes.ColourType | Literal["edge"]
        joinstyle: mptypes.JoinStyleType | Literal["miter", "round", "bevel"]
        linewidth: float
        lw: float  # alias for linewidth
        transform: mpl_transforms.Transform

    class TickParamsKwargs(TypedDict, total=False):
        """kwargs for matplotlib.axes.Axes.tick_params()"""

        axis: Literal["x", "y", "both"]
        which: Literal["major", "minor", "both"]
        reset: bool
        direction: Literal["in", "out", "inout"]
        length: float
        width: float
        color: mptypes.ColourType
        pad: float
        labelsize: float | str
        labelcolor: mptypes.ColourType
        labelfontfamily: str
        colors: mptypes.ColourType
        zorder: float
        bottom: bool
        top: bool
        left: bool
        right: bool
        labelbottom: bool
        labeltop: bool
        labelleft: bool
        labelright: bool
        labelrotation: float
        labelrotation_mode: Literal["anchor", "default", "xtick", "ytick"]
        grid_color: mptypes.ColourType
        grid_alpha: float
        grid_linewidth: float
        grid_linestyle: mptypes.LineStyleType
