from typing import overload

import numpy as np
from scipy.interpolate import PchipInterpolator

from CFDCRN_KeroH2.util import config

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path
    from typing import TypedDict, Unpack

    from CFDCRN_KeroH2.util.types import Float1DArr

    class NPLoadtxtKwargs(TypedDict, total=False):
        delimiter: str
        skiprows: int
        comments: str | Sequence[str] | None
        converters: Mapping[int | str, Callable[[str], object]] | Callable[[str], object] | None
        usecols: int | Sequence[int] | None
        unpack: bool
        encoding: str | None
        max_rows: int | None
        quotechar: str | None


def _load_csv_xy_abs(filepath: str | Path, **kwargs: Unpack[NPLoadtxtKwargs]) -> tuple[Float1DArr, Float1DArr]:
    """
    Load a CSV file with two columns (x, y) and return the data as two numpy arrays.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    **kwargs
        Additional keyword arguments to pass to `numpy.loadtxt()`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two numpy arrays (1-D) containing the x and y data.
    """
    # default values for delimiter and skiprows if not provided
    kwargs["delimiter"] = kwargs.get("delimiter", ",")
    kwargs["skiprows"] = kwargs.get("skiprows", 1)
    data = np.loadtxt(filepath, **kwargs)
    x: Float1DArr = data[:, 0]
    y: Float1DArr = data[:, 1]
    return x, y


def load_exp_csv_xy(*relpath: str, **kwargs: Unpack[NPLoadtxtKwargs]) -> tuple[Float1DArr, Float1DArr]:
    """
    Load a CSV file with two columns (x, y) from the experimental data directory,
    and return the data as two numpy arrays.

    Parameters
    ----------
    *relpath : str
        Relative path to the CSV file, from the experimental data directory
        (can be in parts that will be joined).

    **kwargs
        Additional keyword arguments to pass to `numpy.loadtxt()`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two numpy arrays (1-D) containing the x and y data.
    """
    filepath = config.EXP_DATA_DIR.joinpath(*relpath)
    return _load_csv_xy_abs(filepath, **kwargs)


@overload
def interp_from_exp_csv(x: float, *relpath: str, **kwargs: Unpack[NPLoadtxtKwargs]) -> float: ...
@overload
def interp_from_exp_csv(x: Float1DArr, *relpath: str, **kwargs: Unpack[NPLoadtxtKwargs]) -> Float1DArr: ...
def interp_from_exp_csv(x: float | Float1DArr, *relpath: str, **kwargs: Unpack[NPLoadtxtKwargs]) -> float | Float1DArr:
    """
    Load a CSV file with two columns (x, y) from the experimental data directory,
    and return a function that interpolates the data.

    Parameters
    ----------
    x : float or array of float
        The x value(s) to interpolate.

    *relpath : str
        Relative path to the CSV file, from the experimental data directory
        (can be in parts that will be joined).
    **kwargs
        Additional keyword arguments to pass to `numpy.loadtxt()`.

    Returns
    -------
    float or array of float
        The interpolated y value(s) corresponding to the input x value(s).
        Type corresponds to the type of `x`.
    """
    xarr, yarr = load_exp_csv_xy(*relpath, **kwargs)
    return np.interp(x, xarr, yarr)  # ty: ignore[unsound-return-statement]


@overload
def polyfit_from_exp_csv(
    x: float, *relpath: str, deg: int | Sequence[int] = ..., **kwargs: Unpack[NPLoadtxtKwargs]
) -> float: ...
@overload
def polyfit_from_exp_csv(
    x: Float1DArr, *relpath: str, deg: int | Sequence[int] = ..., **kwargs: Unpack[NPLoadtxtKwargs]
) -> Float1DArr: ...
def polyfit_from_exp_csv(
    x: float | Float1DArr, *relpath: str, deg: int | Sequence[int] = (1, 2), **kwargs: Unpack[NPLoadtxtKwargs]
) -> float | Float1DArr:
    """
    Load a CSV file with two columns (x, y) from the experimental data directory,
    and apply the polynomial fit of the data to the input x values.

    Parameters
    ----------
    x: float or array of float
        The x value(s) to evaluate the polynomial fit at.
    *relpath : str
        Relative path to the CSV file, from the experimental data directory
        (can be in parts that will be joined).
    deg : int or sequence of int, default (1, 2)
        Degree of the polynomial fit.
        If a sequence of degrees is provided, only the terms with those degrees will be included in the fit.
    **kwargs
        Additional keyword arguments to pass to `numpy.loadtxt()`.

    Returns
    -------
    float or array of float
        The calculated y value(s) corresponding to the input x value(s).
        Type corresponds to the type of `x`.
    """
    # R2 value can be obtained if needed with: 1 - ((y - p(x))**2).sum() / ((y - y.mean())**2).sum()
    xarr, yarr = load_exp_csv_xy(*relpath, **kwargs)
    p = np.polynomial.Polynomial.fit(xarr, yarr, deg, domain=[])
    ret: float | Float1DArr = p(x)
    return ret  # ty: ignore[unsound-return-statement]


@overload
def pchip_from_exp_csv(x: float, *relpath: str, **kwargs: Unpack[NPLoadtxtKwargs]) -> float: ...
@overload
def pchip_from_exp_csv(x: Float1DArr, *relpath: str, **kwargs: Unpack[NPLoadtxtKwargs]) -> Float1DArr: ...
def pchip_from_exp_csv(x: float | Float1DArr, *relpath: str, **kwargs: Unpack[NPLoadtxtKwargs]) -> float | Float1DArr:
    """
    Load a CSV file with two columns (x, y) from the experimental data directory,
    and apply the polynomial fit of the data to the input x values.

    Parameters
    ----------
    x: float or array of float
        The x value(s) to evaluate the polynomial fit at.
    *relpath : str
        Relative path to the CSV file, from the experimental data directory
        (can be in parts that will be joined).
    deg : int or sequence of int, default (1, 2)
        Degree of the polynomial fit.
        If a sequence of degrees is provided, only the terms with those degrees will be included in the fit.
    **kwargs
        Additional keyword arguments to pass to `numpy.loadtxt()`.

    Returns
    -------
    float or array of float
        The calculated y value(s) corresponding to the input x value(s).
        Type corresponds to the type of `x`.
    """
    xarr, yarr = load_exp_csv_xy(*relpath, **kwargs)
    pchip = PchipInterpolator(xarr, yarr)
    ret: float | Float1DArr = pchip(x)
    return ret  # ty: ignore[unsound-return-statement]
