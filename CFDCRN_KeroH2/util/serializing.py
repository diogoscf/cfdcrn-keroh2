import pickle
from pathlib import Path
from typing import overload, override

from CFDCRN_KeroH2.util import config, python_tools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Literal, Protocol

    # copied from stdlib/_pickle.pyi
    class _ReadableFileobj(Protocol):
        def read(self, n: int, /) -> bytes: ...
        def readline(self) -> bytes: ...


PICKLE_DIRNAME = "pickles"

# renamed modules mapping for backward compatibility when loading pickles
# key is old module, value is new module
RENAMED_MODULES = {
    "CFDCRN_KeroH2.CRN.CRN_HOPE": "CFDCRN_KeroH2.CRN.reactor_network",
}


# from https://stackoverflow.com/a/53327348/7729429
class _RenameUnpickler(pickle.Unpickler):
    @override
    def find_class(self, module: str, name: str) -> object:
        renamed_module = module
        if module in RENAMED_MODULES:
            renamed_module = RENAMED_MODULES[module]

        kls: object = super().find_class(renamed_module, name)
        return kls


def _load_renamed_pickle(file_obj: _ReadableFileobj) -> object:
    """Load a pickle file that may have been saved with renamed modules."""
    loaded_obj: object = _RenameUnpickler(file_obj).load()
    return loaded_obj


def _save_to_file_abs(obj: object, filepath: Path, *, mkdirs: bool = True) -> None:
    """Save an object to a pickle file (absolute path)."""
    if mkdirs:
        filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("wb") as f:
        pickle.dump(obj, f)


def _load_from_file_abs(filepath: Path) -> tuple[bool, object]:
    """Load an object from a pickle file (absolute path)."""
    if not filepath.exists():
        return False, None

    # use patchospath to ensure that podixpath/windowspath can be loaded on other os
    with filepath.open("rb") as f, python_tools.PatchOSPath():
        obj = _load_renamed_pickle(f)

    return True, obj


def save_to_file(obj: object, *relpath: str | Path, mkdirs: bool = True) -> Path:
    """
    Save an object to a pickle file (relative to the pickles folder).

    Parameters
    ---------
    obj
        The object to save.
    *relpath: str
        The relative path to the pickle file (can be in parts that will be joined).

    Returns
    -------
    Path
        The path to the pickle file (relative to project root).
    """
    path_from_root = Path(PICKLE_DIRNAME).joinpath(*relpath)
    _save_to_file_abs(obj, config.PROJECT_ROOT / path_from_root, mkdirs=mkdirs)

    return path_from_root


def load_from_file(*relpath: str | Path) -> tuple[bool, object]:
    """
    Load an object from a pickle file (relative to the pickles folder).

    Parameters
    ---------
    relpath: str
        The relative path to the pickle file. (can be in parts that will be joined).

    Returns
    -------
    bool
        Whether the file load succeeded (i.e. does the file exist)
    object
        The object loaded from the pickle file.
    """
    return _load_from_file_abs(config.PROJECT_ROOT.joinpath(PICKLE_DIRNAME, *relpath))


def pickle_cfd_path(model: str, hps: float, extra: str = "") -> Path:
    """Define the path to the pickle file for the CFD data."""
    if len(extra) > 0:
        extra = "-" + extra
    return config.PROJECT_ROOT / PICKLE_DIRNAME / "CFDData" / f"{model}-{hps:.2f}{extra}.pkl"


def save_cfd_to_file(obj: object, model: str, hps: float, extra: str = "") -> Path:
    """
    Saves a (CFDData) object from a pickle file.

    Parameters
    ---------
    obj: object
        The object to save. Expected to be an instance of `BaseCFDData`, but works with any object.
    model: str
        The CFD model used (e.g. "RANS" or "SBES").
    hps: float
        The HPS value used (0 to 1, only two decimals used by rounding).
    extra: str
        Extra string to append to the pickle file name.

    Returns
    -------
    Path
        The path where the file was saved
    """
    fp = pickle_cfd_path(model, hps, extra)
    _save_to_file_abs(obj, fp)
    return fp


def load_cfd_from_file(model: str, hps: float, extra: str = "") -> tuple[bool, object]:
    """
    Load a CFDData object from a pickle file.

    Parameters
    ---------
    model: str
        The CFD model used (e.g. "RANS" or "SBES").
    hps: float
        The HPS value used (0 to 1, only two decimals used by rounding).
    extra: str
        Extra string to append to the pickle file name.

    Returns
    -------
    bool
        Whether the file load succeeded (i.e. is there a file in the path there)
    object
        The loaded object. Should be of type BaseCFDData, but not guaranteed.
    """
    return _load_from_file_abs(pickle_cfd_path(model, hps, extra))


@overload
def load_crn(*relpath: str | Path, return_success: Literal[False] = ..., add_ext_ifneeded: bool = ...) -> object: ...
@overload
def load_crn(
    *relpath: str | Path, return_success: Literal[True] = ..., add_ext_ifneeded: bool = ...
) -> tuple[bool, object]: ...
@overload  # unknown bool value, so return type is union of the two above
def load_crn(
    *relpath: str | Path, return_success: bool = ..., add_ext_ifneeded: bool = ...
) -> tuple[bool, object] | object: ...
def load_crn(
    *relpath: str | Path, return_success: bool = False, add_ext_ifneeded: bool = True
) -> tuple[bool, object] | object:
    """
    Load a CRN object from a pickle file (relative to the pickles folder).

    Parameters
    ---------
    relpath: str
        The relative path to the pickle file. (can be in parts that will be joined).

    Returns
    -------
    bool
        Whether the file load succeeded (i.e. does the file exist)
    object
        The object loaded from the pickle file.
    """
    if add_ext_ifneeded and not str(relpath[-1]).endswith(".pkl"):
        relpath = (*relpath[:-1], str(relpath[-1]) + ".pkl")
    s, obj = load_from_file("CRN", *relpath)
    if return_success:
        return s, obj
    return obj
