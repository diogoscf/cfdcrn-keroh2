import gc
import re

from CFDCRN_KeroH2.CRN import CRN_HOPE
from CFDCRN_KeroH2.util import serializing

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import Literal, cast


def get_cfd_conditions(layout_name: str) -> tuple[Literal["RANS", "SBES"], float, str | None]:
    # pattern like e.g. layout_manualcluster_0.00_RANS
    s = re.search(r"layout_manualcluster_([01]\.\d+)_([a-zA-Z]+)_?(\w+)?", layout_name)
    if s is None:
        raise ValueError(f"Could not parse layout name {layout_name} for CFD conditions")

    cfd_solver: str | None = s.group(2)
    HPS: float | None = float(s.group(1)) if s.group(1) is not None else None
    extra: str | None = s.group(3)

    if cfd_solver is None or HPS is None:
        raise ValueError(f"Could not parse layout name {layout_name} for CFD conditions")

    if cfd_solver not in {"RANS", "SBES"}:
        raise ValueError(f"Could not parse layout name {layout_name} for CFD conditions: unknown solver {cfd_solver}")

    if TYPE_CHECKING:  # see https://github.com/python/mypy/issues/12535 for why this is needed
        cfd_solver = cast("Literal['RANS', 'SBES']", cfd_solver)

    return cfd_solver, HPS, extra


def get_crn_names(multiline_str: str) -> list[str]:
    """Extract CRN names from a multiline string."""
    return [line.strip() for line in multiline_str.strip().splitlines() if line.strip()]


def load_crns(crn_names: str | Iterable[str], *, gc_every_iter: bool = True) -> Iterator[CRN_HOPE]:
    if isinstance(crn_names, str):  # multiline string
        crn_names = get_crn_names(crn_names)

    for name in crn_names:
        crn = serializing.load_crn(name)
        if not isinstance(crn, CRN_HOPE):
            raise TypeError(f"Could not load CRN from path: {name}. Got type: {type(crn)} (obj: {crn})")

        if gc_every_iter:
            gc.collect()

        yield crn


class CRN_Loader:
    def __init__(self, crn_names: str | Iterable[str]):
        if isinstance(crn_names, str):  # multiline string
            crn_names = get_crn_names(crn_names)

        self.crn_names = list(crn_names)

    def __call__(self, *, gc_every_iter: bool = True) -> Iterator[CRN_HOPE]:
        return load_crns(self.crn_names, gc_every_iter=gc_every_iter)

    def __iter__(self) -> Iterator[CRN_HOPE]:
        return load_crns(self.crn_names)


def crn_loader(crn_names: str | Iterable[str]) -> CRN_Loader:
    return CRN_Loader(crn_names)
