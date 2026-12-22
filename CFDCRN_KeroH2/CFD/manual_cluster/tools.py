from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from CFDCRN_KeroH2 import plotting
from CFDCRN_KeroH2.util import geometry

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Literal, Protocol

    from CFDCRN_KeroH2.util import types

type LdictType = dict[Literal["x", "y"], list[float]]
type LType = str | LdictType | list[tuple[float, float]]


def concat_lines(
    l1: LType, l2: LType, ldict: dict[str, LdictType], *, concat_in_order: bool = False
) -> list[tuple[float, float]]:
    if isinstance(l1, str):
        l1 = ldict[l1]
    if isinstance(l2, str):
        l2 = ldict[l2]
    if isinstance(l1, dict):
        l1 = [(x, y) for x, y in zip(l1["x"], l1["y"], strict=True)]
    if isinstance(l2, dict):
        l2 = [(x, y) for x, y in zip(l2["x"], l2["y"], strict=True)]

    if concat_in_order:
        return l1 + l2

    # If the two lines share a point at an end, concat appropriately (and do not duplicate shared point)
    if l1[-1] == l2[0]:
        return l1 + l2[1:]
    if l1[0] == l2[-1]:
        return l2 + l1[1:]
    if l1[0] == l2[0]:
        return l1[::-1] + l2[1:]
    if l1[-1] == l2[-1]:
        return l1 + l2[::-1][1:]

    raise ValueError("Lines do not share a point at an end, cannot concat")


def accumulate_lines(*lines: LType, ldict: dict[str, LdictType]) -> types.Float2DArr:
    def accum_fc(l1: LType, l2: LType) -> list[tuple[float, float]]:
        return concat_lines(l1, l2, ldict=ldict)

    arr: types.Float2DArr = np.array(list(itertools.accumulate(lines, accum_fc))[-1])
    return arr


if TYPE_CHECKING:

    class AccLinesCallable(Protocol):
        def __call__(self, *ls: LType) -> types.Float2DArr: ...


def acc_lines_fc(ldict: dict[str, LdictType]) -> AccLinesCallable:
    def acc_lines(*ls: LType) -> types.Float2DArr:
        return accumulate_lines(*ls, ldict=ldict)

    return acc_lines


def close_lines(poly_vtxs: dict[str, types.Float2DArr]) -> None:
    for n, p in poly_vtxs.items():
        p0: types.Float1DArr = p[0]
        p_last: types.Float1DArr = p[-1]
        closed: types.Bool1DArr = p0 == p_last
        if np.all(closed):
            poly_vtxs[n] = p[:-1]


def gen_poly_dict(poly_vtxs: dict[str, types.Float2DArr]) -> dict[str, geometry.MonotoneXPoly]:
    return {n: geometry.MonotoneXPoly(p, name=f"region_{n}") for n, p in poly_vtxs.items()}


def closelines_and_gendict(poly_vtxs: dict[str, types.Float2DArr]) -> dict[str, geometry.MonotoneXPoly]:
    close_lines(poly_vtxs)
    return gen_poly_dict(poly_vtxs)


@dataclass
class NamedPoint:
    name: str
    x: float
    y: float


def plot_polys(poly_vtxs: dict[str, types.Float2DArr]) -> None:
    _, ax = plotting.figax(figsize=(12, 3))
    for n, p in poly_vtxs.items():
        ax.fill(p[:, 0], p[:, 1], alpha=0.5)
        centroid_appx = np.mean(p, axis=0)
        cx: float = centroid_appx[0]
        cy: float = centroid_appx[1]
        ax.text(cx, cy, str(n), fontsize=12, ha="center", va="center")

    plotting.plot_burner_outline(ax=ax, color="k")
    plotting.showall()
