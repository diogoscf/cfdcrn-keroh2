from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import art3d

from CFDCRN_KeroH2.plotting.util import figax_3d

TYPE_CHECKING = False
if TYPE_CHECKING:
    from mpl_toolkits.mplot3d import axes3d

    from CFDCRN_KeroH2.CFD.data_intake import CFD_Cell, CFD_CellFace
    from CFDCRN_KeroH2.util.types import Float1DArr


def plot_face(
    cfd_face: CFD_CellFace,
    *,
    ax: axes3d.Axes3D | None = None,
    colors: Float1DArr | None = None,
    plot_normal: bool = True,
    annotate_cells: bool | tuple[str, str] = True,
    alpha: float = 0.5,
) -> axes3d.Axes3D:
    if ax is None:
        _, ax = figax_3d()
    if colors is None:
        nfacetot = sum(len(c.faces) for c in cfd_face.cells)
        colors = plt.cm.rainbow(np.linspace(0, 1, nfacetot))

    plot_cell(cfd_face.cells[0], ax=ax, colors=colors[: len(cfd_face.cells[0].faces)], alpha=alpha)
    if not cfd_face.at_wall:
        plot_cell(cfd_face.cells[1], ax=ax, colors=colors[: len(cfd_face.cells[0].faces)], alpha=alpha)

    txts = None
    if isinstance(annotate_cells, tuple):
        txts = annotate_cells
    elif annotate_cells:
        txts = ("0", "1")

    if txts is not None:
        ax.text(*cfd_face.cells[0].coords, txts[0], color="k", size=20)  # type: ignore[no-untyped-call]
        if not cfd_face.at_wall:
            ax.text(*cfd_face.cells[1].coords, txts[1], color="k", size=20)  # type: ignore[no-untyped-call]

    ax.scatter(*cfd_face.coords, color="k", s=2)
    ax.scatter(*cfd_face.centre_coords, color="k", s=10)
    if plot_normal:
        avg_own_v_l = np.linalg.norm(cfd_face.coords[:, 1:] - cfd_face.coords[:, 0:1], axis=0).mean()
        ax.quiver(*cfd_face.centre_coords, *cfd_face.normal_vector, color="k", length=avg_own_v_l, normalize=True)

    return ax


def plot_cell(
    cfd_cell: CFD_Cell, *, ax: axes3d.Axes3D | None = None, colors: Float1DArr | None = None, alpha: float = 0.5
) -> axes3d.Axes3D:
    faces = cfd_cell.faces
    if ax is None:
        _, ax = figax_3d()
    if colors is None:
        colors = plt.cm.rainbow(np.linspace(0, 1, len(faces)))
    for i, f in enumerate(faces):
        fc = f.coords
        fc = np.hstack((fc, fc[:, :1]))

        fc_lst = [fc.T.tolist()]
        colour: float = colors[i]
        ax.add_collection3d(art3d.Poly3DCollection(fc_lst, alpha=alpha, fc=colour))  # type: ignore[no-untyped-call]
    return ax
