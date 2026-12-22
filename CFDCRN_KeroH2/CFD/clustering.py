from __future__ import annotations

from typing import Literal, override  # override needed at runtime

import numpy as np

from CFDCRN_KeroH2.CFD import manual_cluster
from CFDCRN_KeroH2.util import cachedproperty_at_complete, gen_id, geometry, logtools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable

    from CFDCRN_KeroH2.CFD import CFD_Cell, CFD_CellFace, CFDData
    from CFDCRN_KeroH2.util.types import Float1DArr, Int1DArr, Int2DArr


class CellCluster:
    def __init__(
        self, cfd_data: CFDData, *, name: str = "", on_surface: bool = False, block: str | None = None
    ) -> None:
        self.cfd_data = cfd_data
        self.on_surface = on_surface
        self.block = block or self.cfd_data.default_block
        self.name = name or gen_id(5)

        self.cells: set[CFD_Cell] = set()

        # face: direction -> direction useful for mass flow rate (multiply with result to get correct sign)
        self.faces_at_edge: dict[CFD_CellFace, Literal[-1, 1]] = {}
        self.cells_at_edge: set[CFD_Cell] = set()  # mostly useful for graphing

        self.completed = False  # allows for some properties to be cached once completed

    @cachedproperty_at_complete
    def cell_idxs(self) -> Int1DArr:
        idx_arr: Int1DArr = np.fromiter((c.idx for c in self.cells), dtype=int, count=len(self.cells))
        return np.sort(idx_arr)

    @cachedproperty_at_complete
    def edge_cell_idxs(self) -> Int1DArr:
        idx_arr: Int1DArr = np.fromiter((c.idx for c in self.cells_at_edge), dtype=int, count=len(self.cells_at_edge))
        return np.sort(idx_arr)

    @cachedproperty_at_complete
    def volume(self) -> float:
        return self.flowsol_sum("cell_volume")

    def flowsol_arr(self, key: str) -> Float1DArr:
        fsol_arr: Float1DArr = self.cfd_data.flowsol(key, on_surface=self.on_surface, block=self.block)[self.cell_idxs]
        return fsol_arr

    def flowsol_arrs(self, *keys: str) -> list[Float1DArr]:
        return [self.flowsol_arr(k) for k in keys]

    def flowsol_arrs_prod(self, *keys: str) -> Float1DArr:
        arrs = self.flowsol_arrs(*keys)
        prod_arrs: Float1DArr = np.vstack(arrs).prod(axis=0)
        return prod_arrs

    def flowsol_avg(self, key: str) -> float:
        return self.flowsol_arr(key).mean()

    def flowsol_sum(self, key: str) -> float:
        return self.flowsol_arr(key).sum()

    def flowsol_prod_sum(self, *keys: str) -> float:
        return self.flowsol_arrs_prod(*keys).sum()

    def flowsol_weighted_avg(self, key: str, *weight_keys: str) -> float:
        weights = self.flowsol_arrs_prod(*weight_keys)
        return (self.flowsol_arr(key) * weights).sum() / weights.sum()

    def flowsol_gasmass_avg(self, key: str) -> float:
        return self.flowsol_weighted_avg(key, "gas_mass")

    def __len__(self) -> int:
        return len(self.cells)

    @override
    def __str__(self) -> str:
        return f"<CellCluster object ({self.name}) with {len(self.cells)} cells>"

    __repr__ = __str__


class ClusteredRegion(logtools.LogClass):
    def __init__(
        self,
        cfd_data: CFDData,
        *,
        poly: geometry.MonotoneXPoly | None = None,
        cluster: CellCluster | None = None,
        name: str | None = None,
        polys_for_plot: Iterable[geometry.MonotoneXPoly] | None = None,
    ) -> None:
        self.cfd_data = cfd_data

        if poly is None and cluster is None:
            raise ValueError("Either poly or cluster must be provided.")

        self.poly = poly
        self.polys_for_plot = (
            tuple(polys_for_plot) if polys_for_plot is not None else (poly,) if poly is not None else ()
        )

        if cluster is not None:
            self.cluster = cluster
        else:
            self._gen_cluster()

        self.name = name if name is not None else (poly.name if poly is not None else self.cluster.name)

    def _gen_cluster(self) -> None:
        if self.poly is None:
            raise ValueError("Cannot generate cluster without a polygon.")

        self.log(f"Generating cluster for polygon {self.poly.name}", level=4)

        s = logtools.get_time()
        ax_c, rad_c, _ = self.cfd_data.default_cyl_coords
        coords = np.column_stack((ax_c, rad_c))
        inpoly = self.poly.pts_in_poly(coords)

        mc, small_clusters = create_clusters(self.cfd_data, inpoly.nonzero()[0], name=self.poly.name, threshold=50)
        if len(mc) == 0:
            raise ValueError("No sufficiently large cluster found for polygon!")

        if len(mc) > 1:
            self.warn(f"Multiple (large) clusters found for polygon {self.poly.name}, using largest one")
            maincluster = max(mc, key=len)
            small_clusters += [c for c in mc if c is not maincluster]
        else:
            maincluster = mc[0]

        maincluster.name = self.poly.name  # rename cluster to match polygon

        self.cluster = maincluster
        self.small_clusters = small_clusters

        self.logtime(
            s,
            f"Cluster generated for polygon {self.poly.name} in {{:.2f}}s"
            f" ({len(maincluster)} cells, {len(small_clusters)} extra small clusters)",
            level=3,
        )


def create_clusters(
    cfd_data: CFDData,
    idxs: Int1DArr,
    *,
    name: str | Callable[[float], str] = "",
    on_surface: bool = False,
    block: str | None = None,
    threshold: int = 50,
) -> tuple[list[CellCluster], list[CellCluster]]:
    """
    Create clusters from a list of cell indices.
    Each cluster will be a set of connected CFD cells.

    Parameters
    ---------
    idxs : array of int
        Array of cell indices.
    cfd_data : CFDData
        CFD data object.
    name : str or callable, default ""
        Name of the cluster. If a string, each cluster will be called `"name_i"`
        If a callable, each cluster will be called `name(i)`
    on_surface : bool, default False
        Whether the cells are on a surface rather than volume.
    block : str, optional
        The block to retrieve data from (e.g. "burner").
    threshold : int, default 50
        Minimum number of cells in a cluster. Smaller clusters will be returned separately.

    Returns
    -------
    (list of CellCluster, list of CellCluster)
        Two lists of generated clusters. The first list contains the main clusters (above threshold),
        the second list contains the smaller clusters.
    """
    block = block or cfd_data.default_block
    cells, _ = cfd_data.cells_and_faces[on_surface, block]

    selected_cells: set[CFD_Cell] = {cells[i] for i in idxs}
    clusters: list[CellCluster] = []
    small_clusters: list[CellCluster] = []

    name_fc: Callable[[float], str] = (lambda i: f"{name}_{i}") if isinstance(name, str) else name

    remaining_cells = selected_cells.copy()
    curr_cell = remaining_cells.pop()
    curr_cluster = CellCluster(cfd_data, name=name_fc(len(clusters)), on_surface=on_surface, block=block)
    curr_cluster.cells.add(curr_cell)

    tocheck_samecluster: set[CFD_Cell] = set()

    while True:
        for face in curr_cell.faces:
            _, other_cell = face.get_connected(curr_cell)
            if other_cell is not None:  # equivalent to not at wall
                if other_cell in remaining_cells:  # not yet visited, but a valid connection
                    curr_cluster.cells.add(other_cell)
                    remaining_cells.remove(other_cell)
                    tocheck_samecluster.add(other_cell)
                elif other_cell not in curr_cluster.cells:  # in different cluster, so an edge face
                    curr_cluster.faces_at_edge[face] = -1 if face.is_before(curr_cell) else 1
                    curr_cluster.cells_at_edge.add(curr_cell)
            else:
                curr_cluster.cells_at_edge.add(curr_cell)

        if tocheck_samecluster:
            curr_cell = tocheck_samecluster.pop()
            continue

        # we are done with this cluster!
        if len(curr_cluster.cells) > threshold:
            clusters.append(curr_cluster)
            curr_cluster.completed = True
        else:
            small_clusters.append(curr_cluster)

        if not remaining_cells:  # all cells have been assigned
            break

        curr_cell = remaining_cells.pop()
        curr_cluster = CellCluster(cfd_data, name=name_fc(len(clusters)), on_surface=on_surface, block=block)
        curr_cluster.cells.add(curr_cell)

    return clusters, small_clusters


def join_clusters(cluster1: CellCluster, cluster2: CellCluster, new_name: str | None = None) -> CellCluster:
    """
    Join two clusters into a single cluster.

    Parameters
    ----------
    cluster1, cluster 2 : CellCluster
        Clusters to join.
    new_name : str, optional
        Name of the new cluster. If not provided, the name of `cluster1` will be used.

    Returns
    -------
    CellCluster
        The joined cluster.

    Raises
    ------
    ValueError
        If the clusters cannot be joined into a single cluster.
        Happens if these are unconnected clusters (no common faces).
    """
    if cluster1 is cluster2:
        cluster1.name = new_name or cluster1.name
        return cluster1

    joint_idxs = np.concatenate((cluster1.cell_idxs, cluster2.cell_idxs))
    main, small = create_clusters(cluster1.cfd_data, joint_idxs, on_surface=cluster1.on_surface, block=cluster1.block)

    if len(main) != 1 or len(small) != 0:
        raise ValueError(
            f"Could not join clusters {cluster1.name} and {cluster2.name} into single cluster. "
            f"Resulted in {len(main)} main cluster(s) and {len(small)} small cluster(s)."
        )

    main[0].name = new_name or cluster1.name
    return main[0]


def reassign_small_clusters(regions: list[ClusteredRegion]) -> None:
    for r1 in regions:
        for r2 in regions:
            if r1 is r2:
                continue

            if not r1.small_clusters:
                break  # inner loop only, advance to next r1

            toremove: list[bool] = np.zeros(len(r1.small_clusters), dtype=bool).tolist()
            for i, sc in enumerate(r1.small_clusters):
                if sc.faces_at_edge.keys() & r2.cluster.faces_at_edge.keys():
                    r2.cluster = join_clusters(r2.cluster, sc, new_name=r2.name)
                    toremove[i] = True

            r1.small_clusters = [sc for i, sc in enumerate(r1.small_clusters) if not toremove[i]]

        if r1.small_clusters:
            raise ValueError(f"Small clusters remaining for region {r1.name} after reassignment!")


def cluster_from_polys(
    cfd_data: CFDData, polys: Iterable[geometry.MonotoneXPoly] | None = None
) -> list[ClusteredRegion]:
    if polys is None:
        cfdpolydict = manual_cluster.polys_for_cfd(cfd_data, error_unavailable=False)
        if cfdpolydict is None:
            raise ValueError(
                f"No manual polygons available for solver {cfd_data.model} and HPS {cfd_data.hps}. "
                "Please provide polygons explicitly via the `polys` argument."
            )
        polys = cfdpolydict.values()

    cltd_regions = [ClusteredRegion(cfd_data, poly=p) for p in polys]
    reassign_small_clusters(cltd_regions)

    return cltd_regions


# this functions avoids calling flowsol for every single face, every single time
# which would happen for e.g. [cluster1.faces_at_edge[f] * f.mass_flow for f in common_faces]
def flow_rates_at_faces(
    faces: Collection[CFD_CellFace],
    dir_dict: dict[CFD_CellFace, Literal[-1, 1]] | None = None,
    *,
    use_V_liq: bool = True,
) -> tuple[Float1DArr, Float1DArr]:
    if len(faces) == 0:
        return np.empty(0), np.empty(0)

    idx_lst = [f.cell_idxs for f in faces]
    cell_idxs: Int2DArr = np.array(idx_lst)
    cfddata = next(iter(faces)).cfd_data

    def at_faces(k: str) -> Float1DArr:
        flow_arr = cfddata.flowsol(k)
        at_faces: Float1DArr = (flow_arr[cell_idxs[:, 0]] + flow_arr[cell_idxs[:, 1]]) / 2
        return at_faces

    V = np.vstack([at_faces("Vx"), at_faces("Vy"), at_faces("Vz")])
    rho_V = at_faces("rho") * V

    try:
        V_liq = np.vstack([at_faces("Vx_liq"), at_faces("Vy_liq"), at_faces("Vz_liq")]) if use_V_liq else V
        conc_V_liq = at_faces("liq_concentration") * V_liq
    except KeyError:  # no spray in this CFD case
        conc_V_liq = np.zeros_like(rho_V)

    A_n_lst: list[Float1DArr] = [np.multiply(*f.area_and_normal) for f in faces]
    A_n = np.array(A_n_lst)

    mf: Float1DArr = np.vecdot(rho_V.T, A_n)
    mf_liq: Float1DArr = np.vecdot(conc_V_liq.T, A_n)

    if dir_dict is not None:
        dirs: Int1DArr = np.fromiter((dir_dict[f] for f in faces), dtype=int, count=len(faces))
        mf *= dirs
        mf_liq *= dirs

    return mf, mf_liq


def get_flow_rate(
    cluster1: CellCluster, cluster2: CellCluster, *, use_V_liq: bool = True
) -> tuple[float, float, float, float]:
    """
    Get the flow rate between two clusters.

    Parameters
    ----------
    cluster1, cluster2 : CellCluster
        The two clusters to get the flow rate between.
        The flow rate is positive from cluster1 to cluster2.

    use_V_liq : bool, default True
        Whether to use the liquid velocity for the liquid phase flow rate.
        If False, the gas velocity is used to calculate the liquid flow rate.

    Returns
    -------
    pos_gas, neg_gas, pos_liq, neg_liq : tuple of float
        The positive and negative flow rates for the gas and liquid phases.
        Note that the negative flow rates are the actual negative values, not just the absolute of the negative.

    """
    if cluster1 is cluster2:
        return 0, 0, 0, 0

    common_faces = cluster1.faces_at_edge.keys() & cluster2.faces_at_edge.keys()

    # use cluster2.faces_at_edge such that positive goes from 1 to 2
    mf_gas, mf_liq = flow_rates_at_faces(common_faces, cluster2.faces_at_edge, use_V_liq=use_V_liq)
    pos_gas, neg_gas = mf_gas[mf_gas > 0].sum(), mf_gas[mf_gas < 0].sum()
    pos_liq, neg_liq = mf_liq[mf_liq > 0].sum(), mf_liq[mf_liq < 0].sum()

    return pos_gas, neg_gas, pos_liq, neg_liq
