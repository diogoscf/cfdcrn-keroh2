from CFDCRN_KeroH2.tarjan.tarjan import GraphType, tarjan

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Hashable


def tc_tarjan[T: Hashable](g: GraphType[T]) -> dict[T, tuple[T, ...]]:
    """Given a graph @g, returns the transitive closure of @g"""
    ret: dict[T, tuple[T, ...]] = {}
    for scc in tarjan(g):
        ws: set[T] = set()
        ews: set[T] = set()
        for v in scc:
            ws.update(g[v])
        for w in ws:
            ews.add(w)
            ews.update(ret.get(w, ()))
        if len(scc) > 1:
            ews.update(scc)
        for v in scc:
            ret[v] = tuple(ews)
    return ret
