from dataclasses import dataclass, field

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Iterator, Mapping
    from typing import Literal


type GraphType[T: Hashable] = Mapping[T, Iterable[T]]


# Context used to implement the algorithm without recursion in @tarjan and @tarjan_iter
@dataclass
class TarjanContext[V: Hashable]:
    """
    Context used to implement the algorithm without recursion in @tarjan and @tarjan_iter

    Attributes
    ----------
    g: Mapping (e.g. dict) of hashable to iterable of hashable
        The graph represented as a dictionary `{ <vertex> : <successors of vertex> }

    S: list of hashable
        The main stack of the algorithm.
    S_set: set of hashable
        A set containing the same elements as S, for performance.
    idx: dict of hashable to int
        A mapping from vertex to its index in the algorithm.
    lowlink: dict of hashable to int
        A mapping from vertex to its lowlink value in the algorithm.
    T: list of tuples like (iterator, bool, vertex, vertex or None)
        Stack to replace recursion. Each tuple contains:
        - an iterator over the successors of a vertex,
        - a boolean indicating whether we are inside the recursive call,
        - the current vertex,
        - the successor vertex (or None if we are not inside a recursive call).
    ret: list of lists of hashable
        The return value
    """

    g: GraphType[V]  # the graph
    S: list[V] = field(default_factory=list)  # the main stack of the alg.
    S_set: set[V] = field(default_factory=set)  # == set(S) for performance
    idx: dict[V, int] = field(default_factory=dict)  # {v: <index of v>}
    lowlink: dict[V, int] = field(default_factory=dict)  # {v: <lowlink of v>}
    T: list[tuple[Iterable[V], Literal[True], V, V] | tuple[Iterable[V], Literal[False], V, None]] = field(
        default_factory=list
    )
    ret: list[list[V]] = field(default_factory=list)  # the return value


def _tarjan_head[T: Hashable](ctx: TarjanContext[T], v: T) -> None:
    """Used by @tarjan and @tarjan_iter.  This is the head of the main iteration"""
    ctx.idx[v] = len(ctx.idx)
    ctx.lowlink[v] = ctx.idx[v]
    ctx.S.append(v)
    ctx.S_set.add(v)
    it = iter(ctx.g.get(v, ()))
    ctx.T.append((it, False, v, None))


def _tarjan_body[T: Hashable](ctx: TarjanContext[T], it: Iterable[T], v: T) -> None:
    """Used by @tarjan and @tarjan_iter.  This is the body of the main iteration"""
    w: T | None
    for w in it:
        if w not in ctx.idx:
            ctx.T.append((it, True, v, w))
            _tarjan_head(ctx, w)
            return
        if w in ctx.S_set:
            ctx.lowlink[v] = min(ctx.lowlink[v], ctx.idx[w])
    if ctx.lowlink[v] == ctx.idx[v]:
        scc = []
        w = None
        while v != w:
            w = ctx.S.pop()
            scc.append(w)
            ctx.S_set.remove(w)
        ctx.ret.append(scc)


def tarjan_iter[T: Hashable](g: GraphType[T]) -> Iterator[list[T]]:
    """
    Returns the strongly connected components of a graph in topological order.

    This function does not recurs. It returns an iterator.

    Parameters
    ----------
    g: mapping of hashable to iterable of hashable
        The graph represented as a dictionary `{ <vertex> : <successors of vertex> }`.

    Yields
    -------
    list
        The next strongly connected component of the graph in topological order.
    """

    ctx = TarjanContext(g=g)
    main_iter = iter(g)
    while True:
        try:
            v = next(main_iter)
        except StopIteration:
            return
        if v not in ctx.idx:
            _tarjan_head(ctx, v)
        while ctx.T:
            it, inside, v, w = ctx.T.pop()
            if inside:
                if TYPE_CHECKING:
                    # because inside is True, w is guaranteed to be type T
                    assert w is not None
                ctx.lowlink[v] = min(ctx.lowlink[w], ctx.lowlink[v])
            _tarjan_body(ctx, it, v)
            if ctx.ret:
                yield ctx.ret.pop()


def tarjan[T: Hashable](g: GraphType[T]) -> list[list[T]]:
    """
    Returns the strongly connected components of a graph in topological order.

    This function does not recurse.

    Parameters
    ----------
    g: mapping of hashable to iterable of hashable
        The graph represented as a dictionary `{ <vertex> : <successors of vertex> }`.

    Returns
    -------
    list of lists
        The strongly connected components of the graph in topological order.
    """

    ctx = TarjanContext(g=g)
    main_iter = iter(g)
    while True:
        try:
            v = next(main_iter)
        except StopIteration:
            return ctx.ret
        if v not in ctx.idx:
            _tarjan_head(ctx, v)
        while ctx.T:
            it, inside, v, w = ctx.T.pop()
            if inside:
                if TYPE_CHECKING:
                    # because inside is True, w is guaranteed to be type T
                    assert w is not None
                ctx.lowlink[v] = min(ctx.lowlink[w], ctx.lowlink[v])
            _tarjan_body(ctx, it, v)


def tarjan_recursive[T: Hashable](g: GraphType[T]) -> list[list[T]]:
    """
    Returns the strongly connected components of a graph in topological order.

    This function recurses, large stacks may cause a stack overflow.

    Parameters
    ----------
    g: mapping of hashable to iterable of hashable
        The graph represented as a dictionary `{ <vertex> : <successors of vertex> }`.

    Returns
    -------
    list of lists
        The strongly connected components of the graph in topological order.
    """

    S = []
    S_set = set()
    idx: dict[T, int] = {}
    lowlink = {}
    ret = []

    def visit(v: T) -> None:
        idx[v] = len(idx)
        lowlink[v] = idx[v]
        S.append(v)
        S_set.add(v)
        w: T | None
        for w in g.get(v, ()):
            if w not in idx:
                visit(w)
                lowlink[v] = min(lowlink[w], lowlink[v])
            elif w in S_set:
                lowlink[v] = min(lowlink[v], idx[w])
        if lowlink[v] == idx[v]:
            scc = []
            w = None
            while v != w:
                w = S.pop()
                scc.append(w)
                S_set.remove(w)
            ret.append(scc)

    for v in g:
        if v not in idx:
            visit(v)
    return ret
