"""Geometry-related classes and functions for the CFDCRN_KeroH2 project."""

import math
from collections.abc import Iterable, Iterator, Sequence, Sized  # Sequence is used in isinstance directly
from dataclasses import dataclass
from functools import cached_property, total_ordering

# overload/override needed at runtime
from typing import Final, Literal, Self, SupportsIndex, TypedDict, TypeIs, Unpack, overload, override

import numpy as np

from CFDCRN_KeroH2.util import vectors

# AllNumbers needed at runtime
from CFDCRN_KeroH2.util.number_types import AllNumbers

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util.types import Bool1DArr, Float1DArr, Float2DArr, Int1DArr, IntType, Obj1DArr, ObjArr


_2D_dims: Final = 2
_triangle_vtx_count: Final = 3  # used a couple times to avoid magic value comparisons


@total_ordering
class Vertex:
    """
    Class representing a point in n-dimensional space.

    Parameters
    ----------
    coords: Iterable[float] | float | Vertex
        Coordinates of the vertex. Can be an iterable of floats, a single float (for 1D), or another Vertex instance.
        Can also be passed as positional arguments for each coordinate (e.g., `Vertex(1.0, 2.0)` for a 2D vertex).

    Attributes
    ----------
    coords: tuple of float
        The coordinates of the vertex.
    dimensions: int
        The number of dimensions of the vertex (length of `coords`).
    chain_id: int or None
        Optionally, the ID of the chain to which the vertex belongs.
    """

    plural: str = "vertices"  # used for some error messages

    def __init__(self, coords: Iterable[float] | float | Vertex, *further_coords: float) -> None:
        if len(further_coords) > 0 and not isinstance(coords, AllNumbers):
            raise ValueError(f"Further coords given positionally, but coords is not a number ({coords}).")

        if isinstance(coords, Vertex):
            act_coords = coords.coords
        elif isinstance(coords, Iterable):
            act_coords = tuple(coords)
        else:  # coords is a single number, further coords is an empty tuple if not given, so not a problem
            act_coords = (coords, *further_coords)

        self.coords: Final[tuple[float, ...]] = act_coords
        self.dimensions: Final = len(act_coords)
        self.chain_id: int | None = None

    def asarray(self) -> Float1DArr:
        """
        Return the coordinates of the vertex as a 1-D array.

        Returns
        -------
        1-D array of float
            The coordinates of the vertex as a 1-D array.
        """
        arr: Float1DArr = np.array(self.coords)
        return arr

    @staticmethod
    def _check_type_comparison(other: object) -> TypeIs[Sequence[float] | Vertex]:
        """
        Check whether an object is of a compatible type for comparing to a Vertex.
        That is, whether it is another Vertex, or a sequence of floats.


        Parameters
        ----------
        other : object
            The object to compare to a Vertex.

        Returns
        -------
        bool
            Whether the object is of a compatible type for comparing to a Vertex.
        """
        if not isinstance(other, Vertex | Sequence):
            return False

        return all(isinstance(c, AllNumbers) for c in other)

    def __gt__(self, other: Sequence[float] | Vertex) -> bool:
        if not self._check_type_comparison(other):
            return NotImplemented
        if len(other) != self.dimensions:
            raise ValueError(
                f"Cannot compare {self.plural} of different dimensions: {self.dimensions} and {len(other)}."
            )

        for i in range(self.dimensions):
            # if greater, then True, if smaller, then False, if equal continue to next dimension
            if self[i] > other[i]:
                return True
            if self[i] < other[i]:
                return False

        # only get here if all dimensions are equal, so not greater
        return False

    @override
    def __eq__(self, other: object) -> bool:
        if not self._check_type_comparison(other):
            return NotImplemented

        if len(other) != self.dimensions:
            return False

        return all(self[i] == other[i] for i in range(self.dimensions))

    @override
    def __hash__(self) -> int:
        return hash(self.coords)

    @override
    def __repr__(self) -> str:
        clsname = self.__class__.__name__
        return f"{clsname}({', '.join(str(c) for c in self.coords)})"

    @overload
    def __getitem__(self, idx: IntType) -> float: ...
    @overload
    def __getitem__(self, idx: slice[IntType | None, IntType | None, IntType | None]) -> tuple[float, ...]: ...

    def __getitem__(
        self, idx: IntType | slice[IntType | None, IntType | None, IntType | None]
    ) -> float | tuple[float, ...]:
        return self.coords[idx]

    def __iter__(self) -> Iterator[float]:
        return iter(self.coords)

    def __len__(self) -> int:
        return self.dimensions

    @property
    def x(self) -> float:
        """The x-coordinate of the vertex."""
        return self.coords[0]

    @property
    def y(self) -> float:
        """The y-coordinate of the vertex. Only valid for 2+D vertices."""
        return self.coords[1]

    def __add__(self, other: Sequence[float] | Vertex) -> Self:
        if not self._check_type_comparison(other):
            return NotImplemented
        if self.dimensions != len(other):
            raise ValueError(f"Cannot add {self.plural} of different dimensions: {self.dimensions} and {len(other)}.")

        return self.__class__([(self[i] + other[i]) for i in range(self.dimensions)])

    __radd__ = __add__  # order is irrelevant

    def __sub__(self, other: Sequence[float] | Vertex) -> Self:
        if not self._check_type_comparison(other):
            return NotImplemented
        if self.dimensions != len(other):
            raise ValueError(
                f"Cannot subtract {self.plural} of different dimensions: {self.dimensions} and {len(other)}."
            )

        return self.__class__([(self[i] - other[i]) for i in range(self.dimensions)])

    def __rsub__(self, other: Sequence[float] | Vertex) -> Self:
        if not self._check_type_comparison(other):
            return NotImplemented
        if self.dimensions != len(other):
            raise ValueError(
                f"Cannot subtract {self.plural} of different dimensions: {self.dimensions} and {len(other)}."
            )

        return self.__class__([(other[i] - self[i]) for i in range(self.dimensions)])

    def __mul__(self, scalar: float) -> Self:
        if not isinstance(scalar, AllNumbers):
            return NotImplemented

        return self.__class__([c * scalar for c in self.coords])

    __rmul__ = __mul__  # order is irrelevant

    def __truediv__(self, scalar: float) -> Self:
        if not isinstance(scalar, AllNumbers):
            return NotImplemented

        return self.__class__([c / scalar for c in self.coords])

    def __pos__(self) -> Self:
        return self.__class__(self.coords)  # return a copy

    def __neg__(self) -> Self:
        return self.__class__([-c for c in self.coords])


class Vector(Vertex):
    """
    Class representing a vector in n-dimensional space.

    See `Vertex` for details on parameters and main methods.
    """

    plural: str = "vectors"  # used for some error messages

    def norm(self) -> float:
        """
        Calculate the length (norm) of the vector.

        Returns
        -------
        float
            Norm of the vector.
        """
        return math.hypot(*self.coords)  # faster than np.linalg.norm

    def unit(self) -> Vector:
        """
        Return the unit vector equivalent.
        That is, the vector with same direction but norm 1.

        Returns
        -------
        Vector
            Unit vector in the same direction as this vector.
        """
        return Vector(vectors.unit_vector(self.asarray()))


type VertexArr[T: tuple[int, ...]] = ObjArr[T]  # does not work with [Vertex] type directly
type Vertex1DArr = Obj1DArr

if TYPE_CHECKING:

    class EdgeIntersects_Kwargs(TypedDict, total=False):
        overlap_intersects: bool
        endpoint_intersects: bool
        endpoint_on_line_intersects: bool


class Edge2D:
    """
    Class representing a 2D edge between two vertices.

    Parameters
    ----------
    vA, vB: Vertex (2-D), or iterable of (2) floats
        The vertices that define the edge. Must be two-dimensional.
        The order of the vertices does not matter, as the edge is undirected.
    """

    def __init__(self, vA: Vertex | Iterable[float], vB: Vertex | Iterable[float]):
        if not isinstance(vA, Vertex):
            vA = Vertex(vA)
        if not isinstance(vB, Vertex):
            vB = Vertex(vB)

        if not vA.dimensions == _2D_dims or not vB.dimensions == _2D_dims:
            raise ValueError(f"Edge2D vertices must be 2D, but got {vA.dimensions} and {vB.dimensions}.")

        if vA > vB:  # ensure consistent ordering of vertices for hashing
            vA, vB = vB, vA
        self.v1: Final = vA
        self.v2: Final = vB

    def asvector(self) -> Vector:
        """
        Return the vector representation of the edge.
        This vector has a positive x direction, unless the edge is vertical,
        in which case it has a positive y direction.

        Returns
        -------
        Vector
            The vector representation of the edge.
        """
        return Vector(self.v2 - self.v1)

    @cached_property
    def vector(self) -> Vector:
        """Vector representation of the edge. Positive x direction unless vertical, then positive y direction."""
        return self.asvector()

    @cached_property
    def length(self) -> float:
        """Length of the edge."""
        return self.vector.norm()

    @cached_property
    def slope(self) -> float:
        """Slope of the edge. Returns (positive) infinity for vertical edges."""
        if self.v2.x == self.v1.x:
            return math.inf  # vertical line
        return (self.v2.y - self.v1.y) / (self.v2.x - self.v1.x)

    @cached_property
    def y_intercept(self) -> float:
        """Y-intercept of the line with the same direction as the edge. Unavailable for vertical edges."""
        if self.slope == math.inf:
            raise ValueError("Vertical line has no y-intercept.")
        return self.v1.y - self.slope * self.v1.x

    def _asarray(self) -> Float2DArr:
        """2-D array representation of the edge"""
        arr: Float2DArr = np.vstack([self.v1.asarray(), self.v2.asarray()])
        return arr

    @cached_property
    def array(self) -> Float2DArr:
        """2-D array representation of the edge"""
        return self._asarray()

    def pts_on_edge(self, points: Float1DArr | Float2DArr, /, *, include_endpoints: bool = True) -> Bool1DArr:
        """
        Determine whether given points lie on the edge.

        Parameters
        ----------
        points : array of float, shape (N, 2) or (2,)
            The points to check.
            1-D array of shape (2,) for a single point, or 2-D array of shape (N, 2) for multiple points.
        include_endpoints : bool, default True
            Whether to consider points that are exactly at the edge's endpoints as being on the edge.

        Returns
        -------
        array of boolean
            A boolean array indicating which points lie on the edge.
            Note that the return type is always a 1-D array, even if a single point is provided.
        """
        if points.ndim == 1:  # just one point
            points = points.reshape(1, -1)

        v1x, v1y = self.v1.x, self.v1.y
        v2x, v2y = self.v2.x, self.v2.y

        # x values should be in order anyways but whatevs
        inbox = (
            (min(v1x, v2x) <= points[:, 0])
            & (points[:, 0] <= max(v1x, v2x))
            & (min(v1y, v2y) <= points[:, 1])
            & (points[:, 1] <= max(v1y, v2y))
        )

        xmatchv1: Bool1DArr = points[:, 0] == v1x
        if self.slope == math.inf:  # vertical line -> same x and within y bounds is all that matters!
            result: Bool1DArr = inbox & xmatchv1
        else:
            # if xmatchesv1, normal denom = 0, so use v2 instead
            slopes = np.zeros(points.shape[0], dtype=float)
            slopes[~xmatchv1] = (points[~xmatchv1][:, 1] - v1y) / (points[~xmatchv1][:, 0] - v1x)
            slopes[xmatchv1] = (points[xmatchv1][:, 1] - v2y) / (points[xmatchv1][:, 0] - v2x)
            eq_slopes: Bool1DArr = slopes == self.slope
            result = inbox & eq_slopes

        ymatchv1: Bool1DArr = points[:, 1] == v1y
        xmatchv2: Bool1DArr = points[:, 0] == v2x
        ymatchv2: Bool1DArr = points[:, 1] == v2y
        is_endpoint = (xmatchv1 & ymatchv1) | (xmatchv2 & ymatchv2)
        if not include_endpoints:
            result &= ~is_endpoint
        else:
            result |= is_endpoint

        result_arr: Bool1DArr = result
        return result_arr

    def collinear(self, other: Edge2D) -> bool:  # not Self, as can compare a subclass to Edge2D too
        """
        Check if two edges are collinear.
        That is, they have the same direction and lie on the same line

        Parameters
        ----------
        other : Edge2D
            The other edge to check for collinearity with this edge.

        Returns
        -------
        bool
            Whether the two edges are collinear.
        """
        if self.slope != other.slope:
            return False

        if self.slope == math.inf:  # both vertical lines
            return self.v1.x == other.v1.x  # must have same x value to be collinear

        return self.y_intercept == other.y_intercept

    def overlaps(self, other: Edge2D, /, *, single_endpoint_overlaps: bool = False) -> bool:
        """
        Check if two edges overlap. That is, they are collinear and share some portion of their lengths.

        Parameters
        ----------
        other : Edge2D
            The other edge to check for overlap with this edge.
        single_endpoint_overlaps : bool, default False
            Whether to consider edges that only share a single endpoint as overlapping.

        Returns
        -------
        bool
            Whether the two edges overlap.
        """
        if not self.collinear(other):
            return False

        # v1 and v2 are in order thanks to __init__ => vtx comparison is x first and y if x equal

        if single_endpoint_overlaps:
            return self.v1 <= other.v2 and other.v1 <= self.v2
        return self.v1 < other.v2 and other.v1 < self.v2

    def intersects(
        self,
        other: Edge2D,
        /,
        *,
        overlap_intersects: bool = True,
        endpoint_intersects: bool = True,
        endpoint_on_line_intersects: bool = True,
    ) -> bool:
        """
        Check if two edges intersect.

        Parameters
        ----------
        other: Edge2D
            The other edge to check for intersection with this edge.
        overlap_intersects: bool, default True
            Whether to consider overlapping edges as an intersection.
        endpoint_intersects: bool, default True
            Whether to consider common end points as an intersection.
        endpoint_on_line_intersects: bool, default True
            Whether to consider an endpoint of one edge lying on the other edge as an intersection.

        Returns
        -------
        bool
            Whether the two edges intersect.
        """
        if self.overlaps(other):
            return overlap_intersects

        if self.v1 in {other.v1, other.v2} or self.v2 in {other.v1, other.v2}:
            return endpoint_intersects  # common end point

        A, B = self.v1.asarray(), self.v2.asarray()
        C, D = other.v1.asarray(), other.v2.asarray()

        acd_dir = cwdir(np.vstack([A, C, D]))
        bcd_dir = cwdir(np.vstack([B, C, D]))
        abc_dir = cwdir(np.vstack([A, B, C]))
        abd_dir = cwdir(np.vstack([A, B, D]))

        if any(d == 0 for d in (acd_dir, bcd_dir, abc_dir, abd_dir)):
            return endpoint_on_line_intersects

        return acd_dir != bcd_dir and abc_dir != abd_dir

    def intersection(
        self, other: Edge2D, /, *, endpoint_intersection: bool = True, suppress_overlap_error: bool = False
    ) -> Vertex | None:
        """
        Calculate the intersection point of two edges, if it exists.

        Parameters
        ----------
        other : Edge2D
            The other edge to calculate the intersection point with.
        endpoint_intersection : bool, default True
            Whether to consider common end points as an intersection.
        suppress_overlap_error : bool, default False
            Whether to suppress the error that is normally raised when the edges overlap.

        Returns
        -------
        Vertex or None
            The intersection point of the two edges, or None if they don't intersect
            (or if they overlap and `suppress_overlap_error` is True).

        Raises
        ------
        ValueError
            If the edges overlap (thus the intersection is not a single point) and `suppress_overlap_error` is False.
        """
        if not self.intersects(other, endpoint_intersects=endpoint_intersection, overlap_intersects=True):
            return None

        if self.overlaps(other):
            if not suppress_overlap_error:
                raise ValueError("Edges overlap, so intersection is not a single point.")
            return None

        # if endpoint_intersection is False and this is the case, self.intersects will be false and we never get here
        if self.v1 in {other.v1, other.v2}:
            return self.v1
        if self.v2 in {other.v1, other.v2}:
            return self.v2

        A, B = self.v1, self.v2
        C, D = other.v1, other.v2
        denom = (D.y - C.y) * (B.x - A.x) - (D.x - C.x) * (B.y - A.y)  # only 0 if lines are parallel, already checked
        t = ((D.x - C.x) * (A.y - C.y) - (D.y - C.y) * (A.x - C.x)) / denom

        return A + t * (B - A)

    @override
    def __hash__(self) -> int:
        return hash((self.v1, self.v2))

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Edge2D):
            return NotImplemented
        # Order is consistent due to __init__, so we can just compare v1 with v1 and v2 with v2
        return self.v1 == other.v1 and self.v2 == other.v2

    @override
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.v1}, {self.v2})"


@dataclass
class TriCache:
    v0: Vertex
    v1: Vertex
    v2: Vertex
    area: float
    signed_area: float
    s_k: float
    s_prex: float
    s_prey: float
    t_k: float
    t_prex: float
    t_prey: float
    one_over_2area: float


class Triangle:
    """
    Class representing a triangle, as defined by three vertices.

    Parameters
    ----------
    vtxs: iterable of Vertex or of iterable of floats
        An iterable containing the three vertices of the triangle.
        Each vertex can be a `Vertex` instance, an iterable of floats, or a single float (for 1D).
        Note that some methods may only work for 2D triangles.
    name: str, optional
        A name for the triangle.
    """

    def __init__(self, vtxs: Iterable[Vertex | Iterable[float] | float], name: str = ""):
        # tuple of list comprehension is faster than tuple(generator expr)
        self.vtxs: Final = tuple([v if isinstance(v, Vertex) else Vertex(v) for v in vtxs])
        self.name: Final = name

        if not len(self.vtxs) == _triangle_vtx_count:
            raise ValueError(f"A triangle has exactly 3 vertices, but {len(self.vtxs)} provided.")

    @cached_property
    def edges(self) -> list[Edge2D]:
        """List of the three edges of the triangle, in order of the vertices."""
        return list(map(Edge2D, self.vtxs, [*self.vtxs[1:], self.vtxs[0]], strict=True))

    @cached_property
    def vtx_arr(self) -> Float2DArr:
        """2-D array representation of the triangle's vertices, shape: (3, N)."""
        lst_coords: list[tuple[float, ...]] = [v.coords for v in self.vtxs]
        arr: Float2DArr = np.array(lst_coords)
        return arr

    @cached_property
    def bounding_box_xy(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Bounding box of the triangle in the xy-plane, as ((xmin, xmax), (ymin, ymax))."""
        xmin, xmax = np.min(self.vtx_arr[:, 0]), np.max(self.vtx_arr[:, 0])
        ymin, ymax = np.min(self.vtx_arr[:, 1]), np.max(self.vtx_arr[:, 1])

        return (xmin, xmax), (ymin, ymax)

    @cached_property
    def _cache(self) -> TriCache:
        v0, v1, v2 = self.vtxs

        signed_area = 0.5 * (-v1[1] * v2[0] + v0[1] * (-v1[0] + v2[0]) + v0[0] * (v1[1] - v2[1]) + v1[0] * v2[1])
        area = abs(signed_area)

        s_k = v0[1] * v2[0] - v0[0] * v2[1]
        s_prex = v2[1] - v0[1]
        s_prey = v0[0] - v2[0]
        t_k = v0[0] * v1[1] - v0[1] * v1[0]
        t_prex = v0[1] - v1[1]
        t_prey = v1[0] - v0[0]
        one_over_2area = 1 / (2 * signed_area) if signed_area != 0 else math.inf

        return TriCache(v0, v1, v2, area, signed_area, s_k, s_prex, s_prey, t_k, t_prex, t_prey, one_over_2area)

    # Using barycentric coords, see https://stackoverflow.com/a/14382692/7729429
    def pts_in_triangle(self, points: Float1DArr | Float2DArr, /, *, include_edges: bool = True) -> Bool1DArr:
        """
        Determine whether given points lie inside the triangle.

        Parameters
        ----------
        points : array of float, shape (N, 2) or (2,)
            The points to check.
            Single point can be passed as a 1-D array of shape (2,), or multiple points as a 2-D array of shape (N, 2).
        include_edges : bool, default True
            Whether points lying exactly on the edges of the triangle should be considered as within the triangle.

        Returns
        -------
        1-D array of bool
            A boolean array indicating which points lie inside the triangle.
            Note that the return type is always a 1-D array, even if a single point is provided.
        """
        if points.ndim == 1:
            points = points.reshape(1, -1)

        result: Bool1DArr = np.zeros(points.shape[0], dtype=bool)
        (xmin, xmax), (ymin, ymax) = self.bounding_box_xy

        inbox = (xmin <= points[:, 0]) & (points[:, 0] <= xmax) & (ymin <= points[:, 1]) & (points[:, 1] <= ymax)
        tocheck = points[inbox, :]

        # we are only checking x and y coords
        s = self._cache.one_over_2area * (
            self._cache.s_k + self._cache.s_prex * tocheck[:, 0] + self._cache.s_prey * tocheck[:, 1]
        )
        t = self._cache.one_over_2area * (
            self._cache.t_k + self._cache.t_prex * tocheck[:, 0] + self._cache.t_prey * tocheck[:, 1]
        )

        if include_edges:
            result[inbox] = (s >= 0) & (t >= 0) & (s + t <= 1)
        else:
            result[inbox] = (s > 0) & (t > 0) & (s + t < 1)

        return result

    def intersects(self, other: Triangle, **kwargs: Unpack[EdgeIntersects_Kwargs]) -> bool:
        """
        Determine whether this triangle intersects with another triangle.
        An intersection is defined as a common area (and optionally a common point or line segment),
        meaning a contained triangle or identical triangles are also considered an intersection.

        Parameters
        ----------
        other : Triangle
            The other triangle to check for intersection with this triangle.
        **kwargs
            Additional keyword arguments to pass to the `Edge2D.intersects` method for edge intersection checks.
            These determine whether overlapping edges, common endpoints, or endpoints on edges
            are considered as intersections.
            By default, triangles are considered to intersect only if they share an area, not just a line or point.

        Returns
        -------
        bool
            Whether the two triangles intersect.
        """
        if (
            self.pts_in_triangle(other.vtx_arr, include_edges=True).all()
            or other.pts_in_triangle(self.vtx_arr, include_edges=True).all()
        ):
            # one triangle is completely inside the other
            # also includes the case where the triangles are the same
            return True

        default_kwargs: EdgeIntersects_Kwargs = {
            # default definition => overlapping triangles are those that share an AREA, not just a line or point
            "overlap_intersects": False,
            "endpoint_intersects": False,
            "endpoint_on_line_intersects": False,
        }
        kwargs = default_kwargs | kwargs  # merge with user kwargs, user kwargs take precedence
        for e1 in self.edges:
            for e2 in other.edges:
                if e1.intersects(e2, **kwargs):
                    return True
        return False

    def __getattr__(self, key: str) -> Vertex | float:
        # will instantiate self.cache if not already done!
        if hasattr(self._cache, key):
            val: Vertex | float = getattr(self._cache, key)
            return val

        raise AttributeError(f"Triangle object has no attribute '{key}'", name=key, obj=self)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Triangle):
            return NotImplemented
        return set(self.vtxs) == set(other.vtxs)

    @override
    def __hash__(self) -> int:
        return hash(frozenset(self.vtxs))

    @override
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({', '.join(str(v) for v in self.vtxs)})"


if TYPE_CHECKING:

    class PolygonKwargs(TypedDict, total=False):
        name: str


class Polygon:
    """
    Class representing a polygon, defined by a sequence of vertices.

    Parameters
    ----------
    vertices : 2-D array of float, shape (N_vtx, ND)
        An array of vertices defining the polygon, with `N_vtx` vertices, in `ND` dimensions.
        `N_vtx` must be at least 3 for a valid polygon.
    name : str, optional
        A name for the polygon.

    Attributes
    ----------
    vtxs : 1-D array of Vertex, shape (N_vtx,)
        An array of vertices defining the polygon, with `N_vtx` vertices.
        Each entry is a `Vertex` instance.
    vtx_arr : 2-D array of float, shape (N_vtx, ND)
        An array of vertices defining the polygon, with `N_vtx` vertices, in `ND` dimensions.
    name : str
        A name for the polygon.
    triangulation : list of Triangle
        A list of triangles that form a triangulation of the polygon.
        Note that this is not calculated by default for arbitrary polygons.
    triangulation_edges : set of Edge2D
        A set of edges that form the triangulation of the polygon.
    """

    triangulation: list[Triangle]
    triangulation_edges: set[Edge2D]

    def __init__(self, vertices: Float2DArr, /, *, name: str = ""):
        self.vtx_arr: Final = vertices
        vtx_lst: list[Vertex] = [Vertex(tuple(v)) for v in vertices]
        self.vtxs: Final[Vertex1DArr] = np.array(vtx_lst, ndmax=1, dtype=Vertex)
        self.name: Final = name

        if vertices.shape[0] < _triangle_vtx_count:
            raise ValueError("Polygon must have at least 3 vertices.")

    @cached_property
    def bounding_box(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Bounding box of the polygon in the xy-plane, as ((xmin, xmax), (ymin, ymax))."""
        xmin, xmax = np.min(self.vtx_arr[:, 0]), np.max(self.vtx_arr[:, 0])
        ymin, ymax = np.min(self.vtx_arr[:, 1]), np.max(self.vtx_arr[:, 1])
        return (xmin, xmax), (ymin, ymax)

    @cached_property
    def edges(self) -> list[Edge2D]:
        """List of edges of the polygon, in order of the vertices."""
        return list(map(Edge2D, self.vtxs, np.roll(self.vtxs, -1), strict=True))

    def pts_in_poly(self, points: Float1DArr | Float2DArr) -> Bool1DArr:
        """
        Determine whether given points lie inside the polygon.

        This requires the polygon to have a triangulation defined.

        Parameters
        ----------
        points : array of float, shape (N_pts, 2) or (2,)
            An array of points to check, with shape (N_pts, 2) or (2,) for a single point.

        Returns
        -------
        1-D array of bool
            An array of boolean values indicating whether each point lies inside the polygon.
            Note that the return type is always a 1-D array, even if a single point is provided.
        """
        if points.ndim == 1:  # just one point
            points = points.reshape(1, -1)

        result: Bool1DArr = np.zeros(points.shape[0], dtype=bool)
        (xmin, xmax), (ymin, ymax) = self.bounding_box

        remaining_possible = (
            (xmin <= points[:, 0]) & (points[:, 0] <= xmax) & (ymin <= points[:, 1]) & (points[:, 1] <= ymax)
        )

        triangles = self.triangulation
        for t in triangles:
            none_remaining: bool = remaining_possible.sum() == 0
            if none_remaining:
                break

            curr_res = t.pts_in_triangle(points[remaining_possible, :])
            rp_curr = remaining_possible.copy()
            result[rp_curr] |= curr_res
            remaining_possible[rp_curr] &= ~curr_res  # no need to re-test points we know are in poly

        return result

    # from https://en.wikipedia.org/wiki/Centroid#Of_a_polygon
    def area(self, *, signed: bool = False) -> float:
        """
        Calculate the area of the polygon.

        Parameters
        ----------
        signed : bool, default False
            Whether to return the signed area (positive for counterclockwise, negative for clockwise)
            or the absolute area (always positive).

        Returns
        -------
        float
            The area of the polygon.
        """
        x: Float1DArr = self.vtx_arr[:, 0]
        y: Float1DArr = self.vtx_arr[:, 1]
        area = 0.5 * ((x * np.roll(y, -1)).sum() - (y * np.roll(x, -1)).sum())
        return area if signed else abs(area)

    # from https://en.wikipedia.org/wiki/Centroid#Of_a_polygon
    def centroid(self) -> Vertex:
        """
        Calculate the centroid of the polygon.

        Returns
        -------
        Vertex
            The centroid of the polygon.
        """
        x: Float1DArr = self.vtx_arr[:, 0]
        y: Float1DArr = self.vtx_arr[:, 1]
        sig_area = self.area(signed=True)
        cx = (1 / (6 * sig_area)) * ((x + np.roll(x, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)).sum()
        cy = (1 / (6 * sig_area)) * ((y + np.roll(y, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)).sum()
        return Vertex((cx, cy))

    @overload
    def __getitem__(self, idx: IntType) -> Vertex: ...
    @overload  # explicit any is due to np.integer. refer to util.number_types.py for an explanation
    def __getitem__[T: tuple[int, ...]](self, idx: np.ndarray[T, np.dtype[np.integer | np.bool_]]) -> VertexArr[T]: ...  # type: ignore[explicit-any]
    @overload
    def __getitem__(self, idx: slice[SupportsIndex, SupportsIndex, SupportsIndex]) -> Vertex1DArr: ...
    @overload
    def __getitem__(self, idx: SupportsIndex) -> Vertex | VertexArr[tuple[int, ...]]: ...

    def __getitem__(
        self, idx: SupportsIndex | slice[SupportsIndex, SupportsIndex, SupportsIndex]
    ) -> Vertex | VertexArr[tuple[int, ...]]:
        vtx_or_arr: Vertex | VertexArr[tuple[int, ...]] = self.vtxs[idx]
        return vtx_or_arr

    def __getattr__(self, key: str) -> object:
        keys_from_triang = ("triangulation", "triangulation_edges")
        if key in keys_from_triang:
            raise NotImplementedError("Triangulation for arbitrary polygons is not implemented yet.")

        # this is only called for missing keys
        raise AttributeError(f"MonotonePoly object has no attribute '{key}'", name=key, obj=self)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Polygon):
            return NotImplemented
        # two polygons are the same if they have the same edges
        # the order of vertices is not important, as long as they define the same edges
        # naturally if the edges are the same, the vertices must be the same too (just maybe in a different order)
        return self.name == other.name and set(self.edges) == set(other.edges)

    @override
    def __hash__(self) -> int:
        vtx_set: frozenset[Vertex] = frozenset(self.vtxs)
        return hash((self.name, vtx_set))


def cwdir(polygon: Float2DArr) -> Literal[0, 1, -1]:
    direction_n = 0.0
    zipobj: zip[tuple[Float1DArr, Float1DArr]] = zip(polygon, np.roll(polygon, -1, axis=0), strict=True)
    for p1, p2 in zipobj:
        p1x: float = p1[0]
        p1y: float = p1[1]
        p2x: float = p2[0]
        p2y: float = p2[1]
        direction_n += (p2x - p1x) * (p2y + p1y)

    dir_sign: Literal[0, 1, -1] = np.sign(direction_n)
    return dir_sign


def is_clockwise(polygon: Float2DArr) -> bool:
    # the bool() is necessary as otherwise it returns a numpy.bool_ which cannot be used as 'is True'
    return bool(cwdir(polygon) > 0)  # if positive, it's clockwise


def flip_if_clockwise(polygon: Float2DArr) -> Float2DArr:
    if is_clockwise(polygon):
        flipped: Float2DArr = polygon[::-1]
        return flipped
    return polygon


def is_monotone_x(polygon: Float2DArr) -> bool:
    """
    Check if a polygon is monotone with respect to the x-axis.
    Note that this assumes the vertices are all on the same plane (i.e. only x and y coordinate are considered).
    This function also does not check for self-intersection.
    """
    poly = flip_if_clockwise(polygon)  # ensure it's counterclockwise for the angle check to work correctly
    for i in range(poly.shape[0]):
        prev_vtx, curr_vtx, next_vtx = poly[i - 1, 0:2], poly[i, 0:2], poly[(i + 1) % poly.shape[0], 0:2]
        vc_curr_prev: Float1DArr = prev_vtx - curr_vtx
        vc_curr_next: Float1DArr = next_vtx - curr_vtx
        angle = vectors.angle_between_signed(vc_curr_next, vc_curr_prev)
        if angle > 0:  # below 180 deg means convex angle, no need to check
            continue

        # if both vectors go in the same direction (both positive or both negative x-coord), then it's not monotone
        vc_prev_x: float = vc_curr_prev[0]
        vc_next_x: float = vc_curr_next[0]
        if (vc_prev_x > 0 and vc_next_x > 0) or (vc_prev_x < 0 and vc_next_x < 0):
            return False
    return True


class MonotoneXPoly(Polygon):
    """
    Polygon that is monotone with respect to the x-axis.
    """

    __dict__: dict[str, object]  # for type checking
    upper_chain: Vertex1DArr
    lower_chain: Vertex1DArr
    left_vtx: Vertex
    right_vtx: Vertex

    def __init__(self, vertices: Float2DArr, *, assume_monotone: bool = False, name: str = ""):
        vertices = flip_if_clockwise(vertices)
        super().__init__(vertices, name=name)
        if not assume_monotone and not is_monotone_x(vertices):
            raise ValueError(
                f"{self.__class__.__name__} ({self.name}): Input polygon is not monotone with respect to the x-axis."
            )

    @cached_property
    def chain_arrs(self) -> tuple[Float2DArr, Float2DArr]:
        # this step by step crap is needed due to type checking...
        ucv_lst: list[Vertex] = self.upper_chain.tolist()
        lcv_lst: list[Vertex] = self.lower_chain.tolist()
        uc_lst: list[Float1DArr] = [v.asarray() for v in ucv_lst]
        lc_lst: list[Float1DArr] = [v.asarray() for v in lcv_lst]
        uc: Float2DArr = np.array(uc_lst)
        lc: Float2DArr = np.array(lc_lst)
        return uc, lc

    def _get_chains(self) -> tuple[Vertex1DArr, Vertex1DArr, Vertex, Vertex]:
        left_idx, right_idx = np.argmin(self.vtx_arr[:, 0]), np.argmax(self.vtx_arr[:, 0])
        left, right = self[left_idx], self[right_idx]

        # chains don't include extreme vertices
        lower_chain: Vertex1DArr = self[wrap_select(self.vtx_arr, left_idx + 1, right_idx)]
        upper_chain: Vertex1DArr = self[wrap_select(self.vtx_arr, right_idx + 1, left_idx)[::-1]]
        if upper_chain.shape[0] == self.vtx_arr.shape[0]:
            upper_chain = np.empty(0, dtype=Vertex)
        if lower_chain.shape[0] == self.vtx_arr.shape[0]:
            lower_chain = np.empty(0, dtype=Vertex)

        left.chain_id, right.chain_id = -1, -1  # extreme vertices have chain_id -1
        v: Vertex
        for v in upper_chain:
            v.chain_id = 0
        for v in lower_chain:
            v.chain_id = 1

        left_arr: Vertex1DArr = np.array(left, ndmax=0, dtype=np.object_(Vertex))
        right_arr: Vertex1DArr = np.array(right, ndmax=0, dtype=np.object_(Vertex))
        self.upper_chain: Vertex1DArr = np.hstack((left_arr, upper_chain, right_arr))
        self.lower_chain: Vertex1DArr = np.hstack((left_arr, lower_chain, right_arr))

        self.left_vtx, self.right_vtx = left, right

        return self.upper_chain, self.lower_chain, self.left_vtx, self.right_vtx

    @override
    def pts_in_poly(
        self, points: Float1DArr | Float2DArr, *, use_triangulation: bool = False, include_onedge: bool | None = None
    ) -> Bool1DArr:
        """
        Determine whether points are within polygon

        Parameters
        ----------
        points: array of float
            The points to test for. A 1-D array represents the coordinates of a single point.
            A 2-D array represents a sequence of point coordinates

        use_triangulation: bool, default False
            Whether to test whether the points are in the polygon by using the triangulation.
            By default, will simply compare against local max and min (y) of the polygon, as we know it is monotone.
        include_onedge: bool or None, default None
            Whether points on the edges should be counted as within the polygon.
            By default (None), points on edge are counted, but with a basic calculation prone to floating point errors.
            If True, a more rigorous calculation is used. If False, points on edges are excluded.

        Returns
        -------
        array of bool
            An array representing whether each point is within the polygon.
            Note that an array (with one element) is returned even for a single point provided.
        """
        if use_triangulation:
            return super().pts_in_poly(points)

        if points.ndim == 1:  # just one point
            points = points.reshape(1, -1)

        result: Bool1DArr = np.zeros(points.shape[0], dtype=bool)
        (xmin, xmax), (ymin, ymax) = self.bounding_box

        inbox: Bool1DArr = (
            (xmin <= points[:, 0]) & (points[:, 0] <= xmax) & (ymin <= points[:, 1]) & (points[:, 1] <= ymax)
        )

        uc, lc = self.chain_arrs
        x_pt_inbox: Float1DArr = points[inbox, 0]
        y_pt_inbox: Float1DArr = points[inbox, 1]

        upper_chain_interp = np.interp(x_pt_inbox, uc[:, 0], uc[:, 1])
        lower_chain_interp = np.interp(x_pt_inbox, lc[:, 0], lc[:, 1])

        result[inbox] = (upper_chain_interp >= y_pt_inbox) & (lower_chain_interp <= y_pt_inbox)

        if include_onedge is not None:
            onedge = np.any([e.pts_on_edge(points[inbox, :], include_endpoints=True) for e in self.edges], axis=0)
            if include_onedge:
                result[inbox] |= onedge
            else:
                result[inbox] &= ~onedge

        return result

    # TODO: intersection of monotone polygons
    # some form of sweeping line algorithm should work => need sorted vertices from both polygons
    # then between each, check if there is a change in which is on top of the other
    # if yes, calculate intersection
    # also need to pay attention to contained polygons (one polygon completely inside the other)
    # both as a whole, and during each sweeping line progression
    # check https://math.stackexchange.com/questions/2425504/intersection-of-two-monotone-polygons

    @override
    def __getattr__(self, key: str) -> list[Triangle] | set[Edge2D] | Vertex1DArr | Vertex:
        keys_from_triang = {"triangulation", "triangulation_edges"}
        if key in keys_from_triang:
            t, e, _ = monotone_triangulate(self, assume_monotone=True)
            if key == "triangulation":
                return t
            return e  # key == "triangulation_edges"

        keys_from_chains = {"upper_chain", "lower_chain", "left_vtx", "right_vtx"}
        if key in keys_from_chains:
            uc, lc, left, right = self._get_chains()
            match key:
                case "upper_chain":
                    return uc
                case "lower_chain":
                    return lc
                case "left_vtx":
                    return left
                case _:  # one option left: "right_vtx"
                    return right

        # this is only called for missing keys
        raise AttributeError(f"MonotoneXPoly object has no attribute '{key}'", name=key, obj=self)


def wrap_select(arr: Sized, s: IntType, e: IntType) -> Int1DArr:
    if e <= s:
        e += len(arr)
    selection: Int1DArr = np.arange(s, e) % len(arr)
    return selection


# Based on https://homepages.math.uic.edu/~jan/mcs481/triangulating.pdf
def monotone_triangulate(
    polygon: Float2DArr | MonotoneXPoly, *, assume_monotone: bool = False, force_renew: bool = False
) -> tuple[list[Triangle], set[Edge2D], MonotoneXPoly]:
    """
    Triangulate a monotone polygon (w.r.t x line) using the Fournier and Montuno algorithm.
    The algorithm assumes the input polygon is already monotone. Non-monotone polygons will return unexpected results.
    This algortihm assumes the vertices are planar (only x and y coordinates used)

    Parameters
    ---------
    polygon: array of float with shape (n, ndim) or MonotoneXPoly
        Array of polygon vertex coordinates, ordered counterclockwise
    assume_monotone: bool, default False
        Whether to skip the monotonicity check (for performance reasons)
        Assuming monotonicity when the polygon is not monotone will result in unexpected behaviour
    force_renew: bool, default False
        Whether to force a new triangulation even if the polygon has already been triangulated

    Returns
    -------
    list[Triangle], set[Edge], MonotoneXPoly
        List of Triangle objects representing the triangulation of the polygon,
        Set of Edge objects representing the edges of the triangulation (including original polygon edges),
        and the MonotonePoly object representing the input polygon with additional vertex information.
    """
    poly = (
        polygon
        if isinstance(polygon, MonotoneXPoly)
        else MonotoneXPoly(polygon[:, :2], assume_monotone=assume_monotone)
    )
    # note: cannot use hasattr as that would call this function for triangulation...
    if "triangulation" in poly.__dict__ and not force_renew:
        return poly.triangulation, poly.triangulation_edges, poly

    if len(poly.vtxs) == _triangle_vtx_count:  # already a triangle, no further triangulation needed
        lst_polyvtx: list[Vertex] = poly.vtxs.tolist()
        return (
            [Triangle(lst_polyvtx)],
            {Edge2D(lst_polyvtx[a], lst_polyvtx[b]) for a, b in ((0, 1), (1, 2), (2, 0))},
            poly,
        )

    # chain attributes includes extreme vertices
    upper_chain: Vertex1DArr = poly.upper_chain[1:-1]
    lower_chain: Vertex1DArr = poly.lower_chain[1:-1]

    left_arr: Vertex1DArr = np.array(poly.left_vtx, ndmax=0, dtype=np.object_(Vertex))
    right_arr: Vertex1DArr = np.array(poly.right_vtx, ndmax=0, dtype=np.object_(Vertex))
    all_vtxs: Vertex1DArr = np.hstack((left_arr, right_arr, upper_chain, lower_chain))

    sorted_vtxs: list[Vertex] = all_vtxs[np.argsort(all_vtxs)].tolist()

    edges = set(map(Edge2D, poly.vtxs, np.roll(poly.vtxs, -1), strict=True))  # to store the edges of the triangulation

    triangles = []
    v_r: Vertex
    v_l: Vertex
    v_m: Vertex
    # start with left and right vertices in the stack
    stack = sorted_vtxs[:2]
    for v_r in sorted_vtxs[2:]:
        while True:
            if len(stack) == 1:  # only one vertex left in stack, done with this vertex
                break

            v_l, v_m = stack[0], stack[1]
            i_l, i_m = 0, 1
            if v_m.chain_id == v_r.chain_id:  # if they are on the same chain, better to go RTL
                v_l, v_m = stack[-2], stack[-1]
                i_l, i_m = -2, -1

            check_inside: bool
            if (edge := Edge2D(v_r, v_l)) not in edges:  # we want the other edge
                idx_to_rm = i_m
                # (if they were connected by triangulation from different chains, would have cut off L)
                # positive at bottom chain if convex, opposite for top chain
                ang = vectors.angle_between_signed((v_r - v_m).asarray(), (v_l - v_m).asarray())
                # v_m.chain_id is defined as v_m can never be an extreme
                check_inside = (ang > 0 and v_m.chain_id == 1) or (ang < 0 and v_m.chain_id == 0)

            elif (edge := Edge2D(v_r, v_m)) not in edges:
                idx_to_rm = i_l
                check_inside = True  # we are removing left-most point, new edge is always inside poly
            else:  # we are at the right most point, and no past stacks to adjust
                triangles.append(Triangle([v_l, v_m, v_r]))  # we are missing the last triangle
                break

            # if the angle is convex, we can add the triangle
            if check_inside:  # if the angle is convex, we can add the triangle
                edges.add(edge)
                stack.pop(idx_to_rm)
                triangles.append(Triangle([v_l, v_m, v_r]))
            else:
                break

        stack.append(v_r)  # add current vertex to the stack

    poly.triangulation = triangles
    poly.triangulation_edges = edges

    return triangles, edges, poly
