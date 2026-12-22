# ruff: noqa: RUF005  # several "wrong" concatenations, when actually testing errors
import math

import numpy as np
import pytest

from CFDCRN_KeroH2.util import geometry

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util import types


# Note this is a completely arbitrary polygon, there are some limitations based on the implementation
def gen_random_monotone_polygon(
    n: int, n_top: int | None = None, x_range: tuple[float, float] = (0, 1), y_range: tuple[float, float] = (0, 1)
) -> tuple[types.Float2DArr, types.Float2DArr, types.Float2DArr]:
    if n < 3:
        raise ValueError("Number of vertices must be at least 3.")

    if n_top is None:
        n_top = np.random.randint(2, n)  # Randomly decide how many vertices are on the top chain
    elif n_top < 2 or n_top >= n:
        raise ValueError("n_top must be between 2 and n-1.")
    n_bottom = n - n_top

    top_chain = np.random.uniform((x_range[0], y_range[0]), (x_range[1], y_range[1]), size=(n_top, 2))
    top_chain = top_chain[np.argsort(top_chain[:, 0])]  # Sort by x-coordinate

    bottom_chain_x = np.sort(np.random.uniform(top_chain[0, 0], top_chain[-1, 0], size=n_bottom))

    max_y_per_x = np.interp(bottom_chain_x, top_chain[:, 0], top_chain[:, 1])
    bottom_chain_y: list[float] = []
    for i, (x, max_y_from_line) in enumerate(zip(bottom_chain_x, max_y_per_x, strict=True)):
        prev_y = bottom_chain_y[i - 1] if i > 0 else top_chain[0, 1]  # Start below the first top vertex
        prev_x = bottom_chain_x[i - 1] if i > 0 else top_chain[0, 0]
        c_top_inbtw = top_chain[np.where((top_chain[:, 0] > prev_x) & (top_chain[:, 0] < x))]
        y_from_slopes = (1 / (c_top_inbtw[:, 0] - prev_x)) * (
            (c_top_inbtw[:, 1] - prev_y) * x + c_top_inbtw[:, 0] * prev_y - prev_x * c_top_inbtw[:, 1]
        )
        loc_max_y = np.min(np.concatenate((y_from_slopes, [max_y_from_line])))
        if i == len(bottom_chain_x) - 1:  # we also need to consider all upcoming top vertices
            next_x, next_y = top_chain[-1, :]  # Start below the first top vertex
            c_top_inbtw = top_chain[np.where(top_chain[:-1, 0] > x)]
            y_from_slopes = (1 / (c_top_inbtw[:, 0] - next_x)) * (
                (c_top_inbtw[:, 1] - next_y) * x + c_top_inbtw[:, 0] * next_y - next_x * c_top_inbtw[:, 1]
            )
            loc_max_y = np.min(np.concatenate((y_from_slopes, [loc_max_y])))

        # Place it below the minimum if no valid position is available
        y = (
            loc_max_y - 0.1 * (y_range[1] - y_range[0])
            if loc_max_y <= y_range[0]
            else np.random.uniform(y_range[0], loc_max_y)
        )
        bottom_chain_y.append(y)

    bottom_chain = np.column_stack((bottom_chain_x, bottom_chain_y))

    # roll to ensure we don't already know the left most
    return (
        np.roll(np.vstack((top_chain, bottom_chain[::-1, :])), np.random.randint(1, n + 1), axis=0),
        top_chain,
        bottom_chain,
    )


@pytest.mark.parametrize(("x", "y"), [(1, 5), (2, 600), (-1000, 126)])
def test_Vertex_base(x, y):
    for geo_cls in (geometry.Vertex, geometry.Vector):
        vtx = geo_cls((x, y))
        assert vtx.coords == (x, y)
        assert vtx.dimensions == 2
        assert np.all(vtx.asarray() == np.array([x, y]))
        assert vtx.x == vtx[0] == x
        assert vtx.y == vtx[1] == y
        assert vtx == (x, y)
        assert vtx == [x, y]

        vtx2 = geo_cls((x, y))
        dd = {vtx: "t"}
        assert vtx == vtx2
        assert dd[vtx2] == "t"  # test hashing

        assert vtx != geo_cls((x, y + 1))
        assert vtx != geo_cls((x + 1, y))
        assert vtx != (x, y, 0)

        # Instatiation possibilities
        assert geo_cls(x, y) == vtx
        assert geo_cls(x).coords == (x,)  # 1D vertex
        assert geo_cls((x, y, x * y, y - x)).coords == (x, y, x * y, y - x)  # 4D vertex
        assert geo_cls(vtx) == vtx  # can instantiate from another Vertex
        assert geo_cls(vtx) is not vtx  # but does not just copy object

    assert geometry.Vertex((x, y)).plural == "vertices"
    assert geometry.Vector((x, y)).plural == "vectors"
    assert geometry.Vertex(x, y) == geometry.Vector((x, y))


@pytest.mark.parametrize(
    ("coords1", "coords2", "expected"),
    [
        (2, 1, True),
        ((2, 3), (1, 10), True),  # x-coord first
        ((2, 3), (3, 10), False),
        ((3, 3), (3, 10), False),  # y-coord if x-coord is the same
        ((3, 3), (3, -1), True),
        ((3, 3), (3, 3), False),  # same coords compares False
    ],
)
def test_Vertex_comparison(coords1, coords2, expected):
    for geo_cls in (geometry.Vertex, geometry.Vector):
        assert (geo_cls(coords1) > geo_cls(coords2)) is expected
        assert (geo_cls(coords1) >= geo_cls(coords2)) is (expected or coords1 == coords2)

        expected2 = not expected if coords1 != coords2 else False
        assert (geo_cls(coords1) < geo_cls(coords2)) is expected2
        assert (geo_cls(coords1) <= geo_cls(coords2)) is (expected2 or coords1 == coords2)

        # comparison with other sequence types (here just tuple)
        if isinstance(coords1, tuple):
            assert (coords1 > geo_cls(coords2)) is expected
            assert (coords1 >= geo_cls(coords2)) is (expected or coords1 == coords2)

            assert (coords1 < geo_cls(coords2)) is expected2
            assert (coords1 <= geo_cls(coords2)) is (expected2 or coords1 == coords2)

        if isinstance(coords2, tuple):
            assert (geo_cls(coords1) > coords2) is expected
            assert (geo_cls(coords1) >= coords2) is (expected or coords1 == coords2)

            assert (geo_cls(coords1) < coords2) is expected2
            assert (geo_cls(coords1) <= coords2) is (expected2 or coords1 == coords2)


@pytest.mark.parametrize(
    ("c1", "c2"), [((1,), (2,)), ((-1, 4), (10, 25)), ((11231.2, 4652, 378, 938920), (1025, 67, -867.10, -975))]
)
def test_Vertex_addition(c1, c2):
    for geo_cls in (geometry.Vertex, geometry.Vector):
        assert geo_cls(c1) + geo_cls(c2) == geo_cls(x1 + x2 for x1, x2 in zip(c1, c2, strict=True))
        assert geo_cls(c1) - geo_cls(c2) == geo_cls(x1 - x2 for x1, x2 in zip(c1, c2, strict=True))

        assert geo_cls(c1) + c2 == geo_cls(x1 + x2 for x1, x2 in zip(c1, c2, strict=True))
        assert geo_cls(c1) - c2 == geo_cls(x1 - x2 for x1, x2 in zip(c1, c2, strict=True))
        assert geo_cls(c1) + list(c2) == geo_cls(x1 + x2 for x1, x2 in zip(c1, c2, strict=True))
        assert geo_cls(c1) - list(c2) == geo_cls(x1 - x2 for x1, x2 in zip(c1, c2, strict=True))

        assert c1 + geo_cls(c2) == geo_cls(x1 + x2 for x1, x2 in zip(c1, c2, strict=True))
        assert c1 - geo_cls(c2) == geo_cls(x1 - x2 for x1, x2 in zip(c1, c2, strict=True))


@pytest.mark.parametrize(
    ("c1", "scalar"),
    [
        ((1,), 2),
        ((-1, 4), 10),
        ((11231, 4652, 378, 938920), -975),
        ((1.5, 2.5), 3.0),
        ((1.5, 2.5), 3e10),
        ((1.5, 2.5), (2 + 5j)),
    ],
)
def test_Vertex_scalar_multiplication(c1, scalar):
    for geo_cls in (geometry.Vertex, geometry.Vector):
        assert geo_cls(c1) * scalar == geo_cls(x * scalar for x in c1)
        assert scalar * geo_cls(c1) == geo_cls(x * scalar for x in c1)

        assert geo_cls(c1) / scalar == geo_cls(x / scalar for x in c1)


@pytest.mark.parametrize("c", [((1, 2, 3)), ((-20.6, 9007.6, -10))])
def test_Vertex_unary_operators(c):
    for geo_cls in (geometry.Vertex, geometry.Vector):
        assert +geo_cls(c) == geo_cls(c)
        assert -geo_cls(c) == geo_cls(-x for x in c)

        v1 = geo_cls(c)
        v1.chain_id = 20
        assert +v1 == v1
        assert -v1 == geo_cls(-x for x in c)
        assert v1.chain_id == 20
        assert (+v1).chain_id is None  # unary plus works as copy of coords, i.e. not of attributes
        assert (-v1).chain_id is None  # negation should not copy attributes either


def test_Vertex_errors():
    for geo_cls in (geometry.Vertex, geometry.Vector):
        with pytest.raises(ValueError, match="Further coords given positionally, but coords is not a number"):
            geo_cls((1, 2), 3)  # first coord is iterable, and further coords provided

        # INCOMPATIBLE DIMENSIONS
        with pytest.raises(ValueError, match=f"Cannot compare {geo_cls.plural} of different dimensions: 3 and 2"):
            geo_cls(1, 2, 3) > geo_cls(1, 2)
        with pytest.raises(ValueError, match=f"Cannot compare {geo_cls.plural} of different dimensions: 3 and 2"):
            geo_cls(1, 2, 3) < geo_cls(1, 2)

        with pytest.raises(ValueError, match=f"Cannot add {geo_cls.plural} of different dimensions: 2 and 3"):
            geo_cls(3, 4) + geo_cls(1, 2, 20)
        with pytest.raises(ValueError, match=f"Cannot add {geo_cls.plural} of different dimensions: 2 and 1"):
            geo_cls(5, 1000) + (10,)
        with pytest.raises(ValueError, match=f"Cannot add {geo_cls.plural} of different dimensions: 1 and 2"):
            (2, 3) + geo_cls(5)

        with pytest.raises(ValueError, match=f"Cannot subtract {geo_cls.plural} of different dimensions: 2 and 3"):
            geo_cls(3, 4) - geo_cls(1, 2, 20)
        with pytest.raises(ValueError, match=f"Cannot subtract {geo_cls.plural} of different dimensions: 2 and 3"):
            geo_cls(-3.27, 80) - (1, 2, 20.9)
        with pytest.raises(ValueError, match=f"Cannot subtract {geo_cls.plural} of different dimensions: 3 and 2"):
            (-3, 80) - geo_cls(1, 2, 20)

        # INCOMPATIBLE TYPES
        with pytest.raises(TypeError):
            geo_cls(1, 2) + "string"
        with pytest.raises(TypeError):
            {10, 20} + geo_cls(1, 2)  # a set is not indexable
        with pytest.raises(TypeError):
            geo_cls(1, 2) - 20  # at the moment, scalar subtraction is not supported
        with pytest.raises(TypeError):
            True - geo_cls(1, 2)
        with pytest.raises(TypeError):
            geo_cls(1, 2) + ["1", 30, 50]
        with pytest.raises(TypeError):
            [30, 50, 1, "20"] + geo_cls(1, 2, 3, 4.5)
        with pytest.raises(TypeError):
            geo_cls(1, 2, 3, 4.5) * "string"
        with pytest.raises(TypeError):
            (2, 3, 4, 5) * geo_cls(1, 2, 3, 4.5)  # element-wise multiplication is not supported
        with pytest.raises(TypeError):
            geo_cls(1, 2, 3, 4.5) / "string"

        with pytest.raises(TypeError):
            geo_cls(1, 2) > "string"
        with pytest.raises(TypeError):
            True <= geo_cls(1, 2)  # noqa: SIM300 # yoda condition on purpose for error testing :))

    # check plural is correct
    with pytest.raises(ValueError, match="vertices"):
        geometry.Vertex(1, 2) + geometry.Vertex(1, 2, 3)

    with pytest.raises(ValueError, match="vectors"):
        geometry.Vector(1, 2) + geometry.Vector(1, 2, 3)


@pytest.mark.parametrize(
    ("c", "norm", "unit"),
    [
        ((1, 0), 1, (1, 0)),
        ((-5.0, 0), 5.0, (-1, 0)),
        ((0, 3.8), 3.8, (0, 1)),
        ((3, 4), 5.0, (0.6, 0.8)),
        ((-12, 5), 13.0, (-12 / 13.0, 5 / 13.0)),
        (-9.35, 9.35, (-1,)),
        ((-2, -1, 2), 3.0, (-2 / 3.0, -1 / 3.0, 2 / 3.0)),
        ((1, -1, -1, 2, -3.0), 4.0, (1 / 4, -1 / 4, -1 / 4, 2 / 4, -3 / 4)),
    ],
)
def test_Vector(c, norm, unit):
    assert geometry.Vector(c).norm() == pytest.approx(norm)
    assert geometry.Vector(c).unit() == pytest.approx(unit)


@pytest.mark.parametrize(("x", "y"), [(1, 5), (2, 600), (-1000, 126)])
def test_Vertex_Vector_repr(x, y):
    vtx = geometry.Vertex((x, y))
    assert str(vtx) == f"Vertex({x}, {y})"

    vc = geometry.Vector(x, y)
    assert str(vc) == f"Vector({x}, {y})"


@pytest.mark.parametrize(
    ("c1", "c2"),
    [
        ((2, 3), (1, 10)),
        ((2, 3), (3, 10)),
        ((3, 3), (3, 10)),
        ((3, 3), (3, -1)),
        ((3, 3), (3, 3)),
    ],
)
def test_Edges(c1, c2):
    v1, v2 = geometry.Vertex(c1), geometry.Vertex(c2)
    e = geometry.Edge2D(v1, v2)
    e2 = geometry.Edge2D(v2, v1)

    # instantiation types
    assert geometry.Edge2D(v1, v2) == e
    assert geometry.Edge2D(c1, c2) == e
    assert geometry.Edge2D(v1, c2) == e
    assert geometry.Edge2D(c1, v2) == e

    assert (e.v1 == v1 and e.v2 == v2) or (e.v1 == v2 and e.v2 == v1)
    assert (e.v2 > e.v1) or (e.v2 == e.v1)
    assert (e2.v2 > e2.v1) or (e2.v2 == e2.v1)
    assert e == e2
    assert e == geometry.Edge2D(c2, c1)

    assert e != geometry.Edge2D(v1, -v2)  # compare False to different edges
    assert e != (geometry.Vertex(c1), geometry.Vertex(c2))  # compare False to objects other than Edge

    dd = {e: "t"}
    assert dd[e2] == "t"  # test hashing

    expected_repr = f"Edge2D({v1!r}, {v2!r})" if v1 < v2 else f"Edge2D({v2!r}, {v1!r})"
    assert str(e) == expected_repr

    # array representation
    assert (e.array == np.array([c1, c2])).all() or (e.array == np.array([c2, c1])).all()
    assert (e._asarray() == np.array([c1, c2])).all() or (e._asarray() == np.array([c2, c1])).all()
    assert (e.array == e2._asarray()).all()


@pytest.mark.parametrize(
    ("c1", "c2", "vec_exp"),  # note that because Edge reorders v1 and v2, vector[0] is >= 0
    [
        ((0, 0), (1, 0), (1, 0)),
        ((1, 0), (0, 0), (1, 0)),
        ((0, 1), (0, 0), (0, 1)),
        ((-1, -1), (1, 1), (2, 2)),
        ((-30.2, 100.5), (10.1, -20.2), (40.3, -120.7)),
    ],
)
def test_Edges_vectors(c1, c2, vec_exp):
    e = geometry.Edge2D(c1, c2)
    vec = geometry.Vector(vec_exp)
    # v2 > v1
    assert e.v2 - e.v1 == e.vector == vec
    assert e.v1 - e.v2 == -e.vector == -vec

    assert e.length == vec.norm() == pytest.approx(sum(abs(x) ** 2 for x in vec_exp) ** 0.5)


@pytest.mark.parametrize(
    ("common_x", "y1", "y2"),
    [
        (0, 0, 1),
        (0, 1.890, -1e7),
        (0, -1, 1),
        (0, -1, -2),
        (10, 100, 200.3e-5),
        (-5, -10, -20),
    ],
)
def test_Edges_verticalslope(common_x, y1, y2):
    e = geometry.Edge2D((common_x, y1), (common_x, y2))
    assert e.slope == math.inf
    assert e.length == abs(y2 - y1)  # this should be precise, no need for approx

    with pytest.raises(ValueError, match="Vertical line has no y-intercept"):
        e.y_intercept  # vertical line has no y-intercept


@pytest.mark.parametrize(
    ("c1", "c2", "slope", "y_intercept"),
    [
        ((0, 0), (1, 0), 0, 0),
        ((1, 0), (0, 0), 0, 0),
        ((-1, -1), (1, 1), 1, 0),
        ((-10, 5), (10, 0), -0.25, 2.5),
        ((-0.892, -1), (-1.892, -1.5), 0.5, -0.554),
        ((1000, 3), (2000, 5), 0.002, 1),
    ],
)
def test_Edges_slope_y(c1, c2, slope, y_intercept):
    e = geometry.Edge2D(c1, c2)
    assert e.slope == pytest.approx(slope)
    assert e.y_intercept == pytest.approx(y_intercept)


@pytest.mark.parametrize(
    ("c1", "c2", "pts_on", "pts_off"),
    [
        ((0, 0), (1, 0), ((0.5, 0), (0, 0), (1, 0)), ((0.5, 1e-10), (0.5, -1e-10), (1.00000001, 0))),
        ((-1, -1), (1, 1), ((0, 0), (-0.5, -0.5), (1, 1)), ((-1.00000001, -1), (2, 2), (0.5, -0.5))),
        ((-10, 5), (10, 0), ((-5, 3.75), (10, 0)), ((-10.00000001, 5), (10.00000001, 0), (-11, 6))),
        ((0, 0), (0, 1), ((0, 0.5), (0, 0), (0, 1)), ((1e-10, 0.5), (-1e-10, 0.5), (0, 1.00000001))),
    ],
)
def test_Edges_ptsonedge(c1, c2, pts_on, pts_off):
    e = geometry.Edge2D(c1, c2)
    pts_on = np.vstack(pts_on)
    pts_off = np.vstack(pts_off)

    assert np.all(e.pts_on_edge(pts_on))
    assert e.pts_on_edge(pts_on[0, :].flatten())  # test single point, i.e. not well shaped
    assert not np.any(e.pts_on_edge(pts_off))

    assert e.pts_on_edge(np.array(c1))
    assert not e.pts_on_edge(np.array(c1), include_endpoints=False)


@pytest.mark.parametrize(
    ("c1", "c2", "c3", "c4", "expected"),
    [
        ((0, 0), (1, 1), (2, 2), (3, 3), True),  # same slope, collinear
        ((0, 0), (1, 1), (0, 1), (1, 2), False),  # same slope, but not collinear
        ((0, 0), (0, 1), (0, -10), (0, -5.6), True),  # vertical slope, collinear (same x)
        ((0, 0), (0, 1), (2, 0), (2, 1), False),  # vertical slope, not collinear
        ((-5, 1), (12, 3), (-8, 7), (3e4, -1.4), False),  # different slope
    ],
)
def test_Edges_collinear(c1, c2, c3, c4, expected):
    e1 = geometry.Edge2D(c1, c2)
    e2 = geometry.Edge2D(c3, c4)
    assert e1.collinear(e2) == e2.collinear(e1) == expected


@pytest.mark.parametrize(
    ("c1", "c2", "c3", "c4", "expected", "expected_single_pt_overlap"),
    [
        ((0, 0), (1, 1), (0.5, 0.5), (3, 3), True, True),  # collinear, overlap! [partial]
        ((0, 0), (1, 1), (0.5, 0.5), (0.75, 0.75), True, True),  # collinear, overlap! [contained]
        ((45, 2), (7.3, 9e6), (45, 2), (7.3, 9e6), True, True),  # collinear, overlap! [identical]
        ((0, 0), (7.3, 9e6), (0, 0), (-7.3, -9e6), False, True),  # collinear, overlap depends [one common endpoint]
        ((0, 0), (1, 1), (2, 2), (3, 3), False, False),  # collinear, no overlap
        ((8, -10), (8, -5.6), (8, -12), (8, -6.5), True, True),  # vertical slope, collinear (same x), overlap!
        ((0, 0), (0, 1), (0, -10), (0, -5.6), False, False),  # vertical slope, collinear (same x), no overlap
        ((0, 0), (1, 1), (0, 1), (1, 2), False, False),  # same slope, not collinear -> no overlap
        ((0, 0), (0, 1), (2, 0), (2, 1), False, False),  # vertical slope, not collinear -> no overlap
        ((-5, 1), (12, 3), (-8, 7), (3e4, -1.4), False, False),  # different slope -> no overlap
    ],
)
def test_Edges_overlapping(c1, c2, c3, c4, expected, expected_single_pt_overlap):
    e1 = geometry.Edge2D(c1, c2)
    e2 = geometry.Edge2D(c3, c4)
    assert e1.overlaps(e2) == e2.overlaps(e1) == expected
    assert (
        e1.overlaps(e2, single_endpoint_overlaps=True)
        == e2.overlaps(e1, single_endpoint_overlaps=True)
        == expected_single_pt_overlap
    )


@pytest.mark.parametrize(
    (
        "c1",
        "c2",
        "c3",
        "c4",
        # combinations: overlap_intersection, endpoint_intersection, endpoint_on_line_intersection
        "expected_0",  # True, True, True -> default
        "expected_1",  # False, False, False
        "expected_2",  # True, False, False
        "expected_3",  # False, True, False
        "expected_4",  # False, False, True
        "expected_5",  # True, True, False
        "expected_6",  # True, False, True
        "expected_7",  # False, True, True
    ),
    [
        # normal intersection
        ((1.5, 3), (2.5, 10), (0, 10), (3, -1.2), True, True, True, True, True, True, True, True),
        ((-5, 1), (12, 3), (-8, 2.77), (3e4, -1.4), True, True, True, True, True, True, True, True),
        # normal no intersection
        ((-5, 1), (12, 3), (-8, 7), (3e4, -1.4), False, False, False, False, False, False, False, False),
        ((1e3, -2000), (-1e-8, 12), (-12, 100), (34.679, 13), False, False, False, False, False, False, False, False),
        # special cases
        ((0, 0), (1, 1), (0.5, 0.5), (3, 3), True, False, True, False, False, True, True, False),  # partial overlap
        ((0, 0), (7.3, 9e6), (0, 0), (-1, 12), True, False, False, True, False, True, False, True),  # common endpoint
        ((0, 0), (1, 1), (0.5, 0.5), (-2, 1), True, False, False, False, True, False, True, True),  # endpoint on line
    ],
)
def test_Edges_intersects(
    c1, c2, c3, c4, expected_0, expected_1, expected_2, expected_3, expected_4, expected_5, expected_6, expected_7
):
    e1 = geometry.Edge2D(c1, c2)
    e2 = geometry.Edge2D(c3, c4)

    assert e1.intersects(e2) == e2.intersects(e1) == expected_0

    def kw(*, b1: bool, b2: bool, b3: bool) -> dict[str, bool]:
        return {"overlap_intersects": b1, "endpoint_intersects": b2, "endpoint_on_line_intersects": b3}

    # test all combinations of the three boolean parameters
    assert (
        e1.intersects(e2, **kw(b1=False, b2=False, b3=False))
        == e2.intersects(e1, **kw(b1=False, b2=False, b3=False))
        == expected_1
    )
    assert (
        e1.intersects(e2, **kw(b1=True, b2=False, b3=False))
        == e2.intersects(e1, **kw(b1=True, b2=False, b3=False))
        == expected_2
    )
    assert (
        e1.intersects(e2, **kw(b1=False, b2=True, b3=False))
        == e2.intersects(e1, **kw(b1=False, b2=True, b3=False))
        == expected_3
    )
    assert (
        e1.intersects(e2, **kw(b1=False, b2=False, b3=True))
        == e2.intersects(e1, **kw(b1=False, b2=False, b3=True))
        == expected_4
    )
    assert (
        e1.intersects(e2, **kw(b1=True, b2=True, b3=False))
        == e2.intersects(e1, **kw(b1=True, b2=True, b3=False))
        == expected_5
    )
    assert (
        e1.intersects(e2, **kw(b1=True, b2=False, b3=True))
        == e2.intersects(e1, **kw(b1=True, b2=False, b3=True))
        == expected_6
    )
    assert (
        e1.intersects(e2, **kw(b1=False, b2=True, b3=True))
        == e2.intersects(e1, **kw(b1=False, b2=True, b3=True))
        == expected_7
    )


@pytest.mark.parametrize(
    ("c1", "c2", "c3", "c4", "expected_intersection", "overlapping", "common_endpoint"),
    [
        # normal intersection
        ((1.5, 3), (2.5, 10), (0, 10), (3, -1.1), (175 / 107, 175 / 107 * 7 - 7.5), False, False),
        ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0), False, False),
        # normal no intersection
        ((-5, 1), (12, 3), (-8, 7), (3e4, -1.4), None, False, False),
        ((1e3, -2000), (-1e-8, 12), (-12, 100), (34.679, 13), None, False, False),
        # special cases
        ((0, 0), (1, 1), (0.5, 0.5), (3, 3), None, True, False),  # partial overlap
        ((0, 0), (7.3, 9e6), (0, 0), (-1, 12), (0, 0), False, True),  # common endpoint
        ((0, 0), (1, 1), (0.5, 0.5), (-2, 1), (0.5, 0.5), False, False),  # endpoint on line
    ],
)
def test_Edges_intersection(c1, c2, c3, c4, expected_intersection, overlapping, common_endpoint):
    e1 = geometry.Edge2D(c1, c2)
    e2 = geometry.Edge2D(c3, c4)

    exp_V = geometry.Vertex(expected_intersection) if expected_intersection is not None else None
    kwargs = {"suppress_overlap_error": True}  # just to make things shorter
    # would be on the same line but pytest.approx == pytest.approx does not work
    assert e1.intersection(e2, **kwargs) == pytest.approx(e2.intersection(e1, **kwargs))
    assert e1.intersection(e2, **kwargs) == pytest.approx(exp_V)

    if common_endpoint:
        assert (
            e1.intersection(e2, endpoint_intersection=False) == e2.intersection(e1, endpoint_intersection=False) is None
        )

    if overlapping:
        with pytest.raises(ValueError, match="Edges overlap, so intersection is not a single point"):
            e1.intersection(e2)
        with pytest.raises(ValueError, match="Edges overlap, so intersection is not a single point"):
            e2.intersection(e1)


def test_Edges_errors():
    with pytest.raises(ValueError, match="Edge2D vertices must be 2D, but got 2 and 3"):
        geometry.Edge2D((1, 2), (1, 2, 3))  # different dimensions
    with pytest.raises(ValueError, match="Edge2D vertices must be 2D, but got 1 and 1"):
        geometry.Edge2D(1, 2)  # 1-D not supported
    with pytest.raises(ValueError, match="Edge2D vertices must be 2D, but got 3 and 3"):
        geometry.Edge2D((1, 2, 4), (1, 2, 3))  # nor is 3+-D


@pytest.mark.parametrize(
    ("c1", "c2", "c3", "name"),
    [
        ((0, 0), (0, 1), (1, 1), "test"),
        ((436, -124), (-1, 10000), (-6, 200), "abc"),
        ((545, 0.12321), (1e10, -5e-5), (0.2121, -9.1232), "asdas"),
        ((0, 0), (0, 0), (0, 0), "triangle"),  # weird but should work!
    ],
)
def test_Triangle(c1, c2, c3, name):
    v1, v2, v3 = geometry.Vertex(c1), geometry.Vertex(c2), geometry.Vertex(c3)
    t = geometry.Triangle([v1, v2, v3], name)

    assert t.vtxs == (v1, v2, v3)
    assert t.name == name
    assert geometry.Triangle([v1, v2, v3]).name == ""  # default name
    assert t.vtxs == geometry.Triangle([c1, c2, c3]).vtxs  # alternative initialization

    # Comparison
    assert t == geometry.Triangle([v1, v2, v3])
    assert t == geometry.Triangle([c1, c2, c3])
    assert t == geometry.Triangle([c2, c1, c3])
    assert t != geometry.Triangle([v1, v2, v3 + (1, 1)])  # different vertices

    assert t != "string"
    assert t != [v1, v2, v3]  # not a Triangle object

    assert np.all(t.vtx_arr == np.vstack((v1.coords, v2.coords, v3.coords)))

    assert np.all(t.v0 == c1)
    assert np.all(t.v1 == c2)
    assert np.all(t.v2 == c3)

    with pytest.raises(ValueError, match="A triangle has exactly 3 vertices, but 2 provided"):
        geometry.Triangle([v1, v2])

    xmin, xmax = min(c1[0], c2[0], c3[0]), max(c1[0], c2[0], c3[0])
    ymin, ymax = min(c1[1], c2[1], c3[1]), max(c1[1], c2[1], c3[1])
    assert t.bounding_box_xy == ((xmin, xmax), (ymin, ymax))

    # Representation
    assert str(t) == f"Triangle({v1!r}, {v2!r}, {v3!r})"

    # Hashing
    assert hash(t) == hash(geometry.Triangle([v2, v1, v3]))
    s = {t, geometry.Triangle([v2, v1, v3]), geometry.Triangle([v3, v1, v2])}
    assert len(s) == 1  # all triangles are the same, so only one unique hash (and eq)


@pytest.mark.parametrize(
    ("c1", "c2", "c3"),
    [
        ((0, 0), (0, 1), (1, 1)),
        ((436, -124), (-1, 10000), (-6, 200)),
        ((545, 0.12321), (1e10, -5e-5), (0.2121, -9.1232)),
        ((0, 0), (0, 0), (0, 0)),  # weird but should work!
    ],
)
def test_Triangle_edges(c1, c2, c3):
    v1, v2, v3 = geometry.Vertex(c1), geometry.Vertex(c2), geometry.Vertex(c3)
    t = geometry.Triangle([v1, v2, v3])

    e1, e2, e3 = t.edges
    assert e1 == geometry.Edge2D(v1, v2)
    assert e2 == geometry.Edge2D(v2, v3)
    assert e3 == geometry.Edge2D(v3, v1)


@pytest.mark.parametrize(
    ("c1", "c2", "c3", "area", "sign"),
    [
        ((0, 0), (0, 1), (1, 1), 0.5, -1),  # clockwise so -1
        ((0, 0), (1, 0), (1, 1), 0.5, 1),  # counter clockwise so 1
        ((0, 0), (0, 0), (0, 0), 0, 1),  # sign is meaningless here
        ((-100, 0), (100, 0), (0, 5), 500, 1),
        ((-0.1, 0), (0.1, 0), (0, -50), 5, -1),
    ],
)
def test_Triangle_area(c1, c2, c3, area, sign):
    v1, v2, v3 = geometry.Vertex(c1), geometry.Vertex(c2), geometry.Vertex(c3)
    t = geometry.Triangle([v1, v2, v3])

    assert t.signed_area == sign * t.area
    assert t.area == area


@pytest.mark.parametrize(
    ("c1", "c2", "c3", "pts_in", "pts_out"),
    [
        (
            (0, 0),
            (0, 1),
            (1, 1),
            ((0.4, 0.5), (0.3, 0.9), (0, 0), (0.5, 0.5)),
            ((0.6, 0.5), (1, 0), (0.5 + 1e-10, 0.5)),
        ),
        (
            (0, 0),
            (1, 0),
            (1, 1),
            ((0.6, 0.5), (1, 0), (0.5, 0.5)),
            ((0.4, 0.5), (0.3, 0.9), (0, 1), (0.5, 0.5 + 1e-10)),
        ),
        ((-100, 0), (100, 0), (0, 5), ((0, 2), (1, 4), (-50, 2.5)), ((0, 5.1), (1, -4), (-50, 2.6))),
    ],
)
def test_Triangle_ptsin(c1, c2, c3, pts_in, pts_out):
    v1, v2, v3 = geometry.Vertex(c1), geometry.Vertex(c2), geometry.Vertex(c3)
    t = geometry.Triangle([v1, v2, v3])
    pts_in = np.vstack(pts_in)
    pts_out = np.vstack(pts_out)

    assert np.all(t.pts_in_triangle(pts_in))
    assert t.pts_in_triangle(pts_in[0, :].flatten())  # test single point, i.e. not well shaped
    assert not np.any(t.pts_in_triangle(pts_out))

    assert t.pts_in_triangle(np.array(c1))
    assert not t.pts_in_triangle(np.array(c1), include_edges=False)
    halfway = (np.array(c1) + np.array(c2)) / 2
    assert t.pts_in_triangle(halfway)
    assert not t.pts_in_triangle(halfway, include_edges=False)


@pytest.mark.parametrize(
    ("c1", "c2", "c3", "c4", "c5", "c6", "expected", "kwargs"),
    [
        ((0, 0), (0, 1), (1, 1), (0.5, 0.5), (0.3, 0.9), (0, 0), True, {}),  # contained (shared partial edge)
        ((5, 5), (5, 6), (6, 5), (5.5, 5.5), (5.6, 5.6), (5.4, 5.4), True, {}),  # contained (shared partial edge)
        ((0, 0), (0, 1), (1, 1), (0, 0), (-1, -1), (-1, 3), False, {}),  # common endpoint only
        ((0, 0), (0, 1), (1, 1), (0, 0), (-1, -1), (-1, 3), True, {"endpoint_intersects": True}),
    ],
)
def test_Triangle_intersects(c1, c2, c3, c4, c5, c6, expected, kwargs):
    t1 = geometry.Triangle([geometry.Vertex(c1), geometry.Vertex(c2), geometry.Vertex(c3)])
    t2 = geometry.Triangle([geometry.Vertex(c4), geometry.Vertex(c5), geometry.Vertex(c6)])

    assert t1.intersects(t2, **kwargs) == expected
    assert t2.intersects(t1, **kwargs) == expected


def test_Triangle_cache():
    v1, v2, v3 = geometry.Vertex((0, 0)), geometry.Vertex((0, 1)), geometry.Vertex((1, 1))
    t = geometry.Triangle([v1, v2, v3])

    assert t.signed_area == t._cache.signed_area
    # in cache, not main triangle
    assert hasattr(t, "area")
    assert "area" not in t.__dict__
    assert t.area == pytest.approx(0.5)  # but this should work!

    with pytest.raises(AttributeError):
        t.randomname  # getattr raises error if attribute does not exist


@pytest.mark.parametrize(
    ("coords", "name"),
    [
        (((0, 0), (0, 1), (1, 1)), "test"),
        (((436, -124), (-1, 10000), (-6, 200), (2, 5)), "abc"),
        (((545, 0.12321), (1e10, -5e-5), (0.2121, -9.1232), (1, 0), (0, 0), (10000, -10000)), "asdas"),
        (((0, 0), (0, 0), (0, 0)), "triangle"),  # weird but should work!
    ],
)
def test_Polygon(coords, name):
    coords_arr = np.array(coords)
    vtxs = np.array([geometry.Vertex(c) for c in coords], ndmax=1, dtype=np.object_(geometry.Vertex))
    p = geometry.Polygon(coords_arr, name=name)

    assert np.all(p.vtx_arr == coords_arr)
    assert np.all(p.vtxs == vtxs)

    assert p.name == name
    assert geometry.Polygon(coords_arr).name == ""  # default name

    with pytest.raises(ValueError, match="Polygon must have at least 3 vertices"):
        geometry.Polygon(coords_arr[:2, :])  # 2 coordinates, not a polygon!

    xmin, xmax = min(v[0] for v in coords), max(v[0] for v in coords)
    ymin, ymax = min(v[1] for v in coords), max(v[1] for v in coords)

    assert p.bounding_box == ((xmin, xmax), (ymin, ymax))

    with pytest.raises(NotImplementedError):
        p.triangulation

    with pytest.raises(AttributeError):
        p.randomname


@pytest.mark.parametrize(
    ("coords", "pts_in", "pts_out"),
    [
        (((0, 0), (1, 0), (1, 1), (0, 1)), ((0.5, 0.5), (0, 0), (0.9, 0.1)), ((2, 2), (-0.01, 0.5), (0.5, -0.01))),
        (
            ((-1, 0), (0, 1), (1, 0), (0, -1)),
            ((0.5, 0.5), (0, 0), (0.5, -0.01), (-0.01, 0.5)),
            ((2, 2), (1, 1), (0.9, 0.3)),
        ),
    ],
)
def test_Polygon_pts_in(coords, pts_in, pts_out):
    coords_arr = np.array(coords)
    vtxs = np.array([geometry.Vertex(c) for c in coords], ndmax=1, dtype=np.object_(geometry.Vertex))
    p = geometry.Polygon(coords_arr)

    # need to generate own triangulation, since not implemented
    # we parametrize with convex only, so triangulation is just the first vertex, and every pair of two subsequent ones
    triangles = [geometry.Triangle([vtxs[0], vtxs[i], vtxs[i + 1]]) for i in range(1, len(coords_arr) - 1)]

    p.triangulation = triangles

    pts_in = np.vstack(pts_in)
    pts_out = np.vstack(pts_out)

    assert np.all(p.pts_in_poly(pts_in))
    assert p.pts_in_poly(pts_in[0, :].flatten())  # test single point, i.e. not well shaped
    assert not np.any(p.pts_in_poly(pts_out))


@pytest.mark.parametrize(
    ("coords", "clockwise"),
    [
        (((0, 0), (0, 1), (1, 1)), True),
        (((0, 0), (1, 0), (1, 1)), False),
        (((-100, 0), (100, 0), (0, 5)), False),
        (((-0.1, 0), (0.1, 0), (0, -50)), True),
        (((0, 0), (1, 0), (1, 1), (0, 1)), False),
        (((-1, 0), (0, 1), (1, 0), (0, -1)), True),
    ],
)
def test_clockwise_and_flip(coords, clockwise):
    coords = np.array(coords)
    assert geometry.is_clockwise(coords) == clockwise

    flipped = geometry.flip_if_clockwise(coords)
    assert (np.all(flipped == coords[::-1])) == clockwise
    assert not geometry.is_clockwise(flipped)


@pytest.mark.parametrize(
    ("coords", "expected"),
    [
        (((-1, 0), (0, 1), (1, 0), (0, -1)), True),
        (((0, 0), (0, 1), (1, 1)), True),
        (((0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)), False),
        (((0.2, 0), (0, 1), (1, 0), (0, -1)), False),
    ],
)
def test_is_monotone_x(coords, expected):
    coords = np.array(coords)
    assert geometry.is_monotone_x(coords) == expected

    random_monotone, *_ = gen_random_monotone_polygon(np.random.randint(3, 100))
    assert geometry.is_monotone_x(random_monotone)


def test_MonotoneXPoly():
    for _ in range(10):
        rm, uc, lc = gen_random_monotone_polygon(np.random.randint(3, 100))
        left, right = uc[0], uc[-1]

        mp = geometry.MonotoneXPoly(rm)
        assert np.all(mp.chain_arrs[0] == uc)
        assert np.all(mp.chain_arrs[1] == np.vstack(([left], lc, [right])))

        assert np.all(mp.left_vtx.asarray() == left)
        assert np.all(mp.right_vtx.asarray() == right)

    # NOTE: because of the randomness, there is a small chance that some lines in the code relating to
    #       empty chains are not tested. If coverage is not at 100%, just run it again until it is

    rm, uc, lc = gen_random_monotone_polygon(10, 2)  # test empty top chain
    left, right = uc[0], uc[-1]
    mp = geometry.MonotoneXPoly(rm)
    assert np.all(mp.chain_arrs[0] == uc)
    assert np.all(mp.chain_arrs[1] == np.vstack(([left], lc, [right])))
    assert np.all(mp.left_vtx.asarray() == left)
    assert np.all(mp.right_vtx.asarray() == right)

    # flip so we have an empty bottom chain
    rm[:, 1] *= -1
    uc[:, 1] *= -1
    lc[:, 1] *= -1
    # left and right are apparently pointers and not copies, so no need to flip them
    uc, lc = lc, uc  # the old bottom chain is now the upper chain
    mp = geometry.MonotoneXPoly(rm)
    assert np.all(mp.chain_arrs[0] == np.vstack(([left], uc, [right])))
    assert np.all(mp.chain_arrs[1] == lc)
    assert np.all(mp.left_vtx.asarray() == left)
    assert np.all(mp.right_vtx.asarray() == right)

    c = ((0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5))  # these are not monotone
    with pytest.raises(ValueError, match="Input polygon is not monotone with respect to the x-axis"):
        geometry.MonotoneXPoly(np.array(c))


def test_MonotoneXPoly_getattr():
    # for each of the non-initialised by default values, check they get initialised when calling getattr
    p, _, _ = gen_random_monotone_polygon(np.random.randint(3, 100))

    mp = geometry.MonotoneXPoly(p)
    assert isinstance(mp.triangulation, list)
    assert isinstance(mp.triangulation[0], geometry.Triangle)

    mp = geometry.MonotoneXPoly(p)
    assert isinstance(mp.triangulation_edges, set)
    assert isinstance(mp.triangulation_edges.pop(), geometry.Edge2D)

    mp = geometry.MonotoneXPoly(p)
    assert isinstance(mp.upper_chain, np.ndarray)
    assert mp.upper_chain.ndim == 1
    assert isinstance(mp.upper_chain[0], geometry.Vertex)

    mp = geometry.MonotoneXPoly(p)
    assert isinstance(mp.lower_chain, np.ndarray)
    assert mp.lower_chain.ndim == 1
    assert isinstance(mp.lower_chain[0], geometry.Vertex)

    mp = geometry.MonotoneXPoly(p)
    assert isinstance(mp.left_vtx, geometry.Vertex)

    mp = geometry.MonotoneXPoly(p)
    assert isinstance(mp.right_vtx, geometry.Vertex)

    with pytest.raises(AttributeError):
        mp.randomattr


@pytest.mark.parametrize(
    ("coords", "pts_in", "pts_out"),
    [
        (
            ((-1, 0), (0, 1), (1, 0), (0, -1)),
            ((0.5, 0.5), (0, 0), (0.5, -0.01), (-0.01, 0.5)),
            ((2, 2), (1, 1), (0.9, 0.3)),
        ),
    ],
)
def test_ptsin_MonotonePoly(coords, pts_in, pts_out):
    c = np.array(coords)
    p = geometry.MonotoneXPoly(c)

    pts_in = np.vstack(pts_in)
    pts_out = np.vstack(pts_out)

    assert np.all(p.pts_in_poly(pts_in))
    assert p.pts_in_poly(pts_in[0, :].flatten())  # test single point, i.e. not well shaped
    assert not np.any(p.pts_in_poly(pts_out))

    # test using super() function in Polygon, that uses triangulation
    assert np.all(p.pts_in_poly(pts_in, use_triangulation=True))
    assert p.pts_in_poly(pts_in[0, :].flatten(), use_triangulation=True)  # test single point, i.e. not well shaped
    assert not np.any(p.pts_in_poly(pts_out, use_triangulation=True))

    random_vtx_idx = np.random.randint(c.shape[0])
    v1, v2 = c[random_vtx_idx], c[(random_vtx_idx + 1) % c.shape[0]]
    halfway = (v1 + v2) / 2
    assert p.pts_in_poly(halfway)
    # behaviour should be pretty much the same for include_onedge=None (default) and include_onedge=True
    assert p.pts_in_poly(halfway, include_onedge=True)
    assert not p.pts_in_poly(halfway, include_onedge=False)


def test_monotone_triangulate():
    rm, _, _ = gen_random_monotone_polygon(np.random.randint(3, 50))
    triang, edges, monopoly = geometry.monotone_triangulate(rm)

    assert isinstance(triang, list)
    assert isinstance(triang[0], geometry.Triangle)

    assert isinstance(edges, set)
    assert isinstance(edges.pop(), geometry.Edge2D)

    assert isinstance(monopoly, geometry.MonotoneXPoly)

    monopoly.triangulation_edges = monopoly.triangulation = "temp"
    assert geometry.monotone_triangulate(monopoly)[0] == "temp"  # should not be re-doing it
    assert geometry.monotone_triangulate(monopoly, force_renew=True)[0] != "temp"  # unless forced

    triangle_coords = np.array([(0, 0), (1, 0), (1, 1)])
    tri, *_ = geometry.monotone_triangulate(triangle_coords)
    assert len(tri) == 1
    assert np.all(tri[0].vtx_arr == triangle_coords)
