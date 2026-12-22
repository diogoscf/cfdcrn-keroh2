import pytest

from CFDCRN_KeroH2.util.python_tools import (
    BidirMap,
    cache_keepsignature,
    cachedproperty_at_complete,
    freezecache,
    freezekeydefaultdict,
    overwriteable_property,
    profile_keepsignature,
)


def test_freezecache():
    counter = 0

    @freezecache
    def foo(a, b, c):
        nonlocal counter
        counter += 1
        return a, b, c

    # check that the function works as expected
    assert foo(1, {"b": 2}, c={"c": 3}) == (1, {"b": 2}, {"c": 3})

    # caching behaviour
    counter = 0
    foo(1, {"b": 3}, c={"c": 3})
    assert counter == 1
    foo(1, {"b": 2}, c={"c": 3})  # called before!
    assert counter == 1

    assert foo(1, 2, {"c": 3}) == (1, 2, {"c": 3})
    assert counter == 2  # cachetools cannot see that the pos arg and kwarg are the same, so it counts as a new call

    with pytest.raises(TypeError):
        foo(1, {"b": 2}, c=[1, 2, 3])  # list is not hashable, so should raise TypeError


def test_cache_keepsignature():
    counter = 0

    @cache_keepsignature
    def foo(a, b, c):
        nonlocal counter
        counter += 1
        return a, b, c

    # should go up by 1
    assert counter == 0
    assert foo(1, 2, 3) == (1, 2, 3)
    assert counter == 1

    # should not go up by 1, as the function is cached
    assert foo(1, 2, 3) == (1, 2, 3)
    assert counter == 1

    # but a different call should go up by 1
    assert foo(1, 2, 4) == (1, 2, 4)
    assert counter == 2

    # NOTE: we are only testing caching, not the signature preservation
    # That is a typeshed issue and cannot be tested in runtime


def test_profile_keepsignature():
    def foo(a, b, c):
        return a, b, c

    @profile_keepsignature
    def bar(a, b, c):
        return a, b, c

    # no effect on the function
    assert foo(1, 2, 3) == bar(1, 2, 3) == (1, 2, 3)


def test_cachedproperty_at_complete():
    ret_val = "A"

    class Foo:
        @cachedproperty_at_complete
        def a(self):
            """docstring for a"""
            return ret_val

        @cachedproperty_at_complete(completed_attr="bar")
        def b(self):
            return ret_val

        @property
        def c(self):
            return ret_val

    foo = Foo()
    assert foo.a == "A"
    assert foo.b == "A"
    assert foo.c == "A"

    assert Foo.a.__doc__ == "docstring for a"

    foo.completed = True
    ret_val = "B"
    assert foo.a == "B"  # should now cache
    assert foo.b == "B"
    assert foo.c == "B"

    foo.bar = True
    ret_val = "C"
    assert foo.a == "B"
    assert foo.b == "C"  # should now cache
    assert foo.c == "C"

    ret_val = "D"
    assert foo.a == "B"
    assert foo.b == "C"
    assert foo.c == "D"


def test_cachedproperty_at_complete_errors():
    class SpecialCallable:
        def __call__(self):
            return None

    with pytest.raises(ValueError, match="Method must have a \\(str\\) __name__ attribute"):

        class Foo:
            b = cachedproperty_at_complete(SpecialCallable())


def test_overwriteable_property():
    class Foo:
        x = 1

        @overwriteable_property
        def a(self):
            """fc a docstring"""
            return self.x

    assert Foo.a.__doc__ == "fc a docstring"

    foo = Foo()
    assert foo.a == 1

    foo.x = 2
    assert foo.a == 2

    foo.a = 3
    assert foo.a == 3
    assert foo.x == 2  # should not change x

    foo.x = 4
    assert foo.a == 3  # overwritten => no change

    del foo.a
    assert foo.a == 4  # should now return the property value again


def test_freezekeydefaultdict():
    d = freezekeydefaultdict(lambda x: x)

    d["t"] = 1
    assert d["t"] == 1  # dict behaviour

    assert d[[1]] == [1]  # defaultdict behaviour
    assert d[{"a": 1}] == {"a": 1}  # defaultdict behaviour

    d[{"b": 2}] = 5
    assert d["b"] == 5  # freeze key behaviour

    assert d[[1, 2]] == d[[2, 1]]  # freeze key + defaultdict behaviour

    d2 = freezekeydefaultdict(str)
    d2["a"] = 1
    assert d2["a"] == 1

    assert d2[[2]] == "[2]"

    # test __getattr__
    assert list(d2.keys()) == [frozenset("a"), frozenset([2])]
    assert list(d2.values()) == [1, "[2]"]
    assert list(d2.items()) == [(frozenset("a"), 1), (frozenset([2]), "[2]")]


def test_bidirmap():
    # initialisation
    bdmp = BidirMap({"a": 1, "b": 2})

    empty_init = BidirMap()
    assert len(empty_init) == 0

    # test bidirectional mapping
    assert bdmp["a"] == 1
    assert bdmp[1] == "a"

    # adding new key-value pair
    bdmp["c"] = 3
    assert bdmp["c"] == 3
    assert bdmp[3] == "c"

    # deleting key-value pair
    del bdmp["b"]
    assert "b" not in bdmp
    assert 2 not in bdmp
    with pytest.raises(KeyError):
        bdmp["b"]
    with pytest.raises(KeyError):
        bdmp[2]

    # overwriting existing key-value pair
    bdmp["a"] = 4
    assert bdmp["a"] == 4
    assert bdmp[4] == "a"
    assert 1 not in bdmp

    bdmp[4] = "x"
    assert bdmp["x"] == 4
    assert bdmp[4] == "x"
    assert "a" not in bdmp

    # also works if only the value already exists
    bdmp["y"] = 4
    assert bdmp["y"] == 4
    assert bdmp[4] == "y"
    assert "x" not in bdmp

    # str representation
    bdmp2 = BidirMap({"V": 10})
    expected_str = "BidirMap({'V': 10, 10: 'V'})"
    assert str(bdmp2) == expected_str
    assert repr(bdmp2) == expected_str
    assert f"{bdmp2}" == expected_str

    # length => double counting of key-value pairs (because iter/items/keys/etc. will have that length)
    assert len(bdmp2) == 2
    assert len(bdmp) == 4  # only y <-> 4 and c <-> 3 left

    # testing __iter__
    assert set(bdmp) == {"y", 4, "c", 3}
    assert next(iter(bdmp)) in {"y", 4, "c", 3}

    # __reversed__
    assert list(reversed(bdmp)) == list(bdmp)[::-1]  # current order not known, but should be persistent

    # keys, items, values
    assert set(bdmp.keys()) == set(bdmp.values()) == {"y", 4, "c", 3}
    assert set(bdmp.items()) == {("y", 4), (4, "y"), ("c", 3), (3, "c")}

    # pop
    assert bdmp.pop("y") == 4
    assert "y" not in bdmp
    assert 4 not in bdmp
    assert "c" in bdmp
    assert 3 in bdmp

    # clear
    assert len(bdmp) == 2  # only c <-> 3 left
    bdmp.clear()
    assert len(bdmp) == 0
    assert len(bdmp2) == 2
    bdmp2.clear()
    assert len(bdmp2) == 0

    # get
    bdmp3 = BidirMap({"a": 1, "b": 2, "c": 3})
    assert bdmp3.get("a") == 1
    assert bdmp3.get("d") is None
    assert bdmp3.get("d", "default") == "default"


def test_bidirmap_errors():
    # Duplicate key values at initalisation
    with pytest.raises(ValueError, match="Duplicate key / value found"):
        BidirMap({"a": 1, "b": 1})  # duplicate value

    with pytest.raises(ValueError, match="Duplicate key / value found"):
        BidirMap({"a": 1, 1: "b"})  # duplicate value as key

    BidirMap({"a": 1, 1: "a"})  # should work fine -> duplicate but same
    BidirMap({"a": "a"})  # also no problem assigning same key and value
