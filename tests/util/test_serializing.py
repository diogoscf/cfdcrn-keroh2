from pathlib import Path
from unittest import mock

import pytest

from CFDCRN_KeroH2.util import config, serializing


class Foo:
    pass


@pytest.mark.parametrize(
    ("a", "b", "c", "expected"),
    [("a", 1, "x", "a-1.00-x"), ("b", 0.5, "", "b-0.50"), ("c", 0.55, "y", "c-0.55-y"), ("d", 0.661, "", "d-0.66")],
)
def test_pickle_path(a, b, c, expected):
    base = config.PROJECT_ROOT / "pickles" / "CFDData"
    assert serializing.pickle_cfd_path(a, b, c) == base / f"{expected}.pkl"


@pytest.mark.parametrize(
    ("obj", "a", "b", "c", "expected"),
    [
        (123, "a", 1, "x", "a-1.00-x"),
        (set(), "b", 0.5, "", "b-0.50"),
        ("abc", "c", 0.55, "y", "c-0.55-y"),
        (Foo(), "d", 0.661, "", "d-0.66"),
    ],
)
def test_save_cfd_to_file(obj, a, b, c, expected):
    base = config.PROJECT_ROOT / "pickles" / "CFDData"
    m = mock.Mock()
    with mock.patch("CFDCRN_KeroH2.util.serializing._save_to_file_abs", m):
        fpout = serializing.save_cfd_to_file(obj, a, b, c)

    expected_out = base / f"{expected}.pkl"
    assert fpout == expected_out
    m.assert_called_once_with(obj, expected_out)


@pytest.mark.parametrize(
    ("a", "b", "c", "expected"),
    [("a", 1, "x", "a-1.00-x"), ("b", 0.5, "", "b-0.50"), ("c", 0.55, "y", "c-0.55-y"), ("d", 0.661, "", "d-0.66")],
)
def test_load_cfd_from_file(a, b, c, expected):
    base = config.PROJECT_ROOT / "pickles" / "CFDData"
    m = mock.Mock(return_value=(True, "abc"))
    with mock.patch("CFDCRN_KeroH2.util.serializing._load_from_file_abs", m):
        s, obj = serializing.load_cfd_from_file(a, b, c)

    m.assert_called_once_with(base / f"{expected}.pkl")
    assert s is True
    assert obj == "abc"


def test_load_from_file_abs():
    assert serializing._load_from_file_abs(Path("nonexistentpath")) == (False, None)

    with (
        mock.patch("pathlib.Path.open", mock.mock_open()),
        mock.patch("pathlib.Path.exists", mock.Mock(return_value=True)),
        mock.patch("CFDCRN_KeroH2.util.serializing._RenameUnpickler.load", mock.Mock(return_value="abc")),
    ):
        assert serializing._load_from_file_abs(Path("nonexistentpath")) == (True, "abc")


def test_save_and_load_abs(tmp_path):
    obj = "abc"
    path = tmp_path / "test.pkl"
    serializing._save_to_file_abs(obj, path)
    assert serializing._load_from_file_abs(path) == (True, obj)


@pytest.mark.parametrize(
    ("obj", "fp"), [(123, ("a.pkl")), (set(), ("b.c")), (Foo(), ("c.pickle")), ([], ("folder", "file.pkl"))]
)
def test_save_to_file(obj, fp):
    m = mock.Mock()
    with mock.patch("CFDCRN_KeroH2.util.serializing._save_to_file_abs", m):
        p = serializing.save_to_file(obj, *fp)

    expected_p = Path("pickles", *fp)
    assert p == expected_p
    m.assert_called_once_with(obj, config.PROJECT_ROOT / expected_p, mkdirs=True)


@pytest.mark.parametrize("fp", [("a.pkl"), ("b.c"), ("c.pickle"), ("folder", "file.pkl")])
def test_load_from_file(fp):
    m = mock.Mock()
    with mock.patch("CFDCRN_KeroH2.util.serializing._load_from_file_abs", m):
        serializing.load_from_file(*fp)

    m.assert_called_once_with(config.PROJECT_ROOT.joinpath("pickles", *fp))
