import datetime as dt

import pytest

from CFDCRN_KeroH2.util import id_funcs


@pytest.mark.parametrize(("length"), [5, 8, 12])
def test_genid(length):
    assert len(id_funcs.gen_id(length)) == length


def test_date_and_id():
    assert len(id_funcs.date_and_id()) == len("YYYYMMDD-HHMMSS-XXXX")
    assert id_funcs.date_and_id(0) == dt.datetime.now(tz=dt.UTC).astimezone().strftime("%Y%m%d-%H%M%S")
    assert id_funcs.date_and_id()[:16] == dt.datetime.now(tz=dt.UTC).astimezone().strftime("%Y%m%d-%H%M%S") + "-"
