import datetime as dt
import uuid


def gen_id(length: int = 8) -> str:
    return uuid.uuid4().hex[:length]


def date_and_id(id_length: int = 4) -> str:
    timestamp = dt.datetime.now(tz=dt.UTC).astimezone().strftime("%Y%m%d-%H%M%S")
    if id_length == 0:
        return timestamp
    return f"{timestamp}-{gen_id(id_length)}"
