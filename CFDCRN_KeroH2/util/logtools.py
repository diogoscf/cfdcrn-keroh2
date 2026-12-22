"""
Useful logging functions for printing messages to the console with timestamps and message types.
"""

import atexit
import datetime as dt
import functools
import sys
import time
import weakref
from pathlib import Path
from typing import cast, overload, override  # needed at runtime

from colorama import Fore, Style

from CFDCRN_KeroH2.util import config, python_tools
from CFDCRN_KeroH2.util.id_funcs import date_and_id

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Hashable
    from typing import ClassVar, Final, Literal, Protocol, Unpack

    from typing_extensions import TypedDict  # such that closed= is supported

    from CFDCRN_KeroH2.util.types import NotHashable

    class FileIOLike[T_contra](Protocol):
        def write(self, s: T_contra, /) -> object: ...
        def flush(self) -> object: ...
        def close(self) -> None: ...
        @property
        def closed(self) -> bool: ...

    class PrintKwargs(TypedDict, total=False):
        # sep: str => sep between messages -> not used in our implementation
        end: str
        flush: bool
        file: FileIOLike[str] | None

    class LogKwargs(PrintKwargs, TypedDict, total=False):
        msgtype: str
        override_prepend: bool | str | MsgPrependCallable | None
        show_date: bool
        level: int
        loglevel: int | None
        colour: str | None
        file_loglevel: int | None
        extrafile: FileIOLike[str] | None

    class DebugKwargs(LogKwargs, TypedDict, total=False):
        debugmode: bool | None

    class ClosedLogKwargs(LogKwargs, TypedDict, total=False, closed=True):
        # this class serves to mark that the LogCallable below does NOT need to accept any extra kwargs
        pass

    type LogTypes = Literal["log", "warn", "error", "debug"]

    class LogtimeKwargs(LogKwargs, TypedDict, total=False):
        t_func: Callable[[], float]
        logtype: LogTypes

    class LogCallable(Protocol):
        def __call__(self, *messages: object, **kwargs: Unpack[ClosedLogKwargs]) -> None: ...

    class MsgPrependCallable(Protocol):
        def __call__(self, msgtype: str = "INFO", *, show_date: bool = True, empty_msg: bool = False) -> str: ...


LOGLEVEL: int = 1
"""Global log level. Messages with level above this value will not be printed.
    This is set to 1 by default. The user can change this value themselves at any point."""
DEBUGMODE: bool = False
"""Whether to print debug messages (global setting).
    Note that when running in -O mode, debug messages are disabled regardless of this setting."""
FILE_LOGLEVEL: int | None = None
"""Global log level for printing to extra file, if it is set by the user.
    Messages with level above this value will not be printed to `extrafile`.
    If set to None, uses the same log level as `LOGLEVEL`."""
PRINTFILE: FileIOLike[str] | None = None
"""File to print log messages to (global setting).
    Must be an object with a `.write()` method. If None, prints to stdout."""
DEFAULT_EXTRAFILE: FileIOLike[str] | None = None
"""Default extra file to print log messages to (global setting).
    Must be an object with a `.write()` method. If None, no extra file is used."""

ERRORLEVEL: int = -1
WARNLEVEL: int = 0
INFOLEVEL: int = 1
VERBOSELEVEL: int = 4


def _get_default_logfolder() -> Path:
    folder_path = config.PROJECT_ROOT / "logs"
    folder_path.mkdir(parents=True, exist_ok=True)  # create folder if it does not exist
    return folder_path


# delay such that user can set config.PROJECT_ROOT before this is evaluated
LOGFOLDER: Path = python_tools.proxy(_get_default_logfolder)
"""Path to the logs folder. Log files created by logtools will be saved in this folder by default.
    This is set to `config.PROJECT_ROOT/logs` by default, but can be changed by the user."""


def get_time() -> float:
    """
    Alias for `time.perf_counter()` to get the current time in seconds with high resolution.

    This is mostly so that modules importing logtools do not need to import `time` themselves.
    """
    return time.perf_counter()


BEGIN_TIME = get_time()  # time when logtools was imported, default start time for logtime if not provided

global_settings_keys: Final = (
    "LOGLEVEL",
    "DEBUGMODE",
    "FILE_LOGLEVEL",
    "PRINTFILE",
    "DEFAULT_EXTRAFILE",
    "ERRORLEVEL",
    "WARNLEVEL",
    "INFOLEVEL",
    "VERBOSELEVEL",
    "LOGFOLDER",
    "BEGIN_TIME",
)


class GlobalLogSettings:
    def __init__(self) -> None:
        glob: dict[str, object] = globals()
        self.glob_settings = {k: v for k, v in glob.items() if k in global_settings_keys}

    def set_toglobal(self) -> None:
        glob: dict[str, object] = globals()
        glob.update(self.glob_settings)

    @override
    def __repr__(self) -> str:
        return f"GlobalLogSettings({self.glob_settings})"


def curr_settings() -> GlobalLogSettings:
    return GlobalLogSettings()


def set_settings(globsettings: GlobalLogSettings | None = None, /, **kwargs: object) -> None:
    if globsettings is not None:
        globsettings.set_toglobal()

    glob: dict[str, object] = globals()
    glob.update(kwargs)


def _gen_logname() -> str:
    return f"log_{date_and_id()}"


# Legacy support
class FlushPeriodically:
    pass


class LogFile:
    __dict__: dict[str, object]
    _periodic_flush: python_tools.RunPeriodically | None = None
    all_logfiles: ClassVar[weakref.WeakSet[LogFile]] = weakref.WeakSet()
    _file: FileIOLike[str] | None = None
    _awaiting_open: bool = False  # false by default

    def __init__(
        self,
        fname: str | None = None,
        *,
        fpath: str | Path | None = None,
        encoding: str | None = "utf-8",
        open_at_init: bool = True,
        flush_interval: float | None = 30.0,
    ) -> None:
        if fname is not None and fpath is not None:
            warn("Both fname and fpath are provided. Using fpath and ignoring fname.")

        self.fpath = LOGFOLDER / (fname or _gen_logname() + ".log") if fpath is None else Path(fpath)
        self.encoding = encoding

        if open_at_init:
            self._awaiting_open = True  # no need to open at initialisation, open once write is first called
            self._interval_at_open = flush_interval  # store the interval to use when opening the file

        LogFile.all_logfiles.add(self)

    @staticmethod
    def flush_all() -> None:
        """
        Flush all log files in the `all_logfiles` list.
        """
        for logfile in LogFile.all_logfiles:
            logfile.flush()

    @staticmethod
    def close_all() -> None:
        """
        Close all log files in the `all_logfiles` list.
        """
        for logfile in LogFile.all_logfiles:
            logfile.close()

    def _start_periodic_flush(self, interval: float = 30.0) -> None:
        """
        Start a separate thread that periodically flushes the log file.

        Parameters
        ----------
        interval : float, default 30.0
            The time to wait in seconds before flushing the log file.
        """
        if self._file is None:
            raise ValueError("Log file is not open. Cannot start periodic flushing.")
        self._periodic_flush = python_tools.RunPeriodically(self.flush, interval=interval, use_weakref=True)

    def set_flush_interval(self, interval: float | None) -> None:
        """
        Set the interval for periodic flushing of the log file.

        Parameters
        ----------
        interval : float or None
            The new time to wait in seconds before flushing the log file.
            If None, stops the periodic flushing.
        """
        if interval is None:
            if self._periodic_flush is not None:
                self._periodic_flush.stop()
                self._periodic_flush = None
        elif self._periodic_flush is None:
            self._start_periodic_flush(interval=interval)
        else:
            self._periodic_flush.interval = interval

    def open(
        self,
        *,
        mode: Literal["a", "w"] | None = None,
        flush_interval: float | None = None,
        mkdir_if_needed: bool = True,
    ) -> None:
        if self._file is None or self._file.closed:
            if mkdir_if_needed:
                self.fpath.parent.mkdir(parents=True, exist_ok=True)

            mode = mode or "a"  # by default, append to the log file if it already exists
            self._file = self.fpath.open(mode=mode, encoding=self.encoding)
            if flush_interval is not None:
                self._start_periodic_flush(flush_interval)

    def close(self) -> None:
        if self._file is not None and not self._file.closed:
            self._file.flush()  # make sure all is flushed
            self._file.close()

    @property
    def closed(self) -> bool:
        if self._awaiting_open:
            return False  # if awaiting open, then not closed
        return self._file is None or self._file.closed

    def write(self, s: str, /) -> object:
        if self._awaiting_open:
            self.open(flush_interval=self._interval_at_open)
            self._awaiting_open = False

        if self._file is None or self._file.closed:
            raise ValueError("Cannot write to closed log file.")

        return self._file.write(s)

    def flush(self) -> object:
        return self._file.flush() if (self._file is not None and not self._file.closed) else None

    def __del__(self) -> None:
        self.flush()  # flush to file before closing, to avoid losing logs
        self.close()  # close file before object is deleted/de-referenced

    @override
    def __getstate__(self) -> dict[str, object]:
        """
        Get the state of the object for pickling.
        """
        self.flush()  # flush before pickling, to avoid losing logs
        state = self.__dict__.copy()
        state["was_open"] = self._file is not None and not self._file.closed
        state["_prev_interval"] = self._periodic_flush.interval if self._periodic_flush is not None else None
        state["_periodic_flush"] = None  # cannot pickle threads
        state["_file"] = None  # cannot pickle even closed file => will re-open from path if needed
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """
        Set the state of the object for unpickling.
        """
        was_open = state.pop("was_open", False)
        prev_interval = state.pop("_prev_interval", None)
        self.__dict__.update(state)

        self.fpath = Path(self.fpath)  # some old pickles may have fpath as a string, so convert to Path

        if was_open:
            self._awaiting_open = True  # re-open at next write if was open before pickling
            if TYPE_CHECKING:  # we know prev_interval is a float (or None)
                assert prev_interval is None or isinstance(prev_interval, float)
            self._interval_at_open = prev_interval

        LogFile.all_logfiles.add(self)  # add self back to the weak set of log files

    @override
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(fpath='{self.fpath}', encoding='{self.encoding}', closed={self.closed})"


atexit.register(LogFile.close_all)  # close (and flush) all log files at exit, to avoid losing logs


def flush_all_logfiles() -> None:
    """
    Flush all log files in the `all_logfiles` list.
    """
    LogFile.flush_all()


def set_logfile(
    fname: str | None = None,
    *,
    fpath: str | Path | None = None,
    dup_to_stdout: bool = True,
    encoding: str | None = "utf-8",
    flush_interval: float | None = 30.0,
) -> LogFile:
    logfile = LogFile(fname=fname, fpath=fpath, encoding=encoding, open_at_init=True, flush_interval=flush_interval)

    global PRINTFILE, DEFAULT_EXTRAFILE  # noqa: PLW0603

    if not dup_to_stdout:
        # if not duping to stdout, simply set PRINTFILE to the logfile
        PRINTFILE = logfile
        DEFAULT_EXTRAFILE = None  # do not print to extra file if not duping to stdout
    else:
        DEFAULT_EXTRAFILE = logfile
        PRINTFILE = None  # None is equivalent to stdout

    return logfile


def get_logfolder(
    dirname: str | Path,
    *,
    abspath: bool = False,
    rel_to_curr_dir: bool | str | Path = False,
    create_if_needed: bool = True,
    set_global: bool = True,
) -> Path:
    """
    Set the folder where log files will be saved.

    Parameters
    ----------
    dirname : str
        The name of the folder to set as the log folder.
        If `abspath` is False, this is relative to the default or current log folder (see `rel_to_curr_dir`).
        If `abspath` is True, this is an absolute path.
    abspath : bool, default False
        Whether `dirname` is an absolute or relative path.
    rel_to_curr_dir : bool, default False
        Whether to make the path relative to the current logging folder rather than the default
        (`{config.PROJECT_ROOT}/logs`).
        Ignored if `abspath` is True.
    create_if_needed : bool, default True
        Whether to create the folder if it does not exist.
    set_global : bool, default True
        Whether to set the global `LOGFOLDER` variable to the new folder.
    """
    global LOGFOLDER  # noqa: PLW0603
    # relative to default logfolder if not abspath
    if abspath:
        new_logfolder = Path(dirname)
    else:
        rel_folder = (
            _get_default_logfolder()
            if not rel_to_curr_dir
            else (LOGFOLDER if rel_to_curr_dir is True else Path(rel_to_curr_dir))  # True or str
        )
        new_logfolder = rel_folder / dirname

    if create_if_needed:
        new_logfolder.mkdir(parents=True, exist_ok=True)

    if set_global:
        LOGFOLDER = new_logfolder

    return new_logfolder


def init_logfolder_and_logfile(
    fname: str | None,
    *,
    dirname: str | None = None,
    append_dateid_to_name: bool = True,
    add_logextension: bool = True,
    dup_to_stdout: bool = True,
    encoding: str | None = "utf-8",
    flush_interval: float | None = 30.0,
    create_if_needed: bool = True,
    suppress_announcement: bool = False,
    rel_to_curr_dir: bool | Path | str = False,
) -> None:
    if dirname is None and fname is None:
        dirname = _gen_logname()
        fname = dirname + ".log"
    else:
        append_str = f"_{date_and_id()}" if append_dateid_to_name else ""
        logext = ".log" if add_logextension else ""
        if dirname is None:
            if TYPE_CHECKING:  # we know from the above check dirname and fname cannot be None simultaneously
                assert fname is not None
            dirname = fname + append_str
            fname += append_str + logext
        elif fname is None:
            dirname += append_str
            fname = dirname + ".log"  # fname was undefined so always add .log
        else:
            dirname += append_str
            fname += append_str + logext

    dirname = dirname or _gen_logname()
    fname = fname or dirname + ".log"
    get_logfolder(dirname, create_if_needed=create_if_needed, rel_to_curr_dir=rel_to_curr_dir, set_global=True)
    set_logfile(fname, dup_to_stdout=dup_to_stdout, encoding=encoding, flush_interval=flush_interval)

    if not suppress_announcement:
        # for windows, replace backslashes with forward slashes
        relpath = LOGFOLDER.relative_to(config.PROJECT_ROOT, walk_up=True).as_posix()
        # print to stdout regardless of settings
        log(f"Logging to folder ./{relpath}/", msgtype="INFO", level=0, loglevel=1, file=None, extrafile=None)


init_logtofile = init_logfolder_and_logfile  # alias for convenience


# keep track of all periodic alive threads running
# the threads are never .join'd so it is not a problem to save them forever, the program will still exit
_heartbeat_threads_running: list[python_tools.RunPeriodically] = []


def heartbeat_message(interval: float = 300.0, msg: str | None = None) -> None:
    """
    Print a heartbeat message to the console at some interval, indicating that the program is still running.

    Parameters
    ----------
    interval : float or None, default 300.0
        The interval at which to print the heartbeat message, in seconds.
        If 0 or a negative number, no heartbeat message is created (useful for default values).
    """
    if interval <= 0:
        return
    rp = python_tools.RunPeriodically(
        # override_prepend=False => otherwise logging without msg would mean blank line
        # (heartbeat prepend and time would not appear)
        lambda: log(msg or "", msgtype="HEARTBEAT", override_prepend=False),
        fc_last=None,
        interval=interval,
        use_weakref=False,  # as it is a lambda function, weakref would mean it immediately got deleted!
    )
    _heartbeat_threads_running.append(rp)


def stop_all_heartbeats() -> None:
    for rp in _heartbeat_threads_running:
        rp.stop()


def msgprepend(msgtype: str = "INFO", *, show_date: bool = True, empty_msg: bool = False) -> str:
    """
    Create the prepend string for a log message, including the message type and optionally the current date and time.

    Parameters
    ----------
    msgtype : str, default "INFO"
        The type of message being printed. This will appear at the start of the message.
    show_date : bool, default True
        Whether to prepend the current date and time to the message.

    Returns
    -------
    str
        The prepend string to be added to the start of a log message.
        For example, `"[INFO] [2026-01-01 12:00:00] "`.
    """
    if empty_msg:
        return ""

    prepend = f"[{msgtype}] "
    if show_date:
        prepend += f"[{dt.datetime.now(tz=dt.UTC).astimezone().strftime('%Y-%m-%d %H:%M:%S')}] "
    return prepend


_suppress_all_above: int | None = None  # used by context manager to also suppress custom loglevels


def log(
    *messages: object,  # replicate print() args
    msgtype: str = "INFO",
    override_prepend: bool | str | MsgPrependCallable | None = None,
    show_date: bool = True,
    level: int = INFOLEVEL,
    loglevel: int | None = None,
    file_loglevel: int | None = None,
    extrafile: FileIOLike[str] | None = None,
    colour: str | None = None,
    **kwargs: Unpack[PrintKwargs],
) -> None:
    """
    Print a message to the console, with the current date and time prepended.

    Parameters
    ----------
    *messages
        The message(s) to print. Joined by spaces.
        If no messages are provided, prints a blank line.

    msgtype : str, default "INFO"
        The type of message being printed. This will appear at the start of the message
    override_prepend : bool or str or () -> (str, True), optional
        Whether to override the default prepend (msgtype + datetime).
        If a string, it replaces the default prepend completely.
        If a callable, replaces the default prepend with the return value of the callable.
        Setting this to True will supress the prepend (override it with an empty string).
        In most cases, not providing or setting to False have the same effect (prepend is included).
        One exception is when the message is blank (whitespace only). Then, if not provided, prepend is NOT included.
    show_date : bool, default True
        Whether to prepend the current date and time to the message.
        This is included in the prepend, so if `override_prepend` is True, this will be ignored.
    level : int, default 1
        The level of the message.
    loglevel : int, optional
        The log level to use. If None, uses the global `LOGLEVEL`.
        Determines whether the message is printed by comparing to message level.
    file_loglevel : int, optional
        The log level to use for printing to `extrafile`.
        If None, uses global `FILE_LOGLEVEL` if it is set, otherwise uses `loglevel`.
        Ignored if `extrafile` is not set.
    extrafile : file-like object, optional
        An additional file to print the message to. Must have a `.write()` method.
        Printing to this file is controlled by `file_loglevel` compared to message level.
        Defaults to `DEFAULT_EXTRAFILE` if it is set, otherwise no extra file is used.
    colour : str, optional
        The colour to print the message in. If None, uses default console colour.
        As supported by colorama.

    **kwargs
        Additional keyword arguments to pass to `print`.
    """
    # do not print message if level is above suppress_all_above
    if _suppress_all_above is not None and level > _suppress_all_above:
        return

    if loglevel is None:
        loglevel = LOGLEVEL

    if file_loglevel is None:
        file_loglevel = FILE_LOGLEVEL if FILE_LOGLEVEL is not None else loglevel

    # default_extrafile can also be None, but if it is set, use rather than not printing
    extrafile = extrafile if extrafile is not None else DEFAULT_EXTRAFILE

    if level > loglevel and (level > file_loglevel or extrafile is None):
        return  # do not print message if level is above loglevel

    msg = " ".join([str(m) for m in messages])

    if override_prepend is True or (override_prepend is None and not msg.strip()):
        prepend = ""
    elif override_prepend is False or override_prepend is None:  # here if None, msg has length
        prepend = msgprepend(msgtype=msgtype, show_date=show_date)
    elif isinstance(override_prepend, str):  # override_prepend is a string
        prepend = override_prepend
    else:  # override_prepend is a callable
        prepend = override_prepend(msgtype=msgtype, show_date=show_date, empty_msg=(not msg.strip()))

    msg = prepend + msg

    if colour is not None:
        colour_symbol: str = getattr(Fore, colour.upper(), "")
        msg = colour_symbol + msg + Style.RESET_ALL

    if level <= loglevel:
        out_kwargs = {"file": PRINTFILE} | kwargs
        print(msg, **out_kwargs)  # noqa: T201
    if extrafile is not None and level <= file_loglevel:
        # here, specifically want to override file kwarg (which could be e.g. stderr) => print only to file
        file_kwargs = kwargs | {"file": extrafile}
        print(msg, **file_kwargs)  # noqa: T201


_already_warned: dict[Hashable, int] = {}


# overload to mark that non-hashable messages require hashval to be provided (if maxrepeats is specified)
@overload
def warn(
    *messages: object,
    maxrepeats: None = ...,
    hashval: Hashable | None = ...,
    extra_msg_on_lim: str | None = ...,
    **kwargs: Unpack[LogKwargs],
) -> None: ...


@overload
def warn(
    *messages: NotHashable,
    maxrepeats: int = ...,
    hashval: Hashable = ...,
    extra_msg_on_lim: str | None = ...,
    **kwargs: Unpack[LogKwargs],
) -> None: ...


@overload
def warn(
    *messages: Hashable,
    maxrepeats: int = ...,
    hashval: Hashable | None = ...,
    extra_msg_on_lim: str | None = ...,
    **kwargs: Unpack[LogKwargs],
) -> None: ...


def warn(
    *messages: object,
    maxrepeats: int | None = None,
    hashval: Hashable | None = None,
    extra_msg_on_lim: str | None = "This warning has been issued {} times. It will not be issued again.",
    **kwargs: Unpack[LogKwargs],
) -> None:
    """
    Print a warning message to the console.


    By default, will be printed to `stderr` in yellow colour.

    To avoid flooding the console with repeated warnings,
    this function can be configured to only print a warning a limited number of times.

    Parameters
    ----------
    *messages
        The message(s) to print. Joined by spaces.
        If no messages are provided, prints a blank line.
    maxrepeats : int, optional
        The maximum number of times to print the warning message.
        If None, the warning will be printed every time.
    hashval : Hashable, optional
        A hashable value to use as a key for tracking the number of times the warning has been issued.
        If not provided, the messages themselves will be used as the key. In that case, the messages must be hashable.
    extra_msg_on_lim : str or None, default "This warning has been issued {} times. It will not be issued again."
        An additional message to print when the warning has reached its maximum number of repeats.
        In this message, {} will be replaced with the number of times the warning has been issued.
        If None, no additional message will be printed.

    **kwargs
        Additional keyword arguments to pass to `log`.
    """
    # set level to 0 => always print unless user specifically asks not to
    concat_kwargs: LogKwargs = {
        "msgtype": "WARNING",
        "colour": "yellow",
        "file": sys.stderr,
        "level": WARNLEVEL,
        **kwargs,
    }

    if maxrepeats is not None:
        if hashval is None:
            hashval = messages  # use messages as hash if not provided
        try:
            count = _already_warned.get(hashval, 0)
        except TypeError as e:
            raise TypeError(f"Cannot use non-hashable messages ({messages}) without providing a hashval.") from e

        if count >= maxrepeats:
            return

        _already_warned[hashval] = count + 1

    log(*messages, **concat_kwargs)

    if maxrepeats is not None and _already_warned[hashval] == maxrepeats and extra_msg_on_lim is not None:
        log(extra_msg_on_lim.format(_already_warned[hashval]), msgtype="WARNING", colour="yellow", file=sys.stderr)


def error(
    *messages: object, blank_line_before: bool = True, blank_line_after: bool = True, **kwargs: Unpack[LogKwargs]
) -> None:
    """
    Print an error message to the console.

    By default, will be printed to `stderr` in red colour.
    A blank line is printed before and after the error message for easier readability.

    Parameters
    ----------
    *messages
        The message(s) to print. Joined by spaces.
        If no messages are provided, prints a blank line.
    **kwargs
        Additional keyword arguments to pass to `log`.
    """
    # set level to -1 => always print unless user specifically asks not to
    common_kwargs: LogKwargs = {"file": sys.stderr, "level": ERRORLEVEL, **kwargs}
    err_kwargs: LogKwargs = {"msgtype": "ERROR", "colour": "red", **common_kwargs}

    # blank line before and after error message for visibility
    if blank_line_before:
        log(**common_kwargs)
    log(*messages, **err_kwargs)
    if blank_line_after:
        log(**common_kwargs)


def debug(*messages: object, debugmode: bool | None = None, **kwargs: Unpack[LogKwargs]) -> None:
    """
    Print a debug message to the console.

    This functions similarly to `log`, but whether to print depends on the
    `debugmode` argument (or global `DEBUGMODE` if not provided) rather than the log level.

    Parameters
    ----------
    *messages
        The message(s) to print.
        If no messages are provided, prints a blank line.
    debugmode : bool, optional
        Whether to print the debug message.
        By default, uses the global `DEBUGMODE`.
    **kwargs
        Additional keyword arguments to pass to `log`.
    """
    if not __debug__:
        return  # no need for further checks if in -O mode, just do nothing

    if debugmode is None:
        debugmode = DEBUGMODE

    if debugmode:
        # set loglevel to 1000 (only for this log message) to ensure message is printed
        kwargs = {"msgtype": "DEBUG", "show_date": False, "level": -1, "loglevel": 1000, **kwargs}
        log(*messages, **kwargs)


_logtype_to_func: dict[LogTypes, LogCallable] = {"log": log, "warn": warn, "error": error, "debug": debug}


def logtime(
    start: float | None,
    message: str | None = None,
    *,
    t_func: Callable[[], float] = get_time,
    logtype: LogTypes = "log",
    no_add_time: bool = False,
    **kwargs: Unpack[LogKwargs],
) -> float:
    """
    Log the time elapsed since `start`, as part of a message.
    Also returns the current time for convenience, so that it can be used as the start time for another logtime call.

    Parameters
    ----------
    start : float or None
        The start time (e.g. as returned by `get_time()`).
        If None, uses the time when logtools was imported (`BEGIN_TIME`).
    message : str, optional
        The message to log.
        If it contains a formatting placeholder, it will be filled with the time elapsed since `start`.
        If there is no formatting placeholder, the time elapsed will be appended to the message
        (unless `no_add_time` is True).
        If None, defaults to "Time elapsed: [XX] s".

    t_func : (() -> float), default `get_time`
        A function that returns the current time in seconds.
        Should match the time function used to get `start`.
    logtype : str, default "log"
        The type of log message to print. One of "log", "warn", "error", or "debug".
    no_add_time : bool, default False
        If True, does not add the time elapsed to the message if the message does not contain a formatting placeholder.
    **kwargs
        Additional keyword arguments to pass to the log function.

    Returns
    -------
    float
        The current time, as returned by `t_func()`
    """
    if message is None:
        message = "Time elapsed: {:.2f}s"
    if start is None:
        start = BEGIN_TIME

    curr_t = t_func()
    diff = curr_t - start
    formatted_message = message.format(diff)

    # message was not formatted, so it does not have a placeholder for time
    if formatted_message == message and not no_add_time:
        formatted_message += f" ({diff:.2f}s)"

    logger_fc = _logtype_to_func.get(logtype, log)
    logger_fc(formatted_message, **kwargs)
    return curr_t  # for ease of continuing


def log_configchanges(*, logtype: LogTypes = "log", **kwargs: Unpack[LogKwargs]) -> None:
    """
    Log the changes made to the configuration since the original configuration was loaded.

    Parameters
    ----------
    **kwargs
        Additional keyword arguments to pass to the log function.
    """

    logger_fc = _logtype_to_func.get(logtype, log)

    changes = config.get_config_changes()
    if not changes:
        logger_fc("No configuration changes detected.", **kwargs)
        return

    log("Configuration changes detected:", **kwargs)
    maxklen = max(len(k) for k in changes)
    for key, (orig_val, curr_val) in changes.items():
        logger_fc(f"   {key.rjust(maxklen)}: {orig_val!r} -> {curr_val!r}", **kwargs)


# Decorators with optional arguments: https://www.pythonmorsels.com/decorators-with-optional-arguments/


@overload
def logfunc[TN, **PN](
    fc: None = ...,
    /,
    *,
    start_message: str | None = ...,
    end_message: str | None = ...,
    logstart: bool = ...,
    logend: bool = ...,
    cls_log: bool = False,
    **kwargs: Unpack[LogKwargs],
) -> Callable[[Callable[PN, TN]], Callable[PN, TN]]: ...


@overload
def logfunc[T, **P](
    fc: Callable[P, T],
    /,
    *,
    start_message: str | None = ...,
    end_message: str | None = ...,
    logstart: bool = ...,
    logend: bool = ...,
    cls_log: bool = False,
    **kwargs: Unpack[LogKwargs],
) -> Callable[P, T]: ...


# note the use of T/P and TN/PN
# this is because T/P refers to the type of a supplied function, so would return a callable with the same signature
# meanwhile TN/PN refers to the type of a function that is not yet supplied (decorator factory) -> unrelated to T/P
# so the return is a callable that takes a function with signature PN/TN and returns a callable with the same signature
def logfunc[T, TN, **P, **PN](
    fc: Callable[P, T] | None = None,
    /,
    *,
    start_message: str | None = None,
    end_message: str | None = None,
    logstart: bool = True,
    logend: bool = True,
    cls_log: bool = False,
    **kwargs: Unpack[LogKwargs],
) -> Callable[P, T] | Callable[[Callable[PN, TN]], Callable[PN, TN]]:
    """
    Decorator for logging at function start and end.

    Parameters
    ----------
    fc : Callable, optional
        The function to be wrapped. (Automatically passed by decorator if used directly.)

    start_message : str, optional
        The log message to print at the start.
        Defaults to "Running [FUNC NAME]..." where [FUNC NAME] is the name of the function being wrapped.
    end_message : str, optional
        The log message to print at the end.
        If it includes a formatting placeholder, it will be filled with the time taken to run the function.
        Defaults to "Finished running [FUNC NAME] in XX s" where [FUNC NAME] is the name of the function being wrapped.
    logstart : bool, default True
        Whether to log the start of the function.
    logend : bool, default True
        Whether to log the end of the function.
    cls_log : bool, default False
        Whether the decorated function is a class method, that should be using self.log
    **kwargs
        Additional keyword arguments to pass to the `log` function.
    """

    # the decorator function inside needs yet another set of type variables
    # in essence, this decorator could be outside the outer function, apart from some arguments it uses
    # thus it is generic over the function it is decorating
    def decorator[TT, **PP](func: Callable[PP, TT]) -> Callable[PP, TT]:

        @functools.wraps(func)
        def wrapper(*func_args: PP.args, **func_kwargs: PP.kwargs) -> TT:
            func_name: str = getattr(func, "__name__", str(func))
            start_msg = f"Running {func_name}..." if start_message is None else start_message
            end_msg = f"Finished running {func_name} in {{:.2f}} s" if end_message is None else end_message

            log_fc: LogCallable
            if cls_log:
                if len(func_args) < 1 or not hasattr(func_args[0], "log"):
                    raise ValueError("Cannot use class logger unless on a method of a class with a 'log' attribute")

                cls_log_fc: object = func_args[0].log  # func_args[0] is self (or should be at least)
                if not callable(cls_log_fc):
                    raise TypeError("The 'log' attribute of the class is not callable, despite cls_log being True.")

                # there is a change the call signature does not match, but that will error later
                # and not realistic to type check statically
                # in principle one could use a runtime checkable protocol, but that is slow and imperfect
                log_fc = cast("LogCallable", cls_log_fc)
            else:
                log_fc = log

            if logstart:
                log_fc(start_msg, **kwargs)  # log start

            start_time = get_time()
            return_val = func(*func_args, **func_kwargs)
            end_time = get_time()
            if isinstance(end_msg, str):
                end_msg = end_msg.format(end_time - start_time)
            if logend:
                log_fc(end_msg, **kwargs)  # log completion

            return return_val

        return wrapper

    if callable(fc):  # directly used as decorator
        return decorator(fc)
    return decorator  # used as decorator factory


@overload
def logstart[TN, **PN](
    fc: None = None, /, *, message: str | None = ..., **kwargs: Unpack[LogKwargs]
) -> Callable[[Callable[PN, TN]], Callable[PN, TN]]: ...


@overload
def logstart[T, **P](
    fc: Callable[P, T], /, *, message: str | None = ..., **kwargs: Unpack[LogKwargs]
) -> Callable[P, T]: ...


def logstart[T, TN, **P, **PN](
    fc: Callable[P, T] | None = None,
    /,
    *,
    message: str | None = None,
    **kwargs: Unpack[LogKwargs],
) -> Callable[P, T] | Callable[[Callable[PN, TN]], Callable[PN, TN]]:
    """
    A decorator to log the start of a function.
    Essentially an alias for `logfunc` with `logstart=True`, `logend=False`, and `start_message`
    set to the provided message.
    """
    return logfunc(fc, start_message=message, end_message=None, logstart=True, logend=False, cls_log=False, **kwargs)


@overload
def logcompletion[TN, **PN](
    fc: None = None, /, *, message: str | None = ..., **kwargs: Unpack[LogKwargs]
) -> Callable[[Callable[PN, TN]], Callable[PN, TN]]: ...


@overload
def logcompletion[T, **P](
    fc: Callable[P, T], /, *, message: str | None = ..., **kwargs: Unpack[LogKwargs]
) -> Callable[P, T]: ...


def logcompletion[T, TN, **P, **PN](
    fc: Callable[P, T] | None = None,
    /,
    *,
    message: str | None = None,
    **kwargs: Unpack[LogKwargs],
) -> Callable[P, T] | Callable[[Callable[PN, TN]], Callable[PN, TN]]:
    """
    A decorator to log the completion of a function.
    Essentially an alias for `logfunc` with `logstart=False`, `logend=True`, and `end_message`
    set to the provided message.
    """
    return logfunc(fc, start_message=None, end_message=message, logstart=False, logend=True, cls_log=False, **kwargs)


class LogSuppressionContext:
    def __init__(self, suppress_above: int | None = None) -> None:
        self.suppress_above = suppress_above

    def __enter__(self) -> None:
        global _suppress_all_above  # noqa: PLW0603
        self.prev_suppress_above = _suppress_all_above
        _suppress_all_above = self.suppress_above

    def __exit__(self, *_: object) -> None:
        global _suppress_all_above  # noqa: PLW0603
        _suppress_all_above = self.prev_suppress_above


def suppress_logs() -> LogSuppressionContext:
    """
    Context manager to suppress log messages.
    """
    return LogSuppressionContext(suppress_above=WARNLEVEL)


def suppress_warnings() -> LogSuppressionContext:
    """
    Context manager to suppress warning (and log) messages.
    """
    return LogSuppressionContext(suppress_above=ERRORLEVEL)


def suppress_all() -> LogSuppressionContext:
    """
    Context manager to suppress all log messages.
    """
    return LogSuppressionContext(suppress_above=-1000)


class LogClass:
    """
    A parent class to allow classes to have logging methods that use an own log level and debug mode.

    A class inheriting from this class can use `self.log` and similar methods to use the own log level and debug mode.
    """

    __dict__: dict[str, object]

    _loglevel: int | None = None
    _file_loglevel: int | None = None
    _logfile: LogFile | None = None
    _debugmode: bool | None = None
    _default_logkwargs: LogKwargs | None = None
    default_dup_to_stdout: ClassVar[bool] = True
    _dup_to_stdout: bool = True  # only relevant if logfile is set

    def set_logfile(
        self,
        logfile: str | None = None,
        *,
        file_loglevel: int | None = None,
        log_to_stdout: bool | None = None,
        abs_path: bool = False,
        flush_interval: float | None = 30.0,
    ) -> None:
        """
        Set the logfile for this class. If a string is provided, it will be opened in append mode.
        If None is provided, the logfile will be set to None (no file logging).
        """
        if logfile is None:
            if self._logfile is not None:
                self._logfile.close()
            self._logfile = None
            self._file_loglevel = None
            if log_to_stdout is False:
                self.warn("Cannot turn off logging to stdout when logfile is None. Ignoring `log_to_stdout=False`.")
            return

        logfile_path = LOGFOLDER / logfile if not abs_path else logfile
        self._logfile = LogFile(fpath=logfile_path, encoding="utf-8", open_at_init=True, flush_interval=flush_interval)
        self._file_loglevel = file_loglevel

        log_to_stdout = log_to_stdout if log_to_stdout is not None else self.default_dup_to_stdout

        if not log_to_stdout:
            if (
                self._loglevel is not None
                and file_loglevel is None
                and (self._file_loglevel is None or self._file_loglevel < self._loglevel)
            ):
                # ensure file_loglevel is higher than loglevel if log_to_stdout is False
                self._file_loglevel = self._loglevel
            self.loglevel = ERRORLEVEL  # only log errors to stdout if logfile is set and log_to_stdout is False
            self._dup_to_stdout = False

    def _full_logkwargs(self, kwargs: LogKwargs) -> LogKwargs:
        """
        Get the full log kwargs for this class, including the class's log level and debug mode.
        """
        default_kwargs: LogKwargs = self._default_logkwargs or {}
        updated_kwargs: LogKwargs = {
            "loglevel": self.loglevel,
            "file_loglevel": self.file_loglevel,
            "extrafile": self._logfile,
            **default_kwargs,
            **kwargs,
        }
        return updated_kwargs

    def log(self, *messages: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message with the class's log level.
        See module `log` for more details.
        """
        log(*messages, **self._full_logkwargs(kwargs))

    def warn(self, *messages: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a warning message with the class's log level.
        See module `warn` for more details.
        """
        warn(*messages, **self._full_logkwargs(kwargs))

    def error(self, *messages: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log an error message with the class's log level.
        See module `error` for more details.
        """
        error(*messages, **self._full_logkwargs(kwargs))

    def debug(self, *messages: object, **kwargs: Unpack[DebugKwargs]) -> None:
        """
        Log a debug message with the class's debug mode.
        See module `debug` for more details.
        """
        updated_kwargs: DebugKwargs = {"debugmode": self.debugmode, **self._full_logkwargs(kwargs)}
        debug(*messages, **updated_kwargs)

    def logtime(self, start: float, message: str | None = None, **kwargs: Unpack[LogtimeKwargs]) -> float:
        """
        Log the time elapsed since `start` with the class's log level.
        See module `logtime` for more details.
        """
        return logtime(start, message, **self._full_logkwargs(kwargs))

    @property
    def loglevel(self) -> int:
        """
        The log level to use for this class. Setting it to `None` will use the global `LOGLEVEL`.
        """
        if self._loglevel is None:
            return LOGLEVEL
        return self._loglevel

    @loglevel.setter
    def loglevel(self, value: int | None) -> None:
        self._loglevel = value

    @property
    def file_loglevel(self) -> int:
        """
        The log level for printing to a file for this class.
        Setting it to `None` will use the class's `loglevel` if also printing to stdout,
        otherwise the global `LOGLEVEL`.
        Only relevant if a logfile argument is defined.
        """
        if self._file_loglevel is None:
            # if logging to stdout too, default is _loglevel, unless it is None,
            # then global FILE_LOGLEVEL if set, otherwise global LOGLEVEL
            if self._dup_to_stdout:
                return (
                    self._loglevel
                    if self._loglevel is not None
                    else (FILE_LOGLEVEL if FILE_LOGLEVEL is not None else LOGLEVEL)
                )
            # if not dupe logging to stdout, use default loglevel, i.e. global loglevel
            # cannot use self._loglevel as that will be set to error level
            return LOGLEVEL
        return self._file_loglevel

    @file_loglevel.setter
    def file_loglevel(self, value: int | None) -> None:
        self._file_loglevel = value

    @property
    def debugmode(self) -> bool:
        """
        The debug mode to use for this class. Setting it to `None` will use the global `DEBUGMODE`.
        """
        if self._debugmode is None:
            return DEBUGMODE
        return self._debugmode

    @debugmode.setter
    def debugmode(self, value: bool | None) -> None:
        self._debugmode = value

    @overload
    @staticmethod
    def logstart[TN, **PN](
        fc: None = None,
        /,
        *,
        message: str | None = None,
        **kwargs: Unpack[LogKwargs],
    ) -> Callable[[Callable[PN, TN]], Callable[PN, TN]]: ...

    @overload
    @staticmethod
    def logstart[T, **P](
        fc: Callable[P, T],
        /,
        *,
        message: str | None = None,
        **kwargs: Unpack[LogKwargs],
    ) -> Callable[P, T]: ...

    @staticmethod
    def logstart[T, TN, **P, **PN](
        fc: Callable[P, T] | None = None,
        /,
        *,
        message: str | None = None,
        **kwargs: Unpack[LogKwargs],
    ) -> Callable[P, T] | Callable[[Callable[PN, TN]], Callable[PN, TN]]:
        """
        A decorator to log the start of a function with the class's log level.
        See module `logstart` and `logfunc` for more details.
        """
        return logfunc(fc, start_message=message, end_message=None, logstart=True, logend=False, cls_log=True, **kwargs)

    @overload
    @staticmethod
    def logcompletion[TN, **PN](
        fc: None = None,
        /,
        *,
        message: str | None = None,
        **kwargs: Unpack[LogKwargs],
    ) -> Callable[[Callable[PN, TN]], Callable[PN, TN]]: ...

    @overload
    @staticmethod
    def logcompletion[T, **P](
        fc: Callable[P, T],
        /,
        *,
        message: str | None = None,
        **kwargs: Unpack[LogKwargs],
    ) -> Callable[P, T]: ...

    @staticmethod
    def logcompletion[T, TN, **P, **PN](
        fc: Callable[P, T] | None = None,
        /,
        *,
        message: str | None = None,
        **kwargs: Unpack[LogKwargs],
    ) -> Callable[P, T] | Callable[[Callable[PN, TN]], Callable[PN, TN]]:
        """
        A decorator to log the completion of a function with the class's log level.
        See module `logcompletion` and `logfunc` for more details.
        """
        return logfunc(fc, start_message=None, end_message=message, logstart=False, logend=True, cls_log=True, **kwargs)
