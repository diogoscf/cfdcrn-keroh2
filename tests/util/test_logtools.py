import datetime as dt
import random
import string
import time

import pytest
from colorama import Fore, Style

from CFDCRN_KeroH2.util import logtools


def rand_str(N):
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=N))


class TestClass_Log(logtools.LogClass):
    pass


class TestClass_NoInherit:
    @logtools.LogClass.logstart
    def trylog(self):
        pass


class TestClass_LogNotCallable:
    @logtools.LogClass.logstart
    def trylog(self):
        pass

    log = "not callable"


class TestClass_LogStart(logtools.LogClass):
    @logtools.LogClass.logstart
    def a(self):
        pass

    @logtools.LogClass.logstart(message="test b")
    def b(self):
        pass


class TestClass_LogCompletion(logtools.LogClass):
    @logtools.LogClass.logcompletion
    def a(self):
        pass

    @logtools.LogClass.logcompletion(message="test b in {:.2f}s")
    def b(self):
        pass

    @logtools.LogClass.logcompletion(message="test c in {:.0f}s")
    def c(self):
        time.sleep(1)


def expected_formatted(msg, msgtype="INFO"):
    return f"[{msgtype}] [{dt.datetime.now(tz=dt.UTC).astimezone().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"


def test_logclass(capfd):
    foo = TestClass_Log()
    assert foo.loglevel == 1  # setting default loglevel

    foo.log(msg := "Hello world")
    out, _ = capfd.readouterr()
    assert out == expected_formatted(msg)

    foo.log("Hello world", level=3)
    out, _ = capfd.readouterr()
    assert not out

    foo.log(msg := "Hello world", override_prepend=True)
    out, _ = capfd.readouterr()
    assert out == msg + "\n"

    foo.log(msg := "Hello world", msgtype="ERROR")
    out, _ = capfd.readouterr()
    assert out == expected_formatted(msg, "ERROR")

    foo.loglevel = 4
    foo.log(msg := "Hello world", level=3)
    out, _ = capfd.readouterr()
    assert out == expected_formatted(msg)

    t = time.perf_counter()
    foo.logtime(t)
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Time elapsed: 0.00s")

    with pytest.raises(AttributeError):
        foo.abc

    foo.warn("xyz")
    out, err = capfd.readouterr()
    assert not out
    assert err == Fore.YELLOW + expected_formatted("xyz" + Style.RESET_ALL, "WARNING")

    foo.error("cba")
    out, err = capfd.readouterr()
    assert not out
    assert err == "\n" + Fore.RED + expected_formatted("cba" + Style.RESET_ALL, "ERROR") + "\n"

    foo.debugmode = True
    foo.debug("abc")
    out, _ = capfd.readouterr()
    assert out == "[DEBUG] abc\n"

    foo.debugmode = False
    foo.debug("abc")
    out, _ = capfd.readouterr()
    assert not out

    foo.debugmode = None  # None means use global value
    logtools.DEBUGMODE = True
    foo.debug("def")
    out, _ = capfd.readouterr()
    assert out == "[DEBUG] def\n"

    logtools.DEBUGMODE = False
    foo.debug("def")
    out, _ = capfd.readouterr()
    assert not out

    bar = TestClass_NoInherit()
    with pytest.raises(ValueError, match="Cannot use class logger unless on a method of a class with a 'log' attr"):
        bar.trylog()

    bar2 = TestClass_LogNotCallable()
    with pytest.raises(TypeError, match="The 'log' attribute of the class is not callable, despite cls_log being True"):
        bar2.trylog()


def test_logstart(capfd):
    foo = TestClass_LogStart()
    foo.a()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Running a...")

    foo.b()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("test b")


def test_logcompletion(capfd):
    foo = TestClass_LogCompletion()
    foo.a()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Finished running a in 0.00 s")

    foo.b()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("test b in 0.00s")

    foo.c()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("test c in 1s")


def test_base_log(capfd):
    logtools.log("abc")
    out, _ = capfd.readouterr()
    assert out == expected_formatted("abc")

    logtools.log()
    out, _ = capfd.readouterr()
    assert out == "\n"

    logtools.log(" \n ")
    out, _ = capfd.readouterr()
    assert out == " \n " + "\n"

    logtools.log(" \n ", override_prepend=False)
    out, _ = capfd.readouterr()
    assert out == expected_formatted(" \n ")

    logtools.log(1, 2, 3)
    out, _ = capfd.readouterr()
    assert out == expected_formatted("1 2 3")

    logtools.log(1, 2, 3, override_prepend=True)
    out, _ = capfd.readouterr()
    assert out == "1 2 3" + "\n"

    logtools.log("abc", colour="green")
    out, _ = capfd.readouterr()
    assert out == Fore.GREEN + expected_formatted("abc" + Style.RESET_ALL)

    logtools.log("abc", colour="dsgs")
    out, _ = capfd.readouterr()
    assert out == expected_formatted("abc" + Style.RESET_ALL)


def test_warn_error(capfd):
    logtools.warn("abc")
    out, err = capfd.readouterr()
    assert not out
    assert err == Fore.YELLOW + expected_formatted("abc" + Style.RESET_ALL, "WARNING")

    logtools.error("abc")
    out, err = capfd.readouterr()
    assert not out
    assert err == "\n" + Fore.RED + expected_formatted("abc" + Style.RESET_ALL, "ERROR") + "\n"


def test_warn_maxrepeats(capfd):
    # no max repeat
    reps = 100
    for _ in range(reps):
        logtools.warn("msg_1")
    out, err = capfd.readouterr()
    assert not out
    assert err == (Fore.YELLOW + expected_formatted("msg_1" + Style.RESET_ALL, "WARNING")) * reps

    # no extra msg
    maxreps = 3
    for _ in range(100):
        logtools.warn("msg_2", maxrepeats=maxreps, extra_msg_on_lim=None)

    expected_out = (Fore.YELLOW + expected_formatted("msg_2" + Style.RESET_ALL, "WARNING")) * maxreps
    out, err = capfd.readouterr()
    assert not out
    assert err == expected_out

    # with extra msg
    def maxreps_msg(mreps):
        return f"This warning has been issued {mreps} times. It will not be issued again."

    maxreps = 7

    for _ in range(100):
        logtools.warn("msg_3", maxrepeats=maxreps, extra_msg_on_lim="x")
    expected_out = (Fore.YELLOW + expected_formatted("msg_3" + Style.RESET_ALL, "WARNING")) * maxreps
    out, err = capfd.readouterr()
    assert not out
    assert err == expected_out + Fore.YELLOW + expected_formatted("x" + Style.RESET_ALL, "WARNING")

    for _ in range(maxreps):
        logtools.warn("msg_4", maxrepeats=maxreps, extra_msg_on_lim="x")
    expected_out = (Fore.YELLOW + expected_formatted("msg_4" + Style.RESET_ALL, "WARNING")) * maxreps
    out, err = capfd.readouterr()
    assert not out
    # extra prints already when the max count if hit
    assert err == expected_out + Fore.YELLOW + expected_formatted("x" + Style.RESET_ALL, "WARNING")

    # default extra msg
    maxreps = 5
    for _ in range(100):
        logtools.warn("msg_5", maxrepeats=maxreps)
    expected_out = (Fore.YELLOW + expected_formatted("msg_5" + Style.RESET_ALL, "WARNING")) * maxreps
    out, err = capfd.readouterr()
    assert not out
    assert err == expected_out + Fore.YELLOW + expected_formatted(maxreps_msg(maxreps) + Style.RESET_ALL, "WARNING")

    # custom with formatting
    maxreps = 4
    for _ in range(100):
        logtools.warn("msg_6", maxrepeats=maxreps, extra_msg_on_lim=f"x {maxreps} y")
    expected_out = (Fore.YELLOW + expected_formatted("msg_6" + Style.RESET_ALL, "WARNING")) * maxreps
    out, err = capfd.readouterr()
    assert not out
    assert err == expected_out + Fore.YELLOW + expected_formatted(f"x {maxreps} y" + Style.RESET_ALL, "WARNING")

    # test with hashval
    maxreps = 8
    for _ in range(100):
        logtools.warn(rand_str(10), maxrepeats=maxreps, hashval="hashval_1")

    out, err = capfd.readouterr()
    err_lines = err.splitlines()
    assert not out
    assert len(err_lines) == maxreps + 1  # each line has a newline, plus the last one
    assert err_lines[-1] + "\n" == Fore.YELLOW + expected_formatted(maxreps_msg(maxreps) + Style.RESET_ALL, "WARNING")

    # and using hashval for non-hashable messages
    maxreps = 6
    for _ in range(100):
        logtools.warn(["msg_7"], maxrepeats=maxreps, hashval="hashval_2")
    expected_out = (Fore.YELLOW + expected_formatted("['msg_7']" + Style.RESET_ALL, "WARNING")) * maxreps
    out, err = capfd.readouterr()
    assert not out
    assert err == expected_out + Fore.YELLOW + expected_formatted(maxreps_msg(maxreps) + Style.RESET_ALL, "WARNING")

    # and lastly, an error is raised if a non-hashable message is used without a hashval
    with pytest.raises(TypeError):
        logtools.warn(["msg_8"], maxrepeats=3)


def test_debuglog(capfd):
    logtools.DEBUGMODE = True
    logtools.debug("abc")
    out, _ = capfd.readouterr()
    assert out == "[DEBUG] abc\n"

    logtools.debug("abc", 1)
    out, _ = capfd.readouterr()
    assert out == "[DEBUG] abc 1\n"

    logtools.DEBUGMODE = False
    logtools.debug("abc")
    out, _ = capfd.readouterr()
    assert not out


@logtools.logfunc
def wrapped_fc():
    pass


@logtools.logfunc(logstart=False)
def wrapped_fc2():
    pass


@logtools.logfunc(logend=False)
def wrapped_fc3():
    pass


@logtools.logfunc(logstart=False, logend=False)
def wrapped_fc4():
    pass


@logtools.logfunc(start_message="fc_msg", end_message="fc_msg2")
def wrapped_fc_msg():
    pass


@logtools.logstart
def wrapped_fc_logstart():
    pass


@logtools.logstart(message="logstart2")
def wrapped_fc_logstart2():
    pass


@logtools.logcompletion
def wrapped_fc_logcompletion():
    pass


@logtools.logcompletion(message="logcompletion2 {:.1f}")
def wrapped_fc_logcompletion2():
    pass


@logtools.logstart(msgtype="ABC")
def wrapped_fc_logstart_args():
    pass


def test_fc_log(capfd):
    wrapped_fc()
    out, _ = capfd.readouterr()
    lstart = expected_formatted("Running wrapped_fc...")
    lend = expected_formatted("Finished running wrapped_fc in 0.00 s")
    assert out == lstart + lend

    wrapped_fc2()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Finished running wrapped_fc2 in 0.00 s")

    wrapped_fc3()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Running wrapped_fc3...")

    wrapped_fc4()
    out, _ = capfd.readouterr()
    assert not out

    wrapped_fc_msg()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("fc_msg") + expected_formatted("fc_msg2")

    wrapped_fc_logstart()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Running wrapped_fc_logstart...")

    wrapped_fc_logcompletion()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Finished running wrapped_fc_logcompletion in 0.00 s")

    wrapped_fc_logstart2()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("logstart2")

    wrapped_fc_logcompletion2()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("logcompletion2 0.0")

    wrapped_fc_logstart_args()
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Running wrapped_fc_logstart_args...", msgtype="ABC")


def test_logtime(capfd):
    t_s = time.perf_counter()
    logtools.logtime(t_s)
    out, _ = capfd.readouterr()
    assert out == expected_formatted("Time elapsed: 0.00s")

    t_s = time.perf_counter()
    logtools.logtime(t_s, "test in {:.2f}s")
    out, _ = capfd.readouterr()
    assert out == expected_formatted("test in 0.00s")

    # Add time if there is no placeholder
    t_s = time.perf_counter()
    logtools.logtime(t_s, "forgot placeholder")
    out, _ = capfd.readouterr()
    assert out == expected_formatted("forgot placeholder (0.00s)")

    # ... unless no_add_time is True
    t_s = time.perf_counter()
    logtools.logtime(t_s, "forgot placeholder", no_add_time=True)
    out, _ = capfd.readouterr()
    assert out == expected_formatted("forgot placeholder")

    t_s = time.perf_counter()
    time.sleep(0.5)
    t_new = logtools.logtime(t_s, "test in {:.1f}s")
    out, _ = capfd.readouterr()
    assert out == expected_formatted("test in 0.5s")
    assert t_new - t_s == pytest.approx(0.5, rel=0.1)

    t_s = time.perf_counter()
    logtools.logtime(t_s, logtype="warn", message="test in {:.2f}s")
    out, err = capfd.readouterr()
    assert not out
    assert err == Fore.YELLOW + expected_formatted("test in 0.00s" + Style.RESET_ALL, "WARNING")

    t_s = time.perf_counter()
    logtools.logtime(t_s, logtype="error", message="test2 in {:.2f}s")
    out, err = capfd.readouterr()
    assert not out
    assert err == "\n" + Fore.RED + expected_formatted("test2 in 0.00s" + Style.RESET_ALL, "ERROR") + "\n"


def test_get_time():
    curr = time.perf_counter()
    assert logtools.get_time() == pytest.approx(curr, rel=0.01)
