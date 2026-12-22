import gc
import time
import traceback
from collections import deque
from dataclasses import dataclass

import multiprocess as mp
import multiprocess.pool as mp_pool

from CFDCRN_KeroH2.util import config, logtools, python_tools

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol, final

    from CFDCRN_KeroH2.util.logtools import GlobalLogSettings

    class _AsyncResultLike[T = object](Protocol):
        def wait(self) -> None: ...

        def get(self) -> T: ...

        def ready(self) -> bool: ...

        def successful(self) -> bool: ...
else:

    def final(cls: type) -> type:
        return cls


# set start method to forkserver if available, else spawn
# this is the default for multiprocessing since 3.14, but for some reason
# multiprocess has not been updated and still uses fork on Linux
if "forkserver" in mp.get_all_start_methods():
    mp.set_start_method("forkserver", force=True)
else:
    mp.set_start_method("spawn", force=True)


class _CallableWithParams[RT]:
    def __init__[**PT](self, target: Callable[PT, RT], *args: PT.args, **kwargs: PT.kwargs) -> None:
        self.fc = target
        self._args = args
        self._kwargs = kwargs

        # for some reason assigning to type here is fine, but not within ParallelHandler._run_parallel body
        self.args_tup: tuple[object, ...] = args
        self.kw_dict: dict[str, object] = dict(kwargs)

    def call(self) -> RT:
        return self.fc(*self._args, **self._kwargs)


class Undaemonize:
    """Context Manager to resolve AssertionError: daemonic processes are not allowed to have children"""

    def __init__(self) -> None:
        self.p = mp.current_process()
        self.orig_daemon_value = self.p.daemon

    def __enter__(self) -> None:
        self.p.daemon = False

    def __exit__(self, *_: object) -> None:
        self.p.daemon = self.orig_daemon_value


@dataclass
class _QueuedProcess[RT]:
    target: _CallableWithParams[RT]
    callback: Callable[[RT], object] | None = None
    err_callback: Callable[[BaseException], None] | bool = True
    name: str | None = None
    running: bool = False  # whether the process is currently running (i.e. has been started in a pool)


class TerminatedJobError(RuntimeError):
    """Raised when a job is terminated before it finishes, and the user tries to get its result."""


class _AsyncResultWrap[T = object]:
    _success_b4_terminate: bool = False
    _errtoraise: BaseException | None = None
    _retvalue: T | None = None
    _async_result: _AsyncResultLike[T] | None

    # using asyncresultlike instead of asyncresult to show the class is covariant
    # for some reason mp_pool.AsyncResult is considered invariant (which is not true)
    def __init__(self, async_result: _AsyncResultLike[T]) -> None:
        self._async_result = async_result
        self._running = True

    def wait(self) -> None:
        # async result is only None if not running, so redudant check but needed for type checker
        if not self._running or self._async_result is None:
            return  # terminated, so no need to wait
        self._async_result.wait()

    def get(self) -> T | None:
        if self._errtoraise is not None:
            raise self._errtoraise
        # async result is only None if not running, so redudant check but needed for type checker
        if not self._running or self._async_result is None:
            return self._retvalue  # can be None if delres was called

        return self._async_result.get()

    def ready(self) -> bool:
        # async result is only None if not running, so redudant check but needed for type checker
        if not self._running or self._async_result is None:
            return True
        return self._async_result.ready()

    def successful(self) -> bool:
        # async result is only None if not running, so redudant check but needed for type checker
        if not self._running or self._async_result is None:
            return self._success_b4_terminate  # terminated, so return whether it finished before termination
        return self._async_result.successful()

    def terminate(self) -> None:
        """
        Mark job as terminated.

        This does not actually kill the job, but marks it as terminated so that it is no longer waited on.
        It is expected that this is called when the pool is terminated, so that the job is actually killed.
        """
        self._running = False
        if self._async_result is None:
            return  # already handled

        if self._async_result.ready():
            try:
                self._retvalue = self._async_result.get()  # store return value in case needed
                self._success_b4_terminate = True
            except BaseException as e:  # noqa: BLE001
                self._success_b4_terminate = False  # job failed so not successful
                self._errtoraise = e  # store exception to raise later if needed
        else:
            self._success_b4_terminate = False  # not finished before termination
            self._errtoraise = TerminatedJobError("Job was terminated before it finished.")

    def delres(self, err: BaseException | None = None) -> None:
        """
        Delete the underlying AsyncResult object to free up memory, keeping any errors but not the return value.

        This is useful for long-running jobs that have finished, to free up memory.

        Parameters
        ----------
        err : BaseException | None, optional
            An exception to store as the error to raise later if needed.
            If None, any known errors are unchanged.
        """
        if self._async_result is None:
            return  # already deleted

        self._async_result = None
        self._retvalue = None  # delete return value to free up memory

        # Success status/errors rely on them being passed
        # this is because this function is expected to be called in a callback, so still within the result obj
        # and obj cannot call .get or .succesful while it is still technically running
        if self._errtoraise is None and err is not None:
            self._errtoraise = err  # store exception to raise later if needed
            self._success_b4_terminate = False  # job failed so not successful
        else:
            self._success_b4_terminate = True  # mark as succesful, as result.succesful will no longer be available

        # make sure memory is actually freed, especially in case user code had some circular references
        # that could delay garbage collection
        gc.collect()


@final
class _NoValueSentinel:
    pass


class ParallelHandler:
    """
    Handler parallel processes using the multiprocessing module.
    Can run functions in parallel or serial, depending on the `run_parallel` flag.

    Parameters
    ----------
    run_parallel : bool, optional
        If True, run functions in parallel using multiprocessing.
        If False, run functions serially in the main process.
        If None, use the global config.RUN_PARALLEL flag.
    max_concurrent : int or None, optional
        The maximum number of concurrent processes to run in parallel.
        If None, there is no maximum. If not specified, defaults to the number of CPU cores.
    update_queue_interval : float, optional
        The interval in seconds to check for finished processes and update the queue.
        This is only relevant when running in parallel. If None, no updates are made.
        Generally, this is not necessary as the callback functions should handle the queue updates,
        but can be useful in case a user-specified callback function fails
    keep_results : bool, default False
        If True, keep the result objects even after the processes have finished.
        If False, delete the result objects after the processes have finished.
        This is useful to free up memory for memory-intensive tasks.
        In that case, the user should ensure an appropriate callback is setup to handle results.

    Attributes
    ----------
    processes : list[AsyncResultLike]
        List of AsyncResult objects for the processes that have been started.
        The list is empty if `run_parallel` is False.
    run_parallel : bool
        Flag indicating whether to run functions in parallel or serial.
    max_processes : int, optional
        The maximum number of processes to use for parallel execution.
    """

    def __init__(
        self,
        *,
        run_parallel: bool | None = None,
        max_concurrent: int | type[_NoValueSentinel] | None = _NoValueSentinel,
        update_queue_interval: float | None = 1.0,
        keep_results: bool = False,
    ) -> None:
        self.processes: list[tuple[mp_pool.Pool, _AsyncResultWrap, str | None]] = []
        self.run_parallel = run_parallel if run_parallel is not None else config.RUN_PARALLEL
        self.max_concurrent = max_concurrent if max_concurrent is not _NoValueSentinel else config.MAX_PROCESSES

        self._process_queue: deque[_QueuedProcess[object]] = deque()
        self._active_processes: dict[mp_pool.Pool, _AsyncResultWrap] = {}

        self._usercallback_errors: list[tuple[Exception, int, str | None]] = []
        self._usererrcallback_errors: list[tuple[Exception, int, str | None]] = []

        self._keep_results = keep_results

        if update_queue_interval is not None:
            self._update_queue_runner = python_tools.RunPeriodically(
                self._run_from_queue, interval=update_queue_interval, use_weakref=True
            )

    def run[RT](
        self,
        target: Callable[[], RT] | _CallableWithParams[RT],
        *,
        callback: Callable[[RT], object] | None = None,
        err_callback: Callable[[BaseException], None] | bool = True,
        name: str | None = None,
        block_until_started: bool = False,
        check_start_interval: float = 1.0,
    ) -> None:
        """
        Run a target function in parallel or serial, depending on the `run_parallel` flag.

        Parameters
        ----------
        target : () -> object | _CallableWithParams
            The target function to run. Can be a callable with no parameters or a _CallableWithParams instance.
            To create a _CallableWithParams instance, use the `with_params` static method of this class.
        callback : (object) -> object | None, optional
            A callback function to be called with the result of the target function, within the main process
            (not the worker process).
            The callback function must accept a single argument, which is the result of the target function.
            If None, no callback is called.
        err_callback : (BaseException) -> None | bool, default True
            A callback function to be called if the target function raises an exception, within the main process.
            The callback function must accept a single argument, which is the exception raised by the target function.
            If True, the exception is logged using logtools.error. If False, the exception is ignored.
        name : str | None, optional
            A name for the process, used for logging and error messages. If None, no name is used.
        block_until_started : bool, default False
            If True, block the main process until the target function has started running in a worker process.
            This may take a while if the maximum number of concurrent processes has been reached
            and the target function is queued.
        check_start_interval : float, default 1.0
            The interval in seconds to check if the target function has started running in a worker process.
            Setting it too small may consume unwanted resources. A value around 1s is generally acceptable.

        Returns
        -------
        AsyncResult, int
            A tuple containing the AsyncResult object and the index of the process in the processes list
        """
        if not isinstance(target, _CallableWithParams):
            target = _CallableWithParams(target)

        if self.run_parallel:
            qp = self._queue_parallel(target=target, callback=callback, err_callback=err_callback, name=name)
            if block_until_started:
                while not qp.running:  # finish while loop once running => stop blocking
                    time.sleep(check_start_interval)  # wait until checking again
        else:
            self._run_serial(target=target, callback=callback, err_callback=err_callback, name=name)

    @staticmethod
    def _initalizer_args() -> tuple[GlobalLogSettings, dict[str, object]]:
        return logtools.curr_settings(), config.curr_config()

    @staticmethod
    def _initalizer(logtools_settings: GlobalLogSettings, config_settings: dict[str, object]) -> None:
        logtools.set_settings(logtools_settings)
        config.set_config(**config_settings)

    def _get_pool(self) -> mp_pool.Pool:
        with Undaemonize():
            pool: mp_pool.Pool = mp_pool.Pool(
                processes=1, initializer=self._initalizer, initargs=self._initalizer_args()
            )
        return pool

    def _curr_running(self, *, update: bool = True) -> int:
        if update:
            for pool, process in self._active_processes.items():
                if process.ready():
                    # job is already finished so no need to separately mark as terminated
                    pool.terminate()  # no longer needed, can kill it here
                    del self._active_processes[pool]

        return len(self._active_processes)

    @staticmethod
    def _log_error(
        err: BaseException, idx: int, name: str | None = None, errmsg_inittxt: str = "Error in process"
    ) -> str:
        name_part = f" ({name})" if name else ""
        logtools.error(f"{errmsg_inittxt} {idx}{name_part}", blank_line_after=False)
        logtools.error(*traceback.format_exception(err), blank_line_before=False)

        return name_part

    def _handle_finished(self, pool: mp_pool.Pool, idx: int, err: BaseException | None = None) -> None:
        # job is already finished so no need to separately mark as terminated
        pool.terminate()  # we only use the pool once, can kill it here
        if pool in self._active_processes:
            del self._active_processes[pool]  # no longer active
        self._run_from_queue()  # run next process in queue if possible

        if not self._keep_results:
            # delete result to free up memory
            self.processes[idx][1].delres(err=err)

    def _callback_func[RT](
        self, pool: mp_pool.Pool, idx: int, name: str | None = None, user_callback: Callable[[RT], object] | None = None
    ) -> Callable[[RT], None]:
        def cb_fc(result: RT) -> None:
            self._handle_finished(pool, idx)
            if user_callback is not None:
                try:
                    user_callback(result)
                except Exception as e:  # noqa: BLE001
                    self._usercallback_errors.append((e, idx, name))
                    self._log_error(e, idx, name, errmsg_inittxt="Error in user callback for process")

        return cb_fc

    def _err_callback_func(
        self,
        *,
        pool: mp_pool.Pool,
        idx: int,
        name: str | None = None,
        user_callback: Callable[[BaseException], None] | bool = True,
    ) -> Callable[[BaseException], None]:
        def err_cb(err: BaseException) -> None:
            # even if callback is False, still need to handle the finished process
            self._handle_finished(pool, idx, err=err)

            if callable(user_callback):
                try:
                    user_callback(err)
                except Exception as e:  # noqa: BLE001
                    self._usererrcallback_errors.append((e, idx, name))
                    self._log_error(e, idx, name, errmsg_inittxt="Error in user-defined error callback for process")
            elif user_callback:  # i.e. if it is True
                self._log_error(err, idx, name)

        return err_cb

    def _queue_parallel[RT](
        self,
        *,
        target: _CallableWithParams[RT],
        callback: Callable[[RT], object] | None = None,
        err_callback: Callable[[BaseException], None] | bool = True,
        name: str | None = None,
    ) -> _QueuedProcess[RT]:
        # QueuedProcess is generic (and invariant), and _process_queue is a deque of QueuedProcess
        # Thus type checker complains about target/callback not matching generic type (object)
        # could use any but in strict mode that causes too many errors
        # I wish there was some "unknown" value that any could match in generic,
        # but that unlike Any did not assume it can go anywhere and thus avoids weird bug
        qp = _QueuedProcess(target=target, callback=callback, err_callback=err_callback, name=name)
        self._process_queue.append(qp)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        self._run_from_queue()  # run if possible

        return qp

    def _run_from_queue(self) -> None:
        while self._process_queue and (self.max_concurrent is None or self._curr_running() < self.max_concurrent):
            qp = self._process_queue.popleft()
            qp.running = True
            self._run_pool(target=qp.target, callback=qp.callback, err_callback=qp.err_callback, name=qp.name)

    def _run_pool[RT](
        self,
        *,
        target: _CallableWithParams[RT],
        callback: Callable[[RT], object] | None = None,
        err_callback: Callable[[BaseException], None] | bool = True,
        name: str | None = None,
    ) -> None:
        # use a pool to be able to get return value from process
        pool = self._get_pool()
        idx = len(self.processes)

        callback = self._callback_func(pool=pool, idx=idx, name=name, user_callback=callback)
        err_callback = self._err_callback_func(pool=pool, idx=idx, name=name, user_callback=err_callback)
        async_res = _AsyncResultWrap(
            pool.apply_async(
                target.fc, args=target.args_tup, kwds=target.kw_dict, callback=callback, error_callback=err_callback
            )
        )

        self._active_processes[pool] = async_res
        self.processes.append((pool, async_res, name))

    def _run_serial[RT](
        self,
        *,
        target: _CallableWithParams[RT],
        callback: Callable[[RT], object] | None = None,
        err_callback: Callable[[BaseException], None] | bool = True,
        name: str | None = None,
    ) -> None:
        try:
            result = target.call()
        except BaseException as e:
            if callable(err_callback):
                err_callback(e)
            elif err_callback:
                self._log_error(e, -1, name)
            raise

        if callback:
            callback(result)

    @staticmethod
    def with_params[RT, **PT](
        target: Callable[PT, RT], /, *args: PT.args, **kwargs: PT.kwargs
    ) -> _CallableWithParams[RT]:
        """
        Create a _CallableWithParams instance that wraps a target function and its parameters.

        Parameters
        ----------
        target : callable
            The target function to wrap.
        *args
            Positional arguments to pass to the target function.
        **kwargs
            Keyword arguments to pass to the target function.

        Returns
        -------
        _CallableWithParams
            An instance of _CallableWithParams that wraps the target function and its parameters.
            Can be directly used with the `run` method of this class.
        """
        return _CallableWithParams(target, *args, **kwargs)

    def await_all(
        self, *, raise_errors: bool = False, log_errors: bool = True
    ) -> tuple[bool, list[tuple[int, Exception]]]:
        """
        Block the main process until all processes have finished.

        Parameters
        ----------
        raise_errors : bool, default False
            If True, raise an exception if any of the processes failed.
            If False, returns any exceptions from the processes but does not raise them.
        log_errors : bool, default True
            If True, log any errors that occur in the processes.
            Ignored (always logs) if `raise_errors` is True.
        """
        successful = True
        exceptions = []
        for i, (pool, process, name) in enumerate(self.processes):
            process.wait()
            if not process.successful():
                successful = False
                try:
                    process.get()  # will raise the exception
                except Exception as e:
                    exceptions.append((i, e))
                    if log_errors or raise_errors:
                        name_part = self._log_error(e, i, name)
                        if raise_errors:
                            self.terminate()
                            raise RuntimeError(f"A parallel process{name_part} failed. See logs for details.") from e
            pool.close()

        if self._usercallback_errors:
            successful = False
            for err, i, name in self._usercallback_errors:
                exceptions.append((i, err))
                if log_errors or raise_errors:
                    name_part = self._log_error(err, i, name, errmsg_inittxt="Error in user callback for process")
                    if raise_errors:
                        err_msg = (
                            f"The user-defined callback for parallel process{name_part} failed. See logs for details."
                        )
                        raise RuntimeError(err_msg) from err

        if self._usererrcallback_errors:
            successful = False
            for err, i, name in self._usererrcallback_errors:
                exceptions.append((i, err))
                if log_errors or raise_errors:
                    name_part = self._log_error(
                        err, i, name, errmsg_inittxt="Error in user-defined error callback for process"
                    )
                    if raise_errors:
                        err_msg = (
                            f"The user-defined error callback for parallel process{name_part} failed "
                            "when handling an error for that process. See logs for details."
                        )
                        raise RuntimeError(err_msg) from err

        return successful, exceptions

    def closejoin(self) -> None:
        """Close the pool of processes and wait for them to finish."""
        for pool, _, _ in self.processes:
            pool.close()
            pool.join()

    def terminate(self) -> None:
        """Terminate the pool of processes."""
        for pool, asyncres, _ in self.processes:
            pool.terminate()
            asyncres.terminate()  # mark the job as terminated so that it does not wait for it
            pool.join()

    def __del__(self) -> None:
        self.terminate()
        self._update_queue_runner.stop()  # stop the periodic runner if it was started
