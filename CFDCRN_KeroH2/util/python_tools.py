from __future__ import annotations

import functools
import itertools
import os
import pathlib
import threading
import time
import types
import warnings
import weakref
from collections.abc import Iterable, Mapping
from typing import cast, final, overload, override  # overload/override needed at runtime

import cachetools
import cachetools.keys
import lazy_object_proxy
from frozendict import frozendict  # replace with built-in when available (Python 3.15)
from line_profiler import profile

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Hashable,
        ItemsView,
        Iterator,
        KeysView,
        Sequence,
        ValuesView,
    )

type AcceptableArgs = Hashable | dict[Hashable, Hashable]


def hashkey_freezeargs(*args: AcceptableArgs, **kwargs: AcceptableArgs) -> tuple[Hashable, ...]:
    frozen_args = (frozendict(arg) if isinstance(arg, dict) else arg for arg in args)
    frozen_kwargs = {k: frozendict(v) if isinstance(v, dict) else v for k, v in kwargs.items()}

    return cachetools.keys.hashkey(*frozen_args, **frozen_kwargs)


def freezecache[T, **P](func: Callable[P, T]) -> Callable[P, T]:
    """
    A decorator that applies both freezeargs and cache to a function.
    """
    cache: cachetools.LRUCache[Hashable, T] = cachetools.LRUCache(maxsize=1024 * 64)
    return cachetools.cached(cache, key=hashkey_freezeargs)(func)


# Just using functools.(lru_)cache destroys the function signature (https://github.com/python/typeshed/issues/11280)
# The problem relates to some edge cases where it does not know the new signature
# This function preserves the signature for those functions where nothing changes
# this is just a helper for cache_keepsignature that can also be called directly (i.e. not as a decorator factory)
def _typed_lru_cache[T, **P](maxsize: int | None = 1024) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    A typed version of functools.lru_cache that preserves the function signature for type checking.
    """
    return cast("Callable[[Callable[P, T]], Callable[P, T]]", functools.lru_cache(maxsize=maxsize))


@overload
def cache_keepsignature[T, **P](fc: Callable[P, T] = ..., /, *, maxsize: int | None = ...) -> Callable[P, T]: ...
@overload
def cache_keepsignature[TN, **PN](
    fc: None = ..., /, *, maxsize: int | None = ...
) -> Callable[[Callable[PN, TN]], Callable[PN, TN]]: ...
# note the use of T/P and TN/PN
# this is because T/P refers to the type of a supplied function, so would return a callable with the same signature
# meanwhile TN/PN refers to the type of a function that is not yet supplied (decorator factory) -> unrelated to T/P
# so the return is a callable that takes a function with signature PN/TN and returns a callable with the same signature
def cache_keepsignature[T, TN, **P, **PN](
    fc: Callable[P, T] | None = None, /, *, maxsize: int | None = 1024
) -> Callable[P, T] | Callable[[Callable[PN, TN]], Callable[PN, TN]]:
    decorator = _typed_lru_cache(maxsize=maxsize)
    if callable(fc):  # directly used as decorator
        return decorator(fc)
    return decorator  # used as decorator factory


# Similar to above, except that the problem is just an untyped decorator (Callable rather than Callable[P, T])
# so can just assign to a variable of the correct type to fix the typing issue
# note that this is already fixed in the source code, but not yet released
# so can be removed when the next version of line_profiler is released
def profile_keepsignature[T, **P](func: Callable[P, T]) -> Callable[P, T]:
    profiled_func: Callable[P, T] = profile(func)
    return profiled_func


class CachedPropertyAtComplete[Instance, Value]:
    """
    Cache a property value once a specified attribute is set to True.

    Parameters
    ----------
    method : class method
        The method to be wrapped as a property.
    completed_attr : str, default "completed"
        The name of the attribute to check for completion.

    Notes
    -----
    This decorator is useful for properties that are expensive to compute but should only be cached
    once a certain condition is met.

    The property will be computed every time until the specified attribute is set to True,
    after which the computed value will be cached. This cache is performed by directly setting an attribute on the
    instance with the same name as the property.
    Note that this means that the caching is irreversible, and the property will not be recomputed
    even if the specified attribute is later set to False. This behaviour is chosen as it avoids memory leaks, and
    because it is more efficient to store the value directly rather than calling a descriptor every time.
    """

    def __init__(self, method: Callable[[Instance], Value], completed_attr: str = "completed"):
        self.method = method
        self.completed_attr = completed_attr
        if not hasattr(method, "__name__") or not isinstance(method.__name__, str):
            raise ValueError("Method must have a (str) __name__ attribute")

        self.__doc__ = method.__doc__
        self.__name__ = method.__name__  # useful both for the cache at complete behaviour and for name access

    @overload
    def __get__(self, instance: None, _: object) -> CachedPropertyAtComplete[Instance, Value]: ...
    @overload
    def __get__(self, instance: Instance, _: object) -> Value: ...

    def __get__(self, instance: Instance | None, _: object) -> Value | CachedPropertyAtComplete[Instance, Value]:
        if instance is None:
            return self  # Return the property object itself when accessed through the class

        res = self.method(instance)
        operations_completed: bool = getattr(instance, self.completed_attr, False)
        if operations_completed:
            setattr(instance, self.__name__, res)
        return res


@overload
def cachedproperty_at_complete[Instance, Value](
    fc: None = None, /, *, completed_attr: str = ...
) -> Callable[[Callable[[Instance], Value]], CachedPropertyAtComplete[Instance, Value]]: ...


@overload
def cachedproperty_at_complete[Instance, Value](
    fc: Callable[[Instance], Value], /, *, completed_attr: str = ...
) -> CachedPropertyAtComplete[Instance, Value]: ...


def cachedproperty_at_complete[Instance, Value](
    fc: Callable[[Instance], Value] | None = None, /, *, completed_attr: str = "completed"
) -> (
    CachedPropertyAtComplete[Instance, Value]
    | Callable[[Callable[[Instance], Value]], CachedPropertyAtComplete[Instance, Value]]
):
    """
    Decorator for class properties that caches once an attribute is set to True.

    Parameters
    ----------
    fc : Callable, optional
        The function to be wrapped. (Automatically passed by decorator if used directly.)
    completed_attr : str, default "completed"
        The name of the attribute to check for completion.
    """

    if callable(fc):
        return CachedPropertyAtComplete(fc, completed_attr=completed_attr)
    return lambda fc: CachedPropertyAtComplete(fc, completed_attr=completed_attr)


# this decorator class may lead to memory leaks if one is not careful!
class OverwriteableProperty[Instance: Hashable, Value]:
    def __init__(self, method: Callable[[Instance], Value]):
        self.method = method
        self.__doc__ = method.__doc__

        self.overwrite_store: dict[Instance, Value] = {}  # store the values for each instance

    @overload
    def __get__(self, instance: None, _: object) -> OverwriteableProperty[Instance, Value]: ...
    @overload
    def __get__(self, instance: Instance, _: object) -> Value: ...

    def __get__(self, instance: Instance | None, _: object) -> Value | OverwriteableProperty[Instance, Value]:
        if instance is None:
            return self  # Return the property object itself when accessed through the class
        if instance in self.overwrite_store:
            return self.overwrite_store[instance]

        return self.method(instance)

    def __set__(self, instance: Instance, value: Value) -> None:
        self.overwrite_store[instance] = value

    def __delete__(self, instance: Instance) -> None:
        # after deleting, the property will revert to its original behavior (i.e., calling the method)
        if instance in self.overwrite_store:
            del self.overwrite_store[instance]


overwriteable_property = OverwriteableProperty  # convenient alias


# Turn the key into a frozenset to make it hashable + use key in missing function
# Not an extension of defaultdict because we want to use the key in the default_factory function
# Also that would require accepting kwargs at __init__, but that gives keys of string, which are the wrong type
class freezekeydefaultdict[IterT: Iterable[Hashable], ValueT]:
    def __init__(
        self,
        default_factory: Callable[[IterT], ValueT],
        init_val: Iterable[tuple[frozenset[Hashable], ValueT]] | Mapping[frozenset[Hashable], ValueT] = (),
    ):
        self.default_factory = default_factory
        self.stored_dict: dict[frozenset[Hashable], ValueT] = dict(init_val)

    # we cannot use __missing__ as otherwise, the dict would call __missing__(frozenset(key)) which we do not want
    @profile_keepsignature
    def _missing(self, key: IterT, frozen_key: frozenset[Hashable]) -> ValueT:
        val = self.default_factory(key)  # default factory is run on non-frozen key
        self.stored_dict[frozen_key] = val
        return val

    @profile_keepsignature
    def __getitem__(self, key: IterT) -> ValueT:
        item: ValueT
        frozen_key = frozenset(key)
        try:
            item = self.stored_dict[frozen_key]
        except KeyError:
            item = self._missing(key, frozen_key)
        return item

    def __setitem__(self, key: IterT, value: ValueT) -> None:
        self.stored_dict[frozenset(key)] = value

    def __getattr__(self, name: str) -> object:
        val: object = getattr(self.stored_dict, name)
        return val


# inspired by https://treyhunner.com/2019/04/why-you-shouldnt-inherit-from-list-and-dict-in-python
# typing logic means BidirMap[A] has keys and values of type A (i.e. pairs A <-> A, full type is BidirMap[A, A])
# while BidirMap[A, B] has pairs with type A <-> B
class BidirMap[K: Hashable, V: Hashable = K]:
    """
    Bi-directional mapping.

    Key-value pairs are stored in both directions, so that one can look up a key by its value and vice versa.
    Note that this means that both keys and values must be unique and hashable.
    """

    # because of how .get is typed, not assigneable to Mapping => need to show that BidirMap is a valid input type
    # Writing BidirMap[X,Y] and init'ing with Mapping[Y,X] would be valid,
    # but allowing that makes type inference more difficult (pretty much always forced to specify types), so not allowed
    def __init__(self, init_map: Mapping[K, V] | BidirMap[K, V] | None = None):
        self.data: dict[K | V, V | K] = {}
        if init_map is None:
            return

        for key, value in init_map.items():
            # Duplicate values not allowed, but OK to also directly supply the reverse
            if (value in self.data and self.data[value] != key) or (key in self.data and self.data[key] != value):
                raise ValueError(f"Duplicate key / value found: {value}")
            self.data[key] = value  # add forward
            self.data[value] = key  # add reverse

    def __delitem__(self, key: K | V) -> None:
        self.pop(key)  # remove both key and value from the dict

    @overload
    def __setitem__(self, key: K, item: V) -> None: ...
    @overload
    def __setitem__(self, key: V, item: K) -> None: ...
    def __setitem__(self, key: K | V, item: K | V) -> None:
        # overwrite current self[item]
        if key in self:
            del self[self[key]]
        if item in self:
            del self[item]

        self.data[key] = item
        self.data[item] = key

    @overload
    def __getitem__(self, key: K) -> V: ...
    @overload
    def __getitem__(self, key: V) -> K: ...
    @overload
    def __getitem__(self, key: K | V) -> V | K: ...
    def __getitem__(self, key: K | V) -> K | V:
        return self.data[key]

    @override
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.data!r})"

    # DICT-LIKE BEHAVIOUR
    def __contains__(self, item: object) -> bool:
        return item in self.data

    def __len__(self) -> int:
        # note that each pair is stored twice (so this might be 2x what is expected)
        # this is on purpose, as this is the length of the underlying dict, and thus of derived methods
        # e.g. iter, items, keys, values, etc. will all have that length
        return len(self.data)

    def __iter__(self) -> Iterator[K | V]:
        return iter(self.data)

    def __reversed__(self) -> Iterator[K | V]:
        return reversed(self.data)

    def clear(self) -> None:
        self.data.clear()

    def keys(self) -> KeysView[K | V]:
        return self.data.keys()

    def values(self) -> ValuesView[K | V]:
        return self.data.values()

    # type of each "item" is actually tuple[K, V] or tuple[V, K], but cannot represent that
    def items(self) -> ItemsView[K | V, V | K]:
        return self.data.items()

    def pop(self, key: K | V) -> K | V:
        value = self.data.pop(key)
        self.data.pop(value, None)
        return value

    @overload
    def get(self, key: K, default: None = ..., /) -> V | None: ...
    @overload
    def get(self, key: V, default: None = ..., /) -> K | None: ...
    @overload
    def get(self, key: K | V, default: None = ..., /) -> V | K | None: ...
    @overload
    def get[T](self, key: K, default: T, /) -> V | T: ...
    @overload
    def get[T](self, key: V, default: T, /) -> K | T: ...
    @overload
    def get[T](self, key: K | V, default: T, /) -> V | K | T: ...
    def get[T](self, key: K | V, default: T | None = None, /) -> V | K | T | None:
        return self.data.get(key, default)


def filter_locvariables(
    vardict: Mapping[str, object], *, exclude: Collection[str] = frozenset({"TYPE_CHECKING"})
) -> dict[str, object]:
    """
    Filter out unwanted variables from a local variable dictionary.
    That is, remove private variables (starting with "_"), modules, and optionally specified variables.

    Parameters
    ----------
    vardict : dict
        The local variable dictionary to filter.
    exclude : set, default {"TYPE_CHECKING"}
        A set of variable names to exclude from the filtered dictionary.

    Returns
    -------
    dict
        A new dictionary containing only the desired variables.
    """
    return {
        k: v
        for k, v in vardict.items()
        if k not in exclude and not k.startswith("_") and not isinstance(v, types.ModuleType)
    }


def get_module_locals(module: types.ModuleType) -> dict[str, object]:
    """
    Get the local variables of a module, excluding private variables and modules.

    Parameters
    ----------
    module : module
        The module from which to retrieve local variables.

    Returns
    -------
    dict
        A dictionary containing the local variables of the module.
    """
    mod_vars: dict[str, object] = vars(module)
    return filter_locvariables(mod_vars)


@final
class _NoValueSentinel:
    pass


class WeakMethodOrFunctionProxy[RT, **PT]:
    __dict__: dict[str, object]
    _weakref: weakref.ReferenceType[Callable[PT, RT]] | weakref.WeakMethod[Callable[PT, RT]] | Callable[[], None]

    def __init__(self, func: Callable[PT, RT]):
        if isinstance(func, types.MethodType):  # type: ignore[misc]  # mypy complains about Any type...
            self._weakref = weakref.WeakMethod(func)
        else:
            self._weakref = weakref.ref(func)

    def __call__(self, *args: PT.args, **kwargs: PT.kwargs) -> RT:
        func = self._weakref()
        if func is None:
            raise ReferenceError("The referenced function or method has been garbage collected.")
        return func(*args, **kwargs)


class RunPeriodically:
    """
    Run a function periodically in a separate thread.

    Attributes
    ----------
    interval : float
        The time (in seconds) to wait between each periodic run.
        If changed, will take effect after the next run.

    Parameters
    ----------
    fc : callable
        The function to run periodically.
    fc_last : callable or None, optional
        The function to run after the last periodic run.
        If not provided, the `fc` function will be used for the last run as well.
        If None is explicitly provided, no function will be run after the last periodic run.
    interval : float, default 30
        The time (in seconds) to wait between each periodic run.
    check_interval : float, default 0.1
        The time (in seconds) to wait between checking if the thread should stop.
        This should be quite small to ensure that the thread stops promptly when requested.
    use_weakref : bool, default False
        If True, the function will be stored as a weak reference (or weak method) to the original function,
        allowing it to be garbage collected if there are no other references to it.
        This should be used with caution, as it means deleting references to the function will stop the periodic run.
    """

    __dict__: dict[str, object]
    _thread: threading.Thread | None = None
    _default_interval: float = 30  # default (s) time between runs
    _default_check_interval: float = 0.1  # default time (s) to wait between checking if thread should stop

    _fc: Callable[[], object]
    _fc_last: Callable[[], object] | None

    def __init__(
        self,
        fc: Callable[[], object],
        *,
        fc_last: Callable[[], object] | type[_NoValueSentinel] | None = _NoValueSentinel,
        interval: float | None = None,
        check_interval: float | None = None,
        use_weakref: bool = False,
    ) -> None:
        fc_last = fc_last if fc_last is not _NoValueSentinel else fc  # if fc_last not specified, use fc for last call

        if use_weakref:
            self._using_weakref = True
            self._fc = WeakMethodOrFunctionProxy(fc)
            self._fc_last = WeakMethodOrFunctionProxy(fc_last) if fc_last else None
        else:
            self._using_weakref = False
            self._fc = fc
            self._fc_last = fc_last

        self.interval = interval if interval is not None else self._default_interval
        self._check_interval = check_interval if check_interval is not None else self._default_check_interval
        if self._check_interval > 1.0:
            # not using logtools as that would create a circular import
            warnings.warn(
                f"check_interval is set to {self._check_interval} seconds, which is quite long. "
                "This may cause delays in stopping the periodic run.",
                UserWarning,
                stacklevel=1,
            )

        self._continue_loop = True
        self._start_thread()

    def _start_thread(self) -> None:
        self._thread = threading.Thread(target=self._run_periodically, daemon=True)
        self._thread.start()

    def _run_fc(self, *, last: bool = False) -> None:
        try:
            if last:
                if self._fc_last is not None:
                    self._fc_last()
            else:
                self._fc()
        except ReferenceError:  # weakref: no longer exists
            # don't call stop as cannot join the thread on same thread
            self._continue_loop = False

    def _run_periodically(self) -> None:
        """
        Wait for a specified interval and run.
        """
        self._run_fc()  # run immediately on start
        time_since_last = 0.0

        while True:
            time.sleep(self._check_interval)
            if not self._continue_loop:
                break
            time_since_last += self._check_interval

            if time_since_last >= self.interval:
                time_since_last = 0.0
                self._run_fc()

    def restart(self, interval: float | None = None) -> None:
        """
        Restart the periodic run with a new interval.

        Parameters
        ----------
        interval : float, optional
            The new time to wait in seconds before flushing the log file.
            If None, uses the previous interval.
        """
        self.stop()
        if interval is not None:
            self.interval = interval
        self._continue_loop = True
        self._start_thread()

    def stop(self, *, run_last: bool = True) -> None:
        """
        Stop the periodic flushing of the log file.
        """
        if run_last:
            self._run_fc(last=True)  # run one last time before stopping
        self._continue_loop = False

        # stop is also called by __del__, including from within thread
        # so check that the thread is not the current thread before joining, otherwise RuntimeError
        if self._thread is not None and self._thread != threading.current_thread():
            self._thread.join()
            self._thread = None

    @override
    def __getstate__(self) -> dict[str, object]:
        """
        Get the state of the object for pickling.
        """
        if self._using_weakref:
            # weakref can be pickled if using dill, but that just always returns a dead reference, so hardly useful
            raise RuntimeError(
                "Cannot pickle RunPeriodically object when using weak references, as weak references cannot be pickled."
            )

        state = self.__dict__.copy()
        self._run_fc(last=True)  # run one last time before pickle
        state["_thread"] = None  # cannot pickle thread

        # if thread is running, we want to restart it when unpickled
        state["_should_restart"] = self._thread is not None
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """
        Set the state of the object for unpickling.
        """
        state.pop("restart", None)  # remove restart if present from old pickle (would overwrite the method)
        should_restart = state.pop("_should_restart", False)
        self.__dict__.update(state)
        if should_restart:
            self._start_thread()

    def __del__(self) -> None:
        self.stop()  # stop thread before object is deleted/de-referenced


class PatchOSPath:
    """
    Context manager to temporarily patch pathlib.PosixPath to pathlib.WindowsPath or vice-versa.

    This is a bit of a hack but useful when loading pickles generated on one platform on another platform,
    since pathlib.PosixPath and pathlib.WindowsPath are not available in the other platform.
    """

    def __enter__(self) -> None:
        self._original_posixpath = pathlib.PosixPath
        self._original_windowspath = pathlib.WindowsPath
        to_patch, patch_to, orig = (
            ("PosixPath", pathlib.WindowsPath, pathlib.PosixPath)
            if os.name == "nt"
            else ("WindowsPath", pathlib.PosixPath, pathlib.WindowsPath)
        )
        setattr(pathlib, to_patch, patch_to)

        self._unpatch: Callable[[], None] = lambda: setattr(pathlib, to_patch, orig)

    def __exit__(self, *_: object) -> None:
        self._unpatch()  # restore original class


def proxy[T](func: Callable[[], T]) -> T:
    """
    Lazy-proxy a function return until the object is accessed.

    This is simply a wrapper around `lazy_object_proxy.Proxy` that adds typing information for the return type.

    Parameters
    ----------
    func : () -> object
        A callable that takes no arguments and returns some object of interest.

    Returns
    -------
    object
        The result of evaluating the given function. Type matches the return type of the function.
    """
    # strictly speaking, the proxied_obj is not a T, but it behaves like one in every way,
    # so it's ok for the type checker to believe it is one
    proxied_obj: T = lazy_object_proxy.Proxy(func)  # ty: ignore[invalid-assignment]
    return proxied_obj


def firstmatch_bidir[T, TB = T](
    seq: Sequence[T],
    condfc: Callable[[T], bool],
    default: TB | type[_NoValueSentinel] = _NoValueSentinel,
    *,
    init: int | None = None,
    wrap: bool = False,
    max_dist: int | None = None,
) -> T | TB:
    """
    Find the first item in a sequence that matches a condition,
    searching both forwards and backwards from an initial index.

    Parameters
    ----------
    seq : Sequence
        The sequence to search through.
    condfc : (T) -> bool
        A function that takes an item from the sequence and returns True if it matches the desired condition
    init_idx : int, optional
        The index to start searching from. If None, starts from the middle of the sequence.
    default : object, optional
        The value to return if no matching item is found. If not provided, raises StopIteration.
    wrap : bool, optional
        If True, the sequence is treated as circular, so that the search wraps around to the beginning/end.
    max_dist : int, optional
        The maximum distance from the initial index to search. If None, searches the entire sequence.

    Returns
    -------
    object
        The first item in the sequence that matches the condition, or the default value if no match is found.

    Raises
    ------
    StopIteration
        If no matching item is found and no default value is provided.
    """
    length = len(seq)
    if init is None:  # start at middle by default
        init = length // 2

    # using islice/reversed means only using iterators, so no need to copy or slice the entire sequence
    # this is much faster for large sequences, especially if the condition is met early in the sequence
    bwd_init = length - init - 1
    seq_fwdfrominit: Iterable[T]
    seq_bwdfrominit: Iterable[T]
    if wrap:
        seq_fwdfrominit = itertools.chain(itertools.islice(seq, init, None), itertools.islice(seq, 0, init))
        seq_bwdfrominit = itertools.chain(
            itertools.islice(reversed(seq), bwd_init, None), itertools.islice(reversed(seq), 0, bwd_init)
        )
    else:
        seq_fwdfrominit = itertools.islice(seq, init, None)
        seq_bwdfrominit = itertools.islice(reversed(seq), bwd_init, None)

    for dist, (it_fwd, it_bwd) in enumerate(itertools.zip_longest(seq_fwdfrominit, seq_bwdfrominit, fillvalue=None)):
        if it_fwd is not None and condfc(it_fwd):
            return it_fwd
        if it_bwd is not None and condfc(it_bwd):
            return it_bwd

        if max_dist is not None and dist >= max_dist:
            break

    if default is not _NoValueSentinel:
        return default

    raise StopIteration("No matching item found in sequence and no default provided.")


@overload
def closest_in_iterable(it: Iterable[float], target: float, default: type[_NoValueSentinel] = ...) -> float: ...
@overload
def closest_in_iterable[T](it: Iterable[float], target: float, default: T = ...) -> float | T: ...
def closest_in_iterable[T](
    it: Iterable[float], target: float, default: T | type[_NoValueSentinel] = _NoValueSentinel
) -> float | T:
    """
    Find the closest value to a target in an iterable of floats.

    Parameters
    ----------
    it : Iterable[float]
        An iterable of float values to search through.
    target : float
        The target value to find the closest match for.
    default : object, optional
        The value to return if the iterable is empty. If not provided, raises ValueError.

    Returns
    -------
    float
        The value from the iterable that is closest to the target.

    Raises
    ------
    ValueError
        If the iterable is empty.
    """

    def _abs_diff(x: float) -> float:
        return abs(x - target)

    try:
        return min(it, key=_abs_diff)
    except ValueError:  # raised if the iterable is empty
        if default is not _NoValueSentinel:
            return default
        raise ValueError("The iterable is empty; cannot find closest value.") from None


def make_hashable_recursive(o: object) -> Hashable:
    """
    Recursively create a hashable object from a possibly non-hashable object.

    This is especially useful for objects like lists and dictionaries, which are turned into frozensets
    of values or of key-value pairs, respectively. The elements are recursively processed to ensure all
    nested elements are also hashable.

    Parameters
    ----------
    o : object
        The object to make hashable.

    Returns
    -------
    Hashable
        A hashable representation of the input object.

    Raises
    ------
    NotImplementedError
        If the object type is not supported for conversion to a hashable type.

    Notes
    -----
    - If the object is already hashable, it is returned as is.

    - Even if the type may be hashable, the type may be changed if some of elements are not hashable.
        For example, a frozendict with non-hashable values will be converted to a frozenset of key-value pairs,
        and NOT a frozendict with with values made hashable.

    - By default, ordering is ignored. This is based on the logic that un-ordered collections (e.g. sets) must
        have the same hash value regardless of order for proper functionality, while it is acceptable that different
        orderings of ordered collections (e.g. lists) have the same hash value, as an equality check should still
        be used to determine if they are the same (similarly to hash collisions). Nevertheless, this may lead to
        unwanted performance issues as many objects may have the same hash value.

    - Not all object types are supported
    """

    try:
        hash(o)
    except TypeError:
        pass  # unhashable
    else:
        if TYPE_CHECKING:
            assert isinstance(o, Hashable)  # obv true given the test but ty does not infer
        return o  # no error => hashable, return as is

    if isinstance(o, Mapping):
        return frozenset((k, make_hashable_recursive(v)) for k, v in o.items())

    if isinstance(o, Iterable):
        return frozenset([make_hashable_recursive(e) for e in o])

    raise NotImplementedError(f"Cannot make object of type {type(o)} hashable recursively.")
