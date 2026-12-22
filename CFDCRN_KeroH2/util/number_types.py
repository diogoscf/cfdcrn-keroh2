import numpy as np

# NOTE: the number types below are a bit confusing, because:
# at runtime, int, float and complex are different types to each other (e.g. isinstance(1, float) is False)
# at type checking time, int is a subtype of float, which is a subtype of complex
# meanwhile, numpy number types are never subtypes of each other
# to make it more complicated:
# np.integer is unrelated to builtin types
# np.floating is a subtype of float only at type checking time, but not at runtime
# np.complex is a subtype of complex both at runtime and type checking time

# from my understanding the bit bases (e.g. np.integer[NBitBase] or np.floating[NBitBase]) are deprecated
# but the type checker still infers Any because internally it uses them...
# not type objects as they are intended for isinstance check
# NOTE: the order matters for performance => put most common types first
# this is because isinstance will stop checking after the first match.
Integers = int | np.integer  # type: ignore[explicit-any]
RealNumbers = float | np.floating | int | np.integer  # type: ignore[explicit-any]
AllNumbers = RealNumbers | complex
