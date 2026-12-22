from CFDCRN_KeroH2.plotting.util import figax

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterable

    import matplotlib.axes as mpl_axes

    from CFDCRN_KeroH2.CRN.reactor_network import SubNetwork


def plot_state_history(subnet: SubNetwork, idxs: Iterable[int], *, ax: mpl_axes.Axes | None = None) -> mpl_axes.Axes:
    if subnet.state_history is None:
        err_msg = (
            "State history not available. Either steady_state() was not called,"
            " it was called with return_state_history=False,"
            " or only solve_steady was used (which does not return state history)."
        )
        raise ValueError(err_msg)

    if ax is None:
        _, ax = figax(nrows=1, ncols=1, figsize=(8, 6), constrained_layout=True)

    time_values = subnet.state_history[:, 0]
    for idx in idxs:
        act_idx = idx + 1
        name = subnet.rnet.component_name(idx)
        norm_val: float = subnet.state_history[0, act_idx]
        ax.plot(time_values, subnet.state_history[:, act_idx] / norm_val, label=name)
    ax.legend()

    return ax
