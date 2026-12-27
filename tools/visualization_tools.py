import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator

NAVY, TEAL, RED = "#17385D", "#008080", "#C34727"
PAPER_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#DEE4E9",
    "grid.linewidth": 0.45,
    "lines.linewidth": 1.15,
    "lines.markersize": 3,
    "legend.frameon": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
}


def matrix_list_multiplication(matrix_A=None, list_B=None):
    return [] if list_B is None else [matrix_A @ value for value in list_B]


def keep_showing_figures():
    plt.show()


def _series(values):
    return np.asarray(values).reshape(len(values), -1)


def _finish(fig, show):
    if show:
        plt.show(block=False)
    return fig


@plt.rc_context(PAPER_STYLE)
def plot_heat_map(
    x=None, Bu=None, myTitle=None, outputFileName=None, left_title=None, right_title=None, *, show=True
):
    panels = [("x", x, left_title or r"$\log_{10}|x|$")]
    if Bu is not None:
        panels.append(("Bu", Bu, right_title or r"$\log_{10}|Bu|$"))
    data = [np.ma.log10(np.abs(_series(values))) for _, values, _ in panels]
    scale = Normalize()
    scale.autoscale(np.ma.concatenate([a.ravel() for a in data]))
    cmap = LinearSegmentedColormap.from_list("response", ["#E3F3F3", TEAL, NAVY])
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.5 * len(panels), 2.45), squeeze=False, constrained_layout=True
    )
    if myTitle:
        fig.suptitle(myTitle, fontsize=10)
    for ax, (name, _, title), values in zip(axes.flat, panels, data):
        ax.grid(False)
        image = ax.imshow(
            values.T, origin="lower", aspect="auto", interpolation="nearest", cmap=cmap, norm=scale
        )
        ax.set(title=title, xlabel="Time step", ylabel="Node")
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        if outputFileName is not None:
            np.savetxt(f"{outputFileName}-{name}.csv", values.filled(-np.inf), delimiter=",")
    if any(values.count() for values in data):
        fig.colorbar(image, ax=axes.ravel().tolist(), pad=0.02)
    return _finish(fig, show)


@plt.rc_context(PAPER_STYLE)
def plot_line_chart(
    list_x=None, list_y=None, title="", xlabel="", ylabel="", line_format="o-", invert_x=False, *, show=True
):
    fig, ax = plt.subplots(figsize=(3.5, 2.3), constrained_layout=True)
    if list_x is not None and list_y is not None:
        ax.plot(list_x, list_y, line_format)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if invert_x:
        ax.invert_xaxis()
    return _finish(fig, show)


@plt.rc_context(PAPER_STYLE)
def plot_time_trajectory(x=None, Bu=None, xDes=None, *, show=True):
    signals = [(r"$x_t$", _series(x), NAVY, "-")]
    if Bu is not None:
        signals.append((r"$Bu_t$", _series(Bu), TEAL, "--"))
    if xDes is not None:
        signals.append((r"$w_t$", _series(xDes), RED, ":"))
    n = signals[0][1].shape[1]
    cols = min(4, int(np.ceil(np.sqrt(n))))
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(7.1, 1.15 * rows + 0.7), sharex=True, sharey=True, squeeze=False
    )
    for node, ax in enumerate(axes.flat):
        if node >= n:
            ax.remove()
            continue
        for label, values, color, style in signals:
            ax.step(
                np.arange(len(values)),
                values[:, node],
                where="post",
                color=color,
                linestyle=style,
                label=label,
            )
        ax.set_title(f"Node {node}", pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.margins(x=0.02, y=0.08)
        if node + cols >= n:
            ax.tick_params(labelbottom=True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=len(signals))
    fig.supxlabel("Time step", fontsize=9)
    fig.supylabel("Amplitude", fontsize=9)
    height = fig.get_figheight()
    fig.tight_layout(rect=(0.025, 0.12 / height, 1, 1 - 0.28 / height), pad=0.55)
    return _finish(fig, show)
