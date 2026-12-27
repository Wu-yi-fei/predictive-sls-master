from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools.visualization_tools import NAVY, PAPER_STYLE, TEAL

ZERO_FORECAST_ERROR_LEVELS = [0.0, 0.1, 0.6, 1.0]


@dataclass(frozen=True)
class ExperimentConfig:
    n: int = 16
    horizon: int = 40
    trials: int = 10
    seed: int = 7
    rho: float = 1.08
    coupling: float = 0.16
    q: float = 1.0
    r: float = 0.05
    sigma_w: float = 0.45


def build_chain_system(cfg: ExperimentConfig):
    nodes = np.arange(cfg.n)
    dist = np.abs(nodes[:, None] - nodes[None, :])
    eye = np.eye(cfg.n)
    weak_long = np.exp(-dist / 4.0) - eye
    a = 0.55 * eye + cfg.coupling * (dist == 1) + 0.055 * weak_long
    a *= cfg.rho / np.max(np.abs(np.linalg.eigvalsh(a)))
    return a, eye, cfg.q * eye, cfg.r * eye, dist


def predictive_lqr_responses(a, b, q, r, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    n, m = b.shape
    feedback = np.zeros((horizon, m, n))
    preview = np.zeros((horizon, horizon, m, n))
    future = np.zeros((horizon, n, n))
    p = q.copy()
    for t in reversed(range(horizon)):
        gain = np.linalg.solve(r + b.T @ p @ b, b.T)
        feedback[t] = -gain @ p @ a
        closed = a + b @ feedback[t]
        future[t] = p
        preview[t, t:] = -gain @ future[t:]
        future[t:] = closed.T @ future[t:]
        p = q + a.T @ p @ closed
    return feedback, preview


def rollout_cost(a, b, q, r, k_local, f_local, w, w_hat) -> float:
    x = np.zeros(a.shape[0])
    preview = np.einsum("tsij,sj->ti", f_local, w_hat, optimize=True)
    cost = 0.0
    for t, disturbance in enumerate(w):
        u = k_local[t] @ x + preview[t]
        cost += x @ q @ x + u @ r @ u
        x = a @ x + b @ u + disturbance
    return float(cost + x @ q @ x)


def level_dependent_disturbance(base_w, error_level: float, rng: np.random.Generator) -> np.ndarray:
    if error_level <= 0:
        return base_w.copy()
    horizon, n = base_w.shape
    t = np.arange(horizon)[:, None]
    temporal = 0.60 + 0.40 * np.sin(2.0 * np.pi * (t + 2) / horizon)
    spatial = np.linspace(0.80, 1.20, n) * (-1.0) ** np.arange(n)
    bias = 0.28 * error_level * temporal * spatial
    noise = rng.normal(scale=0.12 * np.sqrt(error_level), size=base_w.shape)
    return base_w + bias + noise


def run_zero_forecast_sweep(cfg: ExperimentConfig) -> dict[float, np.ndarray]:
    a, b, q, r, dist = build_chain_system(cfg)
    feedback, preview = predictive_lqr_responses(a, b, q, r, cfg.horizon)
    rng = np.random.default_rng(cfg.seed + 991)
    base = rng.normal(scale=cfg.sigma_w, size=(cfg.trials, cfg.horizon, cfg.n))
    results = {}
    for level in ZERO_FORECAST_ERROR_LEVELS:
        gaps = np.empty((cfg.trials, cfg.n - 1))
        trials = [level_dependent_disturbance(w, level, rng) for w in base]
        optimum = [rollout_cost(a, b, q, r, feedback, preview, w, w) for w in trials]
        if min(optimum) <= 0:
            raise ValueError("Normalized regret requires a positive optimal cost")
        for kappa in range(1, cfg.n):
            mask = dist <= kappa
            k_local, f_local = feedback * mask, preview * mask
            for i, w in enumerate(trials):
                forecast = np.zeros_like(w) if level > 0 else w
                cost = rollout_cost(a, b, q, r, k_local, f_local, w, forecast)
                gaps[i, kappa - 1] = (cost - optimum[i]) / optimum[i]
        results[level] = gaps
    return results


@plt.rc_context(PAPER_STYLE)
def plot_tradeoff_error_panels(results: dict[float, np.ndarray], output_path: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(7.1, 2.25), squeeze=False, constrained_layout=True)
    zero_axis = None
    for ax, (level, gaps) in zip(axes.flat, sorted(results.items())):
        kappas = np.arange(1, gaps.shape[1] + 1)
        mean = gaps.mean(axis=0)
        color = TEAL if level > 0 else NAVY
        if level > 0:
            if zero_axis is None:
                zero_axis = ax
            else:
                ax.sharey(zero_axis)
                ax.tick_params(labelleft=False)
        if len(gaps) > 1:
            se = gaps.std(axis=0, ddof=1) / np.sqrt(len(gaps))
            ax.fill_between(kappas, mean - se, mean + se, color=color, alpha=0.18, linewidth=0)
        ax.plot(kappas, mean, marker="o", color=color)
        ax.set_xticks(np.unique(np.linspace(1, kappas[-1], 5, dtype=int)))
        forecast = "Zero" if level > 0 else "Perfect"
        ax.set_title(f"{forecast} forecast\nDisturbance level {level:g}")
    axes[0, 0].set_ylabel("Normalized regret")
    if all(len(gaps) > 1 for gaps in results.values()):
        fig.suptitle("Mean normalized regret with ±1 standard error", fontsize=9)
    fig.supxlabel(r"Communication radius $\kappa$", fontsize=9)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    path = Path(__file__).resolve().parent / "pic" / "rebuttal_zero_forecast_tradeoff_row.pdf"
    path.parent.mkdir(exist_ok=True)
    plot_tradeoff_error_panels(run_zero_forecast_sweep(ExperimentConfig()), path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
