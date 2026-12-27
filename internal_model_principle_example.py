from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools.visualization_tools import NAVY, PAPER_STYLE, TEAL

HORIZON = 180
A = 0.9
KP = 0.8
OMEGA_TRUE = 0.16
OMEGA_PRED = 0.16
PRED_PHASE_BIAS = 0.08
DISTURBANCE_LEVELS = (0.1, 0.3, 0.6, 1.0)


def exosystem_step(omega: float) -> np.ndarray:
    c, s = np.cos(omega), np.sin(omega)
    return np.array([[c, -s], [s, c]])


def generate_disturbance(amplitude: float, omega: float, phase_bias: float = 0.0) -> np.ndarray:
    rotation = exosystem_step(omega)
    z = amplitude * np.array([phase_bias, 1.0])
    d = np.empty(HORIZON)
    for t in range(HORIZON):
        d[t] = z[0]
        z = rotation @ z
    return d


def simulate_with_prediction(disturbance: np.ndarray, disturbance_pred: np.ndarray) -> np.ndarray:
    x = np.zeros(len(disturbance) + 1)
    for t, d in enumerate(disturbance):
        u = -KP * x[t] - disturbance_pred[t]
        x[t + 1] = A * x[t] + u + d
    return x


def simulate_no_prediction(disturbance: np.ndarray) -> np.ndarray:
    return simulate_with_prediction(disturbance, np.zeros_like(disturbance))


@plt.rc_context(PAPER_STYLE)
def main() -> None:
    responses = []
    for amp in DISTURBANCE_LEVELS:
        d = generate_disturbance(amp, OMEGA_TRUE)
        prediction = generate_disturbance(amp, OMEGA_PRED, PRED_PHASE_BIAS)
        responses.append((simulate_no_prediction(d), simulate_with_prediction(d, prediction)))

    x = np.asarray(responses)
    rms = np.sqrt(np.mean(x[:, :, int(0.6 * HORIZON) :] ** 2, axis=-1))
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.4), constrained_layout=True)
    policies = [("Feedback only", NAVY, "--", "o"), ("Feedback with preview", TEAL, "-", "s")]
    for i, (label, color, style, marker) in enumerate(policies):
        left.plot(x[-1, i], color=color, linestyle=style)
        right.plot(DISTURBANCE_LEVELS, rms[:, i], color=color, linestyle=style, marker=marker, label=label)
    left.set(
        xlabel="Time step",
        ylabel=r"State $x_t$",
        xlim=(0, HORIZON),
        title=f"(a) Disturbance amplitude {DISTURBANCE_LEVELS[-1]:g}",
    )
    right.set(
        xlabel="Disturbance amplitude",
        ylabel=r"RMS of $x_t$",
        xticks=DISTURBANCE_LEVELS,
        title="(b) Final 40% of the trajectory",
    )
    right.legend(loc="upper left", fontsize=8)
    path = Path(__file__).resolve().parent / "pic" / "internal_model_principle_case_demo.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
