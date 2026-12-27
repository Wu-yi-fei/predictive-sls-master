<p align="center">
  <img src="pic/predsls.svg" width="100%" alt="PredSLS — Predictive System-Level Synthesis. A two-hop neighborhood on a chain." />
</p>

<p align="center">
  <strong>System-Level Performance and Communication Tradeoff in Networked Control with Predictions</strong><br/>
  Yifei Wu &nbsp; · &nbsp; <a href="https://jingyu.io/">Jing Yu</a> &nbsp; · &nbsp; <a href="https://tongxin.me/">Tongxin Li</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2508.13475">Paper</a> &nbsp;·&nbsp;
  <a href="paper/cdc_2025.pdf">Conference manuscript</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT license</a>
</p>

**How far should a controller communicate when forecasts are imperfect?** A larger neighborhood gives each controller access to more predictions. It can also expose the controller to errors from more distant nodes. [The paper](https://arxiv.org/pdf/2508.13475#page=14) studies when this tradeoff favors a finite communication radius.

PredSLS optimizes the closed-loop responses to disturbances and forecasts subject to spatial constraints. The implementation solves a convex quadratic program for each disturbance source, assembles the response columns, and evaluates the resulting state-feedback controller on a network.

## Quick start

Use Python 3.10 or newer. From the repository root, run the following commands in a POSIX shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --no-show
```

The default run prints the stage cost and writes `results/responses.pdf` and `results/trajectories.pdf`. Omit `--no-show` to display both figures.

<p align="center">
  <img src="pic/responses.png" width="90%" alt="Heatmaps of state and actuation magnitudes across 16 nodes and 20 time steps." />
</p>

*Fig. 1. A single rollout on a 16-node chain with two-hop state locality, exact forecasts and seed 0. The panels show the state and the plant input contribution on a common logarithmic scale. White cells denote zero magnitude.*

## Python interface

The synthesis step depends on the plant, the horizon and the locality constraint. Reuse its output to compare forecasts on the same disturbance sequence.

```python
import numpy as np
from model import chain, simulate, synthesize

plant = chain(n=4)
policy = synthesize(plant, horizon=6, locality=1)

w = np.zeros((6, 4))
w[2, 0] = 1.0

exact = simulate(plant, policy, w, forecast=w)
zero = simulate(plant, policy, w, forecast=np.zeros_like(w))
print(exact.cost, zero.cost)
```

The arrays use time along the first axis. Each call resets the plant and the controller. The returned `Rollout` contains `x`, `u`, `w` and `cost`. Use `synthesize(plant, 6, 1, predictive=False)` to synthesize a feedback-only controller. Passing a zero forecast to a predictive controller keeps its original response matrices.

## Experiments

| Command | Purpose | Output |
| --- | --- | --- |
| `python main.py --radius 3 --bias 0.1 --seed 7` | Inspect one predictive rollout | Two PDFs in `results/` |
| `python main.py --causal --no-show` | Synthesize and simulate feedback only | Two PDFs in `results/` |
| `python main.py --sweep --trials 5` | Compare radii and forecast biases on five common seeds | `results/costs.csv` |
| `python main.py --sweep` | Run the complete repository sweep | `results/costs.csv` |

Use `--output PATH` to keep runs separate. The sweep solves once per source and radius, then reuses each controller across trials. The largest radius covers the full chain. The default sweep records 15 radii, 11 bias levels and 100 seeds, for 16,500 rows.

The driver uses $A=B=\operatorname{tridiag}(0.5,1,0.5)$, $Q=R=I$, $x_0=0$ and $T=20$. At times $1$ through $T-8$, each disturbance component is drawn independently with mean zero and standard deviation $0.5$. All other disturbances are zero. The forecast adds a time-independent bias to the first node, $\hat w_t=w_t+b e_1$, with $b\in\{0,0.1,\ldots,1\}$.

Each CSV row contains `seed`, `radius`, `forecast_bias` and `stage_cost`. The reported cost is

$$
J_{\mathrm{stage}}=\sum_{t=0}^{T-1}\left(x_t^\top Q x_t+u_t^\top R u_t\right).
$$

**Scope.** This driver uses a shorter horizon and a different disturbance and forecast model from [Section 6](https://arxiv.org/pdf/2508.13475#page=16). Its stage cost excludes a terminal penalty. Reproducing normalized regret requires a matched offline reference and a common terminal-cost convention.

### Supplementary examples

| Script | Experiment | Figure in `pic/` |
| --- | --- | --- |
| [zero_forecast_example.py](zero_forecast_example.py) | Spatially truncated predictive LQR gains with perfect or zero forecasts. Positive levels vary the disturbance distribution. | `rebuttal_zero_forecast_tradeoff_row.pdf` |
| [internal_model_principle_example.py](internal_model_principle_example.py) | Feedback and forecast feedforward under a sinusoidal disturbance generated by an exosystem | `internal_model_principle_case_demo.pdf` |

Run either script directly with Python. Both examples use independent controllers.

## From system responses to control inputs

For $x_{t+1}=Ax_t+Bu_t+w_t$, the four closed-loop response maps satisfy

$$
\begin{bmatrix}\mathbf{x}\\ \mathbf{u}\end{bmatrix}
=
\begin{bmatrix}
\Phi^x & \widehat{\Phi}^x \\
\Phi^u & \widehat{\Phi}^u
\end{bmatrix}
\begin{bmatrix}\mathbf{w}\\ \widehat{\mathbf{w}}\end{bmatrix}.
$$

Each column describes the effect of one disturbance source. On the default chain, a state response can reach nodes within $\kappa$ hops of that source. The input support extends one hop further through $B$. The same spatial masks apply to the forecast responses. The simulator takes a fixed forecast at initialization.

| Component | Implementation |
| --- | --- |
| Plant and disturbance sequences | [Plant generators](model/plant_generators.py) · [Noise models](model/noise_models.py) |
| Spatial synthesis and column assembly | [Algorithms](model/PredSLS/algorithms.py) · [Response constraints](model/PredSLS/constraints.py) · [Objective](model/PredSLS/objective.py) |
| Controller realization and simulation | [Controllers](model/controller_models.py) · [Simulator](model/base_process.py) |
| Separate time-indexed formulation | [Joint and two-stage subproblems](model/decomposition/algorithms.py) |

The default driver solves the spatial subproblems sequentially. The time-indexed implementation is a separate research path with its own terminal constraints.

<details>
<summary>Controller block diagram</summary>

![Plant, state feedback and predictive feedforward](pic/PredSLS.png)

</details>

## Citation

```bibtex
@misc{wu2025systemlevel,
  title         = {System-Level Performance and Communication Tradeoff in Networked Control with Predictions},
  author        = {Wu, Yifei and Yu, Jing and Li, Tongxin},
  year          = {2025},
  eprint        = {2508.13475},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY}
}
```

For questions about the implementation, contact [Yifei Wu](mailto:yifeiwu1@link.cuhk.edu.cn), [Jing Yu](mailto:jingyua@umich.edu) or [Tongxin Li](mailto:tongxin@cuhk.edu.cn).
