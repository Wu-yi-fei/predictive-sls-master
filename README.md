<p align="center">
  <img src="pic/predsls.svg" width="100%" alt="Predictive System-Level Synthesis. A two-hop communication neighborhood.">
</p>

<p align="center">
  <strong>System-Level Performance and Communication Tradeoff in Networked Control with Predictions</strong><br>
  Yifei Wu &nbsp;·&nbsp; <a href="https://jingyu.io/">Jing Yu</a> &nbsp;·&nbsp; <a href="https://tongxin.me/">Tongxin Li</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2508.13475">Paper</a> &nbsp;·&nbsp;
  <a href="paper/cdc_2025.pdf">CDC 2025</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT license</a>
</p>

**PredSLS** designs distributed controllers that combine local state feedback with forecasts of future disturbances. Each controller is optimized for a specified communication radius, measured in network hops.

**Does an extra hop always help?** With imperfect forecasts, a controller can perform better with a smaller communication neighborhood.

<p align="center">
  <img src="pic/fig1-communication-tradeoff.png" width="100%" alt="The normalized cost gap decreases with communication distance without disturbances. With imperfect forecasts, the orange curve reaches its minimum at six hops.">
</p>

[**Fig. 1**](https://arxiv.org/pdf/2508.13475v1#page=2) · Normalized cost gap between truncated controllers and the offline optimum, without disturbances (left) and with imperfect forecasts (right).

<details>
<summary><h3>Controller and demo</h3></summary>

<p align="center">
  <img src="pic/PredSLS.png" width="65%" alt="PredSLS controller block diagram">
  <img src="pic/result.gif" width="32%" alt="Four agents tracking a trajectory">
</p>

</details>

<details>
<summary><h3>Quick start</h3></summary>

<a id="quick-start"></a>With Python 3.10 or newer, run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python main.py
```

The default run uses a two-hop radius on a 16-node chain. It prints the stage cost and saves [response heatmaps](pic/responses.png) and [node trajectories](pic/trajectories.png) in `results/` as PDFs.

</details>

<details>
<summary><h3>Experiments</h3></summary>

<a id="experiments"></a>Compare stage costs at two communication radii with the same disturbances and forecast bias.

```bash
python main.py --radius 1 --bias 0.1 --seed 7 --output results/one-hop
python main.py --radius 3 --bias 0.1 --seed 7 --output results/three-hop
```

Use `python main.py --sweep` to compare all radii and bias levels across 100 seeds. The sweep writes the stage cost of each run to `results/costs.csv`.

| Additional examples | Command |
| --- | --- |
| Feedback without forecasts | `python main.py --causal` |
| [Perfect and zero forecasts with truncated LQR gains](pic/zero-forecast.png) | `python zero_forecast_example.py` |

</details>

<details>
<summary><h3>Cite this work</h3></summary>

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

</details>
