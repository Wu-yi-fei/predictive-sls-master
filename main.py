import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from model import chain, simulate, synthesize
from tools.visualization_tools import plot_heat_map, plot_time_trajectory


def disturbances(horizon, nodes, seed):
    rng = np.random.RandomState(seed)
    w = np.zeros((horizon, nodes))
    active = max(horizon - 8, 0)
    w[1 : active + 1] = rng.normal(0, 0.5, (active, nodes))
    return w


def run_case(system, controller, w, bias):
    forecast = None
    if bias is not None:
        forecast = w.copy()
        forecast[:, 0] += bias
    return simulate(system, controller, w, forecast)


def plot_case(system, result, output=None, show=True):
    Bu = result.u @ system._B2.T
    heatmap = plot_heat_map(result.x, Bu, show=False)
    traces = plot_time_trajectory(result.x, Bu, result.w, show=False)
    if output is not None:
        heatmap.savefig(output / "responses.pdf")
        traces.savefig(output / "trajectories.pdf")
    if show:
        plt.show()
    plt.close(heatmap)
    plt.close(traces)


def distributed_control(
    sim_horizon,
    agent_number,
    predictive,
    d_locality,
    comm_speed=100,
    prediction_error=0,
    order=0,
    *,
    output=None,
    show=True,
):
    system = chain(agent_number)
    policy = synthesize(system, sim_horizon, d_locality, predictive)
    w = disturbances(sim_horizon, agent_number, order)
    result = run_case(system, policy, w, prediction_error if predictive else None)
    print(f"Stage cost = {result.cost:.10g}")
    plot_case(system, result, output, show)
    return np.array([[result.cost]])


def sweep(system, args):
    path = args.output / "costs.csv"
    biases = np.arange(11) / 10 if args.predictive else [None]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "radius", "forecast_bias", "stage_cost"])
        for radius in range(1, args.nodes):
            policy = synthesize(system, args.horizon, radius, args.predictive)
            for seed in range(args.seed, args.seed + args.trials):
                w = disturbances(args.horizon, args.nodes, seed)
                for bias in biases:
                    result = run_case(system, policy, w, bias)
                    writer.writerow([seed, radius, bias, result.cost])
            stream.flush()
            print(f"Completed radius {radius}/{args.nodes - 1}", flush=True)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description="PredSLS on an open chain")
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--bias", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--causal", dest="predictive", action="store_false")
    parser.add_argument("--sweep", action="store_true", help="Scan all radii and forecast biases")
    parser.add_argument("--trials", type=int, default=100, help="Number of seeds for the sweep")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening windows")
    args = parser.parse_args()
    if args.nodes < 2 or args.horizon < 1 or args.radius < 0 or args.trials < 1:
        parser.error("Use at least two nodes, a positive horizon and trial count, and radius >= 0")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.sweep:
        sweep(chain(args.nodes), args)
    else:
        distributed_control(
            args.horizon,
            args.nodes,
            args.predictive,
            args.radius,
            prediction_error=args.bias,
            order=args.seed,
            output=args.output,
            show=not args.no_show,
        )
        print(f"Wrote responses.pdf and trajectories.pdf in {args.output}")


if __name__ == "__main__":
    main()
