"""Sobol search of TinyLoRA: train_bo's objective on one quasi-random sequence, keeping the best measured θ."""

import unsloth  # noqa: F401  must import before peft/transformers

import argparse
import json
from pathlib import Path
from typing import Callable

import torch
from torch.quasirandom import SobolEngine

from turbolora import train_bo
from turbolora.adapters import TinyLoRA
from turbolora.bo import Objective


def search(
    args: argparse.Namespace,
    objective: Objective,
    dim: int,
    out: Path,
    on_snapshot: Callable[[int, dict], None] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> dict | None:
    """Evaluate a scrambled Sobol sequence over [-θ_range, θ_range]^dim, logging to `<out>/trials.json`; returns the trial with the best measured value.

    Trials match LlMBO's count for the same arguments: `n_baseline` θ=0 replicates and `n_sobol` points (its initial design for
    the same seed), then `n_evals` more batches of the sequence, which are the steps. Resumes from the log; once `should_stop()` the running
    batch finishes and search returns None. `on_snapshot(step, pick)` fires after step 1, 2, 4, ... and the last.
    """
    trials_path = out / "trials.json"
    trials: list[dict] = (
        json.loads(trials_path.read_text()) if trials_path.exists() else []
    )

    # every θ of the run, fixed up front
    unit = (
        SobolEngine(dim, scramble=True, seed=args.seed)
        .draw(args.n_sobol + args.n_evals * args.batch)
        .double()
    )
    sobol = -args.theta_range + 2 * args.theta_range * unit
    warmup = torch.cat(
        [torch.zeros(args.n_baseline, dim, dtype=torch.float64), sobol[: args.n_sobol]]
    ).split(args.batch)
    batches = [*warmup, *sobol[args.n_sobol :].split(args.batch)]
    best_measured = lambda: max(trials, key=lambda t: t["value"])  # noqa: E731

    last_snapshot_done = False
    while (b := trials[-1]["batch"] + 1 if trials else 0) < len(
        batches
    ) and not should_stop():
        thetas, is_warmup = batches[b], b < len(warmup)
        results = objective(thetas, b)
        for theta, (value, sem) in zip(thetas, results):
            trials.append(
                dict(
                    trial=len(trials),
                    batch=b,
                    design=is_warmup,
                    baseline=is_warmup and bool((theta == 0).all()),
                    theta=theta.tolist(),
                    value=value,
                    sem=sem,
                )
            )
        trials_path.write_text(json.dumps(trials, indent=1))
        print(
            f"batch {b}: best {max(v for v, _ in results):.4f} over {len(results)} θ's (best so far {best_measured()['value']:.4f})"
        )
        step = b + 1 - len(warmup)
        if (
            on_snapshot
            and step >= 1
            and (not step & (step - 1) or step == args.n_evals)
        ):
            on_snapshot(step, best_measured())
            last_snapshot_done = step == args.n_evals
    if should_stop():
        print("stopped on signal; rerun to resume")
        return None
    # a resume that finds every batch done never enters the loop, so the last snapshot may still be owed
    if on_snapshot and not last_snapshot_done:
        on_snapshot(args.n_evals, best_measured())

    chosen = best_measured()
    baseline = torch.tensor([t["value"] for t in trials if t["baseline"]])
    baseline_sem = baseline.std(unbiased=len(baseline) > 1) / len(baseline) ** 0.5
    print(
        f"selected trial {chosen['trial']}: measured {chosen['value']:.4f}, θ={chosen['theta']}; "
        f"θ=0 baseline {baseline.mean():.4f} ± {baseline_sem:.4f}"
    )
    return dict(
        chosen,
        steps=len(trials),
        baseline=baseline.mean().item(),
        baseline_sem=baseline_sem.item(),
    )


def main() -> None:
    args = train_bo.argument_parser().parse_args()
    train_bo.run(args, TinyLoRA, search, "sobol")


if __name__ == "__main__":
    main()
