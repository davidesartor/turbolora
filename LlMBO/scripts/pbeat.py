"""Per LlMBO snapshot, the posterior probability that its pick beats θ = 0 (the θ = 0 rule's input), to results-pbeat.json.

Refits the region-scaled GP of turbo.region_pick on the trials up to each snapshot, so it needs the project env:
`uv run --with matplotlib LlMBO/scripts/pbeat.py --shard i/n` per shard, then `--merge`.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from common import PBEAT, RUNS, step_of
from turbolora.bo import fit_gp

PARTS = Path("tmp/pbeat")


def snapshot_pbeats(seed_dir: Path) -> dict[int, float]:
    """Snapshot step -> P(pick beats θ = 0) under the GP the search held at that snapshot; the last step scores the returned θ."""
    run = json.loads((seed_dir / "run.json").read_text())
    trials = json.loads((seed_dir / "trials.json").read_text())
    half_width, dim = run["theta_range"], len(trials[0]["theta"])
    to_unit = lambda theta: [(x + half_width) / (2 * half_width) for x in theta]
    unit_bounds = torch.tensor([[0.0] * dim, [1.0] * dim], dtype=torch.float64)
    steps = sorted(step_of(p) for p in seed_dir.glob("snapshots/step-*"))

    # the last batch of each snapshot: the one whose GP-guided count reaches the step
    end_of, guided = {}, 0
    for batch in sorted({t["batch"] for t in trials}):
        guided += not next(t for t in trials if t["batch"] == batch)["design"]
        end_of.setdefault(guided, batch)
    out = {}
    for step in steps:
        last = step == steps[-1]
        prefix = (
            trials
            if last
            else [t for t in trials if t["batch"] <= end_of.get(step, math.inf)]
        )
        X = torch.tensor([to_unit(t["theta"]) for t in prefix], dtype=torch.float64)
        gp = fit_gp(
            [dict(t, theta=x.tolist()) for t, x in zip(prefix, X)],
            unit_bounds,
            prefix[-1]["length"],
        )
        with torch.no_grad():
            pick = (
                to_unit(run["theta"])
                if last
                else X[gp.posterior(X).mean.squeeze(-1).argmax()].tolist()
            )
            posterior = gp.posterior(
                torch.tensor([pick, [0.5] * dim], dtype=torch.float64)
            )
            mean, cov = posterior.mean.squeeze(-1), posterior.covariance_matrix.squeeze(
                0
            )
        diff_sd = math.sqrt(max((cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]).item(), 1e-12))
        out[step] = 0.5 * (
            1 + math.erf((mean[0] - mean[1]).item() / diff_sd / math.sqrt(2))
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shard",
        default="0/1",
        help="i/n: this process takes every n-th seed dir from the i-th",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="merge the shard files into results-pbeat.json",
    )
    args = parser.parse_args()
    if args.merge:
        merged = {
            k: v
            for part in sorted(PARTS.glob("*.json"))
            for k, v in json.loads(part.read_text()).items()
        }
        PBEAT.write_text(json.dumps(merged, indent=0))
        print(len(merged), "seed dirs")
        return

    torch.set_num_threads(1)
    i, n = map(int, args.shard.split("/"))
    seed_dirs = sorted(
        p.parent for p in RUNS.glob("*/*/tinylora-turbo/*/seed*/run.json")
    )[i::n]
    PARTS.mkdir(parents=True, exist_ok=True)
    part = PARTS / f"{i:03d}.json"
    done = json.loads(part.read_text()) if part.is_file() else {}
    for seed_dir in seed_dirs:
        run_path, trials_path = seed_dir / "run.json", seed_dir / "trials.json"
        if not trials_path.is_file() or "theta" not in json.loads(run_path.read_text()):
            continue
        stamp = trials_path.stat().st_mtime
        if done.get(str(seed_dir), {}).get("stamp") == stamp:
            continue
        done[str(seed_dir)] = dict(stamp=stamp, p=snapshot_pbeats(seed_dir))
        part.write_text(json.dumps(done))
        print(seed_dir, flush=True)


if __name__ == "__main__":
    main()
