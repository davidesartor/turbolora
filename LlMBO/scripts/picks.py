"""Macros numbers_picks.tex: which kind of trial LlMBO returns (initial design, restart design, GP-guided), over its b = 1 runs, θ = 0 rule applied."""

import json
from collections import Counter
from pathlib import Path

from common import OUT, is_search, load_data


def pick_kind(run: dict, trials: list[dict]) -> str:
    """Kind of the trial whose theta the run returned."""
    pick = next(t for t in trials if t["theta"] == run["theta"])
    if pick["baseline"]:
        return "zero"
    if pick["design"]:
        return "initial" if pick["trial"] < run["design"] else "restart"
    return "gp"


def main(baselines: dict, cells: dict) -> None:
    kinds = Counter()
    for model in cells:
        for method, by_u in cells[model].items():
            if not is_search(method) or "-b4" in method:
                continue
            for r in (r for records in by_u.values() for r in records):
                run_path = Path(r["dir"]) / "run.json"
                run = json.loads(run_path.read_text())
                if r["reverted"]:
                    kinds["zero"] += 1
                elif "theta" in run:
                    kinds[pick_kind(run, json.loads((run_path.parent / "trials.json").read_text()))] += 1
    total = sum(kinds.values())
    share = lambda *ks: f"{100 * sum(kinds[k] for k in ks) / total:.0f}"
    out = {
        "pickRuns": str(total),
        "pickGpShare": share("gp"),
        "pickDesignShare": share("initial", "restart"),
        "pickZeroShare": share("zero"),
    }
    (OUT / "numbers_picks.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items()))


if __name__ == "__main__":
    main(*load_data())
