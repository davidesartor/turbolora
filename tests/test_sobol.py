"""CPU tests: `train_sobol.search` on a toy objective and under `train_bo.run`, with test_bo's fakes."""

import json

import pytest
import torch

from test_bo import (
    SMALL,
    FakeAdapter,
    quadratic,
    search_args,
    stubbed,
)  # noqa: F401  stubs vllm on import
from turbolora import bo, train_bo, turbo
from turbolora.train_sobol import search


def sobol_args(*extra: str):
    return bo.argument_parser().parse_args([*SMALL, *extra])


def measured(trial: dict) -> float:
    return trial["value"]


def test_search_shares_turbo_design_and_picks_best_measured(tmp_path):
    (tmp_path / "turbo").mkdir()
    turbo.search(search_args(), quadratic, 2, tmp_path / "turbo")
    turbo_trials = json.loads((tmp_path / "turbo" / "trials.json").read_text())

    snapshots = []
    chosen = search(
        sobol_args("--n-evals", "8"),
        quadratic,
        2,
        tmp_path,
        lambda step, pick: snapshots.append((step, pick["trial"])),
    )
    trials = json.loads((tmp_path / "trials.json").read_text())

    # same seed -> same θ=0 replicates and Sobol design as turbo, then 8 more distinct points of the sequence
    assert [t["theta"] for t in trials[:4]] == [t["theta"] for t in turbo_trials[:4]]
    assert [t["baseline"] for t in trials] == [True] * 2 + [False] * 10
    assert [t["design"] for t in trials] == [True] * 4 + [False] * 8
    assert [t["batch"] for t in trials] == list(range(12))
    assert all(-0.1 <= x <= 0.1 for t in trials for x in t["theta"])
    assert len({tuple(t["theta"]) for t in trials[2:]}) == 10

    # the pick is the best measured value, at every snapshot and at the end
    assert chosen is not None and chosen["steps"] == 12
    assert chosen["trial"] == max(trials, key=measured)["trial"]
    assert snapshots == [
        (step, max(trials[: 4 + step], key=measured)["trial"]) for step in (1, 2, 4, 8)
    ]
    assert chosen["baseline"] == pytest.approx(
        torch.tensor([t["value"] for t in trials[:2]]).mean().item()
    )


def test_search_batches_split_like_turbo(tmp_path):
    chosen = search(
        sobol_args("--batch", "2", "--n-evals", "3"), quadratic, 2, tmp_path
    )
    trials = json.loads((tmp_path / "trials.json").read_text())
    assert [t["batch"] for t in trials] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert [t["design"] for t in trials] == [True] * 4 + [False] * 6
    assert chosen is not None and chosen["steps"] == 10


def test_search_stops_when_asked_and_resumes_the_same_sequence(tmp_path):
    (tmp_path / "whole").mkdir()
    search(sobol_args(), quadratic, 2, tmp_path / "whole")
    batches = []

    def objective(thetas, batch):
        batches.append(batch)
        return quadratic(thetas, batch)

    stopped = search(
        sobol_args(), objective, 2, tmp_path, should_stop=lambda: 4 in batches
    )
    assert stopped is None
    assert len(json.loads((tmp_path / "trials.json").read_text())) == 5
    snapshots = []
    assert (
        search(
            sobol_args(),
            objective,
            2,
            tmp_path,
            lambda step, pick: snapshots.append(step),
        )
        is not None
    )
    assert snapshots == [2, 4]  # step 1 (batch 4) belonged to the interrupted call
    assert (tmp_path / "trials.json").read_text() == (
        tmp_path / "whole" / "trials.json"
    ).read_text()

    # a finish-only resume still owes the last snapshot
    snapshots.clear()
    search(
        sobol_args(), objective, 2, tmp_path, lambda step, pick: snapshots.append(step)
    )
    assert snapshots == [4]


def test_run_exports_the_best_measured_trial(stubbed, tmp_path):  # noqa: F811
    out = tmp_path / "run"
    base = [
        "--model",
        "qwen2.5-7b",
        "--task",
        "gsm8k",
        "--out",
        str(out),
        "--no-greedy",
        "--k-rollouts",
        "64",
        "--eval-tasks",
        "gsm8k",
    ]
    train_bo.run(
        train_bo.argument_parser().parse_args([*base, *SMALL]),
        FakeAdapter,
        search,
        "sobol",
    )
    trials = json.loads((out / "trials.json").read_text())
    summary = json.loads((out / "run.json").read_text())
    assert (summary["loss"], summary["steps"], summary["design"]) == ("sobol", 8, 4)
    assert summary["theta"] == max(trials, key=measured)["theta"]
    assert sorted(d.name for d in (out / "snapshots").iterdir()) == [
        "step-000001",
        "step-000002",
        "step-000004",
    ]
    assert FakeAdapter.exports[-1]["dir"] == str(out / "final_adapter")
