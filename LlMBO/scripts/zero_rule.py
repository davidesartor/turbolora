"""Tables tab_zero_rule_{bo,tau}.tex and macros numbers_zero_rule.tex: LlMBO with the θ = 0 rule against no rule."""

import numpy as np

from common import (
    INSTRUCTS,
    LARGE,
    OBJECTIVE_METRIC,
    OUT,
    PRIMARY,
    SMALL,
    TAU,
    TAU_GRID,
    TAU_SCORES,
    bench_label,
    load_data,
    logo_label,
    paired,
    without_zero_rule,
)
from tables import U_WORDS, pm, tabular, with_se

US = [1, 2, 4, 8]
GROUPS = (("Large", LARGE), ("Small", SMALL), ("Inst", INSTRUCTS))
OBJECTIVES = (("bo", "Noisy"), ("bo-greedy", "Greedy"))


def reverted(
    cells: dict, objective: str, models: list[str], us: list[int]
) -> list[bool]:
    return [
        r["reverted"]
        for m in models
        for u in us
        for r in cells[m][objective].get(u, [])
        if "reverted" in r
    ]


def rule_table(cells: dict, raw: dict, objective: str) -> str:
    """One row per model and u: share reverted, then the paired gap to GRPO without and with the rule per primary bench."""
    k = OBJECTIVE_METRIC[objective]
    rows = []
    for i, model in enumerate(LARGE + SMALL + INSTRUCTS):
        if i and model in (SMALL[0], INSTRUCTS[0]):
            rows.append(r"\midrule")
        for u in US:
            if not (flags := reverted(cells, objective, [model], [u])):
                continue
            cols = [
                logo_label(model) if u == US[0] else "",
                str(u),
                f"{100 * np.mean(flags):.0f}",
            ]
            cols += [
                pm(paired(c, objective, "grpo", k, [u], [model], b))
                for b in PRIMARY
                for c in (raw, cells)
            ]
            rows.append(" & ".join(cols) + r" \\")
    return tabular(
        "l c c cc cc",
        [
            r" & & & "
            + " & ".join(
                rf"\multicolumn{{2}}{{c}}{{{bench_label(b)}}}" for b in PRIMARY
            )
            + r" \\",
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r"Model & $u$ & reverted (\%) & "
            + " & ".join(["no rule", "rule"] * len(PRIMARY))
            + r" \\",
        ],
        rows,
    )


def tau_table(cells: dict) -> str:
    """Per τ on the grid: the tuning score (mean gain over the base, points) and the share reverted, per objective."""
    rows = []
    for tau in TAU_GRID:
        cols = ["no rule" if tau == 0 else f"{tau:g}"]
        for objective, _ in OBJECTIVES:
            flags = [
                bool(r.get("pbeat")) and r["pbeat"][max(r["pbeat"])] < tau
                for m in LARGE + SMALL
                for u in [1, 2, 4]
                for r in cells[m][objective].get(u, [])
            ]
            score = f"{TAU_SCORES[objective][tau]:+.2f}"
            cols += [
                rf"\textbf{{{score}}}" if tau == TAU[objective] else score,
                f"{100 * np.mean(flags):.0f}",
            ]
        rows.append(" & ".join(cols) + r" \\")
    return tabular(
        "c cc cc",
        [
            r" & "
            + " & ".join(
                rf"\multicolumn{{2}}{{c}}{{trained on {'pass rate' if o == 'bo' else 'greedy accuracy'}}}"
                for o, _ in OBJECTIVES
            )
            + r" \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"$\tau$ & gain & reverted (\%) & gain & reverted (\%) \\",
        ],
        rows,
    )


def main(baselines: dict, cells: dict) -> None:
    raw = without_zero_rule(cells)
    for objective in [o for o, _ in OBJECTIVES if TAU[o] > 0]:
        (OUT / f"tab_zero_rule_{objective.replace('-', '_')}.tex").write_text(
            rule_table(cells, raw, objective) + "\n"
        )
    (OUT / "tab_zero_rule_tau.tex").write_text(tau_table(cells) + "\n")

    # macros: tuned τ, then pooled gaps to GRPO without / with the rule and share reverted, per objective, group and u
    out = {}
    for objective, name in OBJECTIVES:
        k = OBJECTIVE_METRIC[objective]
        out[f"zeroRule{name}Tau"] = f"{TAU[objective]:g}"
        out[f"zeroRule{name}GainNoRule"] = f"{TAU_SCORES[objective][0]:+.2f}"
        out[f"zeroRule{name}GainRule"] = f"{TAU_SCORES[objective][TAU[objective]]:+.2f}"
        for group, models in GROUPS:
            for u in US:
                for bench, bname in zip(PRIMARY, ("Gsm", "MathFive")):
                    for c, tag in ((raw, "NoRule"), (cells, "Rule")):
                        if vals := paired(c, objective, "grpo", k, [u], models, bench):
                            out[f"zeroRule{name}{group}U{U_WORDS[u]}{bname}{tag}"] = (
                                with_se(vals)
                            )
                if flags := reverted(cells, objective, models, [u]):
                    out[f"zeroRule{name}{group}U{U_WORDS[u]}Reverted"] = (
                        f"{100 * np.mean(flags):.0f}"
                    )
    (OUT / "numbers_zero_rule.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
    )


if __name__ == "__main__":
    main(*load_data())
