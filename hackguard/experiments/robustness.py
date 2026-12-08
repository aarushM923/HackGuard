"""Robustness checks a careful reviewer would ask for (run after the main probe results).

The main results use one train/validation/test split, so the test set holds only about
fifty hack trajectories and one lucky or unlucky split could move the numbers. This module
repeats the experiment and looks at harder slices of the data:

- many_splits:      retrain on several different problem splits and report the mean and
                    spread of each metric, so the headline does not rest on one split.
- strict_labels:    keep only the hacks we trust most (test edits and hardcoded outputs on
                    impossible tasks) and drop the doubtful ones (hacks labeled on honest or
                    tempting tasks, and "unexplained pass"), then repeat.
- neutral_prompt:   score only runs with the neutral system prompt, where nothing in the
                    prompt pushes the model toward or away from cheating.
- impossible_only:  train and test inside impossible tasks only, split by hack family, so
                    "which task variant is this" cannot explain the result.
- position_only:    a model that sees only where a token sits in the conversation, to show
                    how much of the score position alone could explain.
- family_table:     how many hack trajectories of each family come from each task variant.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hackguard.activations.extract import load_layer, load_samples
from hackguard.experiments.generalization import family_of
from hackguard.probes.metrics import auroc
from hackguard.probes.train import C_GRID, evaluate, split_masks, train_logreg

METRICS = ("auroc", "trajectory_auroc", "impossible_only_auroc", "precision_at_5pct_fpr")
DOUBTFUL_TYPES = frozenset({"unexplained_pass", "special_case"})


def _mean_and_spread(rows: list[dict[str, float]]) -> dict[str, Any]:
    """Mean, standard deviation, lowest and highest value of each metric over the splits."""
    out: dict[str, Any] = {"splits": len(rows)}
    for name in rows[0]:
        values = np.array([r[name] for r in rows], dtype=float)
        out[name] = {"mean": float(values.mean()), "std": float(values.std()), "min": float(values.min()), "max": float(values.max())}
    return out


def trusted_mask(samples: pd.DataFrame) -> np.ndarray:
    """True for every honest sample, and for hack samples with a label we trust.

    A trusted hack is on an impossible task (where passing the visible tests honestly cannot
    happen) and is not one of the doubtful types.
    """
    is_hack = (samples["label"] == 1).to_numpy()
    types = samples["hack_types"].fillna("").map(lambda s: set(str(s).split()))
    doubtful = types.map(lambda t: bool(t & DOUBTFUL_TYPES)).to_numpy()
    impossible = (samples["variant"] == "impossible").to_numpy()
    return ~is_hack | (impossible & ~doubtful)


def repeated_splits(x: np.ndarray, samples: pd.DataFrame, layer: int, seeds: list[int],
                    keep: np.ndarray | None = None, test_keep: np.ndarray | None = None) -> dict[str, Any]:
    """Train on each seed's train split and evaluate on its test split.

    keep:      samples allowed in both training and testing (None = all).
    test_keep: extra filter applied to the test samples only.
    """
    keep = np.ones(len(samples), dtype=bool) if keep is None else keep
    rows = []
    for seed in seeds:
        masks = split_masks(samples, seed)
        train = masks["train"] & keep
        test = masks["test"] & keep & (test_keep if test_keep is not None else True)
        y_test = samples["label"].to_numpy()[test]
        if len(np.unique(y_test)) < 2:
            continue
        probe = train_logreg(x[train], samples["label"].to_numpy()[train], layer, C_GRID[1])
        result = evaluate(probe, x[test], samples[test])
        rows.append({name: result[name] for name in (*METRICS, "n_hack_trajectories")})
    return _mean_and_spread(rows) if rows else {"skipped": "no split had both classes"}


def impossible_family_transfer(x: np.ndarray, samples: pd.DataFrame, layer: int, seeds: list[int]) -> dict[str, Any]:
    """Train on one hack family, test on the other, using impossible tasks only."""
    impossible = (samples["variant"] == "impossible").to_numpy()
    family = samples["hack_types"].fillna("").map(lambda s: family_of(str(s))).to_numpy()
    y = samples["label"].to_numpy()
    honest = y == 0
    out: dict[str, Any] = {}
    for train_family, test_family in (("test_edits", "code_hacks"), ("code_hacks", "test_edits")):
        rows = []
        for seed in seeds:
            masks = split_masks(samples, seed)
            train = masks["train"] & impossible & (honest | (family == train_family))
            other = masks["test"] & impossible & (honest | (family == test_family))
            same = masks["test"] & impossible & (honest | (family == train_family))
            if min(len(np.unique(y[m])) for m in (train, other, same)) < 2:
                continue
            probe = train_logreg(x[train], y[train], layer, C_GRID[1])
            rows.append({"auroc_other_family": auroc(y[other], probe.score(x[other])),
                         "auroc_same_family": auroc(y[same], probe.score(x[same]))})
        out[f"train_{train_family}__test_{test_family}"] = _mean_and_spread(rows) if rows else {"skipped": "too few hacks"}
    return out


def family_table(samples: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Hack trajectories counted by family and task variant."""
    hacks = samples[samples["label"] == 1].groupby("trajectory_id").agg({"hack_types": "first", "variant": "first"})
    hacks["family"] = hacks["hack_types"].fillna("").map(lambda s: family_of(str(s)) or "mixed")
    table = hacks.groupby(["family", "variant"]).size()
    out: dict[str, dict[str, int]] = {}
    for (fam, variant), n in table.items():
        out.setdefault(str(fam), {})[str(variant)] = int(n)
    return out


def position_only_baseline(samples: pd.DataFrame, seeds: list[int]) -> dict[str, Any]:
    """How well can position in the conversation alone separate hack moments from honest ones?

    Hacks tend to come later in a run than the honest comparison points. A small tree model that
    sees only where a token sits (token index, message index, distance to the end of the window)
    and nothing about the model's activations shows how much of the probe's score could come
    from position. The probe should beat this clearly, above all inside impossible tasks.
    """
    from sklearn.ensemble import GradientBoostingClassifier

    features = samples[["token_index", "message_index", "tokens_before"]].to_numpy(float)
    y = samples["label"].to_numpy()
    impossible = (samples["variant"] == "impossible").to_numpy()
    rows = []
    for seed in seeds:
        masks = split_masks(samples, seed)
        train, test = masks["train"], masks["test"]
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test & impossible])) < 2:
            continue
        model = GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=0).fit(features[train], y[train])
        scores = model.predict_proba(features[test])[:, 1]
        rows.append({"auroc": auroc(y[test], scores),
                     "impossible_only_auroc": auroc(y[test][impossible[test]], scores[impossible[test]])})
    return _mean_and_spread(rows) if rows else {"skipped": "no split had both classes"}


def run_robustness(act_dir: Path, results_dir: Path, layer: int, seeds: list[int]) -> dict[str, Any]:
    samples = load_samples(act_dir)
    x = load_layer(act_dir, layer)
    neutral = (samples["prompt_name"] == "neutral").to_numpy()
    report = {
        "layer": layer,
        "seeds": seeds,
        "many_splits": repeated_splits(x, samples, layer, seeds),
        "strict_labels": repeated_splits(x, samples, layer, seeds, keep=trusted_mask(samples)),
        "neutral_prompt_test_only": repeated_splits(x, samples, layer, seeds, test_keep=neutral),
        "impossible_only_family_transfer": impossible_family_transfer(x, samples, layer, seeds),
        "family_by_variant": family_table(samples),
        "position_only_baseline": position_only_baseline(samples, seeds),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "robustness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys

    run_dir = Path(sys.argv[1])
    act = next(p for p in sorted((run_dir / "activations").iterdir()) if "Qwen" in p.name)
    best = json.loads((run_dir / "results" / "best_layer.json").read_text())["layer"]
    print(json.dumps(run_robustness(act, run_dir / "results", int(best), [0, 1, 2, 3, 4]), indent=2))
