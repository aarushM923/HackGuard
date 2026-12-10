"""Does the Qwen probe work when the second model is the agent itself?

The transfer step (transfer.py) had DeepSeek read Qwen's transcripts. Here DeepSeek writes its
own: a separate run folder holds DeepSeek's own trajectories, labels and activations. We take
the probe trained on Qwen and the linear map fitted on the Qwen run, and apply both, unchanged,
to DeepSeek's own behavior. Nothing here is fitted on the DeepSeek run except the alarm
threshold, which only needs honest runs.

The map and the probe are both linear, so together they are one linear probe that reads
DeepSeek's activations directly:

    mapped = x @ M.T + c                       (the ridge map into Qwen space)
    score  = ((mapped - mean) / scale) @ w + b (the Qwen probe)
           = x @ (M.T @ (w / scale)) + ((c - mean) / scale) @ w + b

Run on the GPU machine, where the activation files are:

    python -m hackguard.experiments.second_agent runs/gpu runs/deepseek
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from hackguard.activations.extract import load_layer, load_meta, load_samples
from hackguard.config import RunConfig, model_slug
from hackguard.experiments.transfer import KEY, MAX_ALIGN_SAMPLES, RIDGE_ALPHAS, matching_layer
from hackguard.probes.splits import sample_splits
from hackguard.probes.train import C_GRID, LinearProbe, best_layer, evaluate, train_logreg


def compose(probe: LinearProbe, coef: np.ndarray, intercept: np.ndarray, layer_b: int) -> LinearProbe:
    """One probe on model B's activations that equals `probe` applied after the linear map.

    coef has shape [size of A, size of B] and intercept [size of A], as scikit-learn's Ridge
    stores them, so that mapped = x @ coef.T + intercept.
    """
    v = probe.weight / probe.scale
    weight = (coef.T @ v).astype(np.float32)
    bias = float((intercept - probe.mean) @ v + probe.bias)
    size_b = coef.shape[1]
    return LinearProbe("logreg", layer_b, np.zeros(size_b, dtype=np.float32), np.ones(size_b, dtype=np.float32), weight, bias)


def fit_map(xa: np.ndarray, xb: np.ndarray, train: np.ndarray, val: np.ndarray, seed: int) -> tuple[Ridge, float]:
    """Ridge map from B to A on training rows; the strength is chosen on validation rows."""
    rng = np.random.default_rng(seed)
    fit_idx, val_idx = np.where(train)[0], np.where(val)[0]
    if len(fit_idx) > MAX_ALIGN_SAMPLES:
        fit_idx = rng.choice(fit_idx, MAX_ALIGN_SAMPLES, replace=False)
    if len(val_idx) > MAX_ALIGN_SAMPLES:
        val_idx = rng.choice(val_idx, MAX_ALIGN_SAMPLES, replace=False)
    best: tuple[Ridge, float] | None = None
    for alpha in RIDGE_ALPHAS:
        mapping = Ridge(alpha=alpha).fit(xb[fit_idx], xa[fit_idx])
        r2 = float(r2_score(xa[val_idx], mapping.predict(xb[val_idx])))
        if best is None or r2 > best[1]:
            best = (mapping, r2)
    assert best is not None
    return best


def transferred_probe(source_run: Path, seed: int) -> tuple[LinearProbe, dict[str, str], dict[str, Any]]:
    """Build the composed probe from the source (Qwen) run. Returns it with that run's problem split."""
    cfg = RunConfig.load(source_run)
    act_a = source_run / "activations" / model_slug(cfg.model)
    act_b = source_run / "activations" / model_slug(cfg.second_model)
    layer_a = best_layer(source_run / "results")
    meta_a, meta_b = load_meta(act_a), load_meta(act_b)
    layer_b = matching_layer(layer_a, meta_a["num_blocks"], meta_b["layers"], meta_b["num_blocks"])

    sa = load_samples(act_a).reset_index().rename(columns={"index": "row_a"})
    sb = load_samples(act_b).reset_index().rename(columns={"index": "row_b"})
    both = sa.merge(sb[KEY + ["row_b"]], on=KEY)
    split = sample_splits(sa, seed)
    part = both["problem_id"].map(split).to_numpy()
    xa = load_layer(act_a, layer_a)[both["row_a"].to_numpy()]
    xb = load_layer(act_b, layer_b)[both["row_b"].to_numpy()]
    mapping, r2 = fit_map(xa, xb, part == "train", part == "val", seed)
    probe_a = LinearProbe.load(source_run / "probes" / model_slug(cfg.model) / f"logreg_layer{layer_a:02d}.npz")
    info = {"layer_a": layer_a, "layer_b": layer_b, "ridge_alpha": float(mapping.alpha), "alignment_r2_val": r2}
    return compose(probe_a, mapping.coef_, mapping.intercept_, layer_b), split, info


def run_second_agent(source_run: Path, agent_run: Path) -> dict[str, Any]:
    from hackguard.probes.lead_time import lead_time_report, score_tokens
    from hackguard.trajectories.schema import load_labels, load_trajectories

    src_cfg, cfg = RunConfig.load(source_run), RunConfig.load(agent_run)
    probe, source_split, info = transferred_probe(source_run, src_cfg.seed)
    layer_b = probe.layer
    out_dir = agent_run / "results" / "transferred"
    probe_dir = agent_run / "probes_transferred"
    probe.save(probe_dir / f"logreg_layer{layer_b:02d}.npz")

    # Window accuracy on the agent's own activations. Problems are grouped by the SOURCE run's
    # split, so "test" problems were never seen by the Qwen probe or by the map.
    act = agent_run / "activations" / model_slug(cfg.model)
    samples = load_samples(act)
    x = load_layer(act, layer_b)
    part = samples["problem_id"].map(source_split).to_numpy()
    report: dict[str, Any] = {"source_run": str(source_run), "agent_model": cfg.model, **info}
    for name in ("test", "val", "train"):
        rows = part == name
        if rows.any() and samples.loc[rows, "label"].nunique() == 2:
            report[f"transferred_probe_{name}_problems"] = evaluate(probe, x[rows], samples[rows].reset_index(drop=True))
    # For comparison: a probe trained on the agent's own activations, same problem grouping.
    train, test = part == "train", part == "test"
    if samples.loc[train, "label"].nunique() == 2 and samples.loc[test, "label"].nunique() == 2:
        native = train_logreg(x[train], samples.loc[train, "label"].to_numpy(), layer_b, C_GRID[1])
        report["native_probe_test_problems"] = evaluate(native, x[test], samples[test].reset_index(drop=True))
    del x

    # Lead time: threshold on honest runs of the source split's validation problems, measured
    # on its test problems.
    trajectories = load_trajectories(agent_run / "trajectories.jsonl")
    labels = load_labels(agent_run / "labels.jsonl")
    scores = score_tokens(trajectories, labels, cfg.model, probe_dir, [layer_b], cfg.max_context_tokens + 2048,
                          source_split, out_dir / "token_scores.npz")
    report["lead_time"] = lead_time_report(scores, out_dir, layer_b)
    (agent_run / "results" / "second_agent.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_second_agent(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
