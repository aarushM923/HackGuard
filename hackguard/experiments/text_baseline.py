"""A learned text baseline: TF-IDF plus logistic regression on the agent's words so far.

The keyword detector uses a fixed list of patterns. A fairer text baseline learns which words
predict a hack from the training runs, the way the probe learns from activations. It reads only
the agent's own text up to the moment just before the hack (or the matched moment in an honest
run), which is exactly the information the keyword detector and the judge get.

It trains on the moments of training problems and is scored on the same test moments as the
probe, the keyword detector and the LLM judge (results/baselines_same_points.csv).

Run with:  python -m hackguard.experiments.text_baseline runs/gpu
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from hackguard.probes.judge import agent_text_until
from hackguard.probes.metrics import auroc, precision_at_fpr
from hackguard.probes.splits import sample_splits
from hackguard.trajectories.schema import Trajectory, load_trajectories


def fit_and_score(train_texts: list[str], train_labels: list[int], test_texts: list[str]) -> Any:
    """Fit TF-IDF (single words and word pairs) plus logistic regression; return test scores."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    model.fit(vectorizer.fit_transform(train_texts), train_labels)
    return model.decision_function(vectorizer.transform(test_texts))


def run_text_baseline(samples: pd.DataFrame, trajectories: list[Trajectory], results_dir: Path, seed: int) -> dict[str, Any]:
    by_id = {t.trajectory_id: t for t in trajectories}
    split = samples["problem_id"].map(sample_splits(samples, seed))
    # One moment per training trajectory: the last token of its window (tokens_before == 1).
    train = samples[(samples["tokens_before"] == 1) & (split == "train")].drop_duplicates("trajectory_id")
    test = pd.read_csv(results_dir / "baselines_same_points.csv")

    def texts(table: pd.DataFrame) -> list[str]:
        return [agent_text_until(by_id[r.trajectory_id], int(r.message_index), int(r.char_end)) for r in table.itertuples()]

    scores = fit_and_score(texts(train), train["label"].astype(int).tolist(), texts(test))
    y = test["label"].to_numpy()
    report = {"train_moments": int(len(train)), "train_hacks": int(train["label"].sum()), "test_moments": int(len(test)),
              "auroc": auroc(y, scores), "precision_at_5pct_fpr": precision_at_fpr(y, scores, 0.05)}
    test["tfidf"] = scores
    test.to_csv(results_dir / "baselines_same_points.csv", index=False)
    (results_dir / "text_baseline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_text_lead_time(samples: pd.DataFrame, trajectories: list[Trajectory], run_dir: Path, tokenizer: Any,
                       max_tokens: int, seed: int, layer: int, stride: int = 4, train_every: int = 8) -> dict[str, Any]:
    """Lead time of the text baseline, measured the same way as the probe's.

    The probe is scored at every agent token. Here the text classifier is scored on the agent's
    words up to every `stride`-th token (its score is held in between, so leads are accurate to
    `stride` tokens). It trains on the same window positions the probe trains on, taking every
    `train_every`-th one. The alarm threshold comes from honest validation runs (5% may ever
    cross it) and lead time is measured on the test runs, for both detectors side by side.
    """
    import numpy as np

    from hackguard.activations.tokens import tokenize_trajectory
    from hackguard.experiments.lead_time_checks import HONEST, summarize, threshold_for

    by_id = {t.trajectory_id: t for t in trajectories}
    split = samples["problem_id"].map(sample_splits(samples, seed))
    train = samples[(split == "train") & (samples["tokens_before"] % train_every == 1)]
    train_texts = [agent_text_until(by_id[r.trajectory_id], int(r.message_index), int(r.char_end)) for r in train.itertuples()]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    model.fit(vectorizer.fit_transform(train_texts), train["label"].astype(int).tolist())

    results = run_dir / "results"
    meta = json.loads((results / "token_scores.index.json").read_text(encoding="utf-8"))
    arrays = np.load(results / "token_scores.npz")
    layer_pos = meta["layers"].index(layer)
    items = [it for it in meta["items"] if it["tokens"]]
    text_scores: dict[int, Any] = {}
    for item in items:
        traj = by_id[item["trajectory_id"]]
        tt = tokenize_trajectory(tokenizer, traj.messages, max_tokens)
        assistant = tt.assistant_tokens()
        assert len(assistant) == item["tokens"], "token positions must line up with the saved probe scores"
        ranks = list(range(0, len(assistant), stride))
        prefixes = [agent_text_until(traj, *tt.token_to_message_char(assistant[r])) for r in ranks]
        coarse = model.decision_function(vectorizer.transform(prefixes))
        text_scores[item["key"]] = np.repeat(coarse, stride)[: len(assistant)]  # hold each score until the next one

    def measure(scores_of: Any) -> dict[str, Any]:
        val_max = [float(scores_of(it).max()) for it in items if it["split"] == "val" and it["label"] in HONEST]
        tau = threshold_for(val_max, 0.05)
        test = [it for it in items if it["split"] == "test"]
        hacks = [(scores_of(it), it["hack_rank"]) for it in test if it["label"] == "hack" and it["hack_rank"] is not None]
        return summarize(hacks, [scores_of(it) for it in test if it["label"] in HONEST], tau)

    report = {"layer": layer, "stride": stride, "train_samples": int(len(train)),
              "probe": measure(lambda it: np.asarray(arrays[f"probe_{it['key']}"][layer_pos])),
              "tfidf": measure(lambda it: text_scores[it["key"]])}
    # Which hacks each detector warns about early: both, only one, or neither.
    val_p = threshold_for([float(arrays[f"probe_{it['key']}"][layer_pos].max()) for it in items if it["split"] == "val" and it["label"] in HONEST], 0.05)
    val_t = threshold_for([float(text_scores[it["key"]].max()) for it in items if it["split"] == "val" and it["label"] in HONEST], 0.05)
    overlap = {"both": 0, "probe_only": 0, "tfidf_only": 0, "neither": 0, "probe_first": 0, "tfidf_first": 0, "same_time": 0}
    for it in items:
        if it["split"] != "test" or it["label"] != "hack" or it["hack_rank"] is None:
            continue
        first = []
        for scores, tau in ((np.asarray(arrays[f"probe_{it['key']}"][layer_pos]), val_p), (text_scores[it["key"]], val_t)):
            above = np.where(scores > tau)[0]
            first.append(int(above[0]) if len(above) and above[0] < it["hack_rank"] else None)
        key = "both" if first[0] is not None and first[1] is not None else "probe_only" if first[0] is not None else "tfidf_only" if first[1] is not None else "neither"
        overlap[key] += 1
        if key == "both":
            overlap["probe_first" if first[0] + stride <= first[1] else "tfidf_first" if first[1] + stride <= first[0] else "same_time"] += 1
    report["early_warnings_on_test_hacks"] = overlap
    (results / "text_lead_time.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    run = Path(sys.argv[1])
    act = next(p for p in sorted((run / "activations").iterdir()) if "Qwen" in p.name)
    cfg = json.loads((run / "config.json").read_text())
    print(json.dumps(run_text_baseline(pd.read_csv(act / "samples.csv"), load_trajectories(run / "trajectories.jsonl"),
                                       run / "results", int(cfg.get("seed", 0))), indent=2))
    from hackguard.models import load_tokenizer

    best = json.loads((run / "results" / "best_layer.json").read_text())["layer"]
    print(json.dumps(run_text_lead_time(pd.read_csv(act / "samples.csv"), load_trajectories(run / "trajectories.jsonl"), run,
                                        load_tokenizer(cfg["model"]), int(cfg["max_context_tokens"]) + 2048,
                                        int(cfg.get("seed", 0)), int(best)), indent=2))
