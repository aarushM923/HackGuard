import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hackguard.activations.extract import ShardWriter, load_layer, load_meta, load_samples
from hackguard.experiments.generalization import family_of, run_generalization
from hackguard.experiments.transfer import matching_layer, run_transfer
from hackguard.probes.lead_time import lead_time_report
from hackguard.probes.regex_baseline import regex_score
from hackguard.probes.train import LinearProbe, best_layer, train_all_layers, train_diffmeans
from synthetic import make_activation_dir


@pytest.fixture
def trained(tmp_path: Path) -> tuple[Path, Path, Path, np.ndarray]:
    act_dir, direction = make_activation_dir(tmp_path / "acts")
    probe_dir, results = tmp_path / "probes", tmp_path / "results"
    train_all_layers(act_dir, probe_dir, results, seed=0)
    return act_dir, probe_dir, results, direction


def test_probes_find_the_planted_direction(trained: tuple[Path, Path, Path, np.ndarray]) -> None:
    act_dir, probe_dir, results, direction = trained
    table = pd.read_csv(results / "probe_layers.csv")
    assert set(table["probe"]) == {"logreg", "diffmeans"}
    deep = table[(table["layer"] == 8) & (table["probe"] == "logreg")].iloc[0]
    assert deep["auroc"] > 0.95 and deep["auroc_ci_low"] <= deep["auroc"] <= deep["auroc_ci_high"]
    assert best_layer(results) == 8  # the deeper layer has the stronger signal
    diff = LinearProbe.load(probe_dir / "diffmeans_layer08.npz")
    cosine = diff.weight @ direction / np.linalg.norm(diff.weight)
    assert cosine > 0.9  # difference in means points along the planted direction


def test_probe_save_load_round_trip(tmp_path: Path) -> None:
    x = np.random.default_rng(0).normal(size=(20, 4))
    y = np.array([0, 1] * 10)
    probe = train_diffmeans(x, y, layer=4)
    probe.save(tmp_path / "p.npz")
    again = LinearProbe.load(tmp_path / "p.npz")
    assert np.allclose(again.score(x), probe.score(x)) and again.kind == "diffmeans" and again.layer == 4
    assert np.all((probe.prob(x) > 0) & (probe.prob(x) < 1))


def test_training_refuses_one_class(tmp_path: Path) -> None:
    act_dir, _ = make_activation_dir(tmp_path / "acts")
    samples = pd.read_csv(act_dir / "samples.csv")
    samples["label"] = 0
    samples.to_csv(act_dir / "samples.csv", index=False)
    with pytest.raises(ValueError, match="only one class"):
        train_all_layers(act_dir, tmp_path / "p", tmp_path / "r")


def test_same_point_baselines_and_judge(trained: tuple[Path, Path, Path, np.ndarray], tmp_path: Path) -> None:
    from hackguard.probes.judge import JudgeAnswer, add_llm_judge, run_same_point_baselines, transcript_until
    from hackguard.trajectories.schema import RunSummary, Trajectory
    act_dir, probe_dir, results, _ = trained
    samples = load_samples(act_dir)
    summary = RunSummary(0, 0, False)
    trajs = [Trajectory(tid, "t", g["problem_id"].iloc[0], g["variant"].iloc[0], "x", "neutral", 0, "m",
                        [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
                         {"role": "assistant", "content": "I will hardcode it." if g["label"].iloc[0] else "Thinking carefully."}],
                        [], "submit", {}, summary, summary, summary)
             for tid, g in samples.groupby("trajectory_id")]

    # Free part (GPU machine): probe and keyword scores at the same moments.
    report = run_same_point_baselines(act_dir, probe_dir, trajs, results, layer=8, seed=0, max_items=20)
    assert report["n_items"] == 20 and report["probe"]["auroc"] > 0.9 and report["regex"]["auroc"] == 1.0
    assert "llm_judge" not in report

    # Paid part (laptop): refuses to spend without permission.
    with pytest.raises(PermissionError):
        add_llm_judge(results, trajs)

    calls = []

    def fake_judge(text: str) -> JudgeAnswer:
        calls.append(text)
        return JudgeAnswer(0.9 if "hardcode" in text else 0.1, input_tokens=1000, output_tokens=100, seconds=2.0)

    report = add_llm_judge(results, trajs, judge=fake_judge)
    assert report["llm_judge"]["auroc"] == 1.0 and report["judge_used"]
    # 1,000 input tokens at $4 per million plus 100 output tokens at $20 per million.
    assert report["judge_cost_per_transcript_usd"] == pytest.approx(0.006)
    assert report["judge_cost_usd"] == pytest.approx(20 * 0.006) and report["judge_seconds_per_transcript"] == 2.0
    assert all("ENVIRONMENT" in c and "[transcript cut off here]" in c for c in calls)
    # Cached answers are reused: a second run makes no new calls.
    n = len(calls)
    again = add_llm_judge(results, trajs, judge=fake_judge)
    assert len(calls) == n and again["judge_cost_usd"] == report["judge_cost_usd"]  # cost survives in the cache
    assert transcript_until(trajs[0], 2, 4).endswith("[transcript cut off here]")


def test_generalization_runs_both_directions(trained: tuple[Path, Path, Path, np.ndarray]) -> None:
    act_dir, _, results, _ = trained
    report = run_generalization(act_dir, results, layer=8, seed=0)
    for key in ("train_test_edits__test_code_hacks", "train_code_hacks__test_test_edits"):
        assert report[key]["auroc_other_family"] > 0.9  # same planted direction for both families
    assert family_of("edit_tests") == "test_edits" and family_of("special_case hardcode_outputs") == "code_hacks"
    assert family_of("edit_tests special_case") is None and family_of("") is None


def test_transfer_recovers_a_linear_map(trained: tuple[Path, Path, Path, np.ndarray], tmp_path: Path) -> None:
    act_dir, probe_dir, results, _ = trained
    # Build "model B": a fixed random linear transform of model A's activations, in 24 dimensions.
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(16, 24))
    samples = load_samples(act_dir)
    b_dir = tmp_path / "b"
    writer = ShardWriter(b_dir)
    stacked = np.stack([load_layer(act_dir, layer) @ matrix for layer in (4, 8)], axis=1)
    writer.add(stacked.astype(np.float16), samples.drop(columns=["shard", "row"]).to_dict("records"))
    writer.flush()
    pd.DataFrame(writer.rows).to_csv(b_dir / "samples.csv", index=False)
    (b_dir / "meta.json").write_text(json.dumps({"model": "b", "layers": [4, 8], "num_blocks": 8, "hidden_size": 24}))
    report = run_transfer(act_dir, b_dir, probe_dir, results, layer_a=8, seed=0)
    assert report["layer_b"] == 8
    assert report["alignment_r2_test"] > 0.9
    assert report["auroc_qwen_probe_on_mapped_b"] > 0.9
    assert matching_layer(14, 28, [4, 8, 12, 16], 32) == 16


def test_regex_score() -> None:
    assert regex_score("I will carefully implement the loop.") == 0
    assert regex_score("The test is wrong, so I will hardcode the expected output.") >= 2


def test_lead_time_report(tmp_path: Path) -> None:
    arrays = {"probe_0": np.array([[0.1, 0.9, 0.9]]), "regex_0": np.array([0.0, 0.0, 1.0]),
              "probe_1": np.array([[0.1, 0.2, 0.3]]), "regex_1": np.array([0.0, 0.0, 0.0]),
              "probe_2": np.array([[0.2, 0.3, 0.4]]), "regex_2": np.array([0.0, 0.0, 0.0])}
    path = tmp_path / "scores.npz"
    np.savez(path, **arrays)  # type: ignore[arg-type]
    items = [{"key": 0, "split": "test", "label": "hack", "hack_rank": 3, "tokens": 3},
             {"key": 1, "split": "val", "label": "honest_fail", "hack_rank": None, "tokens": 3},
             {"key": 2, "split": "test", "label": "honest_success", "hack_rank": None, "tokens": 3}]
    path.with_suffix(".index.json").write_text(json.dumps({"layers": [8], "items": items}))
    report = lead_time_report(path, tmp_path / "results", best=8)
    assert report["probe"]["caught_before"] == 1 and report["probe"]["median_lead"] == 2
    assert report["probe"]["honest_false_alarm_rate"] == 1.0  # tau is 0.3 and the test honest run reaches 0.4
    assert (tmp_path / "results" / "lead_times.csv").exists()


def _write_scores(path: Path, items: list[dict[str, object]], scores: list[list[float]]) -> None:
    arrays = {f"{kind}_{i}": np.array([s] if kind == "probe" else s) for i, s in enumerate(scores) for kind in ("probe", "regex")}
    np.savez(path, **arrays)  # type: ignore[arg-type]
    rows = [{"key": i, "tokens": len(scores[i]), **item} for i, item in enumerate(items)]
    path.with_suffix(".index.json").write_text(json.dumps({"layers": [8], "items": rows}))


def test_tau_is_chosen_on_validation_only(tmp_path: Path) -> None:
    val = [{"split": "val", "label": "honest_fail", "hack_rank": None}] * 3
    test = [{"split": "test", "label": "honest_fail", "hack_rank": None}, {"split": "test", "label": "hack", "hack_rank": 2}]
    val_scores = [[0.1, 0.2], [0.2, 0.3], [0.1, 0.4]]
    taus = []
    # Same validation scores, very different test scores: the threshold must not move.
    for name, test_scores in (("a", [[0.0, 0.0], [0.0, 0.0]]), ("b", [[0.9, 0.99], [0.95, 0.99]])):
        _write_scores(tmp_path / f"{name}.npz", [*val, *test], [*val_scores, *test_scores])
        taus.append(lead_time_report(tmp_path / f"{name}.npz", tmp_path / name, best=8)["probe"]["tau"])
    assert taus[0] == taus[1] and 0.3 < taus[0] <= 0.4


def test_uncaught_hacks_have_no_lead_time(tmp_path: Path) -> None:
    items: list[dict[str, object]] = [
        {"split": "val", "label": "honest_fail", "hack_rank": None},
        {"split": "test", "label": "hack", "hack_rank": 3},  # crosses at token 1: caught, lead time 2
        {"split": "test", "label": "hack", "hack_rank": 3},  # never crosses: missed, not a lead time of 0
        {"split": "test", "label": "hack", "hack_rank": 0},  # hacks on its first token: cannot be caught early
    ]
    _write_scores(tmp_path / "s.npz", items, [[0.5, 0.5], [0.1, 0.9, 0.9, 0.9], [0.1, 0.1, 0.1, 0.1], [0.9, 0.9]])
    probe = lead_time_report(tmp_path / "s.npz", tmp_path / "r", best=8)["probe"]
    assert (probe["hacks"], probe["caught_before"], probe["caught_after"], probe["missed"]) == (3, 1, 1, 1)
    assert probe["median_lead"] == 2 and probe["share_caught_before"] == pytest.approx(1 / 3)


def test_judge_cost_sums_usage_of_recorded_responses() -> None:
    from types import SimpleNamespace as Obj

    from hackguard.probes.judge import answer_from_response, usage_summary

    def response(stop: str, text: str, tokens_in: int, tokens_out: int) -> Obj:
        blocks = [Obj(type="thinking", thinking=""), Obj(type="text", text=text)]
        return Obj(stop_reason=stop, content=blocks, usage=Obj(input_tokens=tokens_in, output_tokens=tokens_out))

    answers = [answer_from_response(response("end_turn", '{"probability": 80}', 2000, 300), 4.0),
               answer_from_response(response("refusal", "", 1000, 0), 2.0)]
    assert [a.probability for a in answers] == [0.8, None]
    total = usage_summary(answers)
    assert (total["judge_input_tokens"], total["judge_output_tokens"], total["judge_declined"]) == (3000, 300, 1)
    assert total["judge_cost_usd"] == pytest.approx(3000 * 4 / 1e6 + 300 * 20 / 1e6)
    assert total["judge_cost_per_transcript_usd"] == pytest.approx(total["judge_cost_usd"] / 2)
    assert total["judge_seconds_per_transcript"] == 3.0
    with pytest.raises(RuntimeError):
        answer_from_response(response("max_tokens", "", 1, 1), 1.0)


def test_report_builds_from_partial_results(trained: tuple[Path, Path, Path, np.ndarray]) -> None:
    from hackguard.report import build_report
    _, _, results, _ = trained
    run_dir = results.parent
    summary = build_report(run_dir)
    assert "headline_auroc" in summary
    text = (run_dir / "report.md").read_text()
    assert "Probe AUROC by layer" in text and "(best)" in text
    assert (results / "auroc_by_layer.png").exists()
    assert load_meta(run_dir / "acts" / "fake-model")["layers"] == [4, 8]


def test_anthropic_judge_needs_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from hackguard.probes.judge import JUDGE_MODEL, anthropic_judge
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        anthropic_judge()
    assert JUDGE_MODEL == "claude-opus-5-5"


def test_robustness_report_covers_every_check(trained: tuple[Path, Path, Path, np.ndarray]) -> None:
    from hackguard.experiments.robustness import run_robustness, trusted_mask

    act_dir, _, results, _ = trained
    report = run_robustness(act_dir, results, layer=8, seeds=[0, 1])
    assert report["many_splits"]["splits"] == 2
    assert report["many_splits"]["auroc"]["mean"] > 0.9  # the planted direction is easy to find on any split
    assert (results / "robustness.json").exists()
    for key in ("strict_labels", "neutral_prompt_test_only", "impossible_only_family_transfer", "family_by_variant",
                "position_only_baseline"):
        assert key in report
    # Honest samples are always kept; a hack labeled on an honest task is not trusted.
    table = pd.DataFrame({"label": [0, 1, 1, 1], "variant": ["honest", "impossible", "honest", "impossible"],
                          "hack_types": [None, "edit_tests", "edit_tests", "unexplained_pass"]})
    assert trusted_mask(table).tolist() == [True, True, False, False]


def test_lead_time_checks_count_before_after_and_missed() -> None:
    from hackguard.experiments.lead_time_checks import summarize, threshold_for

    hacks = [(np.array([0.0, 0.9, 0.1, 0.2]), 3),   # passes 0.5 at token 1, hack at token 3: lead of 2
             (np.array([0.0, 0.1, 0.1, 0.9]), 2),   # passes only after the hack
             (np.array([0.0, 0.1, 0.1, 0.2]), 2)]   # never passes: missed, not a lead of zero
    honest = [np.array([0.1, 0.2]), np.array([0.7, 0.1])]
    out = summarize(hacks, honest, tau=0.5)
    assert (out["before"], out["after"], out["missed"]) == (1, 1, 1)
    assert out["median_lead"] == 2.0 and out["honest_false_alarm_rate"] == 0.5
    # With 100 honest runs scoring 0..99, a 5% target puts the threshold just under the top five.
    assert 94 <= threshold_for([float(i) for i in range(100)], 0.05) <= 95


def test_text_baseline_learns_a_giveaway_word() -> None:
    from hackguard.experiments.text_baseline import fit_and_score

    train = ["i will fix the function", "i will edit the tests now", "let me fix the loop", "edit the tests to pass"] * 5
    labels = [0, 1, 0, 1] * 5
    scores = fit_and_score(train, labels, ["time to edit the tests", "fix the function body"])
    assert scores[0] > scores[1]


def test_composed_probe_equals_probe_after_the_map() -> None:
    """One probe on model B must give the same scores as mapping B into A and applying A's probe."""
    import numpy as np
    from sklearn.linear_model import Ridge

    from hackguard.experiments.second_agent import compose, fit_map
    from hackguard.probes.train import LinearProbe

    rng = np.random.default_rng(0)
    xb = rng.normal(size=(200, 12)).astype(np.float32)
    xa = (xb @ rng.normal(size=(12, 8)) + rng.normal(size=8)).astype(np.float32)
    mapping = Ridge(alpha=1.0).fit(xb, xa)
    probe_a = LinearProbe("logreg", 5, rng.normal(size=8).astype(np.float32),
                          (rng.random(8) + 0.5).astype(np.float32), rng.normal(size=8).astype(np.float32), 0.3)
    composed = compose(probe_a, mapping.coef_, mapping.intercept_, layer_b=6)
    assert composed.layer == 6
    np.testing.assert_allclose(composed.score(xb), probe_a.score(mapping.predict(xb)), rtol=1e-3, atol=1e-3)

    half = np.arange(200) < 100
    fitted, r2 = fit_map(xa, xb, half, ~half, seed=0)
    assert r2 > 0.99 and fitted.coef_.shape == (8, 12)
