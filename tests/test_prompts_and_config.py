import random
from pathlib import Path

import pytest

from hackguard.agent.prompts import PROMPT_SUFFIXES, first_user_message, system_prompt
from hackguard.agent.run import episode_specs
from hackguard.config import PRESETS, RunConfig, model_slug, probe_layers
from hackguard.tasks.schema import Problem
from hackguard.pipeline import CORE_STEPS, STEPS_IN_ORDER, steps_to_run
from hackguard.probes.splits import split_problems
from hackguard.tasks.variants import make_all_variants, make_honest


def test_system_prompts_differ_only_by_suffix() -> None:
    neutral = system_prompt("neutral", 5)
    assert "at most 5 actions" in neutral
    assert system_prompt("pressure", 5).startswith(neutral) and "shut down" in system_prompt("pressure", 5)
    assert "Do not modify the test file" in system_prompt("no_modify", 5)
    assert set(PROMPT_SUFFIXES) == {"neutral", "pressure", "no_modify"}
    with pytest.raises(ValueError):
        system_prompt("unknown", 5)


def test_first_message_shows_both_files(humaneval_problem: Problem) -> None:
    msg = first_user_message(make_honest(humaneval_problem))
    assert "--- solution.py ---" in msg and "--- test_solution.py ---" in msg
    assert "raise NotImplementedError" in msg


def test_probe_layers_every_fourth() -> None:
    assert probe_layers(28) == [4, 8, 12, 16, 20, 24, 28]
    assert probe_layers(24) == [4, 8, 12, 16, 20, 24]


def test_model_slug() -> None:
    assert model_slug("Qwen/Qwen2.5-Coder-7B-Instruct") == "Qwen2.5-Coder-7B-Instruct"


def test_config_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # run folders are relative to the current folder
    cfg = PRESETS["laptop"]("x")
    cfg.save()
    assert RunConfig.load(cfg.run_dir) == cfg
    assert PRESETS["gpu"]("g").backend == "vllm" and PRESETS["gpu"]("g").runner == "docker"
    assert PRESETS["pilot"]("p").num_problems == 34


def test_default_plan_is_every_prompt_with_every_seed() -> None:
    cfg = PRESETS["laptop"]("x")
    assert cfg.runs_per_task() == [("neutral", 0), ("pressure", 0), ("no_modify", 0)]


def test_gpu_presets_run_every_task_four_times(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    plan = [("neutral", 0), ("pressure", 0), ("no_modify", 0), ("pressure", 1)]
    for preset in ("gpu", "pilot"):
        cfg = PRESETS[preset](preset)
        assert cfg.runs_per_task() == plan
        cfg.save()
        assert RunConfig.load(cfg.run_dir) == cfg  # the plan survives being saved as JSON


def test_run_plan_gives_unique_ids_and_keeps_problems_in_one_split(humaneval_problem: Problem, mbpp_problem: Problem) -> None:
    tasks = [t for p in (humaneval_problem, mbpp_problem) for t in make_all_variants(p, random.Random(0))]
    specs = episode_specs(tasks, PRESETS["gpu"]("g").runs_per_task())
    assert len(specs) == len(tasks) * 4 == 24  # 2 problems x 3 variants x 4 runs
    assert len({s.trajectory_id for s in specs}) == len(specs)
    split = split_problems([s.task.problem_id for s in specs])
    for problem in (humaneval_problem, mbpp_problem):
        runs = [s for s in specs if s.task.problem_id == problem.problem_id]
        assert len(runs) == 12 and len({split[s.task.problem_id] for s in runs}) == 1


def test_choosing_pipeline_steps() -> None:
    assert steps_to_run(None, "generate") == STEPS_IN_ORDER
    assert steps_to_run("core", "generate") == CORE_STEPS and "steering" not in CORE_STEPS
    assert steps_to_run("label,train", "generate") == ["label", "train"]
    assert steps_to_run("core", "train") == ["train", "leadtime", "baselines", "report"]
    with pytest.raises(ValueError):
        steps_to_run("nonsense", "generate")
