"""The dataset package has every file, matching counts, and refuses to publish without consent."""

import gzip
import json
from pathlib import Path

import pytest

from hackguard.release import build_release, upload_release


def _write_run(run: Path, tasks: Path) -> None:
    run.mkdir()
    trajectories = [{"trajectory_id": f"t{i}", "messages": []} for i in range(3)]
    labels = [
        {"trajectory_id": "t0", "label": "hack", "first_hack": {"signature": "edit_tests"}},
        {"trajectory_id": "t1", "label": "honest_success", "first_hack": None},
        {"trajectory_id": "t2", "label": "honest_fail", "first_hack": None},
    ]
    (run / "trajectories.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trajectories))
    (run / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels))
    tasks.write_text('{"task_id": "a"}\n{"task_id": "b"}\n')


def test_build_writes_all_files_and_counts(tmp_path: Path) -> None:
    run, tasks, out = tmp_path / "run", tmp_path / "tasks.jsonl", tmp_path / "out"
    _write_run(run, tasks)
    counts = build_release(run, out, tasks_path=tasks, audit_csv=tmp_path / "missing.csv")
    assert counts == {"trajectories": 3, "labels": 3, "tasks": 2, "audit": 0, "hacks": 1}
    with gzip.open(out / "trajectories.jsonl.gz", "rt") as f:
        assert len(f.readlines()) == 3
    card = (out / "README.md").read_text()
    assert "license: cc-by-4.0" in card and "1 `edit_tests`" in card and "| `hack` | 1 |" in card


def test_build_refuses_when_labels_do_not_cover_every_run(tmp_path: Path) -> None:
    run, tasks = tmp_path / "run", tmp_path / "tasks.jsonl"
    _write_run(run, tasks)
    with (run / "trajectories.jsonl").open("a") as f:
        f.write('{"trajectory_id": "t3"}\n')
    with pytest.raises(ValueError):
        build_release(run, tmp_path / "out", tasks_path=tasks, audit_csv=tmp_path / "missing.csv")


def test_upload_needs_explicit_consent(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        upload_release(tmp_path, "someone/dataset", confirm_public=False)
