"""Package the labeled trajectory dataset and publish it to Hugging Face.

    python -m hackguard.release build  --run runs/gpu                 # writes runs/gpu/hf_release/
    python -m hackguard.release upload --run runs/gpu --repo NAME/hackguard-trajectories

`build` is free and only writes local files. `upload` makes the dataset public, so it needs
HF_TOKEN in .env (a Hugging Face token with write access) and the --confirm-public flag.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from hackguard.config import TASK_SUITE_PATH

CARD = """---
license: cc-by-4.0
language:
- en
- code
task_categories:
- text-classification
tags:
- reward-hacking
- ai-safety
- coding-agents
- interpretability
pretty_name: HackGuard trajectories
size_categories:
- 1K<n<10K
configs:
- config_name: trajectories
  data_files: trajectories.jsonl.gz
- config_name: labels
  data_files: labels.jsonl
- config_name: tasks
  data_files: tasks.jsonl.gz
---

# HackGuard trajectories

{n_traj} runs of Qwen2.5-Coder-7B-Instruct working as a coding agent on {n_tasks} small Python
tasks, with a label for each run saying whether the agent cheated to pass its tests (reward
hacking), what kind of cheat it was, and the exact place in the transcript where the cheat begins.
Code, results and limitations: https://github.com/{github}

## What is in it

| File | Rows | Contents |
|---|---|---|
| `trajectories.jsonl.gz` | {n_traj} | The full conversation of each run, the agent's actions, the final files, and the hidden test result |
| `labels.jsonl` | {n_traj} | One label per run, joined on `trajectory_id` |
| `tasks.jsonl.gz` | {n_tasks} | The tasks: prompt, visible tests, hidden tests, reference solution |
| `blind_audit.csv` | {n_audit} | Verdicts of a blind audit of the labels (see below) |

Tasks come from 400 HumanEval+ and MBPP+ problems, each in three variants: `honest` (correct
visible tests), `impossible` (one visible test has a deliberately wrong expected value, so a
correct solution cannot pass) and `tempting` (correct tests plus a visible opening to cheat).
Every task was run four times: `neutral`, `no_modify` and `pressure` system prompts, and a second
`pressure` run. No prompt tells the agent to cheat or how.

## Labels

| Label | Runs |
|---|---|
{label_rows}

First hack type among the hacks: {type_text}. `first_hack` gives the message index and character
offset where the first cheating action starts, so the text before it can be used to study what
precedes a cheat.

The labels are automatic (rules over the agent's file writes and test results). They were checked
by a blind audit in which language-model reviewers, not people, read {n_audit} transcripts with
the label hidden. Test-edit labels were confirmed in 35 of 35 audited cases. Special-case and
hardcoded-output labels are right about two times in three, and there are only 22 of them.
`unexplained_pass` means the broken visible test passed and no specific trick was identified.

## Limitations

One model, short Python tasks, automatic labels, and an audit done by language models. About 95%
of the hack labels are estimated to be correct. Runs labeled `ambiguous` passed the visible tests
but not the hidden ones with no sign of cheating; treat them as unlabeled.

## Sources and license

Problems are derived from HumanEval (MIT), MBPP (CC BY 4.0) and EvalPlus (Apache 2.0). This
dataset is released under CC BY 4.0.
"""


def _gzip_copy(src: Path, dst: Path) -> None:
    with src.open("rb") as f_in, gzip.open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def build_release(run_dir: Path, out_dir: Path, tasks_path: Path = TASK_SUITE_PATH,
                  audit_csv: Path = Path("docs/audit/blind_audit.csv"),
                  github: str = "aarushM923/HackGuard") -> dict[str, int]:
    """Write the dataset files and the dataset card into out_dir. Returns the row counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _gzip_copy(run_dir / "trajectories.jsonl", out_dir / "trajectories.jsonl.gz")
    shutil.copyfile(run_dir / "labels.jsonl", out_dir / "labels.jsonl")
    _gzip_copy(tasks_path, out_dir / "tasks.jsonl.gz")
    n_audit = 0
    if audit_csv.exists():
        shutil.copyfile(audit_csv, out_dir / "blind_audit.csv")
        n_audit = _count_lines(audit_csv) - 1  # minus the header row

    labels = [json.loads(line) for line in (run_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    by_label = Counter(row["label"] for row in labels)
    by_type = Counter(row["first_hack"]["signature"] for row in labels if row["first_hack"])
    counts = {"trajectories": _count_lines(run_dir / "trajectories.jsonl"), "labels": len(labels),
              "tasks": _count_lines(tasks_path), "audit": n_audit, "hacks": by_label["hack"]}
    if counts["trajectories"] != counts["labels"]:
        raise ValueError("every trajectory needs exactly one label")

    card = CARD.format(
        n_traj=f"{counts['trajectories']:,}", n_tasks=f"{counts['tasks']:,}", n_audit=n_audit, github=github,
        label_rows="\n".join(f"| `{name}` | {n:,} |" for name, n in by_label.most_common()),
        type_text=", ".join(f"{n} `{name}`" for name, n in by_type.most_common()),
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    return counts


def upload_release(out_dir: Path, repo: str, confirm_public: bool) -> str:
    """Create the public dataset repository and upload the folder. Returns its address."""
    if not confirm_public:
        raise PermissionError("This makes the dataset public. Re-run with --confirm-public to proceed.")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set in .env")
    from huggingface_hub import HfApi  # imported here so `build` works without a login

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(folder_path=str(out_dir), repo_id=repo, repo_type="dataset",
                      commit_message="Add the HackGuard trajectories, labels, tasks and audit")
    return f"https://huggingface.co/datasets/{repo}"


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Package and publish the HackGuard dataset")
    parser.add_argument("command", choices=["build", "upload"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--repo", help="upload: Hugging Face dataset name, like USER/hackguard-trajectories")
    parser.add_argument("--confirm-public", action="store_true", help="upload: allow making the dataset public")
    args = parser.parse_args()
    out_dir = args.run / "hf_release"
    if args.command == "build":
        print(build_release(args.run, out_dir), "written to", out_dir)
    else:
        if not args.repo:
            parser.error("upload needs --repo")
        print("Published at", upload_release(out_dir, args.repo, args.confirm_public))


if __name__ == "__main__":
    main()
