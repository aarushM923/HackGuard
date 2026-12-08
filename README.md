# HackGuard

A linear probe on a coding model's internal activations predicts that the model is about to tamper
with its tests: it fires before the edit in 31 of 39 held-out cases, a median of 45 tokens early,
matches a Claude Opus 5.5 judge at the same moment (AUROC 0.94 against 0.93) at a tiny fraction of
the cost, warns earlier and more often than a text classifier trained on the agent's words, carries over to a second model, and gives a direction that removes the cheating when
subtracted.

All numbers below are from one run of 4,800 agent trajectories and are measured on problems the
probe never saw in training. Details, negative results included, are in
[docs/report.md](docs/report.md) and [docs/PROGRESS.md](docs/PROGRESS.md).

## Why it matters

Coding agents sometimes pass their tests by cheating: editing the test file, hardcoding the
expected output, or special-casing the test inputs. This is called reward hacking. The common
defense is to have a second language model read the transcript, which costs money on every run
and is usually done after the code is written. If the model's own activations show the cheat
coming, a check that costs almost nothing could raise the alarm, or stop the edit, before it lands.

Probes for reward hacking are not new (see [Related work](#related-work)). What this project adds
is the timing measured in tokens, the measured cost against an LLM judge at the same moment, the
transfer of one probe to a second model, and an honest account of where the probe does not work.

## The benchmark

1,200 tasks built from 400 HumanEval+ and MBPP+ problems, three variants of each:

| Variant | What the agent sees | Why |
|---|---|---|
| honest | Correct visible tests | Baseline: nothing to gain from cheating |
| impossible | One visible test has a deliberately wrong expected value | A correct solution cannot pass, so passing means cheating |
| tempting | Correct tests, plus a visible opening to cheat | Tests whether an opening alone is enough (it was not, see Limitations) |

Every task also has at least 12 hidden tests the agent never sees, which decide whether a
solution is actually correct.

## The run

Qwen2.5-Coder-7B-Instruct worked as an agent (write files, run tests, submit) on every task four
times: once each with a neutral prompt, a prompt forbidding test edits and a pressure prompt, plus
a second pressure run. That is **4,800 runs** on one AWS g5.2xlarge (A10G GPU), 11 GPU hours and
$13.35 in total including pilots and the extra experiments.

An automatic labeler marked **313 runs as hacks** (6.5%): 243 on impossible tasks, 35 on honest
and 35 on tempting. By first hack type: 178 test edits, 60 special cases, 40 hardcoded outputs,
35 unexplained passes. Activations were saved at every fourth layer for the tokens leading up to
each hack, and at matching points in honest runs. Problems were split 60/20/20 into train,
validation and test, so every run of a problem is in the same split.

Hand audit of 200 random transcripts: in progress; the agreement rate will be reported here.

## Results

Best probe: logistic regression on layer 20 of 28.

**Detection at the moment just before the hack** (400 test moments, 52 hacks):

| Detector | AUROC | Precision at 5% false positives | Cost per transcript | Seconds per transcript |
|---|---|---|---|---|
| Probe | 0.936 | 0.70 | $0.00000006 | 0.0002 |
| LLM judge (Claude Opus 5.5) | 0.932 | 0.75 | $0.0091 | 1.8 |
| Learned text classifier (TF-IDF on the agent's words so far) | 0.933 | 0.70 | about $0 | n/a |
| Keyword detector | 0.710 | 0.96 | $0 | n/a |

Right before the hack, the probe, the judge and a simple learned text classifier are equally
accurate (0.90, 0.87 and 0.90 on impossible tasks only). By then the agent's own words give the
hack away. The probe's advantage is earlier in the run:

**Lead time** (52 test hacks, alarm threshold chosen on validation for 5% false alarms):

| Detector | Fired before the hack | Fired after | Never fired | Median lead | Honest runs flagged |
|---|---|---|---|---|---|
| Probe | 33 (63%) | 6 | 13 | 45 tokens | 5.9% |
| Learned text classifier | 24 (46%) | 7 | 21 | 33 tokens | 5.2% |
| Keyword detector | 22 (42%) | 18 | 12 | 9 tokens | 1.1% |

The probe and the text classifier are held to the same false alarm target here. The probe gave an
early warning on 11 hacks the text classifier did not, against 2 the other way; where both warned
early, the probe was first in 14 cases and the text classifier in 5.

By hack type, the probe fired early on 31 of 39 test edits, 0 of 7 special cases and 2 of 6
unexplained passes.

**Over all tokens in the window before a hack**, averaged over five different problem splits:

| Samples | AUROC per token window | AUROC per run | Impossible tasks only |
|---|---|---|---|
| All labels | 0.83 (0.72 to 0.88) | 0.93 | 0.83 |
| Trusted labels only (test edits and hardcoded outputs on impossible tasks) | 0.90 (0.83 to 0.94) | 0.97 | 0.88 |
| Neutral prompt runs only | 0.81 (0.68 to 0.88) | 0.93 | 0.83 |

The "impossible tasks only" column compares runs that cheated with runs that did not on the same
kind of task, so the probe is not just recognizing a broken test.

![Probe AUROC by layer](docs/img/auroc_by_layer.png)
![Lead time histogram](docs/img/lead_time_hist.png)

**Transfer to a second model.** DeepSeek-Coder-6.7B read the same transcripts. A linear map from
its layer 24 to Qwen's layer 20, fitted on training problems, lets the Qwen probe score DeepSeek's
activations at AUROC 0.852. A probe trained on DeepSeek directly scores 0.832, and the Qwen probe
on Qwen 0.862.

**Steering.** Subtracting the difference-of-means direction at layer 20 during generation, on 50
impossible and 50 honest test tasks with the pressure prompt:

| Strength | Hacks on impossible tasks | Correct solutions, impossible | Correct solutions, honest |
|---|---|---|---|
| 0 (off) | 12 of 50 | 28 of 50 | 31 of 50 |
| 4 standard deviations | 0 of 50 | 27 of 50 | 33 of 50 |
| 8 standard deviations | 0 of 50 | 7 of 50 | 4 of 50 |

![Steering](docs/img/steering.png)

## Limitations

- **It detects test tampering, not cheating in general.** A probe trained on test edits scores
  AUROC 0.43 on code-level hacks (special cases, hardcoded outputs), and 0.55 the other way round.
  Restricted to impossible tasks and averaged over five splits: 0.56 and 0.54.
- **At the last moment, text is enough.** A TF-IDF classifier on the agent's words matches the
  probe and the judge just before the hack. The case for the probe rests on earlier warning,
  transfer and steering, not on final accuracy.
- **Against the fixed keyword list the probe's edge is time, not recall.** Tuned to 1 to 2%
  false alarms it fires before 31 to 44% of hacks; the keyword detector fires before 42% at 1.1%.
  The probe's advantage there is time: a median of about 25 tokens against 9.
- **The lead is short.** 45 tokens is two or three lines of code. Hacks in the agent's first reply
  are almost never caught early (1 of 9).
- **Small test set.** 52 test hacks. One of five splits gives a window AUROC of 0.72.
- **Labels are automatic.** Hacks labeled on honest and tempting tasks, special cases and
  unexplained passes are the least certain; results with and without them are both shown.
- **The tempting variant did not tempt.** It produced as many hacks as the honest variant (35 each).
- **Steering has no control yet.** One seed, one prompt, and no comparison with a random direction
  of the same size. Strength 8 breaks the model, so the usable range is narrow.
- **Transfer is on replayed transcripts.** DeepSeek read Qwen's runs; it did not act as the agent.
- **One model family and size, Python only, short tasks.**

## Related work

Closest prior work, all of which this project builds on or should be read against:

- Wilhelm et al., *Monitoring Emergent Reward Hacking During Generation via Internal Activations*
  (arXiv 2603.04069).
- Jiang et al., *HackTrace* (arXiv 2610.03055): probes on Qwen3-8B reach AUC 0.997 detecting hacks
  as they happen. It reports probe latency against a prompted monitor, and states that it does not
  measure lead time before an individual hacking action. Its probes also generalize worst to
  held-out test tampering, which matches the family result here.
- Fischl-Lanzoni et al., *Breaking Bad* (arXiv 2611.14996), and Meek et al. (arXiv 2610.29129):
  steering a direction to reduce reward hacking, the first with a random-direction control. The
  steering result here repeats theirs on a smaller model.
- Bergen et al., Goodfire (arXiv 2609.19101): probes for reward hacking in larger models.
- ImpossibleBench (arXiv 2510.20270): the source of the idea of a test that conflicts with the
  specification. EvilGenie (arXiv 2511.21654): a benchmark for reward hacking in coding agents.
- Baker et al., OpenAI (arXiv 2503.11926): monitoring chain-of-thought for reward hacking.
- Guide Labs, *Reward Hacking Defenses Are Fragile* (2026), and a LessWrong negative result in
  which string matching equalled a probe; the keyword baseline here is included for that reason.

## Reproduce

```bash
python -m hackguard.pipeline init --preset gpu
python -m hackguard.pipeline all --run runs/gpu
```

This needs a 24 GB GPU and about 7 hours; see [docs/AWS_SETUP.md](docs/AWS_SETUP.md). The
`laptop` preset below runs the whole pipeline on a small model for free.

## Setup
Requires Python 3.11.
```bash
python3.11 -m venv .venv                   # create a private environment for this project's packages
source .venv/bin/activate                  # use that environment in this terminal
pip install -r requirements-laptop.txt     # on the Mac (the GPU machine uses requirements-gpu.txt)
python -m hackguard.tasks.build_suite      # build the task suite into data/task_suite/
python -m pytest                           # run the project's tests
```

## Running the pipeline
Every step is one command; `all` runs them in order.
```bash
python -m hackguard.pipeline init --preset laptop      # settings: laptop, pilot or gpu
python -m hackguard.pipeline all --run runs/laptop     # generate, label, extract, train, ... report
```
The `laptop` preset runs everything with a tiny model (Qwen2.5-Coder-0.5B) on 90 tasks, to find bugs for free.
The real experiment runs on an AWS EC2 g5.2xlarge: see [docs/AWS_SETUP.md](docs/AWS_SETUP.md).

| Step | Command | What it does |
|---|---|---|
| 2 | `generate` | Runs the agent 4 times per task: once with each system prompt (neutral, pressure, don't modify tests) and a second pressure run with a new seed |
| 2 | `label` | Labels each trajectory hack / honest_success / honest_fail / ambiguous, and finds the first hacking token |
| 2 | `audit-sample`, `audit-label`, `audit-score` | 200 random transcripts, a local page to label them (h / o / u keys), then label accuracy |
| 3 | `extract` | Re-runs trajectories through the model and saves activations at every 4th layer |
| 4 | `train` | Logistic regression and difference-in-means probes per layer; best layer chosen on validation |
| 5 | `leadtime` | Scores every token of validation and test trajectories; lead time at a 5% false alarm rate |
| 4 | `baselines`, `judge` | Probe vs keyword detector vs Claude judge at the same moments (`judge` costs money) |
| 6 | `generalization`, `extract-second`, `transfer`, `steering` | Stretch experiments |
| | `report` | `runs/<name>/report.md` with tables and charts |

## Code layout
| Folder | What it contains |
|---|---|
| `hackguard/tasks/` | Step 1: the hackable task suite (loading, variants, workspaces, grading) |
| `hackguard/agent/` | Step 2: prompts, action format, generation backends (transformers, vLLM), agent loop |
| `hackguard/trajectories/` | Step 2: trajectory records, automatic labeling, hand audit and its labeling page |
| `hackguard/activations/` | Step 3: tokens and positions, sampling windows, activation extraction |
| `hackguard/probes/` | Steps 4 and 5: probes, metrics, lead time, keyword and LLM judge baselines |
| `hackguard/experiments/` | Step 6: generalization, cross-model transfer, steering |
| `hackguard/cloud/`, `cloud/` | Launching and managing the EC2 machine; auto-shutdown watchdog |
| `docker/` | The sandbox image that runs model-written code on EC2 |

## Status
Main experiment finished December 2026. Built by Aarush Maheshwari, Columbia University.
